"""SmartKVAgent —— 顶层智能体。

把 KV 缓存池、cache-aware 路由器、混合策略与本地 Ollama 后端编织起来：

1. 收到 ``chat(session_id, message)`` 后：
   a. 维护会话级别 token 历史 → 把历史 + 新消息编码成 token 序列。
   b. 调用 :class:`CacheAwareRouter` 选择实例（优先持有相关前缀者）。
   c. 在该实例的 KV 池里按层做 longest-prefix-match：命中部分通过
      DualPath / NVLink / RDMA 传输层加载，未命中部分由 LLM 重新 prefill。
   d. 调用 Ollama 生成回复；把新生成 token 对应的 KV 块写回池中，并把
      该会话前缀登记到全局前缀树，供后续 cache-aware 路由复用。
2. 同一 session 反复对话时，前缀越来越长，命中率持续提升 → 加速推理；
   会话历史以 KV 形态保留在多层池中 → 改善"长期记忆"。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from smartkv.kv.entry import KVEntry, KVKey, hash_tokens
from smartkv.kv.hybrid import HybridStrategyRegistry
from smartkv.kv.pool import KVCachePool
from smartkv.kv.prefix import PrefixTree
from smartkv.kv.tiers import DistributedTier, MemoryTier, NVMeTier
from smartkv.kv.transport import (
    DualPathTransport,
    KVTransport,
    NVLinkTransport,
    RDMATransport,
)
from smartkv.llm.base import LLMBackend, LLMResponse, SimpleTokenizer, Tokenizer
from smartkv.llm.ollama_client import OllamaBackend
from smartkv.routing.instance import Instance, InstanceRegistry, InstanceRole
from smartkv.routing.router import CacheAwareRouter, RoutingDecision


# --------------------------------------------------------------------------- #
@dataclass
class ChatTurn:
    role: str
    content: str


@dataclass
class Session:
    session_id: str
    history: List[ChatTurn] = field(default_factory=list)
    token_prefix: List[int] = field(default_factory=list)


@dataclass
class ChatResult:
    text: str
    decision: RoutingDecision
    cached_tokens: int
    new_tokens: int
    bytes_loaded: int
    transfer_bandwidth_gbps: float
    backend_response: LLMResponse


# --------------------------------------------------------------------------- #
class SmartKVAgent:
    """SmartKV 智能体 —— 加速 LLM 推理并改善长程记忆能力。

    技能（Skills）
    --------------
    1. **三层 KV Offload**：RAM → NVMe SSD → 分布式 FS（Ceph/3FS/Lustre/NFS）。
       命中下层时自动晋升，RAM 满时按 LRU spill 到下层；分布式池作为
       "冷 KV"的最终归宿，让长会话/历史前缀不会被淘汰。
    2. **混合架构 KV 策略**：每个 (model, layer) 独立配置策略——full
       attention / sliding window / SSM-Mamba / MoE expert / cross
       attention，按层选 tier、TTL、是否可跨实例共享、块大小。
    3. **Cache-aware Routing**：路由器与 KV 池共享一棵全局前缀树
       (:class:`PrefixTree`)；优先把请求送到已经持有相关前缀的实例，
       未命中时回退到最闲实例 + 分布式池预取。
    4. **多路径数据通路**：NVLink (多链路聚合) + RDMA + DualPath
       (从 prefill 与 decode 实例并行装载 KV 的不同分片)。
    5. **长程记忆**：会话历史以 KV 形式驻留三层池中；同一 session 反复
       对话时命中前缀单调增长，跨 session 同前缀同样能复用。
    6. **本地 Ollama 后端**：默认 ``qwen2.5``；通过 ``OllamaBackend(model_id=...)``
       即可热切换任意已 ``ollama pull`` 的模型；零三方依赖。

    缺省构造
    --------
    单实例 + 三层存储 + DualPath(NVLink 900Gbps×4 + RDMA 400Gbps) + Ollama qwen2.5。
    通过 :meth:`add_instance` 注册更多 ``prefill`` / ``decode`` / ``hybrid``
    实例即可组成集群。

    Examples
    --------
    >>> from smartkv import SmartKVAgent
    >>> from smartkv.llm.ollama_client import OllamaBackend
    >>> agent = SmartKVAgent(backend=OllamaBackend(model_id="qwen2.5"))
    >>> r = agent.chat("session-A", "请用一句话解释 KV cache。")
    >>> print(r.text, r.cached_tokens, r.transfer_bandwidth_gbps)

    集群形态：

    >>> from smartkv.routing import InstanceRole
    >>> agent.add_instance("prefill-1", role=InstanceRole.PREFILL, address="rack-1")
    >>> agent.add_instance("decode-1",  role=InstanceRole.DECODE,  address="rack-1")
    >>> agent.strategies.register_jamba_like("qwen2.5", num_layers=28, attn_every=8)
    """

    def __init__(
        self,
        *,
        backend: Optional[LLMBackend] = None,
        tokenizer: Optional[Tokenizer] = None,
        nvme_root: str | os.PathLike[str] = "./.smartkv/nvme",
        distributed_root: str | os.PathLike[str] = "./.smartkv/distributed",
        memory_capacity_bytes: int = 2 * 1024 * 1024 * 1024,
        nvme_capacity_bytes: int = 32 * 1024 * 1024 * 1024,
        distributed_capacity_bytes: int = 1024 * 1024 * 1024 * 1024,
        use_dualpath: bool = True,
        instance_id: str = "node-0",
        role: InstanceRole = InstanceRole.HYBRID,
        system_prompt: Optional[str] = None,
    ) -> None:
        self.backend: LLMBackend = backend or OllamaBackend()
        self.tokenizer: Tokenizer = tokenizer or SimpleTokenizer()
        self.system_prompt = system_prompt
        self.strategies = HybridStrategyRegistry()
        self.prefix_tree = PrefixTree()
        self.registry = InstanceRegistry()

        # 共享分布式池（所有实例都看得到同一目录）
        Path(distributed_root).mkdir(parents=True, exist_ok=True)
        self._dist_root = distributed_root
        self._dist_capacity = distributed_capacity_bytes
        self._nvme_root = nvme_root
        self._nvme_capacity = nvme_capacity_bytes
        self._mem_capacity = memory_capacity_bytes
        self._use_dualpath = use_dualpath

        # 默认建一个本地实例
        self.add_instance(instance_id=instance_id, role=role)

        self.router = CacheAwareRouter(self.registry, self.prefix_tree)
        self.sessions: Dict[str, Session] = {}

    # ---------------- cluster ----------------
    def add_instance(
        self,
        instance_id: str,
        *,
        role: InstanceRole = InstanceRole.HYBRID,
        address: str = "local",
        max_concurrent: int = 8,
    ) -> Instance:
        memory = MemoryTier(capacity_bytes=self._mem_capacity)
        nvme = NVMeTier(
            root=Path(self._nvme_root) / instance_id,
            capacity_bytes=self._nvme_capacity,
        )
        distributed = DistributedTier(
            mount_root=self._dist_root,
            capacity_bytes=self._dist_capacity,
        )
        transport = self._build_transport()
        pool = KVCachePool(
            instance_id=instance_id,
            memory=memory,
            nvme=nvme,
            distributed=distributed,
            strategies=self.strategies,
            prefix_tree=self.prefix_tree,
            transport=transport,
        )
        instance = Instance(
            instance_id=instance_id,
            role=role,
            pool=pool,
            address=address,
            max_concurrent=max_concurrent,
        )
        self.registry.add(instance)
        return instance

    def _build_transport(self) -> KVTransport:
        nvlink = NVLinkTransport(bandwidth_gbps=900.0, num_links=4)
        rdma = RDMATransport(bandwidth_gbps=400.0)
        if self._use_dualpath:
            # prefill 端走 NVLink，decode 端走 RDMA，二者并行 → 最大化聚合带宽
            return DualPathTransport(prefill_path=nvlink, decode_path=rdma)
        return nvlink

    # ---------------- chat ----------------
    def chat(
        self,
        session_id: str,
        message: str,
        *,
        max_tokens: int = 256,
        temperature: float = 0.7,
    ) -> ChatResult:
        """与智能体进行一轮对话。

        步骤：构造 prompt → tokenize → cache-aware 路由 → 通过传输层装载
        命中前缀的 KV → 调 LLM 生成 → 把新 KV 写回池并登记前缀。

        Parameters
        ----------
        session_id:
            会话标识。同一 session 的历史会被维护并参与下一轮 prompt 拼接，
            历史 KV 也因而能被前缀树命中。
        message:
            用户本轮的输入。
        max_tokens:
            生成 token 上限（透传给后端）。
        temperature:
            采样温度（透传给后端）。

        Returns
        -------
        :class:`ChatResult`
            包含模型输出、路由决策、KV 命中/装载统计与原始后端响应。
        """
        session = self.sessions.setdefault(session_id, Session(session_id=session_id))
        # 1) 拼 prompt + tokenize
        full_prompt = self._build_prompt(session, message)
        tokens = self.tokenizer.encode(full_prompt)

        # 2) 路由
        decision = self.router.route(tokens, prefer_role=InstanceRole.HYBRID)
        instance = decision.instance
        instance.in_flight += 1
        try:
            # 3) 取缓存的前缀 KV（按层），统计搬运带宽
            cached_tokens = (
                decision.prefix_match.matched_tokens if decision.cache_hit else 0
            )
            keys = self._kv_keys_for_prefix(tokens[:cached_tokens])
            _, transfer_stats = instance.pool.fetch_many(keys)

            # 4) 调 LLM 推理
            response = self.backend.generate(
                prompt=full_prompt,
                cached_prefix_tokens=cached_tokens,
                max_tokens=max_tokens,
                temperature=temperature,
            )

            # 5) 把"新增 KV"写回池，并登记前缀。
            #    新增 = 未命中的 prompt prefill 部分 + 生成的 completion 部分，
            #    即 [cached_tokens:] —— 这样下一轮才能命中本轮 prefill 出的 KV。
            new_tokens = self.tokenizer.encode(response.text)
            full_tokens = tokens + new_tokens
            self._store_kv_for(instance, full_tokens, only_new_from=cached_tokens)
            instance.pool.register_prefix(full_tokens)

            # 6) 更新会话
            session.history.append(ChatTurn("user", message))
            session.history.append(ChatTurn("assistant", response.text))
            session.token_prefix = full_tokens

            return ChatResult(
                text=response.text,
                decision=decision,
                cached_tokens=cached_tokens,
                new_tokens=len(new_tokens),
                bytes_loaded=transfer_stats.bytes_moved,
                transfer_bandwidth_gbps=transfer_stats.bandwidth_gbps,
                backend_response=response,
            )
        finally:
            instance.in_flight -= 1

    # ---------------- helpers ----------------
    def _build_prompt(self, session: Session, message: str) -> str:
        parts: List[str] = []
        if self.system_prompt:
            parts.append(f"<|system|>\n{self.system_prompt}")
        for turn in session.history:
            tag = "<|user|>" if turn.role == "user" else "<|assistant|>"
            parts.append(f"{tag}\n{turn.content}")
        parts.append(f"<|user|>\n{message}")
        parts.append("<|assistant|>\n")
        return "\n".join(parts)

    def _kv_keys_for_prefix(self, tokens: Sequence[int]) -> List[KVKey]:
        """按 (model, layer, block) 切分前缀生成 KV key 列表。"""
        if not tokens:
            return []
        keys: List[KVKey] = []
        model = self.backend.model_id
        for layer in range(self.backend.num_layers):
            strat = self.strategies.get(model, layer)
            block = max(1, strat.block_tokens)
            for b_idx, start in enumerate(range(0, len(tokens), block)):
                chunk = tokens[start : start + block]
                keys.append(
                    KVKey(
                        model_id=model,
                        layer_id=layer,
                        prefix_hash=hash_tokens(chunk),
                        block_index=b_idx,
                    )
                )
        return keys

    def _store_kv_for(
        self,
        instance: Instance,
        tokens: Sequence[int],
        *,
        only_new_from: int,
    ) -> None:
        """把 ``tokens[only_new_from:]`` 对应的新 KV 块写入实例的池。"""
        if only_new_from >= len(tokens):
            return
        model = self.backend.model_id
        bptpl = self.backend.bytes_per_token_per_layer
        for layer in range(self.backend.num_layers):
            strat = self.strategies.get(model, layer)
            block = max(1, strat.block_tokens)
            # 仅为"新增前缀"生成块，老前缀已在池中
            for b_idx, start in enumerate(range(0, len(tokens), block)):
                if start + block <= only_new_from:
                    continue
                chunk = tokens[start : start + block]
                if not chunk:
                    continue
                blob = b"\x00" * (len(chunk) * bptpl)  # 占位 KV 张量
                key = KVKey(
                    model_id=model,
                    layer_id=layer,
                    prefix_hash=hash_tokens(chunk),
                    block_index=b_idx,
                )
                entry = KVEntry(
                    key=key,
                    blob=blob,
                    num_tokens=len(chunk),
                    token_sample=tuple(chunk[:8]),
                )
                instance.pool.put(entry, tokens=tokens[: start + len(chunk)], strategy=strat)

    # ---------------- introspection ----------------
    def cluster_summary(self) -> Dict[str, Dict[str, object]]:
        out: Dict[str, Dict[str, object]] = {}
        for inst in self.registry.all():
            s = inst.pool.stats
            tiers: Dict[str, Dict[str, int]] = {}
            for tier in (inst.pool.memory, inst.pool.nvme, inst.pool.distributed):
                if tier is None:
                    continue
                tiers[tier.name] = {
                    "used_bytes": tier.used_bytes(),
                    "capacity_bytes": tier.capacity_bytes,
                }
            out[inst.instance_id] = {
                "role": inst.role.value,
                "address": inst.address,
                "in_flight": inst.in_flight,
                "max_concurrent": inst.max_concurrent,
                "hit_rate": round(s.hit_rate, 4),
                "hits_memory": s.hits_memory,
                "hits_nvme": s.hits_nvme,
                "hits_distributed": s.hits_distributed,
                "misses": s.misses,
                "bytes_promoted": s.bytes_promoted,
                "bytes_spilled": s.bytes_spilled,
                "transfers": len(s.transfers),
                "tiers": tiers,
            }
        return out
