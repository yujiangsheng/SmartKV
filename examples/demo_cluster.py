"""Demo 6：多实例集群 + 跨会话前缀复用 + 路由热点统计。

无需 Ollama。本示例展示当集群里有多台实例时：
- cache-aware 路由如何把"同前缀"的请求黏在同一台实例上（提高本地命中）；
- 跨会话同前缀照样能命中；
- 三层 tier 的占用差异（哪一层热、哪一层冷）。
"""

from __future__ import annotations

import json
from collections import Counter

from smartkv import SmartKVAgent
from smartkv.llm.base import LLMBackend, LLMResponse
from smartkv.routing.instance import InstanceRole


class _MockBackend(LLMBackend):
    def __init__(self) -> None:
        self.model_id = "mock-cluster:1b"
        self.num_layers = 6
        self.bytes_per_token_per_layer = 256

    def generate(self, prompt, *, cached_prefix_tokens=0, max_tokens=256, temperature=0.7):
        return LLMResponse(
            text="ok",
            prompt_tokens=len(prompt.split()),
            completion_tokens=1,
            cached_prefix_tokens=cached_prefix_tokens,
        )


SHARED_PREFIX = (
    "你是一名 LLM 系统工程师。背景：KV cache 是 Transformer 推理"
    "中最重要的中间状态，用来避免重复计算。\n问题："
)
QUESTIONS = [
    "什么是 disaggregated prefill / decode？",
    "为什么 SSM 状态不应跨实例共享？",
    "DualPath 是怎样并行装载 KV 的？",
    "Cache-aware routing 的打分公式怎么设？",
    "三层 offload 的取舍是什么？",
    "PagedAttention 与块状 KV 有何区别？",
    "如何评估 KV 命中率与传输带宽？",
    "RDMA 与 NVLink 在 KV 装载上的差异？",
]


def main() -> None:
    agent = SmartKVAgent(
        backend=_MockBackend(),
        memory_capacity_bytes=128 * 1024 * 1024,
        nvme_capacity_bytes=512 * 1024 * 1024,
    )
    # 4 实例集群：1 hybrid（默认 node-0）+ 1 prefill + 2 decode
    agent.add_instance("prefill-A", role=InstanceRole.PREFILL, address="rack-1")
    agent.add_instance("decode-A", role=InstanceRole.DECODE, address="rack-1")
    agent.add_instance("decode-B", role=InstanceRole.DECODE, address="rack-2")

    print(f"[集群] 已注册 {len(agent.registry.all())} 个实例:")
    for inst in agent.registry.all():
        print(f"  - {inst.instance_id:<10} role={inst.role.value:<7} addr={inst.address}")
    print()

    # 第一阶段：6 个 session 各跑全部 8 个问题，构建出"哪个 session 上过哪个前缀"
    inst_counter: Counter[str] = Counter()
    cached_growth = []
    for sid_idx in range(6):
        sid = f"sess-{sid_idx}"
        for q in QUESTIONS:
            r = agent.chat(sid, SHARED_PREFIX + q, max_tokens=4)
            inst_counter[r.decision.instance.instance_id] += 1
            if sid == "sess-0":
                cached_growth.append(r.cached_tokens)

    print("[路由热点] (越大说明该实例越被'黏住')")
    for inst_id, n in inst_counter.most_common():
        bar = "█" * (n * 30 // max(inst_counter.values()))
        print(f"  {inst_id:<10} {n:>3}  {bar}")
    print()

    print(f"[sess-0 命中曲线] cached_tokens / 轮次: {cached_growth}")
    print(f"  → 第 1 轮 {cached_growth[0]} → 第 {len(cached_growth)} 轮 {cached_growth[-1]}")
    print()

    # 第二阶段：一个全新 session 重复问相同问题 → 应直接命中其它 session 的前缀
    print("[跨会话同前缀]")
    for q in QUESTIONS[:3]:
        r = agent.chat("brand-new-sess", SHARED_PREFIX + q, max_tokens=4)
        print(f"  Q: {q[:30]:<30} → {r.decision.instance.instance_id} | "
              f"cached={r.cached_tokens} tok | hit={r.decision.cache_hit}")
    print()

    print("[Cluster 状态]")
    summary = agent.cluster_summary()
    for inst_id, info in summary.items():
        tiers = info["tiers"]

        def _mb(t: str) -> str:
            if t not in tiers:
                return "—"
            used = tiers[t]["used_bytes"] / 1024 / 1024
            cap = tiers[t]["capacity_bytes"] / 1024 / 1024
            return f"{used:>5.1f}/{cap:.0f}MB"

        print(
            f"  {inst_id:<10} hit={info['hit_rate']:.1%} "
            f"mem={_mb('memory'):<14} nvme={_mb('nvme'):<14} dist={_mb('distributed')}"
        )
    print()
    print("提示：要看完整 JSON，请把上面的 summary 直接 json.dumps 出来。")


if __name__ == "__main__":
    main()
