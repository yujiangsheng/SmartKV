"""混合 attention 模型的逐层 KV 策略。

新一代混合架构（如 Jamba、Mamba-2 + Attention、DeepSeek-MoE、Qwen-MoE
等）在不同层使用不同的注意力/状态机制，对 KV cache 的需求差异巨大：

- Full attention 层    : KV 张量 O(seq) 大小，命中率高，应优先放在 RAM。
- Sliding-window 层    : 只保留窗口内的 KV，可以频繁淘汰，放 NVMe 即可。
- SSM / Mamba 层       : 没有 KV，但有压缩的隐藏状态（"state cache"），
                         体积小但必须随会话流动，宜放 RAM 且快速广播。
- MoE expert 层        : KV 大小依赖被激活的专家，按 expert 分片。
- Cross-attention 层   : 与 encoder 输出耦合，可全量预取并复用。

策略对象告知 KV 池：是否分块、目标 tier、TTL、是否允许跨实例共享。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional


class LayerKind(str, Enum):
    FULL_ATTENTION = "full_attention"
    SLIDING_WINDOW = "sliding_window"
    SSM_MAMBA = "ssm_mamba"
    MOE_EXPERT = "moe_expert"
    CROSS_ATTENTION = "cross_attention"


@dataclass(frozen=True)
class LayerStrategy:
    """单层的 KV 缓存策略。"""

    kind: LayerKind
    block_tokens: int = 128            # 每块覆盖的 token 数
    preferred_tier: str = "memory"     # memory | nvme | distributed
    spill_tier: str = "nvme"           # 内存满了往哪儿降
    ttl_seconds: Optional[float] = None
    shareable: bool = True             # 是否可跨实例共享（影响分布式池）
    window_size: Optional[int] = None  # sliding-window 专用
    # SSM/Mamba 的状态体积通常很小，无需分块
    is_state_cache: bool = False


class HybridStrategyRegistry:
    """按 (model_id, layer_id) 提供策略；缺省退化为 full attention。"""

    DEFAULT_FULL = LayerStrategy(
        kind=LayerKind.FULL_ATTENTION,
        block_tokens=128,
        preferred_tier="memory",
        spill_tier="nvme",
    )
    DEFAULT_SLIDING = LayerStrategy(
        kind=LayerKind.SLIDING_WINDOW,
        block_tokens=64,
        preferred_tier="nvme",
        spill_tier="distributed",
        window_size=4096,
        ttl_seconds=600.0,
    )
    DEFAULT_SSM = LayerStrategy(
        kind=LayerKind.SSM_MAMBA,
        block_tokens=1,
        preferred_tier="memory",
        spill_tier="memory",
        is_state_cache=True,
        shareable=False,  # SSM 状态强耦合于序列，跨实例迁移而非共享
    )
    DEFAULT_MOE = LayerStrategy(
        kind=LayerKind.MOE_EXPERT,
        block_tokens=256,
        preferred_tier="nvme",
        spill_tier="distributed",
    )

    def __init__(self) -> None:
        self._table: Dict[str, Dict[int, LayerStrategy]] = {}

    def set_layer(self, model_id: str, layer_id: int, strategy: LayerStrategy) -> None:
        self._table.setdefault(model_id, {})[layer_id] = strategy

    def set_model(self, model_id: str, strategies: Dict[int, LayerStrategy]) -> None:
        self._table[model_id] = dict(strategies)

    def get(self, model_id: str, layer_id: int) -> LayerStrategy:
        return self._table.get(model_id, {}).get(layer_id, self.DEFAULT_FULL)

    # ---------- 预置布局 ----------
    def register_jamba_like(
        self,
        model_id: str,
        num_layers: int = 32,
        attn_every: int = 8,
    ) -> None:
        """Jamba 风格：每 ``attn_every`` 层插一个 full attention，其余为 SSM。"""
        plan: Dict[int, LayerStrategy] = {}
        for layer in range(num_layers):
            if layer % attn_every == 0:
                plan[layer] = self.DEFAULT_FULL
            else:
                plan[layer] = self.DEFAULT_SSM
        self.set_model(model_id, plan)

    def register_sliding_window_model(
        self,
        model_id: str,
        num_layers: int = 32,
        window_size: int = 4096,
    ) -> None:
        plan: Dict[int, LayerStrategy] = {
            layer: LayerStrategy(
                kind=LayerKind.SLIDING_WINDOW,
                block_tokens=64,
                preferred_tier="memory",
                spill_tier="nvme",
                window_size=window_size,
            )
            for layer in range(num_layers)
        }
        self.set_model(model_id, plan)
