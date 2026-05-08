"""Demo 4：混合架构模型的逐层 KV 策略。

演示如何为一个"混合 Attention + SSM + MoE"的模型分别定义层策略，并观察
不同层的 KV 块被分发到不同的 tier。
"""

from __future__ import annotations

import json

from smartkv import SmartKVAgent
from smartkv.kv.hybrid import LayerKind, LayerStrategy
from smartkv.llm.base import LLMBackend, LLMResponse


class MockHybridBackend(LLMBackend):
    """假装是一个 12 层混合模型：0-3 full-attn, 4-7 sliding, 8-9 SSM, 10-11 MoE."""

    def __init__(self) -> None:
        self.model_id = "mock-hybrid:1b"
        self.num_layers = 12
        self.bytes_per_token_per_layer = 256

    def generate(self, prompt, *, cached_prefix_tokens=0, max_tokens=256, temperature=0.7):
        return LLMResponse(
            text="（mock 输出）" + prompt[-40:],
            prompt_tokens=len(prompt.split()),
            completion_tokens=10,
            cached_prefix_tokens=cached_prefix_tokens,
        )


def configure_layers(agent: SmartKVAgent, model_id: str) -> None:
    reg = agent.strategies
    # 层 0..3 → full attention，放 RAM
    for layer in range(0, 4):
        reg.set_layer(model_id, layer, LayerStrategy(
            kind=LayerKind.FULL_ATTENTION,
            block_tokens=128,
            preferred_tier="memory",
            spill_tier="nvme",
        ))
    # 层 4..7 → sliding window，直接放 NVMe，10 分钟过期
    for layer in range(4, 8):
        reg.set_layer(model_id, layer, LayerStrategy(
            kind=LayerKind.SLIDING_WINDOW,
            block_tokens=64,
            preferred_tier="nvme",
            spill_tier="distributed",
            window_size=2048,
            ttl_seconds=600,
        ))
    # 层 8..9 → SSM 状态，放 RAM 但不跨实例共享（强耦合于序列）
    for layer in range(8, 10):
        reg.set_layer(model_id, layer, LayerStrategy(
            kind=LayerKind.SSM_MAMBA,
            block_tokens=1,
            preferred_tier="memory",
            spill_tier="memory",
            is_state_cache=True,
            shareable=False,
        ))
    # 层 10..11 → MoE expert KV，放 NVMe，spill 到分布式
    for layer in range(10, 12):
        reg.set_layer(model_id, layer, LayerStrategy(
            kind=LayerKind.MOE_EXPERT,
            block_tokens=256,
            preferred_tier="nvme",
            spill_tier="distributed",
        ))


def main() -> None:
    backend = MockHybridBackend()
    agent = SmartKVAgent(backend=backend, memory_capacity_bytes=1 << 20)
    configure_layers(agent, backend.model_id)

    # 打印一下每层策略，确认配置生效
    print("Per-layer KV strategy:")
    for layer in range(backend.num_layers):
        s = agent.strategies.get(backend.model_id, layer)
        print(
            f"  L{layer:>2}  kind={s.kind.value:<16} "
            f"tier={s.preferred_tier:<11} spill={s.spill_tier:<11} "
            f"block={s.block_tokens:<4} share={s.shareable}"
        )

    # 跑两轮对话，让 KV 真的写进各层
    for q in ["你好。", "继续上一句的内容。"]:
        agent.chat("hybrid-demo", q, max_tokens=16)

    print("\nCluster 状态：")
    print(json.dumps(agent.cluster_summary(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
