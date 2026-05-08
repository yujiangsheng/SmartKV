"""Demo 2：多实例集群 + cache-aware 路由 + DualPath 传输。

不依赖 Ollama 也可运行 —— 用一个假 backend 让我们能在任何机器上观察
路由器/KV 池/三层存储/双路径传输的协同行为。
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from smartkv import SmartKVAgent
from smartkv.llm.base import LLMBackend, LLMResponse
from smartkv.routing.instance import InstanceRole


class EchoBackend(LLMBackend):
    """无网络依赖的假后端，把 prompt 反转作为回答。"""

    def __init__(self) -> None:
        self.model_id = "echo-mock:1b"
        self.num_layers = 8
        self.bytes_per_token_per_layer = 1024

    def generate(self, prompt: str, *, cached_prefix_tokens=0, max_tokens=256, temperature=0.7):
        text = "回声: " + prompt[-80:][::-1]
        return LLMResponse(
            text=text,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(text.split()),
            cached_prefix_tokens=cached_prefix_tokens,
        )


def main() -> None:
    agent = SmartKVAgent(
        backend=EchoBackend(),
        memory_capacity_bytes=8 * 1024 * 1024,   # 故意调小，触发 spill
        nvme_capacity_bytes=64 * 1024 * 1024,
    )
    # 再加两个实例：一个专 prefill，一个专 decode
    agent.add_instance("prefill-1", role=InstanceRole.PREFILL, address="rack-1")
    agent.add_instance("decode-1", role=InstanceRole.DECODE, address="rack-1")

    # 给 Jamba 风格的混合模型预置策略（演示混合架构 KV offload）
    agent.strategies.register_jamba_like(model_id="echo-mock:1b", num_layers=8, attn_every=4)

    # 同一会话连续多轮 → 后续轮次应命中前缀，路由也会偏向同一实例
    history_q = [
        "为什么 KV cache 能加速 LLM 推理？",
        "在上面的基础上，请进一步谈谈混合 attention 模型的 KV 策略。",
        "再继续：cache-aware routing 如何减少跨节点传输？",
        "最后：DualPath 和 NVLink 在 KV 装载上的协同？",
    ]
    for q in history_q:
        r = agent.chat("session-cluster", q, max_tokens=64)
        print("──────────")
        print(f"问: {q}")
        print(f"路由 → {r.decision.instance.instance_id} "
              f"(score={r.decision.score:.3f}; cached={r.cached_tokens} tok; "
              f"bw={r.transfer_bandwidth_gbps:.1f} Gbps)")
        print(f"原因: {r.decision.reason}")

    # 制造跨会话但相同前缀的请求 —— 路由器应继续把它送到同一实例
    r = agent.chat("session-other", history_q[0], max_tokens=32)
    print("\n[跨会话同前缀] →", r.decision.instance.instance_id,
          "cached=", r.cached_tokens, "tok")

    print("\n[Cluster 状态]")
    print(json.dumps(agent.cluster_summary(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
