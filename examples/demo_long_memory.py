"""Demo 3：长程记忆 —— 同一会话连续多轮，命中前缀逐步增长。

无需 Ollama；用 EchoBackend 即可观察 KV 复用曲线。
"""

from __future__ import annotations

from smartkv import SmartKVAgent
from smartkv.llm.base import LLMBackend, LLMResponse


class EchoBackend(LLMBackend):
    def __init__(self) -> None:
        self.model_id = "echo:0.1b"
        self.num_layers = 4
        self.bytes_per_token_per_layer = 512

    def generate(self, prompt, *, cached_prefix_tokens=0, max_tokens=256, temperature=0.7):
        # 简单回声，保留 prompt 末尾若干 token 让"新增 token"也有意义
        text = "回声: " + prompt[-60:]
        return LLMResponse(
            text=text,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(text.split()),
            cached_prefix_tokens=cached_prefix_tokens,
        )


def main() -> None:
    agent = SmartKVAgent(backend=EchoBackend(), use_dualpath=True)
    print(f"{'round':>5} | {'cached':>6} | {'new':>4} | {'bw(Gbps)':>8} | hit_rate")
    print("-" * 56)
    for i in range(8):
        r = agent.chat(
            "long-mem",
            f"第 {i} 轮：在你之前的回答基础上，再补充一些新的要点。",
            max_tokens=64,
        )
        hit = agent.cluster_summary()["node-0"]["hit_rate"]
        print(
            f"{i:>5} | {r.cached_tokens:>6} | {r.new_tokens:>4} | "
            f"{r.transfer_bandwidth_gbps:>8.2f} | {hit:.2%}"
        )

    print("\n[结论] cached_tokens 与 hit_rate 应随轮次单调上升 —— 这就是"
          "把历史 KV 当作\"长期记忆\"反复复用的效果。")


if __name__ == "__main__":
    main()
