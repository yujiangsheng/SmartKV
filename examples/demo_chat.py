"""Demo 1：单机 SmartKVAgent + 本地 Ollama (qwen2.5)。

前置：
    1. 安装并启动 Ollama:  `ollama serve`
    2. 拉取模型:          `ollama pull qwen2.5`

运行：
    python examples/demo_chat.py
"""

from __future__ import annotations

import json

from smartkv import SmartKVAgent
from smartkv.llm.ollama_client import OllamaBackend


def main() -> None:
    backend = OllamaBackend(model_id="qwen2.5")
    if not backend.is_available():
        print("[warn] 未检测到 Ollama 服务，演示仅展示 KV/路由层（不会真正生成）。")
        print("       启动方法：`ollama serve` 然后 `ollama pull qwen2.5`")
        return

    agent = SmartKVAgent(
        backend=backend,
        system_prompt="你是一名资深 LLM 系统工程师，回答简短、专业、要点化。",
    )

    questions = [
        "请用一句话介绍 KV cache 在 Transformer 推理中的作用。",
        "在上一句的基础上，进一步说明分页 KV 的好处。",  # 命中前缀
        "再补充：什么是 disaggregated prefill / decode？",  # 继续命中
    ]
    for q in questions:
        result = agent.chat("session-A", q, max_tokens=200)
        print("\n──────────")
        print(f"Q: {q}")
        print(f"A: {result.text.strip()}")
        print(
            f"[路由] {result.decision.instance.instance_id} | "
            f"score={result.decision.score:.3f} | {result.decision.reason}"
        )
        print(
            f"[KV] cached_prefix_tokens={result.cached_tokens}, "
            f"new_tokens={result.new_tokens}, "
            f"loaded_bytes={result.bytes_loaded}, "
            f"transport_bw={result.transfer_bandwidth_gbps:.1f} Gbps"
        )

    print("\n[Cluster 状态]")
    print(json.dumps(agent.cluster_summary(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
