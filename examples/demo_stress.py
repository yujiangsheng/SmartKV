"""Demo 5：压力测试 SmartKV —— 多并发模拟客户端，输出关键指标对照表。

用法：
    PYTHONPATH=. python3 examples/demo_stress.py
    PYTHONPATH=. python3 examples/demo_stress.py --total 256 --conc 16 --sessions 4

不依赖 Ollama —— 用一个 mock 后端，让我们专注观察 KV 池 / 路由 / 传输的
吞吐与命中率随负载变化的曲线。
"""

from __future__ import annotations

import argparse
import json

from smartkv import SmartKVAgent, StressConfig, run_stress
from smartkv.kv.hybrid import LayerKind, LayerStrategy
from smartkv.llm.base import LLMBackend, LLMResponse
from smartkv.routing.instance import InstanceRole


class _MockBackend(LLMBackend):
    """确定性 mock 后端，便于复现指标。"""

    def __init__(self) -> None:
        self.model_id = "mock-stress:1b"
        self.num_layers = 4
        self.bytes_per_token_per_layer = 128

    def generate(self, prompt, *, cached_prefix_tokens=0, max_tokens=256, temperature=0.7):
        return LLMResponse(
            text="(mock-ack)",
            prompt_tokens=len(prompt.split()),
            completion_tokens=2,
            cached_prefix_tokens=cached_prefix_tokens,
        )


def build_agent() -> SmartKVAgent:
    agent = SmartKVAgent(
        backend=_MockBackend(),
        memory_capacity_bytes=256 * 1024 * 1024,
        nvme_capacity_bytes=2 * 1024 * 1024 * 1024,
    )
    agent.add_instance("prefill-1", role=InstanceRole.PREFILL, address="rack-1")
    agent.add_instance("decode-1", role=InstanceRole.DECODE, address="rack-1")

    # 压测策略：所有层 full-attention，三层级联 spill 保证 bytes_loaded 单调增长
    mem_to_nvme = LayerStrategy(
        kind=LayerKind.FULL_ATTENTION, block_tokens=64,
        preferred_tier="memory", spill_tier="nvme", shareable=True,
    )
    nvme_to_dist = LayerStrategy(
        kind=LayerKind.FULL_ATTENTION, block_tokens=64,
        preferred_tier="nvme", spill_tier="distributed", shareable=True,
    )
    for layer in range(_MockBackend().num_layers):
        agent.strategies.set_layer(
            "mock-stress:1b", layer,
            mem_to_nvme if layer % 2 == 0 else nvme_to_dist,
        )
    return agent


def _row(n: int, agent: SmartKVAgent, conc: int, sessions: int, max_tokens: int) -> str:
    cfg = StressConfig(
        total_requests=n,
        concurrency=conc,
        num_sessions=sessions,
        max_tokens=max_tokens,
    )
    r = run_stress(agent, cfg)
    n0 = r.cluster_after["node-0"]
    pool_hits = n0["hits_memory"] + n0["hits_nvme"] + n0["hits_distributed"]
    total = pool_hits + n0["misses"]
    pool_hit = pool_hits / total * 100 if total else 0.0
    return (
        f"{n:>5} | {r.successes:>4} | {r.throughput_rps:>7.1f} | "
        f"{r.latency_ms['p50']:>5.1f} | {r.latency_ms['p95']:>5.1f} | "
        f"{r.cache_hit_rate * 100:>5.1f}% | {pool_hit:>5.1f}% | "
        f"{r.bytes_loaded_total / 1024 / 1024:>7.1f}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="SmartKV 压力测试 demo")
    p.add_argument("--total", type=int, nargs="*", default=[64, 256, 512],
                   help="一次或多次总请求数（默认 64 256 512）")
    p.add_argument("--conc", type=int, default=8, help="并发数")
    p.add_argument("--sessions", type=int, default=4, help="会话数")
    p.add_argument("--max-tokens", type=int, default=16, help="单轮最大生成 token 数")
    p.add_argument("--json", action="store_true", help="输出 JSON 而非表格")
    args = p.parse_args()

    if args.json:
        out = []
        for n in args.total:
            agent = build_agent()
            cfg = StressConfig(
                total_requests=n, concurrency=args.conc,
                num_sessions=args.sessions, max_tokens=args.max_tokens,
            )
            out.append({"total": n, "result": run_stress(agent, cfg).to_dict()})
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return

    print(f"配置: 并发={args.conc}, sessions={args.sessions}, max_tokens={args.max_tokens}")
    print()
    print("total | succ |     rps |   p50 |   p95 | rt_hit | pool_hit | loaded(MB)")
    print("-" * 76)
    for n in args.total:
        agent = build_agent()  # 每次起新 agent，结果互相独立
        print(_row(n, agent, args.conc, args.sessions, args.max_tokens))
    print()
    print("rt_hit  = router 层（PrefixTree 命中比例）")
    print("pool_hit = 池层（实际从 RAM/NVMe/分布式 取出的命中比例）")


if __name__ == "__main__":
    main()
