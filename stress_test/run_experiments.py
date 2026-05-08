"""SmartKV 压力测试实验：5 个场景一键跑完，输出 JSON + 终端表格。

用法：
    PYTHONPATH=. python3 examples/experiment_stress.py
    PYTHONPATH=. python3 examples/experiment_stress.py --json out.json

每个场景独立构造 agent，保证测量互不污染。所有变量改一处即可重跑，
便于在 CI 中做趋势监控。
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Callable, Dict, List

from smartkv import SmartKVAgent, StressConfig, run_stress
from smartkv.kv.hybrid import LayerKind, LayerStrategy
from smartkv.kv.transport import (
    DualPathTransport, NVLinkTransport, RDMATransport,
)
from smartkv.llm.base import LLMBackend, LLMResponse
from smartkv.routing.instance import InstanceRole


# --------------------------------------------------------------------------- #
class MockBackend(LLMBackend):
    """确定性 mock 后端：回复固定，token 数固定，便于复现。"""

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


def build_agent(
    *,
    memory_mb: int = 256,
    nvme_mb: int = 2048,
    transport: str = "dualpath",
) -> SmartKVAgent:
    """构造一个标准压测 agent；transport ∈ {dualpath, nvlink, rdma}."""
    if transport == "dualpath":
        kwargs = {"use_dualpath": True}
    else:
        kwargs = {"use_dualpath": False}
    agent = SmartKVAgent(
        backend=MockBackend(),
        memory_capacity_bytes=memory_mb * 1024 * 1024,
        nvme_capacity_bytes=nvme_mb * 1024 * 1024,
        **kwargs,
    )
    agent.add_instance("prefill-1", role=InstanceRole.PREFILL, address="rack-1")
    agent.add_instance("decode-1", role=InstanceRole.DECODE, address="rack-1")
    # 替换为指定 transport（dualpath 已是默认，无需替换）
    if transport == "nvlink":
        for inst in agent.registry.all():
            inst.pool.transport = NVLinkTransport(bandwidth_gbps=900.0, num_links=4)
    elif transport == "rdma":
        for inst in agent.registry.all():
            inst.pool.transport = RDMATransport(bandwidth_gbps=400.0)

    # 全 full-attention，三层级联 spill：mem→nvme / nvme→distributed
    a = LayerStrategy(kind=LayerKind.FULL_ATTENTION, block_tokens=64,
                      preferred_tier="memory", spill_tier="nvme", shareable=True)
    b = LayerStrategy(kind=LayerKind.FULL_ATTENTION, block_tokens=64,
                      preferred_tier="nvme", spill_tier="distributed", shareable=True)
    for layer in range(MockBackend().num_layers):
        agent.strategies.set_layer(
            "mock-stress:1b", layer, a if layer % 2 == 0 else b,
        )
    return agent


# --------------------------------------------------------------------------- #
def _summarize(result, agent: SmartKVAgent) -> Dict:
    cluster = agent.cluster_summary()
    pool_hits = sum(
        c["hits_memory"] + c["hits_nvme"] + c["hits_distributed"]
        for c in cluster.values()
    )
    pool_total = pool_hits + sum(c["misses"] for c in cluster.values())
    return {
        "rps": round(result.throughput_rps, 1),
        "p50_ms": result.latency_ms["p50"],
        "p95_ms": result.latency_ms["p95"],
        "p99_ms": result.latency_ms["p99"],
        "router_hit": round(result.cache_hit_rate * 100, 1),
        "pool_hit": round(pool_hits / pool_total * 100, 1) if pool_total else 0.0,
        "cached_tok": result.cached_tokens_total,
        "loaded_mb": round(result.bytes_loaded_total / 1024 / 1024, 1),
        "bw_gbps": round(result.aggregate_bandwidth_gbps, 1),
        "tier_used_mb": {
            inst: {
                t: round(info["used_bytes"] / 1024 / 1024, 1)
                for t, info in c["tiers"].items()
            }
            for inst, c in cluster.items()
        },
        "inst_dist": result.instance_distribution,
    }


def _run_one(make_agent: Callable[[], SmartKVAgent], cfg: StressConfig) -> Dict:
    agent = make_agent()
    t0 = time.perf_counter()
    res = run_stress(agent, cfg)
    wall = time.perf_counter() - t0
    out = _summarize(res, agent)
    out["wall_s"] = round(wall, 2)
    return out


# --------------------------------------------------------------------------- #
def exp1_scale() -> Dict:
    """E1 规模扩展。"""
    rows = {}
    for n in (64, 256, 1024):
        cfg = StressConfig(total_requests=n, concurrency=8,
                           num_sessions=4, max_tokens=16)
        rows[n] = _run_one(lambda: build_agent(), cfg)
    return rows


def exp2_concurrency() -> Dict:
    rows = {}
    for c in (1, 4, 8, 16, 32):
        cfg = StressConfig(total_requests=512, concurrency=c,
                           num_sessions=4, max_tokens=16)
        rows[c] = _run_one(lambda: build_agent(), cfg)
    return rows


def exp3_session_locality() -> Dict:
    rows = {}
    for s in (1, 4, 16, 64):
        cfg = StressConfig(total_requests=512, concurrency=8,
                           num_sessions=s, max_tokens=16)
        rows[s] = _run_one(lambda: build_agent(), cfg)
    return rows


def exp4_capacity() -> Dict:
    rows = {}
    for mem_mb in (16, 64, 256):
        cfg = StressConfig(total_requests=512, concurrency=8,
                           num_sessions=4, max_tokens=16)
        rows[mem_mb] = _run_one(lambda: build_agent(memory_mb=mem_mb), cfg)
    return rows


def exp5_transport() -> Dict:
    rows = {}
    for t in ("rdma", "nvlink", "dualpath"):
        cfg = StressConfig(total_requests=512, concurrency=8,
                           num_sessions=4, max_tokens=16)
        rows[t] = _run_one(lambda t=t: build_agent(transport=t), cfg)
    return rows


# --------------------------------------------------------------------------- #
def _print_table(title: str, rows: Dict, key_label: str) -> None:
    print(f"\n=== {title} ===")
    print(f"{key_label:>10} | {'rps':>7} | {'p50':>5} | {'p95':>6} | "
          f"{'rt_hit':>6} | {'pool_hit':>8} | {'loaded_MB':>9} | {'bw_Gbps':>8}")
    print("-" * 78)
    for k, r in rows.items():
        print(f"{str(k):>10} | {r['rps']:>7.1f} | {r['p50_ms']:>5.1f} | "
              f"{r['p95_ms']:>6.1f} | {r['router_hit']:>5.1f}% | "
              f"{r['pool_hit']:>7.1f}% | {r['loaded_mb']:>9.1f} | {r['bw_gbps']:>8.1f}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--json", type=str, default=None,
                   help="把全部结果写入此 JSON 文件")
    p.add_argument("--only", type=str, default=None,
                   help="仅跑某个实验：e1/e2/e3/e4/e5")
    args = p.parse_args()

    plan = {
        "e1_scale": (exp1_scale, "total_req"),
        "e2_concurrency": (exp2_concurrency, "concurr"),
        "e3_session_locality": (exp3_session_locality, "sessions"),
        "e4_capacity": (exp4_capacity, "mem_MB"),
        "e5_transport": (exp5_transport, "transport"),
    }
    if args.only:
        plan = {k: v for k, v in plan.items() if k.startswith(args.only)}

    out = {}
    for name, (fn, label) in plan.items():
        rows = fn()
        out[name] = rows
        _print_table(name, rows, label)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"\n[已写入] {args.json}")


if __name__ == "__main__":
    main()
