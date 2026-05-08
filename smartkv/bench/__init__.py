"""SmartKV 压力测试器。

用可控参数批量发起 ``agent.chat()``，在结束后给出：

- 总耗时、吞吐 (req/s)
- 延迟分布 (avg / p50 / p95 / p99)
- 缓存命中率、命中前缀总 token
- 总搬运字节、聚合传输带宽
- 各实例承担的请求数
- 三层 tier 的最终占用

所有指标都不依赖真实 GPU——KV blob 是 bytes，时间靠真实 wall-clock，
传输带宽来自 :class:`TransferStats`。
"""

from __future__ import annotations

import statistics
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from smartkv.agent import SmartKVAgent


# --------------------------------------------------------------------------- #
@dataclass
class StressConfig:
    total_requests: int = 64
    concurrency: int = 8
    num_sessions: int = 4              # 共享同一个 session 的请求会越用越命中
    shared_prefix: str = (             # 公共前置语境，用来制造跨会话的可命中前缀
        "你是一名资深 LLM 系统工程师。请基于以下上下文回答问题：\n"
        "上下文：KV cache 是 Transformer 推理中最重要的"
        "中间状态，用于避免对历史 token 的重复计算。"
    )
    question_pool: List[str] = field(default_factory=lambda: [
        "请用一句话解释 KV cache 的作用。",
        "请进一步说明分页 KV (PagedAttention) 的好处。",
        "什么是 disaggregated prefill / decode？",
        "Cache-aware routing 如何减少跨节点传输？",
        "DualPath 与 NVLink 在 KV 装载上如何协同？",
        "请概括混合 attention 模型的 KV 策略。",
        "为什么 SSM/Mamba 的状态不应跨实例共享？",
        "RAM/NVMe/分布式 三层 offload 的取舍是什么？",
    ])
    max_tokens: int = 32
    temperature: float = 0.7


@dataclass
class StressResult:
    config: Dict[str, Any]
    total_requests: int
    successes: int
    failures: int
    total_time_s: float
    throughput_rps: float
    latency_ms: Dict[str, float]
    cache_hits: int
    cache_hit_rate: float
    cached_tokens_total: int
    new_tokens_total: int
    bytes_loaded_total: int
    aggregate_bandwidth_gbps: float
    instance_distribution: Dict[str, int]
    cluster_after: Dict[str, Any]
    errors_sample: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": self.config,
            "total_requests": self.total_requests,
            "successes": self.successes,
            "failures": self.failures,
            "total_time_s": round(self.total_time_s, 3),
            "throughput_rps": round(self.throughput_rps, 3),
            "latency_ms": {k: round(v, 2) for k, v in self.latency_ms.items()},
            "cache_hits": self.cache_hits,
            "cache_hit_rate": round(self.cache_hit_rate, 4),
            "cached_tokens_total": self.cached_tokens_total,
            "new_tokens_total": self.new_tokens_total,
            "bytes_loaded_total": self.bytes_loaded_total,
            "aggregate_bandwidth_gbps": round(self.aggregate_bandwidth_gbps, 3),
            "instance_distribution": self.instance_distribution,
            "cluster_after": self.cluster_after,
            "errors_sample": self.errors_sample,
        }


# --------------------------------------------------------------------------- #
def run_stress(agent: SmartKVAgent, cfg: StressConfig) -> StressResult:
    """对给定 agent 跑一次压测；线程并发模拟多 client。"""

    plans: List[tuple[str, str]] = []
    for i in range(cfg.total_requests):
        sid = f"stress-s{i % cfg.num_sessions}"
        q = cfg.question_pool[i % len(cfg.question_pool)]
        # 拼上"共享前缀"，让不同 session 间也能命中
        prompt = cfg.shared_prefix + "\n问题：" + q
        plans.append((sid, prompt))

    latencies: List[float] = []
    cache_hits = 0
    cached_tokens_total = 0
    new_tokens_total = 0
    bytes_loaded_total = 0
    bw_samples: List[float] = []
    inst_counter: Counter[str] = Counter()
    failures = 0
    errors: List[str] = []

    def _one(sid: str, prompt: str) -> Optional[Dict[str, Any]]:
        t0 = time.perf_counter()
        try:
            r = agent.chat(
                sid, prompt,
                max_tokens=cfg.max_tokens,
                temperature=cfg.temperature,
            )
        except Exception as e:  # noqa: BLE001
            return {"err": f"{type(e).__name__}: {e}"}
        latency_ms = (time.perf_counter() - t0) * 1000
        return {
            "latency_ms": latency_ms,
            "instance": r.decision.instance.instance_id,
            "cache_hit": r.decision.cache_hit,
            "cached_tokens": r.cached_tokens,
            "new_tokens": r.new_tokens,
            "bytes_loaded": r.bytes_loaded,
            "bw_gbps": r.transfer_bandwidth_gbps,
        }

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, cfg.concurrency)) as ex:
        futs = [ex.submit(_one, sid, prompt) for sid, prompt in plans]
        for fut in as_completed(futs):
            res = fut.result()
            if res is None or "err" in res:
                failures += 1
                if res and len(errors) < 5:
                    errors.append(res["err"])
                continue
            latencies.append(res["latency_ms"])
            inst_counter[res["instance"]] += 1
            cached_tokens_total += res["cached_tokens"]
            new_tokens_total += res["new_tokens"]
            bytes_loaded_total += res["bytes_loaded"]
            if res["bw_gbps"] > 0:
                bw_samples.append(res["bw_gbps"])
            if res["cache_hit"]:
                cache_hits += 1
    total_time = time.perf_counter() - t_start
    successes = len(latencies)

    def _pct(p: float) -> float:
        if not latencies:
            return 0.0
        idx = max(0, min(len(latencies) - 1, int(round(p / 100 * (len(latencies) - 1)))))
        return sorted(latencies)[idx]

    lat = {
        "avg": (statistics.fmean(latencies) if latencies else 0.0),
        "p50": _pct(50),
        "p95": _pct(95),
        "p99": _pct(99),
        "min": (min(latencies) if latencies else 0.0),
        "max": (max(latencies) if latencies else 0.0),
    }

    return StressResult(
        config={
            "total_requests": cfg.total_requests,
            "concurrency": cfg.concurrency,
            "num_sessions": cfg.num_sessions,
            "max_tokens": cfg.max_tokens,
            "temperature": cfg.temperature,
        },
        total_requests=cfg.total_requests,
        successes=successes,
        failures=failures,
        total_time_s=total_time,
        throughput_rps=(successes / total_time) if total_time > 0 else 0.0,
        latency_ms=lat,
        cache_hits=cache_hits,
        cache_hit_rate=(cache_hits / successes) if successes else 0.0,
        cached_tokens_total=cached_tokens_total,
        new_tokens_total=new_tokens_total,
        bytes_loaded_total=bytes_loaded_total,
        aggregate_bandwidth_gbps=(statistics.fmean(bw_samples) if bw_samples else 0.0),
        instance_distribution=dict(inst_counter),
        cluster_after=agent.cluster_summary(),
        errors_sample=errors,
    )
