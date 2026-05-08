"""KV 多路径传输层。

真实环境中 KV 块需要在 GPU↔CPU、节点↔节点、prefill↔decode 之间高速搬运。
我们抽象出一个 :class:`KVTransport` 接口，并提供四种实现：

1. :class:`LocalTransport`     —— 进程内零拷贝，用作基线 / 单机模式。
2. :class:`RDMATransport`      —— 模拟 RDMA over RoCE/IB 的高带宽单路径。
3. :class:`NVLinkTransport`    —— 模拟 NVIDIA 多节点 NVLink (NVL72 / GB200)：
                                  极高带宽、超低延迟，可与 RDMA 并行。
4. :class:`DualPathTransport`  —— 同时从 prefill 实例与 decode 实例并行拉取
                                  KV 的不同分片，把双侧出口带宽都打满
                                  （借鉴 DualPath / 双管道流式装载的思路）。

为了无需特殊硬件即可运行，所有"硬件传输"都用 ``time.sleep`` 按建模带宽
模拟一次，并通过 :class:`TransferStats` 上报带宽利用率，供上层观测。
"""

from __future__ import annotations

import abc
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Iterable, List, Sequence

from smartkv.kv.entry import KVEntry


@dataclass
class TransferStats:
    bytes_moved: int = 0
    elapsed_s: float = 0.0
    paths_used: int = 1

    @property
    def bandwidth_gbps(self) -> float:
        if self.elapsed_s <= 0:
            return 0.0
        return (self.bytes_moved * 8) / (self.elapsed_s * 1e9)


class KVTransport(abc.ABC):
    """统一传输接口。"""

    name: str

    @abc.abstractmethod
    def fetch(self, entries: Sequence[KVEntry]) -> TransferStats:
        """把 ``entries`` 加载到本地（语义上等同于 DMA 完成）。"""


# --------------------------------------------------------------------------- #
class LocalTransport(KVTransport):
    """进程内传输，零成本。"""

    name = "local"

    def fetch(self, entries: Sequence[KVEntry]) -> TransferStats:
        total = sum(e.size_bytes for e in entries)
        return TransferStats(bytes_moved=total, elapsed_s=1e-9, paths_used=1)


# --------------------------------------------------------------------------- #
class _BandwidthSimulated(KVTransport):
    """按建模带宽 ``GB/s`` 模拟一次传输。"""

    bandwidth_gbps: float  # 单位 Gigabit/s
    name = "sim"

    def __init__(self, bandwidth_gbps: float, *, latency_us: float = 5.0) -> None:
        self.bandwidth_gbps = bandwidth_gbps
        self.latency_us = latency_us

    def _simulate(self, total_bytes: int, paths: int) -> TransferStats:
        if total_bytes == 0:
            return TransferStats(0, 0.0, paths)
        bw_bytes_per_s = (self.bandwidth_gbps * 1e9 / 8) * paths
        elapsed = self.latency_us * 1e-6 + total_bytes / bw_bytes_per_s
        # 真正 sleep 一下以便 demo 可观测；保护上限避免单测过慢
        time.sleep(min(elapsed, 0.05))
        return TransferStats(bytes_moved=total_bytes, elapsed_s=elapsed, paths_used=paths)


class RDMATransport(_BandwidthSimulated):
    """模拟 RoCE/IB 200~400 Gbps 单路径。"""

    name = "rdma"

    def __init__(self, bandwidth_gbps: float = 200.0) -> None:
        super().__init__(bandwidth_gbps=bandwidth_gbps, latency_us=2.0)

    def fetch(self, entries: Sequence[KVEntry]) -> TransferStats:
        total = sum(e.size_bytes for e in entries)
        return self._simulate(total, paths=1)


class NVLinkTransport(_BandwidthSimulated):
    """模拟 NVIDIA 多节点 NVLink（如 NVL72/GB200）。

    单链路带宽显著高于 RDMA（这里默认 900 Gbps，对应 NVLink 5），
    且支持多链路聚合（``num_links``）以模拟 NVSwitch fabric。
    """

    name = "nvlink"

    def __init__(self, bandwidth_gbps: float = 900.0, num_links: int = 4) -> None:
        super().__init__(bandwidth_gbps=bandwidth_gbps, latency_us=0.5)
        self.num_links = num_links

    def fetch(self, entries: Sequence[KVEntry]) -> TransferStats:
        total = sum(e.size_bytes for e in entries)
        return self._simulate(total, paths=self.num_links)


# --------------------------------------------------------------------------- #
class DualPathTransport(KVTransport):
    """从 prefill 实例 + decode 实例同时加载 KV 的不同分片。

    把 ``entries`` 平均切成两份，分别走 ``prefill_path`` 和 ``decode_path``
    的底层传输；两条路径并发执行，最终带宽 ≈ 两条出口带宽之和。这正是
    DualPath 思路：prefill 节点出口带宽与 decode 节点出口带宽都不再闲置。
    """

    name = "dualpath"

    def __init__(
        self,
        prefill_path: KVTransport,
        decode_path: KVTransport,
    ) -> None:
        self.prefill_path = prefill_path
        self.decode_path = decode_path

    def fetch(self, entries: Sequence[KVEntry]) -> TransferStats:
        if not entries:
            return TransferStats(0, 0.0, 2)

        # 按字节数尽量均衡的切分
        sorted_entries = sorted(entries, key=lambda e: -e.size_bytes)
        bin_a: List[KVEntry] = []
        bin_b: List[KVEntry] = []
        size_a = size_b = 0
        for e in sorted_entries:
            if size_a <= size_b:
                bin_a.append(e)
                size_a += e.size_bytes
            else:
                bin_b.append(e)
                size_b += e.size_bytes

        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as ex:
            fut_a = ex.submit(self.prefill_path.fetch, bin_a)
            fut_b = ex.submit(self.decode_path.fetch, bin_b)
            stats_a = fut_a.result()
            stats_b = fut_b.result()
        wall = time.perf_counter() - start

        return TransferStats(
            bytes_moved=stats_a.bytes_moved + stats_b.bytes_moved,
            elapsed_s=wall,
            paths_used=stats_a.paths_used + stats_b.paths_used,
        )
