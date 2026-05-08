"""KV 缓存池：编排三层存储 + 混合策略 + 多路径传输。

::

      ┌──────────────┐  put / get          ┌────────────────────────┐
      │ KVCachePool  │ ──────────────────▶ │ MemoryTier (RAM)       │
      │              │                     ├────────────────────────┤
      │  spill ▼     │   miss ▶            │ NVMeTier (local SSD)   │
      │  promote ▲   │                     ├────────────────────────┤
      │              │                     │ DistributedTier (FS)   │
      └──────────────┘                     └────────────────────────┘

调用方（Agent / Router）只看到 ``get(key)`` 与 ``put(entry, strategy)``。
晋升、降级、驱逐策略由 :class:`HybridStrategyRegistry` 给出的逐层策略驱动。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from smartkv.kv.entry import KVEntry, KVKey, hash_tokens
from smartkv.kv.hybrid import HybridStrategyRegistry, LayerStrategy
from smartkv.kv.prefix import PrefixTree
from smartkv.kv.tiers import (
    DistributedTier,
    MemoryTier,
    NVMeTier,
    StorageTier,
)
from smartkv.kv.transport import KVTransport, LocalTransport, TransferStats


@dataclass
class PoolStats:
    hits_memory: int = 0
    hits_nvme: int = 0
    hits_distributed: int = 0
    misses: int = 0
    bytes_promoted: int = 0
    bytes_spilled: int = 0
    transfers: List[TransferStats] = field(default_factory=list)

    @property
    def total_hits(self) -> int:
        return self.hits_memory + self.hits_nvme + self.hits_distributed

    @property
    def hit_rate(self) -> float:
        total = self.total_hits + self.misses
        return self.total_hits / total if total else 0.0


class KVCachePool:
    """单实例视角的 KV 缓存池。"""

    def __init__(
        self,
        instance_id: str,
        memory: MemoryTier,
        nvme: Optional[NVMeTier] = None,
        distributed: Optional[DistributedTier] = None,
        strategies: Optional[HybridStrategyRegistry] = None,
        prefix_tree: Optional[PrefixTree] = None,
        transport: Optional[KVTransport] = None,
    ) -> None:
        self.instance_id = instance_id
        self.memory = memory
        self.nvme = nvme
        self.distributed = distributed
        self.strategies = strategies or HybridStrategyRegistry()
        self.prefix_tree = prefix_tree or PrefixTree()
        self.transport = transport or LocalTransport()
        self.stats = PoolStats()
        self._lock = threading.RLock()

    # ---------------- public API ----------------
    def get(self, key: KVKey) -> Optional[KVEntry]:
        """按 RAM → NVMe → 分布式 顺序查找；命中后晋升。"""
        with self._lock:
            entry = self.memory.get(key)
            if entry is not None:
                self.stats.hits_memory += 1
                return entry

            if self.nvme is not None and key in self.nvme:
                entry = self.nvme.get(key)
                if entry is not None:
                    self.stats.hits_nvme += 1
                    self._promote(entry, from_tier="nvme")
                    return entry

            if self.distributed is not None and key in self.distributed:
                entry = self.distributed.get(key)
                if entry is not None:
                    self.stats.hits_distributed += 1
                    self._promote(entry, from_tier="distributed")
                    return entry

            self.stats.misses += 1
            return None

    def put(
        self,
        entry: KVEntry,
        tokens: Optional[Sequence[int]] = None,
        strategy: Optional[LayerStrategy] = None,
    ) -> None:
        """按策略选择目标 tier；登记前缀以便后续路由命中。"""
        strat = strategy or self.strategies.get(entry.key.model_id, entry.key.layer_id)
        with self._lock:
            tier = self._tier(strat.preferred_tier)
            self._put_with_spill(entry, tier, strat)
            if tokens is not None and strat.shareable:
                self.prefix_tree.insert(tokens, self.instance_id)

    def fetch_many(self, keys: Iterable[KVKey]) -> Tuple[List[KVEntry], TransferStats]:
        """批量取（命中即走传输层），用于装载远端 KV。"""
        hits: List[KVEntry] = []
        for k in keys:
            e = self.get(k)
            if e is not None:
                hits.append(e)
        stats = self.transport.fetch(hits)
        self.stats.transfers.append(stats)
        return hits, stats

    def register_prefix(self, tokens: Sequence[int]) -> None:
        """显式登记本实例已持有该前缀（用于 router 的 cache-aware 决策）。"""
        self.prefix_tree.insert(tokens, self.instance_id)

    # ---------------- internal ----------------
    def _tier(self, name: str) -> StorageTier:
        if name == "memory":
            return self.memory
        if name == "nvme":
            if self.nvme is None:
                return self.memory
            return self.nvme
        if name == "distributed":
            if self.distributed is not None:
                return self.distributed
            if self.nvme is not None:
                return self.nvme
            return self.memory
        raise ValueError(f"unknown tier: {name}")

    def _put_with_spill(
        self, entry: KVEntry, tier: StorageTier, strat: LayerStrategy
    ) -> None:
        # 容量不足 → 把 LRU 项推到 spill tier
        while tier.free_bytes < entry.size_bytes:
            if isinstance(tier, MemoryTier):
                victim = tier.evict_lru()
            else:
                victim = self._evict_arbitrary(tier)
            if victim is None:
                break
            self.stats.bytes_spilled += victim.size_bytes
            spill = self._tier(strat.spill_tier)
            if spill is not tier:
                self._put_with_spill(victim, spill, strat)
        tier.put(entry)

    def _evict_arbitrary(self, tier: StorageTier) -> Optional[KVEntry]:
        for k in tier.keys():
            return tier.evict(k)
        return None

    def _promote(self, entry: KVEntry, *, from_tier: str) -> None:
        """命中下层后向上晋升一层；保留下层副本以便其它实例共享。"""
        self.stats.bytes_promoted += entry.size_bytes
        strat = self.strategies.get(entry.key.model_id, entry.key.layer_id)
        target = "memory" if from_tier in ("nvme", "distributed") else strat.preferred_tier
        self._put_with_spill(entry, self._tier(target), strat)
