"""三级存储抽象：内存 → NVMe SSD → 分布式文件系统。

每一层实现统一接口 :class:`StorageTier`，由 :class:`KVCachePool` 决定
什么时候晋升 / 降级 / 驱逐。所有 tier 都是字节寻址的（KV blob 是 bytes），
真实部署时可以无痛替换为 GPU buffer / RDMA-pinned 内存 / Ceph / 3FS / Lustre。
"""

from __future__ import annotations

import abc
import os
import shutil
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Iterable, Iterator, Optional

from smartkv.kv.entry import KVEntry, KVKey


class StorageTier(abc.ABC):
    """KV 存储层抽象。线程安全由实现负责。"""

    name: str
    capacity_bytes: int

    @abc.abstractmethod
    def get(self, key: KVKey) -> Optional[KVEntry]: ...

    @abc.abstractmethod
    def put(self, entry: KVEntry) -> None: ...

    @abc.abstractmethod
    def evict(self, key: KVKey) -> Optional[KVEntry]: ...

    @abc.abstractmethod
    def __contains__(self, key: KVKey) -> bool: ...

    @abc.abstractmethod
    def used_bytes(self) -> int: ...

    @abc.abstractmethod
    def keys(self) -> Iterator[KVKey]: ...

    @property
    def free_bytes(self) -> int:
        return max(0, self.capacity_bytes - self.used_bytes())


# --------------------------------------------------------------------------- #
# Tier 1: RAM
# --------------------------------------------------------------------------- #
class MemoryTier(StorageTier):
    """LRU 内存层，对应 GPU/CPU pinned RAM。"""

    name = "memory"

    def __init__(self, capacity_bytes: int = 4 * 1024 * 1024 * 1024) -> None:
        self.capacity_bytes = capacity_bytes
        self._store: "OrderedDict[str, KVEntry]" = OrderedDict()
        self._used = 0
        self._lock = threading.RLock()

    def __contains__(self, key: KVKey) -> bool:
        with self._lock:
            return key.as_str() in self._store

    def get(self, key: KVKey) -> Optional[KVEntry]:
        sk = key.as_str()
        with self._lock:
            entry = self._store.get(sk)
            if entry is None:
                return None
            self._store.move_to_end(sk)
            entry.touch()
            return entry

    def put(self, entry: KVEntry) -> None:
        sk = entry.key.as_str()
        with self._lock:
            if sk in self._store:
                self._used -= self._store[sk].size_bytes
                self._store.pop(sk)
            self._store[sk] = entry
            self._used += entry.size_bytes

    def evict(self, key: KVKey) -> Optional[KVEntry]:
        with self._lock:
            entry = self._store.pop(key.as_str(), None)
            if entry is not None:
                self._used -= entry.size_bytes
            return entry

    def evict_lru(self) -> Optional[KVEntry]:
        with self._lock:
            if not self._store:
                return None
            sk, entry = self._store.popitem(last=False)
            self._used -= entry.size_bytes
            return entry

    def used_bytes(self) -> int:
        with self._lock:
            return self._used

    def keys(self) -> Iterator[KVKey]:
        with self._lock:
            # 拷贝以避免迭代期间被改
            return iter([_parse_key(sk) for sk in list(self._store.keys())])


# --------------------------------------------------------------------------- #
# Tier 2: NVMe SSD (本地磁盘)
# --------------------------------------------------------------------------- #
class NVMeTier(StorageTier):
    """本地 NVMe SSD 层。每个 KV 块以独立文件存储。"""

    name = "nvme"

    def __init__(
        self,
        root: str | os.PathLike[str],
        capacity_bytes: int = 64 * 1024 * 1024 * 1024,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.capacity_bytes = capacity_bytes
        self._lock = threading.RLock()
        self._index: dict[str, int] = {}
        self._used = 0
        self._scan()

    def _scan(self) -> None:
        for p in self.root.glob("*.kv"):
            sz = p.stat().st_size
            self._index[p.stem] = sz
            self._used += sz

    def _path(self, key: KVKey) -> Path:
        # 文件名不能包含 '|'，做一次轻量替换
        safe = key.as_str().replace("|", "__")
        return self.root / f"{safe}.kv"

    def __contains__(self, key: KVKey) -> bool:
        with self._lock:
            return self._path(key).stem in self._index

    def get(self, key: KVKey) -> Optional[KVEntry]:
        path = self._path(key)
        with self._lock:
            if path.stem not in self._index:
                return None
        try:
            blob = path.read_bytes()
        except FileNotFoundError:
            return None
        entry = KVEntry(key=key, blob=blob, num_tokens=_estimate_tokens(blob))
        entry.touch()
        return entry

    def put(self, entry: KVEntry) -> None:
        path = self._path(entry.key)
        with self._lock:
            if path.stem in self._index:
                self._used -= self._index[path.stem]
            path.write_bytes(entry.blob)
            self._index[path.stem] = entry.size_bytes
            self._used += entry.size_bytes

    def evict(self, key: KVKey) -> Optional[KVEntry]:
        path = self._path(key)
        with self._lock:
            if path.stem not in self._index:
                return None
            blob = path.read_bytes()
            self._used -= self._index.pop(path.stem)
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        return KVEntry(key=key, blob=blob, num_tokens=_estimate_tokens(blob))

    def used_bytes(self) -> int:
        with self._lock:
            return self._used

    def keys(self) -> Iterator[KVKey]:
        with self._lock:
            return iter([_parse_key(s.replace("__", "|")) for s in list(self._index.keys())])


# --------------------------------------------------------------------------- #
# Tier 3: 分布式文件系统 (Ceph / 3FS / Lustre / S3FS / NFS)
# --------------------------------------------------------------------------- #
class DistributedTier(StorageTier):
    """分布式文件系统层。

    实现上等价于 :class:`NVMeTier`，但语义不同：路径指向集群挂载点，
    所有实例都能读写——这正是跨实例 KV 共享的物理基础。容量通常很大，
    延迟也较高，作为最终 spill 目标。
    """

    name = "distributed"

    def __init__(
        self,
        mount_root: str | os.PathLike[str],
        capacity_bytes: int = 1024 * 1024 * 1024 * 1024,  # 1 TiB 默认
        cluster_id: str = "default",
    ) -> None:
        self.mount_root = Path(mount_root) / cluster_id
        self.mount_root.mkdir(parents=True, exist_ok=True)
        self.capacity_bytes = capacity_bytes
        self.cluster_id = cluster_id
        self._lock = threading.RLock()

    def _path(self, key: KVKey) -> Path:
        safe = key.as_str().replace("|", "__")
        return self.mount_root / f"{safe}.kv"

    def __contains__(self, key: KVKey) -> bool:
        return self._path(key).exists()

    def get(self, key: KVKey) -> Optional[KVEntry]:
        path = self._path(key)
        if not path.exists():
            return None
        blob = path.read_bytes()
        entry = KVEntry(key=key, blob=blob, num_tokens=_estimate_tokens(blob))
        entry.touch()
        return entry

    def put(self, entry: KVEntry) -> None:
        path = self._path(entry.key)
        with self._lock:
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(entry.blob)
            shutil.move(str(tmp), str(path))

    def evict(self, key: KVKey) -> Optional[KVEntry]:
        path = self._path(key)
        if not path.exists():
            return None
        blob = path.read_bytes()
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        return KVEntry(key=key, blob=blob, num_tokens=_estimate_tokens(blob))

    def used_bytes(self) -> int:
        total = 0
        for p in self.mount_root.glob("*.kv"):
            try:
                total += p.stat().st_size
            except FileNotFoundError:
                pass
        return total

    def keys(self) -> Iterator[KVKey]:
        return iter(
            _parse_key(p.stem.replace("__", "|"))
            for p in self.mount_root.glob("*.kv")
        )


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _parse_key(s: str) -> KVKey:
    model, layer, prefix, block = s.split("|")
    return KVKey(
        model_id=model,
        layer_id=int(layer.lstrip("L")),
        prefix_hash=prefix,
        block_index=int(block.lstrip("B")),
    )


def _estimate_tokens(blob: bytes) -> int:
    """根据 blob 大小粗略反推 token 数（仅用于回填后 num_tokens）。"""
    # 假定 fp16, 每 token 每层 2 * d_head * n_head 字节；这里仅给出占位值。
    return max(1, len(blob) // 2048)
