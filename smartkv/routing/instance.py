"""推理实例描述与注册表。

一个 Instance 代表集群里的一个推理 worker（vLLM / TensorRT-LLM / SGLang
/ Ollama 节点等）。它有：
- 角色：``prefill`` / ``decode`` / ``hybrid``（disaggregated 推理三类形态）
- 一个本地 KV 缓存池（看到自己的 RAM/NVMe，以及共享的分布式池）
- 当前负载、传输能力描述
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, List, Optional

from smartkv.kv.pool import KVCachePool


class InstanceRole(str, Enum):
    PREFILL = "prefill"
    DECODE = "decode"
    HYBRID = "hybrid"


@dataclass
class Instance:
    instance_id: str
    role: InstanceRole
    pool: KVCachePool
    address: str = "local"
    max_concurrent: int = 8
    in_flight: int = 0
    weight: float = 1.0

    @property
    def load(self) -> float:
        return self.in_flight / max(1, self.max_concurrent)

    def can_accept(self) -> bool:
        return self.in_flight < self.max_concurrent


class InstanceRegistry:
    """全局实例表（线程安全）。"""

    def __init__(self) -> None:
        self._items: Dict[str, Instance] = {}

    def add(self, instance: Instance) -> None:
        self._items[instance.instance_id] = instance

    def remove(self, instance_id: str) -> None:
        inst = self._items.pop(instance_id, None)
        if inst is not None:
            inst.pool.prefix_tree.remove_instance(instance_id)

    def get(self, instance_id: str) -> Optional[Instance]:
        return self._items.get(instance_id)

    def all(self) -> List[Instance]:
        return list(self._items.values())

    def by_role(self, role: InstanceRole) -> List[Instance]:
        return [i for i in self._items.values() if i.role in (role, InstanceRole.HYBRID)]
