"""Token 前缀树，用于 longest-prefix-match。

KV cache 命中的本质：新请求的 prompt token 序列与历史会话有相同前缀，
则该前缀对应的 KV 张量可以直接复用，从而避免重新 prefill。

我们维护一棵以 token id 为边的 Radix-style 树，每个节点记录：
- 拥有此前缀 KV 的实例 id 集合（用于 cache-aware routing）
- 该前缀对应的最深 KVKey 列表（按层）

这棵树是路由器和 KV 池协同决策的桥梁。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set

from smartkv.kv.entry import hash_tokens


@dataclass
class _Node:
    children: Dict[int, "_Node"] = field(default_factory=dict)
    instances: Set[str] = field(default_factory=set)
    # 深度（=从根到此节点的 token 数），便于回填
    depth: int = 0
    # 最近一次 hit 时间，用于路由器打分
    last_hit: float = 0.0


@dataclass
class PrefixMatch:
    matched_tokens: int
    instances: List[str]
    prefix_hash: str

    @property
    def hit(self) -> bool:
        return self.matched_tokens > 0


class PrefixTree:
    """共享给路由器与 KV 池的全局前缀索引。"""

    def __init__(self) -> None:
        self._root = _Node(depth=0)
        self._lock = threading.RLock()

    def insert(self, tokens: Sequence[int], instance_id: str) -> None:
        """登记某实例已经持有 ``tokens`` 这条前缀的 KV。"""
        with self._lock:
            node = self._root
            for i, tok in enumerate(tokens, start=1):
                child = node.children.get(tok)
                if child is None:
                    child = _Node(depth=i)
                    node.children[tok] = child
                node = child
                node.instances.add(instance_id)

    def remove_instance(self, instance_id: str) -> None:
        """实例下线时清理所有引用。"""
        with self._lock:
            self._dfs_remove(self._root, instance_id)

    def _dfs_remove(self, node: _Node, instance_id: str) -> None:
        node.instances.discard(instance_id)
        for child in list(node.children.values()):
            self._dfs_remove(child, instance_id)

    def longest_match(self, tokens: Sequence[int]) -> PrefixMatch:
        """返回最长能命中的前缀长度 + 持有该前缀的实例列表。"""
        import time as _time

        with self._lock:
            node = self._root
            matched = 0
            last_with_inst: _Node = self._root
            for tok in tokens:
                child = node.children.get(tok)
                if child is None:
                    break
                node = child
                matched += 1
                if node.instances:
                    last_with_inst = node
            if matched == 0 or not last_with_inst.instances:
                return PrefixMatch(0, [], hash_tokens([]))
            last_with_inst.last_hit = _time.time()
            # 取“持有此前缀”的实例并按 hit 新鲜度排序：调用方决定具体策略
            return PrefixMatch(
                matched_tokens=last_with_inst.depth,
                instances=sorted(last_with_inst.instances),
                prefix_hash=hash_tokens(tokens[: last_with_inst.depth]),
            )

    def all_instances(self) -> Set[str]:
        with self._lock:
            seen: Set[str] = set()
            stack: List[_Node] = [self._root]
            while stack:
                n = stack.pop()
                seen |= n.instances
                stack.extend(n.children.values())
            return seen
