"""Cache-aware 路由器。

打分函数：

    score(inst) = α · prefix_match_ratio
                + β · (1 - load)
                - γ · cross_node_penalty
                + δ · role_bonus

- prefix_match_ratio：在全局前缀树中，该实例命中的前缀长度 / 请求 prompt 长度
- load              ：该实例当前并发占比
- cross_node_penalty：路由到该实例需要远程拉 KV 时的代价（按距离/传输能力）
- role_bonus        ：纯 prefill / 纯 decode 时给予角色匹配加成

如果没有任何实例命中前缀，则回退到“最少负载 + 分布式池预取”路径：
请求会被发往最闲实例，由该实例从分布式池把所需 KV 拉过来。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

from smartkv.kv.prefix import PrefixMatch, PrefixTree
from smartkv.routing.instance import Instance, InstanceRegistry, InstanceRole


@dataclass
class RoutingDecision:
    instance: Instance
    prefix_match: PrefixMatch
    score: float
    reason: str

    @property
    def cache_hit(self) -> bool:
        return self.prefix_match.hit and self.instance.instance_id in self.prefix_match.instances


class CacheAwareRouter:
    def __init__(
        self,
        registry: InstanceRegistry,
        prefix_tree: PrefixTree,
        *,
        alpha: float = 1.0,
        beta: float = 0.4,
        gamma: float = 0.3,
        delta: float = 0.15,
    ) -> None:
        self.registry = registry
        self.prefix_tree = prefix_tree
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta

    def route(
        self,
        tokens: Sequence[int],
        *,
        prefer_role: Optional[InstanceRole] = None,
    ) -> RoutingDecision:
        candidates = [i for i in self.registry.all() if i.can_accept()]
        if not candidates:
            # 退化：选满载里的最低负载实例（仍然要响应）
            candidates = self.registry.all()
        if not candidates:
            raise RuntimeError("no instance available in registry")

        match = self.prefix_tree.longest_match(tokens)
        prompt_len = max(1, len(tokens))

        scored: List[tuple[float, Instance, str]] = []
        for inst in candidates:
            holds_prefix = inst.instance_id in match.instances
            ratio = (match.matched_tokens / prompt_len) if holds_prefix else 0.0
            cross_penalty = 0.0 if holds_prefix or inst.address == "local" else 1.0
            role_bonus = 0.0
            if prefer_role is not None and inst.role in (prefer_role, InstanceRole.HYBRID):
                role_bonus = 1.0
            score = (
                self.alpha * ratio
                + self.beta * (1.0 - inst.load)
                - self.gamma * cross_penalty
                + self.delta * role_bonus
            )
            reason = (
                f"prefix={match.matched_tokens}/{prompt_len} "
                f"load={inst.load:.2f} cross={cross_penalty:.0f} role={inst.role.value}"
            )
            scored.append((score, inst, reason))

        scored.sort(key=lambda t: t[0], reverse=True)
        score, inst, reason = scored[0]
        return RoutingDecision(
            instance=inst,
            prefix_match=match,
            score=score,
            reason=reason,
        )
