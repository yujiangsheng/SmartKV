"""请求路由：cache-aware 优先把会话送到已经持有相关前缀的实例。"""

from smartkv.routing.instance import Instance, InstanceRegistry, InstanceRole
from smartkv.routing.router import CacheAwareRouter, RoutingDecision

__all__ = [
    "Instance",
    "InstanceRegistry",
    "InstanceRole",
    "CacheAwareRouter",
    "RoutingDecision",
]
