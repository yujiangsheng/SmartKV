"""SmartKV —— 加速 LLM 推理并改善长程记忆能力的 KV cache 智能体。

公共顶层入口（按"开箱即用"频率排序）::

    from smartkv import SmartKVAgent           # 智能体
    from smartkv import OllamaBackend          # 默认本地 LLM 后端
    from smartkv import InstanceRole           # 实例角色枚举
    from smartkv import LayerKind, LayerStrategy   # 混合架构逐层策略
    from smartkv import StressConfig, run_stress   # 压力测试器
    from smartkv import __version__

完整子系统按需导入：

    from smartkv.kv      import ...   # KVKey/KVEntry/Tier/Pool/Transport/PrefixTree
    from smartkv.routing import ...   # Instance/Registry/CacheAwareRouter
    from smartkv.llm     import ...   # LLMBackend/Tokenizer
    from smartkv.bench   import ...   # 压测器
    from smartkv.web     import ...   # Web 控制台

设计哲学：**单一智能体 (SmartKVAgent) + 可独立组合的子系统**。
默认配置即可在任何笔记本上跑起来；要上生产把对应子系统替换成
真实硬件实现（NCCL / NVSHMEM、Ceph / 3FS、vLLM / SGLang）即可。
"""

from smartkv.agent import ChatResult, ChatTurn, Session, SmartKVAgent
from smartkv.bench import StressConfig, StressResult, run_stress
from smartkv.kv.hybrid import HybridStrategyRegistry, LayerKind, LayerStrategy
from smartkv.llm.ollama_client import OllamaBackend
from smartkv.routing.instance import InstanceRole

__all__ = [
    "SmartKVAgent",
    "ChatResult",
    "ChatTurn",
    "Session",
    "OllamaBackend",
    "InstanceRole",
    "LayerKind",
    "LayerStrategy",
    "HybridStrategyRegistry",
    "StressConfig",
    "StressResult",
    "run_stress",
    "__version__",
]

__version__ = "0.2.0"
