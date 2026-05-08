# SmartKV 进阶用法

> 本文给出几条"超出 README 快速开始"的常见用法。

## 1. 仅用 KV 子系统（不要 LLM）

如果你只想拿 SmartKV 的三层池 + 多路径传输给自己的推理引擎用：

```python
from smartkv.kv import (
    KVKey, KVEntry, MemoryTier, NVMeTier, DistributedTier,
    KVCachePool, HybridStrategyRegistry, PrefixTree,
    NVLinkTransport, RDMATransport, DualPathTransport,
)

pool = KVCachePool(
    instance_id="gpu-0",
    memory=MemoryTier(capacity_bytes=8 << 30),
    nvme=NVMeTier(root="./.smartkv/nvme/gpu-0", capacity_bytes=64 << 30),
    distributed=DistributedTier(mount_root="/mnt/3fs/smartkv"),
    transport=DualPathTransport(NVLinkTransport(900, 4), RDMATransport(400)),
)

key = KVKey(model_id="qwen2.5", layer_id=12, prefix_hash="abcd", block_index=0)
pool.put(KVEntry(key=key, blob=b"\x00" * 4096, num_tokens=128),
         tokens=[101, 102, 103])
print(pool.get(key))
```

## 2. 自定义混合架构布局

```python
from smartkv.kv.hybrid import LayerKind, LayerStrategy

# 假设某模型 0..3 层是 cross-attn，4..15 层是 sliding-window，16..31 层是 SSM
for layer in range(0, 4):
    agent.strategies.set_layer("my-model", layer, LayerStrategy(
        kind=LayerKind.CROSS_ATTENTION, block_tokens=512, preferred_tier="memory"))
for layer in range(4, 16):
    agent.strategies.set_layer("my-model", layer, LayerStrategy(
        kind=LayerKind.SLIDING_WINDOW, block_tokens=64,
        preferred_tier="nvme", spill_tier="distributed",
        window_size=8192, ttl_seconds=900))
for layer in range(16, 32):
    agent.strategies.set_layer("my-model", layer, agent.strategies.DEFAULT_SSM)
```

## 3. 自定义路由权重

```python
from smartkv.routing import CacheAwareRouter

# 让"前缀命中"压倒一切：哪怕实例满载也优先走过去
agent.router = CacheAwareRouter(
    agent.registry, agent.prefix_tree,
    alpha=2.0, beta=0.1, gamma=0.05, delta=0.0,
)
```

## 4. 接入真实远程 KV 传输

`Transport` 接口很小，把 `fetch()` 实现替换成真实 NCCL / NVSHMEM /
libfabric 调用即可：

```python
from smartkv.kv.transport import KVTransport, TransferStats

class MyNCCLTransport(KVTransport):
    name = "nccl"
    def __init__(self, comm): self.comm = comm
    def fetch(self, entries):
        t0 = time.perf_counter()
        for e in entries:
            # nccl_recv into pinned buffer keyed by e.key
            ...
        return TransferStats(
            bytes_moved=sum(e.size_bytes for e in entries),
            elapsed_s=time.perf_counter() - t0,
            paths_used=self.comm.world_size,
        )
```

把它注入构造器：`SmartKVAgent(use_dualpath=False, ...)` 然后
`agent.registry.get("node-0").pool.transport = MyNCCLTransport(comm)`。

## 5. 接入非 Ollama 的 LLM

```python
from smartkv.llm.base import LLMBackend, LLMResponse

class VLLMBackend(LLMBackend):
    def __init__(self, endpoint: str, model_id: str, num_layers: int):
        self.endpoint = endpoint
        self.model_id = model_id
        self.num_layers = num_layers
        self.bytes_per_token_per_layer = 4096

    def generate(self, prompt, *, cached_prefix_tokens=0, max_tokens=256, temperature=0.7):
        # 调你自己的 vLLM HTTP / gRPC
        text = ...
        return LLMResponse(text=text,
                           prompt_tokens=..., completion_tokens=...,
                           cached_prefix_tokens=cached_prefix_tokens)

agent = SmartKVAgent(backend=VLLMBackend("http://127.0.0.1:8000", "qwen2.5", 28))
```

## 6. 在前端选择不同模型并热切换

只要 Ollama 已 `pull` 过的模型都会出现在左栏下拉。点击"应用并初始化
Agent"会**重新构造** `SmartKVAgent`（KV 池清零）；如果想保留状态，可以
直接改 `agent.backend = OllamaBackend(model_id=...)`，KV 池会沿用。

## 7. 长连接观察 KV 命中

```python
import json, time
from smartkv import SmartKVAgent

agent = SmartKVAgent()
for i in range(10):
    r = agent.chat("session-X", f"第 {i} 轮：请继续上一段。")
    print(f"[{i}] cached={r.cached_tokens} new={r.new_tokens} "
          f"hit_rate={agent.cluster_summary()['node-0']['hit_rate']:.2%}")
    time.sleep(0.2)
```

随轮次推进，`cached_tokens` 与 `hit_rate` 都应单调上升——这就是"长程记忆"的可视化。

## 8. 压力测试

```python
from smartkv import SmartKVAgent, StressConfig, run_stress

agent = SmartKVAgent(...)   # 真实 Ollama 或 mock 后端均可
cfg = StressConfig(total_requests=512, concurrency=16, num_sessions=8, max_tokens=32)
result = run_stress(agent, cfg)
print(f"RPS={result.throughput_rps:.1f}  router_hit={result.cache_hit_rate:.1%}  "
      f"loaded={result.bytes_loaded_total/1024/1024:.1f}MB")
```

或一行命令：

```bash
PYTHONPATH=. python3 examples/demo_stress.py --total 64 256 1024 --conc 16 --sessions 8
```

输出对照表参见 [docs/skills.md §技能 8](skills.md#技能-8--压力测试器)。

## 9. 多实例集群示例

```bash
PYTHONPATH=. python3 examples/demo_cluster.py
```

该 demo 注册 4 个实例（1 hybrid + 1 prefill + 2 decode），用 6 个 session
循环跑 8 个共享前缀的问题，最后展示：

- 路由热点（哪台实例被"前缀黏住"得最多）
- `sess-0` 的命中曲线（cached_tokens 单调增长）
- 一个全新 session 重复同前缀也能命中（跨会话复用）
- 三层 tier 在每台实例上的占用对照

## 10. 把 `bench.run_stress` 接进 CI

```bash
# CI 中跑 mock 压测，把结果落盘做趋势图
PYTHONPATH=. python3 examples/demo_stress.py --total 256 --json > stress.json
python3 -c "import json; r=json.load(open('stress.json'))[0]['result']; \
  assert r['cache_hit_rate'] > 0.9 and r['throughput_rps'] > 100, r"
```
