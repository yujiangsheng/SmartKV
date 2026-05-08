# SmartKV API 速查

## Python API

### `SmartKVAgent`

```python
from smartkv import SmartKVAgent
from smartkv.llm.ollama_client import OllamaBackend
from smartkv.routing.instance import InstanceRole

agent = SmartKVAgent(
    backend=OllamaBackend(model_id="qwen2.5"),
    tokenizer=None,                              # 默认 SimpleTokenizer
    nvme_root="./.smartkv/nvme",
    distributed_root="./.smartkv/distributed",
    memory_capacity_bytes=2 << 30,
    nvme_capacity_bytes=32 << 30,
    distributed_capacity_bytes=1 << 40,
    use_dualpath=True,                           # False 则只用 NVLink
    instance_id="node-0",
    role=InstanceRole.HYBRID,
    system_prompt="你是一名 LLM 系统工程师。",
)

# 集群扩展
agent.add_instance("prefill-1", role=InstanceRole.PREFILL, address="rack-1")
agent.add_instance("decode-1",  role=InstanceRole.DECODE,  address="rack-1")

# 注册混合架构策略
agent.strategies.register_jamba_like("qwen2.5", num_layers=28, attn_every=8)

# 对话
result = agent.chat("session-A", "你好", max_tokens=200, temperature=0.7)
print(result.text)
print(result.decision.instance.instance_id, result.cached_tokens)

# 集群快照
print(agent.cluster_summary())
```

### `ChatResult` 字段

| 字段 | 含义 |
|---|---|
| `text` | 模型生成的回复文本 |
| `decision.instance` | 被选中的 `Instance` |
| `decision.score` | 路由打分 |
| `decision.reason` | 可读的原因字符串 |
| `decision.cache_hit` | 选中实例是否命中前缀 |
| `cached_tokens` | 命中复用的 prefix token 数 |
| `new_tokens` | 新生成的 token 数 |
| `bytes_loaded` | 通过 Transport 实际装载的字节 |
| `transfer_bandwidth_gbps` | 装载带宽（聚合） |
| `backend_response` | 原始 `LLMResponse` |

---

## REST API

由 `smartkv.web.server` 暴露，全部 JSON。默认端口 `8765`。

### `GET /api/models`
返回本机 Ollama 模型列表与当前 agent 选用的模型。
```json
{
  "ollama_host": "http://localhost:11434",
  "available": true,
  "models": [{"name": "qwen2.5:7b", "size": 4683073231, "modified_at": "..."}],
  "current_model": "qwen2.5"
}
```

### `POST /api/agent/init`
```json
{ "model": "qwen2.5", "system_prompt": "你是一名 LLM 系统工程师。" }
```
→ `{ "ok": true, "model": "qwen2.5" }`

### `POST /api/chat`
```json
{ "session_id": "session-A", "message": "你好",
  "max_tokens": 256, "temperature": 0.7 }
```
→
```json
{
  "ok": true,
  "text": "...",
  "routing": { "instance": "node-0", "score": 1.21, "reason": "...",
               "cache_hit": true },
  "kv":      { "cached_prefix_tokens": 36, "new_tokens": 42,
               "loaded_bytes": 1474560, "transport_bw_gbps": 16.1 },
  "backend": { "model": "qwen2.5", "prompt_tokens": 54, "completion_tokens": 42 },
  "cluster": { "node-0": { ... } }
}
```

### `GET /api/cluster`
返回当前集群快照（每个实例的 `hits_*`、`misses`、`bytes_promoted`、`bytes_spilled`、`transfers`）。

### `POST /api/demo/routing`
跑一次 EchoBackend 集群路由演示，返回 4 轮路由结果 + 跨会话同前缀命中。
**无需 Ollama**。

### `GET /api/skills`
返回 SmartKV 暴露的 8 项技能元数据，供前端"技能总览"卡片渲染。
```json
{ "ok": true, "skills": [
  {"id": "tiered_offload", "title": "三层 KV Offload", "summary": "..."},
  ...
]}
```

### `POST /api/stress`
对当前 agent（或一个临时 mock agent）跑一次 :class:`StressConfig` 压测。
```json
{
  "backend_mode": "mock",     // "mock" 或 "current"
  "total_requests": 256,
  "concurrency": 8,
  "num_sessions": 4,
  "max_tokens": 16,
  "temperature": 0.7
}
```
→
```json
{
  "ok": true,
  "backend_mode": "mock",
  "result": {
    "throughput_rps": 280.5,
    "latency_ms": {"avg": 35.0, "p50": 32.0, "p95": 72.0, "p99": 110.0},
    "cache_hit_rate": 0.996,
    "cached_tokens_total": 312503,
    "bytes_loaded_total": 157040640,
    "aggregate_bandwidth_gbps": 18.4,
    "instance_distribution": {"prefill-1": 64, "decode-1": 192},
    "cluster_after": { "prefill-1": {"hit_rate": 0.94, ...}, ... },
    "errors_sample": []
  }
}
```
完整字段见 [docs/skills.md §技能 8](skills.md#技能-8--压力测试器)。

### `POST /api/shutdown`
优雅终止 Web 服务（"退出服务"按钮调用）。
→ `{ "ok": true, "message": "服务正在退出..." }`

### `GET /api/health`
存活探针。`{ "ok": true, "model": "..." }`

---

## CLI

```bash
# Web 控制台
python -m smartkv.web --host 127.0.0.1 --port 8765 [--no-browser] [--ollama-host http://...]
```
