# SmartKV 智能体 · 技能详解

本文逐项描述 SmartKV 智能体提供的能力（"技能"），并给出每项技能的输入 /
输出契约、关键参数、使用示例与典型应用场景。所有技能均通过统一入口
`SmartKVAgent` 暴露给上层，也可单独组合使用。

| # | 技能 | 关键类 | 解决的问题 |
|---|---|---|---|
| 1 | 三层分布式 KV Offload | `MemoryTier` `NVMeTier` `DistributedTier` `KVCachePool` | 突破单机 RAM 限制，让长会话和热门前缀都不被淘汰 |
| 2 | 混合架构 KV 策略 | `LayerKind` `LayerStrategy` `HybridStrategyRegistry` | Jamba/Mamba+Attn/MoE 等混合模型按层差异化缓存 |
| 3 | Cache-aware 路由 | `PrefixTree` `CacheAwareRouter` | 把请求送到已经持有相关前缀的实例，最大化本地命中 |
| 4 | 多路径 KV 传输 | `RDMATransport` `NVLinkTransport` `DualPathTransport` | 用 NVLink + RDMA + 双侧并行把聚合带宽打满 |
| 5 | 长程会话记忆 | `Session` + 前缀树持久化 | 把历史 KV 当作"长期记忆"复用，加速并增强一致性 |
| 6 | 本地 Ollama 后端 | `OllamaBackend` | 缺省接入本机模型，零网络依赖，模型可热切换 |
| 7 | Web 控制台 | `smartkv.web` | 浏览器中演示、监控、随时退出服务 |
| 8 | 压力测试器 | `smartkv.bench` | 一键评估吞吐 / 延迟 / 命中率 / 带宽 |

---

## 技能 1 · 三层分布式 KV Offload

**目的**：把 KV cache 的容量从「单机 RAM」扩展到「RAM + NVMe + 分布式 FS」，
让历史会话不会因为 RAM 满而被驱逐——这是"长期记忆"的物理基础。

**接口**

```python
from smartkv.kv.tiers import MemoryTier, NVMeTier, DistributedTier
from smartkv.kv.pool import KVCachePool

mem  = MemoryTier(capacity_bytes=2 << 30)                    # 2 GiB
ssd  = NVMeTier(root="./.smartkv/nvme/node-0", capacity_bytes=32 << 30)
dist = DistributedTier(mount_root="/mnt/3fs/smartkv", capacity_bytes=1 << 40)

pool = KVCachePool(
    instance_id="node-0",
    memory=mem, nvme=ssd, distributed=dist,
)
```

**行为**

- `pool.get(key)`：先 RAM → NVMe → 分布式；命中下层时自动晋升到 RAM。
- `pool.put(entry)`：按策略写入目标 tier；容量不足时按 LRU spill 到下一层。
- `pool.stats`：观测 `hits_memory / hits_nvme / hits_distributed / misses / bytes_promoted / bytes_spilled`。

**典型场景**：长上下文 RAG、多轮智能体、长期对话记忆。

---

## 技能 2 · 混合架构模型的 KV Offload

**目的**：新一代混合模型（Jamba、Mamba-2 + Attn、Qwen-MoE、DeepSeek-V3 …）
不同层使用不同注意力机制，对 KV 的需求差异巨大；用同一种策略全局应用
会浪费内存或拖慢命中。SmartKV 让你**按层**配置缓存策略。

**5 种 LayerKind**

| LayerKind | 体积 | 默认 tier | 备注 |
|---|---|---|---|
| `FULL_ATTENTION` | 大、O(seq) | RAM | 命中率高，优先 RAM |
| `SLIDING_WINDOW` | 中、O(window) | NVMe | 频繁淘汰，配 TTL |
| `SSM_MAMBA`      | 极小，但是状态 | RAM | `shareable=False`，跟随会话迁移 |
| `MOE_EXPERT`     | 取决于激活 expert | NVMe | 按 expert 分片更易共享 |
| `CROSS_ATTENTION`| 与 encoder 输出耦合 | RAM | 整段预取并复用 |

**示例**

```python
from smartkv.kv.hybrid import HybridStrategyRegistry, LayerKind, LayerStrategy

reg = HybridStrategyRegistry()
# Jamba 风格：每 8 层插一个 full-attn，其余为 SSM
reg.register_jamba_like(model_id="my-jamba:7b", num_layers=32, attn_every=8)

# 自定义某一层
reg.set_layer("my-jamba:7b", layer_id=0, strategy=LayerStrategy(
    kind=LayerKind.FULL_ATTENTION,
    block_tokens=256,
    preferred_tier="memory",
    spill_tier="nvme",
    ttl_seconds=3600,
))
```

---

## 技能 3 · Cache-aware Routing

**目的**：传统 LB（round-robin / least-conn）不知道哪台实例已经缓存了哪些
前缀，导致大量"明明能命中却被路由到别处"的浪费。SmartKV 的路由器与 KV
池**共享一棵全局前缀树**，让"哪个实例最值得接这单"成为可计算的事。

**打分公式**

$$ \text{score}(i) = \alpha\frac{\text{matched}}{\text{prompt\_len}} + \beta(1 - \text{load}_i) - \gamma\,\text{cross\_node}_i + \delta\,\text{role\_bonus}_i $$

| 项 | 含义 | 默认权重 |
|---|---|---|
| `matched/prompt_len` | 实例 i 在前缀树上能命中多长前缀 | α=1.0 |
| `1 - load_i`         | 实例剩余并发占比                  | β=0.4 |
| `cross_node_i`       | 是否需跨节点拉 KV                  | γ=0.3 |
| `role_bonus_i`       | 角色（prefill/decode/hybrid）匹配  | δ=0.15 |

**示例**

```python
from smartkv.routing import CacheAwareRouter, InstanceRegistry, InstanceRole
from smartkv.kv.prefix import PrefixTree

tree = PrefixTree()
registry = InstanceRegistry()
# ... 注册若干 Instance（每个有自己的 KVCachePool）...

router = CacheAwareRouter(registry, tree, alpha=1.2, beta=0.5)
decision = router.route(tokens, prefer_role=InstanceRole.HYBRID)
print(decision.instance.instance_id, decision.score, decision.reason)
```

**回退策略**：若没有任何实例命中前缀，会落到「最少负载实例 + 由该实例从分布式池预取」。

---

## 技能 4 · 多路径 KV 传输

**目的**：在 disaggregated prefill/decode 架构中，KV 块需要在节点之间高速搬运。
单条 RDMA 已不够吃满新型互联（NVLink-NVSwitch、UALink）；SmartKV 给出
**多路径 + 双侧并行**两条加速思路。

**Transport 一览**

| Transport | 单链路带宽 | 是否聚合 | 适合场景 |
|---|---|---|---|
| `LocalTransport`     | ∞     | -            | 单机基线 |
| `RDMATransport`      | 200~400 Gbps | 否     | 跨机房 / 普通跨节点 |
| `NVLinkTransport`    | 900 Gbps × N  | ✓ 多链路 | NVL72 / GB200 NVLink fabric |
| `DualPathTransport`  | 两侧带宽之和 | ✓ 双侧并行 | prefill ↔ decode disaggregation |

**DualPath 是怎么工作的**

```
       请求装载 N 个 KV blocks
                │
        按字节均衡切两份
        ┌───────┴───────┐
        ▼               ▼
   prefill 路径     decode 路径
   (NVLink fabric)  (RDMA)         ← 并发执行
        │               │
        └───────┬───────┘
            合并完成
       wall_time ≈ max(t_prefill, t_decode)
       吞吐 ≈ BW_prefill + BW_decode
```

**示例**

```python
from smartkv.kv.transport import NVLinkTransport, RDMATransport, DualPathTransport

tx = DualPathTransport(
    prefill_path=NVLinkTransport(bandwidth_gbps=900, num_links=4),
    decode_path=RDMATransport(bandwidth_gbps=400),
)
stats = tx.fetch(entries)
print(stats.bandwidth_gbps, "Gbps,", stats.paths_used, "paths")
```

---

## 技能 5 · 长程会话记忆（Long-Term Memory）

**目的**：把历史会话的 KV 当作智能体的"长期记忆"。在三层池 + 前缀树
的加持下，**只要 token 序列前缀相同，KV 就能跨轮次甚至跨会话复用**，
节省 prefill 算力的同时保证语义一致。

**示例：连续多轮命中持续增长**

```python
agent = SmartKVAgent(...)
for q in [
    "请用一句话介绍 KV cache。",
    "在上一句的基础上，进一步说明分页 KV 的好处。",
    "再补充：什么是 disaggregated prefill / decode？",
]:
    r = agent.chat("session-A", q)
    print(f"cached={r.cached_tokens} tok, new={r.new_tokens} tok, "
          f"bw={r.transfer_bandwidth_gbps:.1f} Gbps")
```

实测输出（[demo_routing.py](../examples/demo_routing.py)）：

```
cached=0   tok ...
cached=36  tok, bw=6.0  Gbps
cached=82  tok, bw=16.1 Gbps
cached=130 tok, bw=24.3 Gbps
```

跨会话复用同样有效——同一个问题进入新 session 仍直接命中 17 token 前缀。

---

## 技能 6 · 本地 Ollama 后端

**目的**：默认走本地推理，零外网依赖；模型在前端可即时切换。

```python
from smartkv.llm.ollama_client import OllamaBackend

# 缺省 qwen2.5；也可以指定任何本地已 pull 的模型
backend = OllamaBackend(model_id="qwen3.5:9b", host="http://localhost:11434")
print("Ollama 可用:", backend.is_available())
```

**环境变量**

- `SMARTKV_OLLAMA_HOST`：覆盖 Ollama 服务地址。

---

## 技能 7 · Web 控制台

**目的**：免开发即可演示 / 监控 / 操作 SmartKV。

```bash
PYTHONPATH=. python3 -m smartkv.web --port 8765
```

页面提供：
- 选择本地 Ollama 模型并应用
- 多轮对话窗口；每条消息显示路由实例、命中前缀长度、传输带宽
- 一键运行 Routing Demo（无需 Ollama）
- 实时 Cluster JSON 状态
- **退出服务**按钮（`POST /api/shutdown`）


---

## 技能 8 · 压力测试器

**目的**：把"加速 LLM 推理 / 改善长程记忆"从口号变成可量化的对照表。
压测器在不依赖 GPU 的前提下，并发模拟多客户端并报告关键指标。

**输入**

```python
from smartkv import StressConfig, run_stress

cfg = StressConfig(
    total_requests=512,        # 请求总数
    concurrency=8,             # 线程并发
    num_sessions=4,            # 不同 session id 个数（影响前缀复用率）
    shared_prefix="...",       # 跨 session 共享的前置语境
    question_pool=[...],       # 8 个候选问题，循环选用
    max_tokens=16,
    temperature=0.7,
)
result = run_stress(agent, cfg)
print(result.to_dict())
```

**输出关键字段**

| 字段 | 含义 |
|---|---|
| `throughput_rps` | 总吞吐 (req/s) |
| `latency_ms.{avg,p50,p95,p99}` | 延迟分布 |
| `cache_hit_rate` | **路由层** 命中率（PrefixTree 上的命中比例） |
| `cluster_after.{inst}.hit_rate` | **池层** 命中率（实际从 RAM/NVMe/分布式取出的比例） |
| `cached_tokens_total` | 跨所有请求被复用的 prompt token 总数 |
| `bytes_loaded_total` | Transport 实际搬运字节 |
| `aggregate_bandwidth_gbps` | 平均聚合带宽 |
| `instance_distribution` | 路由热点（哪台实例接得多） |
| `cluster_after` | 集群快照（每实例的 `hits_*`、`misses`、tier 占用） |

**两种命中率必须区分**

- *router_hit*（`cache_hit_rate`）：路由器在 PrefixTree 上做 longest-match，
  通常 90%+，反映"知道哪台机器有相关前缀"。
- *pool_hit*（`cluster_after.<inst>.hit_rate`）：实际从 tier 取出的 entries
  比例；这是"是否真的省了 prefill"的最终指标。

**示例命令**

```bash
PYTHONPATH=. python3 examples/demo_stress.py
PYTHONPATH=. python3 examples/demo_stress.py --total 64 256 1024 --conc 16 --sessions 8
PYTHONPATH=. python3 examples/demo_stress.py --json   # 给 CI 消费
```

**参考结果**（mock 后端，4 sess × 8 并发）：

```
total | succ |     rps |   p50 |   p95 | rt_hit | pool_hit | loaded(MB)
----------------------------------------------------------------------------
   64 |   64 |   329.3 |  18.0 |  35.0 |  98.4% |   84.6% |     6.7
  256 |  256 |   180.6 |  35.0 |  72.0 |  99.6% |   96.8% |   149.8
  512 |  512 |   116.9 |  60.0 | 120.0 |  99.8% |   98.6% |   631.6
```

> Web 控制台「压力测试」标签页就是这个 API 的可视化封装；
> 同样可以在压测后立刻切到「集群状态」标签查看 tier 占用变化。
REST API 速查见 [api.md](api.md)。
