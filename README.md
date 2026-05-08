# SmartKV

> 加速 LLM 推理 · 改善长程记忆 · 默认本地 Ollama
> **MIT License**

SmartKV 是一个面向 LLM 推理服务的「KV cache 智能体」。它把会话的 KV cache
当作一等公民来管理：跨 RAM / NVMe / 分布式文件系统三层存储，跨多实例
（prefill / decode / hybrid）共享，按混合架构模型逐层选择策略，并通过
NVLink + RDMA + DualPath 等多路径传输把聚合带宽打满。

```
┌──────────── SmartKVAgent ────────────┐
│  CacheAwareRouter ──▶ Instance(s)     │
│        │                 │            │
│        ▼                 ▼            │
│  PrefixTree         KVCachePool ──▶ MemoryTier (RAM)
│  (longest match)         │       ──▶ NVMeTier   (SSD)
│                          │       ──▶ DistributedTier (Ceph/3FS/Lustre)
│                          ▼
│                    Transport: Local / RDMA / NVLink / DualPath
└───────────────────────────────────────┘
```

---

## ✨ 核心技能（Capabilities）

SmartKV 智能体在四个维度上对传统 KV cache 做了系统级改造：

### 1. 分布式磁盘 offload（Tiered Storage）
- **三层存储**：`MemoryTier`（GPU/CPU pinned RAM）→ `NVMeTier`（本地 NVMe SSD）→ `DistributedTier`（Ceph / 3FS / Lustre / NFS）。
- **自动晋升 / 降级**：命中下层时晋升到 RAM；RAM 满则按 LRU 推到 NVMe，再向分布式池 spill。
- **容量近乎无上限**：分布式层默认 1 TiB，可作为「冷 KV」的最终归宿，让历史会话不会因 RAM 满而被淘汰。

实现：[smartkv/kv/tiers.py](smartkv/kv/tiers.py) · [smartkv/kv/pool.py](smartkv/kv/pool.py)

### 2. 混合架构模型的 KV offload（Hybrid Strategy）
- **`LayerKind`** 区分 5 类层：`FULL_ATTENTION`、`SLIDING_WINDOW`、`SSM_MAMBA`、`MOE_EXPERT`、`CROSS_ATTENTION`。
- 每层独立配置 `block_tokens / preferred_tier / spill_tier / ttl_seconds / shareable / window_size / is_state_cache`。
- 预置布局：`register_jamba_like()`（Jamba 风格 Attn+SSM 交错）、`register_sliding_window_model()`。
- SSM/Mamba 状态体积小但强耦合于序列 → 标记 `shareable=False`，按"跟随会话迁移"而不是"跨实例共享"。

实现：[smartkv/kv/hybrid.py](smartkv/kv/hybrid.py)

### 3. Cache-aware Routing（路由 ↔ 缓存协同）
- 全局 **`PrefixTree`**：以 token id 为边的 Radix 树，每个节点记录"哪些实例持有此前缀的 KV"。
- **`CacheAwareRouter`** 打分：
  $$ \text{score}(i) = \alpha \cdot \frac{\text{matched}}{\text{prompt\_len}} + \beta \cdot (1 - \text{load}_i) - \gamma \cdot \text{cross\_node}_i + \delta \cdot \text{role\_bonus}_i $$
- 命中即贴该实例（最大化本地命中）；未命中则回退到最闲实例并由其从分布式池预取。
- 跨会话同前缀同样命中：实测同一个问题首次进入新 session 仍能直接复用 17 token 前缀。

实现：[smartkv/kv/prefix.py](smartkv/kv/prefix.py) · [smartkv/routing/router.py](smartkv/routing/router.py)

### 4. 多路径数据通路（NVLink + RDMA + DualPath）
- **`NVLinkTransport`**：模拟 NVL72 / GB200 多链路 NVLink，900 Gbps × `num_links` 聚合，延迟 0.5 µs。
- **`RDMATransport`**：模拟 RoCE/IB 200~400 Gbps 单路径，延迟 2 µs。
- **`DualPathTransport`**：把 KV 块按字节均衡切两份，分别走 prefill 侧与 decode 侧并行拉取——把双侧出口带宽都打满。
- 真实部署时把 `Transport.fetch()` 接到 NCCL / NVSHMEM / libfabric 即可。

实现：[smartkv/kv/transport.py](smartkv/kv/transport.py)

### 5. 缺省本地 Ollama（默认 `qwen2.5`）
- 仅依赖标准库 `urllib`，零三方包。
- 自动尊重环境变量 `SMARTKV_OLLAMA_HOST`。
- 通过 `OllamaBackend(model_id=...)` 一键切换任意本地模型（qwen2.5 / qwen3 / llama3.x / mistral …）。

实现：[smartkv/llm/ollama_client.py](smartkv/llm/ollama_client.py)

### 6. Web 控制台（一键演示 + 随时退出）
- 暗色主题单页前端，HTML/CSS/JS 内联，零依赖。
- 列出本机所有 Ollama 模型供选择；显示每轮路由实例、命中前缀长度、传输带宽、KV 池统计。
- 「退出服务」按钮 / `Ctrl+C` 均可干净停止。

实现：[smartkv/web/server.py](smartkv/web/server.py) · [smartkv/web/static/index.html](smartkv/web/static/index.html)

### 7. 压力测试器（Bench）
- `smartkv.bench.run_stress(agent, cfg)` 一行拿到 RPS / 延迟分布 / 双层命中率 / 汇总带宽 / tier 占用。
- 区分两种命中率：*router_hit*（PrefixTree 判定）vs *pool_hit*（实际从 tier 取出）。
- 命令行：`python3 examples/demo_stress.py --total 64 256 512 --conc 8 --sessions 4`。
- Web 控制台「压力测试」标签页是它的可视化封装。

实现：[smartkv/bench/__init__.py](smartkv/bench/__init__.py)

更多细节见 [docs/skills.md](docs/skills.md)。

---

## 📦 安装与依赖

```bash
git clone <this-repo> Smart_KV && cd Smart_KV
# 无 Python 第三方依赖；仅需 Python 3.10+
# 若要使用真实 LLM：
ollama serve &
ollama pull qwen2.5     # 或任意你喜欢的本地模型
```

> SmartKV 对 Tensor / GPU 框架是「插拔式」的：默认实现把 KV blob 当作
> `bytes` 处理，便于在没有 GPU 的笔记本上完整跑通。集成真实 KV 时只需把
> `KVEntry.blob` 替换为 GPU buffer / DLPack capsule 即可。

---

## 🚀 快速开始

### 1) 启动 Web 控制台（推荐）

```bash
PYTHONPATH=. python3 -m smartkv.web
# 自动打开 http://127.0.0.1:8765/
```

页面操作：
1. 左栏选择本地模型 → 「应用并初始化 Agent」
2. 中栏发送消息；右栏查看路由决策与 KV 池统计
3. 右上「运行 Routing Demo」可在无 Ollama 时也演示集群路由
4. 右上「退出服务」一键终止

### 2) 命令行：纯 Python API

```python
from smartkv import SmartKVAgent
from smartkv.llm.ollama_client import OllamaBackend

agent = SmartKVAgent(
    backend=OllamaBackend(model_id="qwen2.5"),
    system_prompt="你是一名 LLM 系统工程师。",
)

r = agent.chat("session-A", "请用一句话解释 KV cache。")
print(r.text)
print("路由 →", r.decision.instance.instance_id,
      "| 命中前缀:", r.cached_tokens, "tok",
      "| 带宽:", round(r.transfer_bandwidth_gbps, 1), "Gbps")

# 第二轮自动命中前缀（cache hit）
r2 = agent.chat("session-A", "在上一句基础上展开。")
print("第二轮命中:", r2.cached_tokens, "tok")
```

### 3) 仅跑示例（无 Ollama 也能跑）

```bash
PYTHONPATH=. python3 examples/demo_routing.py        # 路由 + DualPath
PYTHONPATH=. python3 examples/demo_long_memory.py    # 长程记忆复用
PYTHONPATH=. python3 examples/demo_hybrid_layers.py  # 混合架构布局
PYTHONPATH=. python3 examples/demo_stress.py         # 压力测试（表格输出）
PYTHONPATH=. python3 examples/demo_cluster.py        # 多实例集群 + 路由热点
PYTHONPATH=. python3 examples/demo_chat.py           # 真实 Ollama 对话
```

---

## 📚 文档

- [docs/intro_for_everyone.md](docs/intro_for_everyone.md) — **科普版**：外行也能看懂的 SmartKV 介绍
- [docs/skills.md](docs/skills.md) — 智能体 8 项技能逐项详解（含压测）
- [docs/architecture.md](docs/architecture.md) — 架构与数据流
- [docs/api.md](docs/api.md) — Python API + REST API 速查
- [docs/usage.md](docs/usage.md) — 进阶用法（自定义 transport / 接 vLLM / 压测 / 集群拓扑）
- [stress_test/REPORT.md](stress_test/REPORT.md) — **压力测试实验报告**（5 场景对照，程序与原始数据均在 [stress_test/](stress_test/)）
- [CHANGELOG.md](CHANGELOG.md) — 版本变更记录
- [CONTRIBUTING.md](CONTRIBUTING.md) — 贡献指南

---

## 🗂️ 目录结构

```
smartkv/
├── agent.py                # SmartKVAgent 顶层
├── kv/
│   ├── entry.py            # KVKey / KVEntry
│   ├── tiers.py            # Memory / NVMe / Distributed
│   ├── hybrid.py           # 混合架构逐层策略
│   ├── prefix.py           # 全局前缀树
│   ├── pool.py             # 三层 KV 缓存池
│   └── transport.py        # Local / RDMA / NVLink / DualPath
├── routing/
│   ├── instance.py         # Instance / InstanceRegistry / Role
│   └── router.py           # CacheAwareRouter
├── llm/
│   ├── base.py             # LLMBackend / Tokenizer
│   └── ollama_client.py    # 默认本地 Ollama 后端
└── web/
    ├── server.py           # http.server 后端
    ├── __main__.py         # python -m smartkv.web
    └── static/index.html   # 单页前端
smartkv/
├── bench/                  # 压力测试器 StressConfig / run_stress
└── py.typed                # PEP 561 类型信息标记
examples/                   # 7 个可运行示例
docs/                       # 中文技能 / 架构 / API / 进阶用法
CHANGELOG.md                # 版本变更
CONTRIBUTING.md             # 开发约定
LICENSE                     # MIT
```

---

## 📝 License

[MIT](LICENSE)
