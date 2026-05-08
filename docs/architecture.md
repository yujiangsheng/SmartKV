# SmartKV 架构

## 总览

```
                      ┌────────────── 用户请求 (chat) ──────────────┐
                      │                                              │
                      ▼                                              │
              ┌──────────────────┐                                  │
              │ SmartKVAgent     │                                  │
              │  · build prompt  │                                  │
              │  · tokenize      │                                  │
              └─────┬────────────┘                                  │
                    ▼                                                │
            ┌────────────────────┐    longest_match    ┌──────────┐ │
            │ CacheAwareRouter   │ ──────────────────▶ │PrefixTree│◀┘
            └─────┬──────────────┘                      └──────────┘
                  ▼ pick instance i
            ┌─────────────────────────────────────────┐
            │ Instance i (prefill / decode / hybrid)   │
            │  ┌─────────────────────────────────┐   │
            │  │ KVCachePool                     │   │
            │  │  get(key) ▶ MemoryTier          │   │
            │  │            ▶ NVMeTier  (spill)  │   │
            │  │            ▶ DistributedTier    │   │
            │  │  fetch_many(keys) ─▶ Transport  │   │
            │  └─────────────────────────────────┘   │
            └─────────────────┬───────────────────────┘
                              ▼
                       ┌────────────┐
                       │ LLMBackend │  (default: Ollama qwen2.5)
                       └─────┬──────┘
                             ▼
                       生成 → 写回 KV → 登记前缀
```

## 数据模型

- **`KVKey`**：`(model_id, layer_id, prefix_hash, block_index)` 唯一定位一个 KV 块。
- **`KVEntry`**：`KVKey + blob(bytes) + num_tokens + last_access + hits`。
- **`PrefixTree`**：以 token id 为边，节点保存"持有此前缀的实例 id 集合"。

## 关键流程

### 一次 `agent.chat(session_id, message)` 的全过程

1. **构造 prompt**：`system + history + user` → 字符串。
2. **Tokenize**：`tokenizer.encode(prompt)` → `tokens`。
3. **路由**：`router.route(tokens)`
   - 在 `PrefixTree` 上做 `longest_match(tokens)` → `(matched_tokens, instances)`
   - 对每个候选实例打分 → 选最高分。
4. **拉取 KV**：根据 matched_tokens 推算需要的 `KVKey` 列表
   → `pool.fetch_many(keys)` 走 RAM/NVMe/Distributed 多级查找
   → 通过 `Transport`（默认 DualPath）完成"模拟 / 真实"DMA。
5. **LLM 推理**：`backend.generate(prompt, cached_prefix_tokens=matched)`。
6. **写回 KV**：把"新生成 token"对应的 KV blocks 按层策略写入池
   → `prefix_tree.insert(full_tokens, instance_id)`。
7. **更新会话**：`Session.history` 与 `Session.token_prefix` 入库。

### 三层 KV 池查询策略

```
get(key):
    if key in MemoryTier  : return entry            # 命中 RAM
    if key in NVMeTier    : promote→Memory; return  # 命中 SSD，晋升
    if key in Distributed : promote→Memory; return  # 命中分布式池
    return None                                     # miss → 上层去 LLM 生成
```

写入时按层策略选 tier，容量不足按 LRU 把"被挤出来"的项 spill 到 `spill_tier`，
直到放得下为止。

### Cache-aware 路由的两种走向

- **命中实例存在**：直接路由到该实例（本地 RAM/NVMe 命中，零跨节点流量）。
- **命中实例满载或不存在**：选择最闲实例，让其从分布式池预取——这正是
  分布式池存在的核心价值之一。

### DualPath 装载

```python
# entries 按 size 排序后均衡分到 bin_a / bin_b
# 两个 ThreadPoolExecutor 任务并发：
prefill_path.fetch(bin_a)   # NVLink 走"prefill 实例 → 本地"出口
decode_path.fetch(bin_b)    # RDMA 走"decode 实例 → 本地"出口
wall_time ≈ max(t_a, t_b)
aggregate_bw ≈ BW_a + BW_b
```

## 扩展点

| 想做的事 | 改这里 |
|---|---|
| 接入真实 GPU KV blob | 把 `KVEntry.blob` 换成 GPU buffer / DLPack |
| 替换 Ollama 后端 | 实现 `LLMBackend.generate()` |
| 用 vLLM / SGLang 实例 | 让 `Instance.address` 指向真实节点，重写 `Transport.fetch()` 调 NCCL/NVSHMEM |
| 新增缓存层（HBM / CXL） | 实现 `StorageTier` 接口，加入 `KVCachePool` |
| 新增混合层类型 | 在 `LayerKind` 加枚举，在 `HybridStrategyRegistry` 写预置 |
| 改路由权重 | 构造 `CacheAwareRouter(alpha=…, beta=…, gamma=…, delta=…)` |
