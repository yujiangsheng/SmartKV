# Changelog

All notable changes to **SmartKV** are documented in this file.

格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [Semantic Versioning](https://semver.org/lang/zh-CN/)。

---

## [0.2.0] - 2026-05-08

本次发布把 SmartKV 从「能跑通」推进到「可演示 + 可压测 + 文档完整」。

### Added
- **压力测试子系统** `smartkv.bench`：`StressConfig` / `StressResult` / `run_stress`，
  线程并发模拟多 client，给出 RPS、延迟分布、命中率、聚合带宽、tier 占用。
- **Web 控制台** 新增 4 个标签页：技能总览 / 对话演示 / **压力测试** / 集群状态。
- **REST 端点**：`GET /api/skills`、`POST /api/stress`、`POST /api/demo/routing` 返回
  结构化 JSON；`/api/cluster` 增加每实例三层 tier 占用。
- **新示例**：
  - `examples/demo_stress.py` —— 命令行跑压测，输出对照表。
  - `examples/demo_cluster.py` —— 多实例集群 + 跨会话前缀复用 + 热点统计。
- **顶层导出**：`from smartkv import StressConfig, run_stress, LayerKind, ...`。
- `smartkv/py.typed` —— 标记为类型完整包，下游 IDE/mypy 可直接消费。
- `CONTRIBUTING.md` —— 开发约定与提交规范。

### Changed
- README 重写技能卡 + 增加压测/集群示例链接。
- `docs/skills.md` 新增 *技能 8 · 压力测试器* 章节。
- `docs/api.md` 新增 `/api/skills`、`/api/stress` 字段说明。
- `docs/usage.md` 增加 *§8 压测脚本* 与 *§9 集群拓扑示例*。

### Fixed
- **关键 bug**：`SmartKVAgent.chat()` 写回 KV 时只把 *completion* 部分入池，
  导致后续轮次 prompt 段始终 miss → 池层命中率长期被低估。改为把
  `[cached_tokens:]` 全部入池（即"未命中前缀的 prefill 段 + completion 段"），
  压测命中率从 5–9% 提升到 84–99%。
- 前端「运行路由演示」按钮加 `white-space:nowrap`，避免中文按钮文字换行。
- Mock 压测后端 SSM 层 `spill_tier=memory` 会丢弃数据 → 改用全 full-attention
  + 三层级联 spill，确保 `bytes_loaded` 单调增长。

### Performance
- 在 mock 压测下（4 sessions × 8 conc × 512 req）：
  - `pool_hit_rate`: 5.4% → **98.6%**
  - `bytes_loaded`: 32.1 MB → **631.6 MB**
  - 三层 tier 全部填充，无 ghost-hit。

---

## [0.1.0] - 2026-04

首个公开版本。

### Added
- `SmartKVAgent` 顶层智能体，集成路由、KV 池、混合策略、本地 Ollama。
- 三层存储：`MemoryTier` / `NVMeTier` / `DistributedTier`（标准库实现）。
- 五种 `LayerKind`：full / sliding / SSM / MoE / cross-attention。
- 全局 `PrefixTree` + `CacheAwareRouter`（α/β/γ/δ 可调）。
- `LocalTransport` / `RDMATransport` / `NVLinkTransport` / `DualPathTransport`。
- `OllamaBackend`（默认 `qwen2.5`，零三方依赖）。
- Web 控制台 `python -m smartkv.web`（http.server，单页前端）。
- 4 个示例：`demo_chat` / `demo_routing` / `demo_long_memory` / `demo_hybrid_layers`。
- 中文文档：`docs/skills.md` / `architecture.md` / `api.md` / `usage.md`。
