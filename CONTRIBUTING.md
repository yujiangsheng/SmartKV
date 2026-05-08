# 贡献指南 (CONTRIBUTING)

欢迎为 SmartKV 提 PR / issue。本项目坚持几条简洁原则：

## 0. 设计纪律

- **零三方依赖**：核心包只允许 Python 3.10+ 标准库。可选硬件后端
  （NCCL / NVSHMEM / Ceph 客户端…）请放在 `smartkv/integrations/` 下并设
  `try: import ... except ImportError:`，不破坏裸环境运行。
- **单一智能体 + 可拆子系统**：`SmartKVAgent` 是聚合根，`smartkv/{kv,routing,llm,bench,web}`
  必须能被独立 `import` 与组合。
- **不要过度工程**：不为"可能用到"的场景加抽象层；每个新类要么修复一个
  已知问题，要么对应一项已写进 `docs/skills.md` 的技能。
- **不依赖 GPU 也能跑**：所有 demo / 压测必须在 macOS 笔记本上 `PYTHONPATH=. python3 ...`
  开箱跑通。

## 1. 目录约定

| 路径 | 用途 |
|---|---|
| `smartkv/agent.py` | 顶层 `SmartKVAgent` |
| `smartkv/kv/` | KV cache 子系统（entry / tiers / pool / hybrid / prefix / transport） |
| `smartkv/routing/` | 实例注册与 cache-aware 路由 |
| `smartkv/llm/` | LLM 后端抽象 + Ollama 默认实现 |
| `smartkv/bench/` | 压力测试 |
| `smartkv/web/` | Web 控制台（`http.server` + 单页 HTML） |
| `examples/` | 可独立运行的演示脚本，文件名 `demo_*.py` |
| `docs/` | 中文文档：架构 / 技能 / API / 用法 |

## 2. 代码风格

- **类型注解**：公共函数与类必须有完整注解；私有 helper 视情况。
- **Docstring**：模块顶部 + 公共类 + 公共函数；用中文，简洁，给出
  *目的 / 输入 / 输出 / 例子*。
- **import 顺序**：stdlib → 第三方 → `smartkv.*`，组间空行。
- **命名**：`snake_case` 函数 / `PascalCase` 类 / `UPPER_SNAKE` 常量；
  避免缩写（`registry` 而不是 `reg`）。
- **行宽**：建议 100；硬上限 120。
- **格式化**：用 `python3 -m black smartkv examples`（若已安装）；否则手工对齐。

## 3. 测试与验证

任何 PR 至少要：

```bash
# 4 个 demo 都能跑（无 Ollama 也能跑前 3 个）
PYTHONPATH=. python3 examples/demo_routing.py
PYTHONPATH=. python3 examples/demo_long_memory.py
PYTHONPATH=. python3 examples/demo_hybrid_layers.py
PYTHONPATH=. python3 examples/demo_stress.py     # 压测
PYTHONPATH=. python3 examples/demo_cluster.py    # 集群

# Web 控制台能起来 + /api/health 200
PYTHONPATH=. python3 -m smartkv.web --no-browser --port 8765 &
curl -fsS http://127.0.0.1:8765/api/health
```

如果改动涉及 KV 池 / 路由 / 传输层的语义，请在 PR 里附一份压测对比表
（修改前 vs 修改后的 RPS、命中率、bytes_loaded）。

## 4. 提交信息

- 推荐 [Conventional Commits](https://www.conventionalcommits.org/zh-hans/)：
  `feat:` / `fix:` / `docs:` / `refactor:` / `test:` / `chore:` / `perf:`
- 涉及外部可见行为，必须同步更新 `CHANGELOG.md` 的 `Unreleased` 段。

## 5. 文档

- README 只放"看了 30 秒就能用"的内容；详细分流到 `docs/`。
- 新增技能 → 在 `docs/skills.md` 加一节，并在 `_skills_payload()` 注册。
- 新增 REST 端点 → 在 `docs/api.md` 增字段，并在前端 `index.html` 接通。

## 6. 许可

提交即视为同意以 [MIT License](LICENSE) 发布你的代码。
