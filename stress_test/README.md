# SmartKV 压力测试

本目录包含 SmartKV 的压力测试实验：脚本、原始数据、中文测试报告。

## 文件结构

```
stress_test/
├── README.md                       # 本文件
├── run_experiments.py              # 实验脚本（5 个场景一键跑完）
├── REPORT.md                       # 中文测试报告
└── results/
    └── baseline_v0.2.0.json        # 基线原始数据（v0.2.0）
```

## 一键复现

```bash
# 跑全部 5 个实验，把结果落到 results/
PYTHONPATH=. python3 stress_test/run_experiments.py \
    --json stress_test/results/$(date +%Y%m%d_%H%M).json

# 只跑某一个实验：e1 / e2 / e3 / e4 / e5
PYTHONPATH=. python3 stress_test/run_experiments.py --only e3
```

## 实验矩阵速览

| ID | 名称        | 自变量                          | 验证假设 |
|----|-------------|---------------------------------|----------|
| E1 | 规模扩展    | `total_requests ∈ {64,256,1024}` | 累计前缀越多 → pool_hit 越高 |
| E2 | 并发扫描    | `concurrency ∈ {1,4,8,16,32}`    | 找出吞吐拐点与延迟尾部 |
| E3 | 会话局部性  | `num_sessions ∈ {1,4,16,64}`     | session 越少 → 复用越强 |
| E4 | RAM 容量消融 | `memory ∈ {16,64,256} MB`        | 三层 spill 链路保数据不丢 |
| E5 | Transport 消融 | `{rdma, nvlink, dualpath}`     | NVLink 多链路聚合带宽优势 |

详细方法、结果与结论见 [REPORT.md](REPORT.md)。

## 关键结论速查

- 三层 spill 不丢数据：RAM 16→256 MB 缩 16 倍，pool_hit 恒 98.6%
- 长程记忆复用：1024 请求时 pool_hit 收敛到 99.2%
- 单实例并发拐点 ≈ 16
- NVLink 4-link 实测聚合带宽 2811 Gbps，是 RDMA 单路径的 8×
- 修复"prefill 段不入池"bug 后，pool_hit 提升 70-94 个百分点
