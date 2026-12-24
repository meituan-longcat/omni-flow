# Qwen3-VL CI

Qwen3-VL CI 按输入能力分为文字理解、图像理解和视频理解三类。
所有功能、精度和性能请求都通过标准 OpenAI Chat Completions 接口
`POST /v1/chat/completions`；CI 不再调用内部 graph `/request` 协议。

## Benchmark 矩阵

| 任务 | Benchmark | 请求数 | 并发 | 同时记录精度 |
| --- | --- | ---: | ---: | --- |
| 文字理解 | GSM8K | 256 | 4 | 是 |
| 文字理解 | MMLU-Pro | 256 | 4 | 是 |
| 图像理解 | RealWorldQA | 256 | 4 | 是 |
| 图像理解 | MMMU（混合 1/2/3 图） | 256 | 4 | 是 |
| 视频理解 | VideoMME | 64 | 4 | 是 |

每个 benchmark 只运行一次 C4。相同的正式请求同时用于精度评分和性能
统计，不再单独运行较小的精度集合，也不再运行 C8。这样既避免重复请求，
又保证精度与性能来自完全相同的样本和模型服务状态。

每次 benchmark 运行前还会发送 2 个预热请求。预热请求不计入表中的
请求数，也不计入性能统计。

MMMU 不拆分单图和多图 run，也不重复题目。固定选样分布如下：

| 场景 | 单图 | 双图 | 三图 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| 精度与性能共用的 C4 run | 227 | 24 | 5 | 256 |

`mixed_1_2_3_images` profile 先按 sample ID 的 SHA-256 排序选出固定的
99 条单图、全部 24 条双图和全部 5 条三图，构成固定的 128 条前缀；
随后追加 128 条固定单图，形成共用的 256 条 C4 workload。数据 revision
或预期的双图、三图数量变化时，benchmark 会直接失败，而不会静默换题。
summary 同时记录选样协议、样本 ID 集合摘要和各图片数量的请求分布。

图像理解只保留两个互补的 benchmark：RealWorldQA 侧重真实世界视觉
问答，MMMU 侧重多学科、高难度视觉推理。MathVision 不在 Qwen3-VL CI
矩阵中。

## CI suite

`benchmark_performance` 包含五个共用的 C4 run。每个 run 都声明精度
evaluator 和性能 contract，因此一次执行会同时完成精度门禁与性能回归。

suite 使用 `restart_policy: per_run`。每个 benchmark run 在独立的
服务生命周期中执行：启动服务、等待健康检查、发送 2 个预热请求和正式
请求、采集精度与性能结果，然后停止并清理服务。整个 nightly benchmark
矩阵因此只需要 5 次服务生命周期。

性能测试复用通用 benchmark runner 输出的请求吞吐、端到端延迟、
TTFT、TPOT、输出 token 数和输出 token 吞吐。新硬件或新 workload key
在没有基线时使用 `missing_baseline: record` 记录首份结果；已有 key 执行
阻塞式性能回归比较。

## Baseline 布局

`baselines/` 当前只保留 CI 消费或复核所需的 14 个 JSON：

- `index.json`：active baseline catalog；coverage 检查从这里确认 key 可用。
- `promoted/accuracy/*.json`：五个 benchmark 共用 C4 suite 的精度聚合。
- `promoted/performance/*.json`：五个 C4 workload 各自的性能 baseline。
- `current/baseline.json`：完整的 5 workload / 5 精度分数 / 35 性能指标快照。
- `evidence/benchmark/*/concurrency-4.json`：五份原始 benchmark summary。
- `evidence/manifest.json`：上述 evidence 和 promoted 文件的 SHA-256、大小及
  模型 revision 清单。

运行时根据当前 workload 计算 `baseline_key`，再读取
`promoted/<kind>/<baseline_key>.json`。capture 和 promotion 过程中的审计
副本不需要提交，因此不保存在该目录中。

## 数量配置

默认请求数可以通过环境变量覆盖：

| 环境变量 | 默认值 | 用途 |
| --- | ---: | --- |
| `QWEN3_VL_CI_PERF_LIMIT` | 256 | 文字和图像共用精度/性能请求数 |
| `QWEN3_VL_CI_VIDEO_PERF_LIMIT` | 64 | 视频共用精度/性能请求数 |

对应配置位于同目录的 `ci.yaml`。
