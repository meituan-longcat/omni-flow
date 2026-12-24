# Python / Rust 全边界迁移最终验收

最终快照 stage77，基线 `1283ef85`，目标分支 `feature/rust-performance-improvements`。
本次迁移与最终复核完成。相关原有 CI 门槛下没有新增失败，有可复现局部收益；这不代表所有性能指标改善，也不代表原 CI 全绿。未修改阈值、promoted baseline、模型输出策略或 SGLang engine。

## 环境、来源和负载

Linux x86_64 / glibc 2.34，CPython 3.12.3，2× NVIDIA H20-3e（143771 MiB/卡），驱动 550.127.08。
SGLang 固定 `d856bc20ab5bd93bc2d0b79d075f14c202959eb8`。
干净 stage50 基线和最终 stage77 使用同样的 C32 负载：DeepSeek 非 PD、同机 1P1D 各 1000 请求、128 输出 token；Qwen3 Omni 多模态 300 请求。质量、流式 C1、取消测试采用原配置。模型性能关闭内部 profiler，计时期间没有并行编译/测试。

stage77 的 536 个 Rust/Lua/Cargo 输入与 stage72 release 逐字节一致，复用已构建的 CF/DF/MM/tokenizer 二进制并核对哈希。Python 适配器按 stage77 冻结；不能从候选目录误加载旧扩展。局部微基准仍标作 stage71：347 个关联桥接/CF/tokenizer 实现文件与 stage77 相同，没有冒称重新计时。

## 契约、集成与安装验证

| 范围 | 最终结果 |
|---|---|
| CF Rust 核心 | 252 passed |
| DF Rust 核心 | 402 passed，6 ignored |
| MM service_process | 63 passed |
| CF Python 全套 | 399 passed，1 skipped |
| Framework / unified_generate | 91 / 30 passed |
| Native client / KV / history CPU / history adapter | 7 passed 1 skipped / 22 passed / 30 passed 5 skipped / 1 passed |
| DF Python | 303 passed，2 skipped，15 subtests；2 个基线已有 preload fixture 失败 |
| Diffusion CPU | 1 passed，2 skipped，2 个错误；干净基线重跑同样报 required parameter prefix is incomplete |
| 同源 stage72 shared Rust / tokenizer | 62 passed、4 ignored benchmark / 29 passed |
| 同源 stage72 history GPU/TCP / resources GPU/TCP | 35 / 39 passed |
| 同源业务回归 | 193 passed、17 subtests；18 个已有失败，基线 25 个，修复 7 个、无新增 |
| 发布与导入 | 实际 setup.py build_py，58 个修改运行时 Python 文件与安装结果一致；CF/DF/tokenizer/shared bridge 从独立安装目录导入通过 |

其余已配对 backend 调用方及关闭测试的原始失败见历史账本：Bagel 的已有失败、MiniCPM segmented 的同基线关闭 hang 未标为通过。不同资源、同资源不同阶段的两个 C32 真实 MM/Redis 退役回归，旧实现均复现 retired-service 错误，stage77 均通过。C32 CUDA Tmp 回归在旧实现挂起，新异步锁实现通过。
Docker 持久声明 daemon/bin 路径；安装脚本语法检查通过。本轮没有重建完整 Docker 镜像，安装验证限 Linux CPython 3.12；不宣称所有平台/全部 backend 已实测。

## 原模型 CI 判定与同负载比较

原 driver 返回：capture 0，DeepSeek 1，Qwen 1。原失败完整保留。
两个 DeepSeek suite 和五个 Qwen suite 的 run、硬契约及精度比较状态逐项覆盖，`new_failures=[]`。
DeepSeek 按原先的 ratio/slack 与干净同 C32 基线比较均无新增越界；非 PD 还与新跑的干净基线重复轮比较，同样无越界。没有提升基线或放宽门槛。

- DeepSeek 非 PD/同机 PD 各 1000/1000 请求成功，各自两项确定性精度通过。原 promoted 性能基线门禁仍失败。
- Qwen combined_perf 300/300 成功，0 failure/timeout；combined_quality 5 项执行通过、audio AB 2 项通过、streaming 16 项输出与音频判分通过。combined_quality 原有 promoted accuracy baseline 缺失仍保留。
- Qwen cancel 与干净基线同为第 2 轮 30 秒超时；未算通过。
- Qwen streaming 原 playback_stall_count 最大允许 0，基线均值 1.8125，候选 1.875，均失败。流式性能为 record_only，combined_perf excluded_from_baseline，不伪造阻断型相对性能门禁。
- 流式 synthesis_alignment（16 条中最小得分）0.955357 → 0.910714；16/16 均通过相同 0.7 absolute_floor，pass_rate 均为 1。得分下降如实保留，不宣称质量相同或改善。

## 关闭探针的端到端性能

| C32 指标 | 干净基线 | stage77 | 解读 |
|---|---:|---:|---|
| 非 PD TTFT avg / p99 (ms) | 271.03 / 430.91 | 295.92 / 484.04 | 变慢 |
| 非 PD E2E avg / p99 (ms) | 6636.38 / 6838.10 | 6680.61 / 6943.30 | +0.67% / +1.54% |
| 非 PD TPOT avg (ms) / tokens/s | 48.90 / 614.28 | 49.29 / 610.22 | 无 E2E 提速证据 |
| 同机 PD TTFT avg / p99 (ms) | 219.42 / 467.40 | 182.74 / 521.45 | 均值 -16.7%，尾部变慢 |
| 同机 PD E2E avg / p99 (ms) | 6691.57 / 7121.01 | 6970.96 / 7322.36 | +4.18% / +2.83% |
| 同机 PD TPOT avg (ms) / tokens/s | 50.33 / 609.29 | 53.15 / 584.05 | +5.60% / -4.14% |
| Qwen E2E p50 / p95 (ms) | 96460.54 / 115957.06 | 94005.88 / 111094.65 | -2.54% / -4.19% |
| Qwen E2E p99 (ms) / requests/s | 117111.33 / .330643 | 118294.29 / .335921 | +1.01% / +1.60% |

新跑非 PD 干净基线 TTFT avg/p99 为 269.43/462.36 ms，E2E avg 6643.73 ms，tokens/s 613.67；同样不能据此宣称最终非 PD 加速。
Qwen 300 份音频均为 24 kHz，平均时长 17.8825 → 17.8270 秒，未缩减输出策略；输出并非逐字节一致。
流式 C1 audio TTFT p50 1603.67 → 1576.49 ms，audio TPOT p50 47.39 → 48.49 ms，E2E p99 7894.41 → 7726.53 ms；audio gap p99 的逐请求 p50 254.33 → 326.11 ms。流式部分指标变差，不能推广为全面性能收益。

## 可复现局部收益与耗时转移

stage71 三轮隔离交错微基准，每种 gate 路径 19200 请求，tokenizer 每种等待设置每侧 1920 请求：

- C32 无竞争 KeyedGate 每请求 385.460 → 5.458 µs，批耗时 881.009 → 312.134 µs（-64.6%）。有竞争批耗时 1252.107 → 1259.939 µs，未改善。
- Tokenizer 原生 Promise 相对外部 Python Future：wait=0 每请求 .7373 → .3057 ms（-58.5%）；wait=1ms 为 .8575 → .4491 ms（-47.6%）。
- 负向对照：纯 Python MM 替身小图 complete 46.529 → 57.062 ms（+22.6%），first WAIT +8.7%；短 SequenceIO 人工对照 prepare 6.3–6.8 → 10.6–10.7 ms。没有隐藏或称为改善。

stage77 probe-on capture 的非 PD 32、PD 64 个角色请求完整；13916 个闭合 span，0 dropped/open。同解析器重算基线：

| 区间均值 (ms) | 基线 | stage77 |
|---|---:|---:|
| 非 PD prefix-plan | 18.102 | 11.158 |
| 非 PD prepare 返回→loop resume | 8.769 | .728 |
| PD prefill prefix-plan / resume | 12.141 / 3.436 | 9.576 / .403 |
| PD decode prefix-plan / resume | 24.589 / .475 | 20.831 / .195 |
| 非 PD send receipt envelope | 2.118 | 12.702 |
| PD decode send receipt envelope | 1.841 | 17.973 |

非 PD resume p95 15.109 → 1.148 ms、p99 15.417 → 1.420 ms。它说明原有交接与循环排队显著缩短，不证明存在固定 15 ms 定时器，也不把整个区间称为纯 GIL 等待。发送回执区间和部分其它调度区间变慢，完整保留。
这些区间有包含和重叠，不相加，不当作 probe-off E2E；32 样本不能提供生产尾延迟保证。SGLang generation-call→pump 含 engine 执行，不算框架独占成本。

## 归档与复现入口

原始产物位于 `/tmp/omni-rust-perf-20261004/artifacts`，模型为 `ci/rust-paired-stage77-c32-{deepseek,qwen,capture}`，基线为 `ci/rust-paired-stage50-baseline-c32-*`。

- `migration-stage77-{model,validation,final-core,package}-state.json`：最终运行与原退出码。
- `migration-stage77-{paired-metrics,paired-ci-policies,suite-contracts}.json`：逐指标、原策略和完整 suite 覆盖。
- `migration-stage77-{cancel,diffusion}-attribution.json`：已有失败的同基线归因。
- `migration-stage77-{native-reuse,local-evidence-source-check}.json`：源码及二进制来源。
- `migration-stage77-{prefix-capture,prefix-baseline,boundary-capture,nonpd-baseline}-analysis.json`：分段及重复基线。
- `migration-stage71-local-analysis.json`、`migration-stage77-qwen-audio-output-final.json`：局部交错对照及输出长度。

阶段失败、被替代的 stage71–76、首次挂起和所有负向实验保存在 [MIGRATION_HISTORY.md](MIGRATION_HISTORY.md)。通用性与必要保留边界见 [REVIEW.md](REVIEW.md)、[BOUNDARIES.md](BOUNDARIES.md)。不提交大型 trace、模型输出、环境秘密或二进制。
