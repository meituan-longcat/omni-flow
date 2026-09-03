# Omni Flow example CI 罗盘

更新时间：2026-08-22。本文描述当前实现和当前证据，不把 planned、provisional
或一次 smoke 运行写成已完成回归门禁。

各模态的热门开源数据源及 18 个 example 的目标映射见
[OPEN_BENCHMARK_SHORTLIST.md](OPEN_BENCHMARK_SHORTLIST.md)。
从 18 份 manifest 自动生成的 93 个精确输入/输出任务、三层 benchmark 计划、
数据源、阻塞原因和 baseline 状态见
[EXAMPLE_BENCHMARK_COVERAGE.md](EXAMPLE_BENCHMARK_COVERAGE.md)。真实失败与
性能结果单独记录在 [RUN_RESULTS_2026-08-21.md](RUN_RESULTS_2026-08-21.md)，
不能用静态 coverage 的 `valid` 替代真实运行结论。

## 北：什么才算完成

一个 example task 只有同时满足以下条件，才算 benchmark-ready：

1. 输入组合、输入基数、传输形式、输出模态和输出基数均在
   `<example>/ci/ci.yaml` 中精确声明。
2. 至少有两个不同的、带不可变 provenance 的已覆盖 benchmark 数据源。
   同一 fixture 重复多次只算一个数据源；planned 数据源不算已覆盖。
3. 默认每个 covered accuracy run 评测固定 16 条，并以 C8 并发执行。运行结束后
   仍须由工件证明 `sample_count >= 16`、没有丢样本，不能只看 manifest 的计划值。
   仅模型专项策略明确覆盖时使用其他规模或并发。
4. performance 默认从 covered accuracy run 的同一批 N16/C8 请求提取，measured
   concurrency 至少为 4；warmup 独立且不进入样本或测量窗口。只有不能共享精度
   样本的真实 load/stress 才保留独立 performance run。
5. 生成文本使用确定性标签、规则评分或 reference parity；生成音频需要
   intelligibility、naturalness，voice clone 还需要 speaker similarity；生成
   图片/视频需要机器 judge，编辑任务必须把 conditioning media 一并交给
   judge，视频还要检查 temporal consistency。
6. accuracy/performance 每次重跑都读取与稳定任务维度匹配的 active baseline。
   baseline 可记录其来源 Git SHA，但普通运行身份不绑定源码 SHA；provisional
   只是证据，不是回归基线。
7. 全部请求、协议、日志、judge、清理和人工复核清单都完整，最终 verdict
   才能为 passed。

严格静态审计命令：

```bash
PYTHONPATH="$PWD/sglang/python:$PWD" \
python3 -m omni_flow.ci.coverage \
  --strict \
  --minimum-benchmarks-per-task 2 \
  --minimum-accuracy-cases 16 \
  --minimum-performance-concurrency 4 \
  --require-benchmark-readiness \
  --output artifacts/ci/coverage-readiness/coverage.json \
  --markdown-output artifacts/ci/coverage-readiness/coverage.md
```

未加 `--require-benchmark-readiness` 时，报告仍会列出相同缺口，但不会让
coverage schema 校验失败；这用于逐步补齐清单。正式门禁必须加该参数。

## 东：一次完整运行如何流转

```text
recursive discovery
  -> exact selection / explicit skip
  -> strict modality + provenance + benchmark-readiness audit
  -> resource / model / dataset / baseline preflight
  -> start owned deployment
  -> warmup (excluded)
  -> accuracy requests + performance extraction from the same measured batch
  -> protocol + output + log validation
  -> stop candidate and exact owned cleanup
  -> deferred ASR/VL pairwise judge when required
  -> merged manual-review inventory
  -> compare or prepare atomic baseline update
  -> examples-summary.{json,md,html}
  -> separately selected functional suites and complete static tests
  -> protected explicit baseline commit (never push)
```

典型命令：

```bash
# 真实 example，失败后继续收集其它模型结果；skip 会被记录为 skipped。
bash omni_flow/ci/run_ci.sh local examples \
  --config omni_flow/ci/pipeline.yaml \
  --run-id examples-001 \
  --continue-on-failure \
  --baseline-mode capture \
  --allow-dirty-capture \
  --model deepseek_v2_llm_only --model qwen3_asr --model qwen3_vl

# clean source 上准备严格改善的 baseline；只有全绿才原子 finalize。
bash omni_flow/ci/run_ci.sh local examples \
  --config omni_flow/ci/pipeline.yaml \
  --run-id examples-update-001 --update-baselines

# example 完成后再单独运行全部静态测试。
bash omni_flow/ci/run_ci.sh local tests \
  --config omni_flow/ci/pipeline.yaml --run-id tests-001

# 只验证提交边界；实际提交还要求受保护 bot 身份、同一 HEAD 和 clean checkout。
bash omni_flow/ci/run_ci.sh local examples \
  --resume examples-update-001 --commit-baselines \
  --tests-run-id tests-001 --dry-run
```

首次把 18 个 example 全部跑一遍时，不使用 selector；失败后继续，生成媒体先
保留并延后 judge。该命令只 capture 证据，不会把脏工作树结果晋升为 baseline：

```bash
export OMNI_FLOW_BENCHMARK_DATA_ROOT=/path/to/pinned/benchmark

bash omni_flow/ci/run_ci.sh local examples \
  --config omni_flow/ci/pipeline.yaml \
  --run-id all-examples-candidate-001 \
  --continue-on-failure --defer-judges \
  --baseline-mode capture --allow-dirty-capture
```

资源不足时应显式 `--skip-model`/`--skip-suite`，并保留 skipped 记录；不能删掉
manifest 或把失败写成 passed。候选服务全部停止后，再按
[`omni_flow/ci/README.md`](../../ci/README.md) 的 retained-artifact 命令启动
Qwen-VL/Qwen-ASR 做双向 A/B judge。固定 absolute judge 写完带 request、
evaluator、judge revision 和 retained-manifest 哈希的结果后，执行
`examples --resume <run> --finalize-deferred-judges --judge-tag <tag>` 回接 case、
model 和 pipeline 报告。候选阶段保存的 baseline 数据在此之前不会
capture/prepare；任一 judge、哈希、人工清单或 examples-summary 门禁失败都不会
进入 promoted baseline。最后在 clean source 上执行独立 `tests` 和
`--commit-baselines --dry-run`。

生成媒体采用两阶段：先停掉 candidate，再启动 Qwen-VL/Qwen-ASR judge。
所有 A/B 任务默认固定 16 个 sample ID。baseline 与 test 必须使用相同的 sample ID 和
逐样本 prompt 映射；生成阶段默认以 N16/C8 同时生成，16 个 prompt 必须非空且互不相同，
禁止把同一 prompt 复制 16 次。生成完成后，每一对以 A/B、B/A 两种顺序各判断一次，judge
默认也以 C8 执行，合法答案只有 `A`、`B`、`A==B`。交换顺序后的首位选择率
应接近 50%/50%，不一致和位置偏差均 fail closed。最后仍输出人工复核列表。

## 南：2026-08-21 历史覆盖快照

以下数字保留当日采用 accuracy>=100 策略时的审计快照，不代表当前 fixed16/C8
默认门禁；当前结果必须重新运行上方命令并查看生成报告。当日严格 schema/provenance
审计为 18 个 example、93 个 task、0 strict
issue；但 benchmark readiness **不完整**。90 个 supported/experimental
task 中 9 个满足本页深度规则，81 个有缺口。共有 85 条问题：76 条
少于两个已覆盖数据源，9 条 covered performance 在 manifest 中并发低于 4
或无法证明。已 covered 的 accuracy run 均已声明至少 100 条，但实跑仍必须由
工件证明没有丢样本。41 个应参与 accuracy/performance 回归的 run 中 active
baseline 为 0；26 个有 provisional 证据，15 个仍 missing。

表中 `A/F/P` 是 accuracy/functional/performance 的 covered tier 数；
`Baseline A/P/M` 是 active/provisional/missing。

| Example | Tasks | A/F/P covered | Benchmark ready | Source gaps | Accuracy <100 | Perf C<4/unverified | Baseline A/P/M |
|---|---:|---:|---:|---:|---:|---:|---|
| bagel_pipeline | 3 | 0/0/0 | 0/3 | 3 | 0 | 0 | 0/0/0 |
| cosmos3 | 14 | 0/7/0 | 0/13 | 13 | 0 | 0 | 0/0/0 |
| deepseek_v2_llm_only | 4 | 3/0/2 | 2/4 | 1 | 0 | 3 | 0/9/5 |
| fish_speech_s2_pro | 3 | 0/0/1 | 0/2 | 2 | 0 | 0 | 0/1/0 |
| hunyuan_image3_e2e | 3 | 0/0/1 | 0/3 | 3 | 0 | 1 | 0/0/1 |
| lance_pipeline | 7 | 0/2/3 | 0/7 | 5 | 0 | 3 | 0/1/2 |
| llama_moe_asr | 2 | 2/0/0 | 2/2 | 0 | 0 | 0 | 0/2/2 |
| longcat_lion | 7 | 2/1/1 | 1/6 | 5 | 0 | 0 | 0/4/0 |
| longcat_next | 8 | 1/1/1 | 0/8 | 7 | 0 | 1 | 0/1/1 |
| minicpmo_4_5 | 10 | 1/1/1 | 0/10 | 9 | 0 | 1 | 0/1/1 |
| openvla | 2 | 0/2/0 | 0/2 | 2 | 0 | 0 | 0/0/0 |
| personaplex | 1 | 0/0/0 | 0/1 | 1 | 0 | 0 | 0/0/0 |
| qwen3_asr | 1 | 1/0/0 | 1/1 | 0 | 0 | 0 | 0/2/0 |
| qwen3_omni | 17 | 1/0/0 | 0/17 | 17 | 0 | 0 | 0/1/0 |
| qwen3_tts | 3 | 0/0/1 | 0/3 | 3 | 0 | 0 | 0/1/0 |
| qwen3_vl | 5 | 1/1/1 | 2/5 | 3 | 0 | 0 | 0/1/3 |
| smolvla | 1 | 0/1/0 | 0/1 | 1 | 0 | 0 | 0/0/0 |
| whisper_asr | 2 | 1/0/0 | 1/2 | 1 | 0 | 0 | 0/2/0 |

因此当前状态是“模态/来源声明严格合法，但 benchmark 深度与 promoted baseline
尚未完成”，不能写成全量 CI 可重复通过。补齐优先顺序是：先让 9 个
performance run 显式声明并执行并发 4，再为 76 个缺口接入第二个独立数据源，
最后从 clean source 重跑并晋升 active baseline。

## 西：DeepSeek-V2 首批精度证据

以下四条均为 DeepSeek-V2-Lite-Chat、GSM8K 100 条、并发 8、
`deterministic_rule_v1`。原始预测和三类 catalog provenance 文件均有 SHA256，
已登记在 `deepseek_v2_llm_only/ci/baselines/index.json`。由于运行时工作树为 dirty，
且 bootstrap 的逐样本“拓扑必须完全一致”门禁发现差异，它们只作为各拓扑
provisional 起点，不是 promoted baseline。

| Topology | Suite | Accuracy | Correct | Artifact run |
|---|---|---:|---:|---|
| non-PD | deterministic_accuracy | 0.69 | 69/100 | `deepseek-chat-fullchain2-20260820` |
| local 1P1D | local_pd_concurrency | 0.74 | 74/100 | `deepseek-chat-fullchain2-20260820` |
| remote P1D1 | remote_pd_p1d1 | 0.71 | 71/100 | `deepseek-chat-p1d1a-20260820` |
| remote P1D2 | remote_pd_p1d2 | 0.72 | 72/100 | `deepseek-chat-p1d2d-20260820` |

首次 bootstrap 应保留逐 sample 一致性报告用于定位调度/采样差异，但这些拓扑
不应永久互相覆盖一个 baseline。clean-source bootstrap 完成后，non-PD、local
1P1D、remote P1D1、remote P1D2、remote P2D1 各自读取和更新自己的 baseline；
拓扑间一致性继续作为独立诊断，不再让一个拓扑的分数掩盖另一个拓扑。

## 产物导航

- 全局：`artifacts/ci/<run-id>/summary.{json,md,html}`、`coverage.json`、
  `examples-summary.{json,md}`、`manual-review.{json,md}`、`progress.json`。
- 模型：`artifacts/ci/<run-id>/models/<model>/<stage-run-id>/`。
- case：`cases/<model>/<deployment>/<level>/<suite>/<run>/iteration-*/case/`，
  包含 request、response、outputs、metrics、assertions、logs、provenance。
- authoritative baseline：`<example>/ci/baselines/promoted/{accuracy,performance}/`。
- provisional/catalog：`<example>/ci/baselines/index.json` 只引用不可变工件和哈希。
- 生成媒体：retained manifest、机器 judge 报告和人工复核清单都留在 run artifact，
  不进入共享输入资产目录。

## 当日真实运行补充

2026-08-21 的完整证据表见
[RUN_RESULTS_2026-08-21.md](RUN_RESULTS_2026-08-21.md)。本轮新增的关键结论：

- Lance 9/9 candidate 在所有性能 workload C4 下完成，但 VL judge 只通过
  T2I；视频生成与编辑语义不合格。
- Cosmos3 Edge 7/7、Nano 6/6 contract 通过，但生成视频 judge 8/8 为
  0 分，只能算协议链路绿。
- Fish Speech、Qwen3-Omni、MiniCPM-o 的延后 ASR judge 通过；PersonaPlex
  quality 通过但 C4 performance 因 MemoryManager 超时失败。
- Qwen3-TTS 性能音频再次出现 0.7222 的低分样本，证明当前绿/红波动
  不可作稳定 baseline。
- OpenVLA vanilla/OFT 和 SmolVLA 3/3 真权重 contract 通过，但尚无
  LIBERO/SO100 精度或受控性能 benchmark。

上述运行来自 dirty worktree，所有 capture 仍是 provisional evidence。
延后 judge 工具当前只回写 case 评测报告，不会重开已结束 pipeline 的
baseline transaction；因此必须在 clean SHA 上增加可恢复的 judge-finalize 阶段，
或用外部 judge 同步重跑，才能晋升 authoritative baseline。
