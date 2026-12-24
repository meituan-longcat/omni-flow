# Model service benchmark

Benchmark 按数据集组织，与模型和推理框架解耦：

开源 benchmark 的选择规则、热门候选和 18 个 example 的推荐映射见
[OPEN_BENCHMARK_SHORTLIST.md](OPEN_BENCHMARK_SHORTLIST.md)；完整 CI 流程和当前
真实缺口见 [CI_FLOW_COMPASS.md](CI_FLOW_COMPASS.md)。

The latest real-service evidence, provisional baseline captures, failures and
promotion blockers are recorded in [RUN_RESULTS_2026-08-21.md](RUN_RESULTS_2026-08-21.md).
Earlier runs remain in [RUN_RESULTS_2026-08-20.md](RUN_RESULTS_2026-08-20.md)
and [RUN_RESULTS_2026-08-19.md](RUN_RESULTS_2026-08-19.md).
Those measurements came from a dirty worktree and therefore remain candidate
evidence; the report does not claim that an authoritative baseline was
promoted.

```text
benchmark/
├── runner.py                  # 通用请求、并发、断点续跑和结果落盘
├── sources.yaml              # 固定版本、许可证和下载策略（不含数据）
├── dataset_manager.py        # 外部数据 list/verify/download
├── utils/                     # 公共类型、答案工具和结果比较
├── gsm8k/                    # 文本数学直接评分
├── realworldqa/
│   ├── benchmark.py           # 数据读取、prompt、解析和评分
│   └── run.sh
├── mathvision/
│   ├── benchmark.py
│   └── run.sh
├── mmmu/
│   ├── benchmark.py
│   └── run.sh
├── odinw13/
│   ├── benchmark.py
│   └── run.sh
├── videomme/
│   ├── benchmark.py
│   └── run.sh
└── librispeech_asr/
    ├── benchmark.py
    ├── selection.json         # 固定 row/transcript/audio digest
    └── run.sh
```

`runner.py` 不包含任何数据集分支。每个 `benchmark.py` 通过统一插件接口提供
`iter_samples`、`evaluate` 和 `summarize`；新增数据集时只需增加自己的目录和入口。

## Shared Rust request client

所有声明性能门禁的 example 使用 `benchmark/client` 的
`omni-benchmark-client`。Python 只准备输入/资产、启动一次原生批次和离线评分，
不保留 resident factories、Python 请求线程池或逐请求 subprocess 发送器。

```bash
python -m omni_flow.ci.benchmark.native_benchmark \
  --prepare omni_flow.ci.benchmark.openai_native:prepare \
  --client-options '{"url":"http://127.0.0.1:8181/v1/chat/completions","payload_file":"/path/to/request_payload.json"}' \
  --requests 16 --concurrency 8 --warmup 2 --warmup-concurrency 1 \
  --request-timeout-s 900 --output /path/to/performance.json
```

具体输入适配器以对应 example 为准。准备阶段导出不可变 wire payload；
正式请求由同一个 Rust SDK 执行 HTTP、SSE、NDJSON、multipart、WebSocket 或
已接线的 gRPC 协议。运行时不回调 Python 发送数据，也不回退 Python transport。
`native_benchmark.execute_prepared` 统一协议批次入口；交互式 HTTP 展示复用
`omni_flow.utils.client.sync_http` 的原生事件观察器，Python 只渲染内容。

计时身份是 `rust-client-send-to-drain-v1`。请求从实际发送计时，到响应排空；
准备、进程启动、连接初始化、warmup、离线评分单列。首输出必须是有效生成内容；
ACK、心跳和 usage-only 不算。没有精确 token 数就保留缺失值，不用字符/单词/chunk
数替代；非流式 ASR 只报实际 E2E、RTF 和吞吐。

同一 owner 负责并发准入、因果请求序列、原生 deadline、取消与物理 join。
失败仍保存原始事件与失败报告；客户端 socket 排空不能代替服务端资源释放 ACK。
旧 `resident_client.py`、`resident_openai.py`、Python warmup 和重复调度实现已删除。
报告解析器可读取历史证据，但不能使用旧 timing identity 的 baseline 声称无退化。
本轮没有提升、覆盖或放宽任何模型基线。

用户明确暂缓剩余 Triton gRPC client 的迁移；已接线的原生 gRPC CI 路径保留。
资产下载、离线统计和服务端业务实现分别审计，不能因性能 client 已接线而宣称
全仓运行时迁移完成。完整范围、验证版本和剩余项见
[CI 与数值状态](../../../.agents/plans/ci-status.md)。

## Benchmark coverage contract

OmniFlow follows the vLLM-Omni CI boundary: an example request proving that a
model starts and returns a decodable response is **functional** coverage, not
accuracy.  Every public input/output signature is tracked independently across
three tiers:

1. `functional`: protocol, shape, media validity, streaming terminal, and
   invalid-request behavior;
2. `accuracy`: a pinned dataset score, a fixed-seed reference parity check, or
   a blocking semantic evaluator with immutable identity;
3. `performance`: timing from the same measured accuracy requests whenever
   possible, with an independently executed and excluded warmup. Only real
   load/stress workloads that cannot share accuracy samples remain standalone.

The per-example `ci/ci.yaml` coverage declaration records exact input
modalities/cardinality/transport, exact output modalities, and an explicit
status for all three tiers.  A missing dataset or evaluator is recorded as a
`planned` tier with `blocked_by`; it must not be hidden behind a successful
functional case.  Synthetic media can exercise functional/performance paths,
but is never accuracy evidence.

The strict report keeps executable coverage and regression readiness separate.
`baseline_readiness` revalidates each example-owned catalog, recomputes every
active payload key from its recorded runtime dimensions, and matches its exact
runner workload fingerprint to each covered accuracy/performance run.
`valid` continues to mean that the coverage schema and evidence declarations
are sound; `complete` remains false until every such run has at least one
matching promoted baseline.  Provisional, planned, missing, stale, and malformed
catalog entries are reported explicitly and never count as active.

A planned tier may name a pinned dataset before its adapter or evaluator is
ready so the intended source remains auditable.  Its `blocked_by` must match the
source state: unresolved receipt/revision/checksum is provenance, unresolved
license is license review, and a received/checksummed source whose evaluation
plugin is pending is a missing evaluator.  Only covered tiers require all of
those gates to be clear and can become baseline-eligible.

This is intentionally stricter than counting modality names.  For example,
`text+image+audio+video` does not prove any of the four single-modality paths;
two-image editing is different from one-image input; and a precomputed audio or
video embedding is not raw WAV/MP4 ingestion.

The layering is based on vLLM-Omni's L2/L3/L4 split at upstream commit
`4cd667875f983819414ca6a19cf612b58e6c138e`: PR tests cover response contracts,
merge tests use real weights/basic accuracy, and nightly keeps function,
accuracy, performance, and documentation examples as separate jobs.  We use
that structure without treating upstream synthetic fixtures as task-quality
data.

## Generated-media verdicts

Generated output needs complementary checks; no single score is sufficient:

| Task | Required automated evidence | Dataset direction |
|---|---|---|
| text generation | exact/structured gold where available; otherwise a pinned semantic judge | GSM8K and task-specific QA/instruction sets |
| text-to-image | decodable/nonblank image; fixed-seed reference SSIM/PSNR for implementation parity; prompt-alignment and visual-quality scores | GenEval2/GEBench-style prompt sets |
| image editing | source image **and** candidate sent to the judge; edit-fidelity, content-preservation, and visual-quality scores; optional fixed-seed parity | GEdit-Bench-style source/instruction pairs |
| text/image-to-video | decodable metadata/frame count/fps; fixed-seed frame parity; uniformly sampled storyboard judged for prompt alignment, visual quality, and temporal consistency | curated T2V/I2V prompt/reference sets |
| video editing | source video storyboard and candidate storyboard; edit fidelity, content preservation, visual quality, temporal consistency | curated source/instruction pairs |
| text-to-speech / voice clone | decodable/non-silent audio; ASR WER/CER; speaker similarity for clone; naturalness/MOS proxy | Seed-TTS-style multilingual prompts/reference voices |

Parity answers “did the Compute Flow implementation change the reference
model output?” while dataset quality answers “is the output good for the
task?”.  Both are accuracy evidence and are reported separately.  A four-step
diffusion smoke request remains functional/performance-only; it cannot replace
the model's normal-step quality benchmark.

Vision judges run once per generated artifact, concurrently, outside the
measured request interval.  Dimensioned judges fail on the weakest required
dimension so visual quality cannot average away a failed edit.  Edit evaluators
must declare repository/run-owned `conditioning_media`; unsafe absolute paths,
parent traversal, symlinks, missing media, incomplete judge JSON, and partial
artifact coverage fail closed.  Videos are represented by uniformly sampled
frames.  Audio intelligibility alone is insufficient for TTS/voice cloning.

Every measured generated artifact and its raw judge result is retained under
the run artifact root.  `manual-review.json` and `manual-review.md` merge the
all-model checklist by case and SHA256; automated judge success does not mark
human review complete.

### vLLM-Omni reference crosswalk

The following upstream checks are design references, not universal thresholds.
They are taken from vLLM-Omni commit
`4cd667875f983819414ca6a19cf612b58e6c138e`:

| Upstream path | What it proves | Reference gate |
|---|---|---|
| Qwen3-Omni Daily-Omni | audio/video question answering quality | accuracy at least `0.69` |
| Qwen3-Omni Seed-TTS | speech intelligibility | mean WER at most `0.35` |
| HunyuanImage3 fixed-seed parity | online/offline implementation equivalence | mean absolute pixel error at most `0.03`, p99 at most `0.30`, SSIM at least `0.97`, PSNR at least `30 dB` on CUDA (`26 dB` on NPU) |
| HunyuanVideo 1.5 T2V/I2V parity | generated-frame implementation equivalence | SSIM at least `0.94`, PSNR at least `28 dB` |
| GEdit-Bench judge flow | semantic edit quality | edit success and content preservation are scored separately from naturalness/artifact freedom; weak dimensions cannot be hidden by averaging |

OmniFlow should use those exact floors only when it runs the same model,
dataset, preprocessing, seed, resolution, step count, and reference path.  For
other examples the first protected reference run establishes a model-specific
baseline, while an independently calibrated absolute floor prevents two bad
runs from comparing equal.  Pixel/video parity and semantic dataset quality
remain two distinct coverage rows.

| 数据集 | 默认 split | 指标 |
|---|---|---|
| RealWorldQA | test | rule accuracy |
| MathVision | testmini | rule accuracy |
| MMMU | validation | rule accuracy |
| ODinW-13 | test | macro COCO mAP |
| VideoMME | test | rule accuracy |
| GSM8K | test | rule accuracy |
| LibriSpeech ASR | test-clean speaker-balanced fixed100 | normalized corpus WER/CER |

`datasets.yaml` is the machine-readable registry for these scored datasets.
It records modalities, PR/nightly sample profiles, and per-model tolerance
overrides. `cases.yaml` is a separate small-fixture registry for text, image,
multi-image, audio, video, image+audio, and image+audio+video requests. Generated
video cases explicitly set `accuracy_eligible: false`; they cover only protocol,
functional behavior, and performance.

Validate both registries and their asset references before starting a model:

```bash
python3 omni_flow/ci/benchmark/validate_manifests.py
python3 omni_flow/ci/assets/validate.py
python3 omni_flow/ci/benchmark/inventory.py \
  --json-output "$CI_ARTIFACT_DIR/dataset_inventory.json"
```

## 外部数据集管理

真实 benchmark 数据永远不进 Git。`sources.yaml` 记录每个数据集的上游地址、
固定 commit、许可证、体量、必需文件与下载策略。默认外部根目录是仓库同级目录：

```text
../benchmark
```

可通过 `OMNI_FLOW_BENCHMARK_DATA_ROOT` 或 `--data-root` 覆盖。不传子命令时只会
执行 `verify`，不会隐式联网或下载：

```bash
python3 omni_flow/ci/benchmark/dataset_manager.py list
python3 omni_flow/ci/benchmark/dataset_manager.py verify realworldqa gsm8k
python3 omni_flow/ci/benchmark/dataset_manager.py download gsm8k geneval2
```

`download` 必须显式给出数据集名（或显式使用 `--all`）。MMMU、VideoMME 和
LibriSpeech 这类 `large/xlarge` 数据还必须加 `--allow-large`：

```bash
python3 omni_flow/ci/benchmark/dataset_manager.py download \
  librispeech_asr --allow-large
```

下载器先检查磁盘空间，再写入外部根目录的稳定 staging 目录；Hugging
Face snapshot、HTTPS 文件和登记了文件 ID/SHA256 的 Google Drive 文件均可断点续传
（Google Drive 需要 `python3 -m pip install gdown`）。必需 glob 和 checksum 验证成功后才
原子 rename 到最终目录，并生成 v2 `.omni-flow-source-receipt.json`。v2 receipt
记录每个 `required_globs` 命中的 regular file 的 repo-relative path、bytes 和
SHA-256；`verify --require-receipt` 会重新计算全部 hash。已存在但不完整的目录
不会被覆盖。旧 v1 receipt 只证明 revision/identity，普通盘点会明确显示
`legacy_unhashed`，不能通过严格校验。对确由旧版 manager 获取且 identity/revision
仍匹配的数据，可显式补录当前 payload hash（不下载、不覆盖数据目录）：

```bash
python3 omni_flow/ci/benchmark/dataset_manager.py \
  upgrade-receipt librispeech_asr
```

同一命令也可接管缺 receipt 的 `direct_files` 数据，但仅限 registry 已为每个
声明文件固定 path、bytes 与 SHA-256，且本地逐文件完全匹配的情况；例如官方
Seed-TTS 归档。Hugging Face snapshot 不能用这种方式接管，因为少量 required
glob 的匹配不足以证明整个 snapshot 的来源；它仍必须由 manager 下载并生成 receipt。

CI 若要强制固定来源和 payload 完整性，应使用：

```bash
python3 omni_flow/ci/benchmark/inventory.py --require-source-receipt
```

GSM8K 已接入确定性直接评分。LongBench-v2 的 503 条长上下文选择题、
LongWriter 的 120 条长文质量 prompts 和 48 条长度 ruler、
T2I-CompBench 的七组官方验证 prompts，以及 VBench 的标准 16 维 prompt
清单都已固定到不可变 revision；在各自请求适配器和官方指标模型接入前仍保持
`planned`，不能仅凭生成结果可解码就计入精度覆盖。LibriSpeech test-clean 已固定数据源；
`librispeech_asr` 插件从 pinned parquet 中按 `selection.json` 的 100 个稳定 row ID
读取内嵌 FLAC，并校验 shard、receipt、transcript 和 audio digest。Qwen3-ASR、
Whisper-ASR 与 Llama-MoE-ASR 共用该请求适配器和 normalized corpus WER/CER。
GenEval2 只下载 prompt 和原子级 VQA
标注；生成图片不作为 asset 输入提交，在固定 Soft-TIFA/VQA judge 接入前不作
阻断性精度门禁。视频生成另登记了 Cosmos HumanEval v1 的 T2V/I2V prompt；
固定快照内 197 个 case 实际包含 3,259 条人工问题（以 JSON `question_<n>` 字段
实数为准，而不是 dataset card 中较旧的汇总值），可覆盖视觉完整性、语义对齐、
物理规律和几何推理；其
OpenMDW-1.1 使用条款仍需审核，且固定 VLM judge/`Unclear` 计分策略尚未接入，
因此保持 `planned`。GEBench 的复杂图像生成 prompt 已固定到官方 commit，只有
在 prompt-specific VQA/VL judge 接入后才可从数据可用升级为精度门禁。

Run the mixed-modal functional/performance cases with the same concurrent
runner used by scored datasets:

```bash
bash omni_flow/ci/benchmark/fixtures/run.sh \
  --backend openai --concurrency 4 --run-name candidate
```

LibriSpeech 固定子集 ASR（最多 16 条，不能通过 `--limit` 扩大）示例：

```bash
bash omni_flow/ci/benchmark/librispeech_asr/run.sh \
  --backend openai-audio --model-profile qwen3_asr \
  --limit 16 --concurrency 4 --run-name candidate
```

## CI artifacts, baseline, and gates

Set `OMNI_FLOW_CI_ARTIFACT_DIR` (or `CI_ARTIFACT_DIR`) to keep predictions,
summaries, diagnostic samples, and verdicts outside the source tree:

```bash
export OMNI_FLOW_CI_ARTIFACT_DIR=/path/to/current-ci-artifacts
bash omni_flow/ci/benchmark/realworldqa/run.sh \
  --backend openai --run-name candidate --concurrency 8 \
  --judge-sample-count 8 \
  --gate-config omni_flow/ci/benchmark/datasets.yaml \
  --model-profile qwen3_vl \
  --baseline-summary /path/to/protected-master/realworldqa_summary.json
```

The runner writes a JSON verdict and exits nonzero when a blocking check fails.
The configurable tolerance contract contains:

- accuracy absolute floor, maximum absolute drop in percentage points, and
  maximum relative regression;
- throughput maximum drop;
- p50/p95/p99 latency maximum increases plus an absolute millisecond slack.

On the first master run, omit `--baseline-summary`. Relative checks are marked
`skipped` rather than silently passing; success rate and a configured absolute
floor still apply. Once that summary is promoted to the protected master
baseline, candidate runs provide it to enable all checks. A standalone verdict
can also be created with `utils/gate.py`.

`--judge-sample-count N` deterministically extracts N successful records to a
separate JSONL file. This is intended for report-only offline review by a fixed
VLM or ASR judge; the complete prediction JSONL remains the source of truth.

VideoMME 插件读取 `VideoMME/videomme/test-*.parquet`，并按 `videoID` 从
`videos_chunked_*.zip` 中读取 MP4。视频查找、消息格式和选择题评分均在
`videomme/benchmark.py` 内实现。运行示例：

```bash
bash omni_flow/ci/benchmark/videomme/run.sh \
  --backend sglang \
  --limit 20 \
  --concurrency 8
```

数据默认从仓库同级目录读取：

```text
../benchmark
```

安装依赖：

```bash
python3 -m pip install -r omni_flow/ci/benchmark/requirements.txt
```

## Qwen3-VL 示例

下面使用 `Qwen3-VL-8B-Instruct`，分别评测 OmniFlow 和原生 SGLang。两个服务默认
使用同一张 GPU，需依次启动和停止，不能同时运行。

模型默认路径为：

```text
/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/models/Qwen/Qwen3-VL-8B-Instruct
```

### 1. 启动并评测 OmniFlow

第一个终端启动服务。这里不传 `--model`，直接使用
`omni_flow/examples/qwen3_vl/start.sh` 中配置的默认模型路径：

```bash
bash omni_flow/ci/benchmark/start_service.sh \
  --backend openai \
  --example qwen3_vl
```

服务地址为 `http://127.0.0.1:8181/v1/chat/completions`。第二个终端先跑 20 条 RealWorldQA
冒烟测试；结果目录必须由用户指定：

```bash
bash omni_flow/ci/benchmark/realworldqa/run.sh \
  --backend openai \
  --limit 20 \
  --concurrency 8
```

确认无误后去掉 `--limit 20` 运行完整 test split。默认输出：

```text
omni_flow/ci/benchmark/realworldqa/result/omniflow_realworldqa_c8.jsonl
omni_flow/ci/benchmark/realworldqa/result/omniflow_realworldqa_c8_summary.json
```

### 2. 停止 OmniFlow，启动并评测 SGLang

在第一个终端按 `Ctrl-C` 停止 OmniFlow，然后启动原生 SGLang：

```bash
bash omni_flow/ci/benchmark/start_service.sh \
  --backend sglang \
  --model /mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/models/Qwen/Qwen3-VL-8B-Instruct
```

启动脚本默认将 served model 注册为 `Qwen3-VL-8B-Instruct`，服务地址为
`http://127.0.0.1:30000/v1/chat/completions`。运行相同的 RealWorldQA 样本：

```bash
bash omni_flow/ci/benchmark/realworldqa/run.sh \
  --backend sglang \
  --limit 20 \
  --concurrency 8
```

默认输出：

```text
omni_flow/ci/benchmark/realworldqa/result/sglang_Qwen3-VL-8B-Instruct_realworldqa_c8.jsonl
omni_flow/ci/benchmark/realworldqa/result/sglang_Qwen3-VL-8B-Instruct_realworldqa_c8_summary.json
```

评测器会访问 `http://127.0.0.1:30000/v1/models` 自动发现 served model，无需手动
填写。各后端的本机默认地址为：

| backend | 默认请求地址 |
|---|---|
| `openai` | `http://127.0.0.1:8181/v1/chat/completions` |
| `openai-audio` | `http://127.0.0.1:8181/v1/audio/transcriptions` |
| `sglang` | `http://127.0.0.1:30000/v1/chat/completions` |
| `sglang-omni` | `http://127.0.0.1:8000/v1/chat/completions` |
| `vllm-omni` | `http://127.0.0.1:8091/v1/chat/completions` |

服务不在本机或端口不同时才传 `--url`。服务没有提供 `/v1/models` 时，才需要通过
`--served-model` 显式指定 OpenAI-compatible 请求体中的模型 ID。

### 3. 比较结果

使用默认结果目录时：

```bash
python3 omni_flow/ci/benchmark/utils/compare.py \
  realworldqa omniflow sglang_Qwen3-VL-8B-Instruct \
  --concurrency 8
```

## 其他后端与模型

统一启动脚本还支持 `sglang-omni` 和 `vllm-omni`：

SGLang-Omni 当前不在本仓库内。拉取源码后需要安装到运行 benchmark 的 Python
环境；仅 clone 仓库但不安装，`start_service.sh` 无法找到 `sgl-omni` 命令：

```bash
git clone https://github.com/sgl-project/sglang-omni.git /path/to/sglang-omni
cd /path/to/sglang-omni
python3 -m pip install -e .
```

安装后先确认 CLI 可用：

```bash
command -v sgl-omni
sgl-omni serve --help
```

随后即可像普通 SGLang 一样通过统一脚本启动：

```bash
bash omni_flow/ci/benchmark/start_service.sh \
  --backend sglang-omni --model /path/to/supported-model

bash omni_flow/ci/benchmark/start_service.sh \
  --backend vllm-omni --model /path/to/supported-model
```

SGLang-Omni 分支实际调用 `sgl-omni serve --model-path ...`，默认端口为 `8000`；
普通 SGLang 分支调用本仓库中的 `python3 -m sglang.launch_server`，默认端口为
`30000`。

查看可直接启动的 OmniFlow examples：

```bash
bash omni_flow/ci/benchmark/start_service.sh --list-models
```

`--concurrency N` 使用 N 个 worker 同时发送正式评测请求。例如 `--concurrency 8`
会先提交 8 个请求，任意请求完成后立即补充下一个，直到数据集结束；不是依次串行发送。
默认在正式评测前串行预热 2 次，预热请求不写入结果。传 `--prewarmup 0` 可关闭，
也可通过 `--prewarmup N` 修改次数。

设置 CI artifact 环境变量时，结果默认写入
`$OMNI_FLOW_CI_ARTIFACT_DIR/benchmark/<dataset>/`；本地未设置时回退到
`omni_flow/ci/benchmark/<dataset>/result/`。也可以通过
`--result-dir` 或 `--output` 覆盖。默认文件名包含数据集与并发数：
`<run-name>_<dataset>_c<N>.jsonl`。同一配置需要区分多次实验时，可通过
`--run-name` 自定义结果标识。额外的服务启动参数放在
`start_service.sh` 的 `--` 后面。
