# Example CI real-run results — 2026-08-21

This record is evidence-based. A request or candidate case being successful is
not reported as a promoted regression baseline unless the baseline, judge, and
clean-source gates also passed.

## Scope and identities

- DeepSeek checkpoint:
  `/path/to/DeepSeek-V2-Lite-Chat`, revision
  `85864749cd611b4353ce1decdb286193298f64c7`.
- Hunyuan checkpoint:
  `/path/to/HunyuanImage-3-Instruct`, revision
  `2ec2c78bee7d4b94157341fba86c4c2c7b1858b2`.
- LongCat-Next checkpoint:
  `/path/to/LongCat-Next`, revision
  `mm_lite-20260320-125433-index-7a68be6ac4e85fb9c0bf0993646d878828641369e2fff258452c352a3919ca72`.
- Qwen3-VL checkpoint:
  `/path/to/Qwen3-VL-8B-Instruct`, revision
  `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`.
- Vision judge: Qwen3-VL-8B-Instruct revision
  `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`.
- ASR judge: Qwen3-ASR-1.7B revision
  `7278e1e70fe206f11671096ffdd38061171dd6e5`.

All candidate deployments and both judge deployments were stopped after use.
The local and remote GPUs returned to 1 MiB idle allocation and the owned
ports/shared-memory paths were released. The run did not stop the global Redis
service on port 6379.

## Current example status

`passed` below means the listed real benchmark and all of its required judges
passed. `partial` preserves any failing suite or missing semantic/benchmark
gate; a contract-only VLA pass is labelled separately.

| Example | Real execution | Current conclusion |
|---|---|---|
| DeepSeek-V2 | 5 topologies, 14 cases | **partial**: every case ran; cross-topology GSM8K spread failed |
| Qwen3-ASR | 3/3 | passed |
| Qwen3-VL | 7/7 | passed; three 100-sample accuracy datasets |
| Qwen3-TTS | 2/2 candidate | **partial**: repeated stochastic ASR-judge failure in perf set |
| Qwen3-Omni | 4/4 candidate + deferred ASR | passed for current cases |
| LongCat-Next | 7/7 candidate + deferred VL/ASR | passed for current cases |
| HunyuanImage-3 | 5/5 candidate + deferred VL | passed for current cases; perf remains below C4 |
| LongCat-LION | 8/10 | **failed**: deterministic empty decode on 2x100 audio datasets |
| Fish-Speech | 2/2 candidate + deferred ASR | passed for current cases |
| Bagel | 2/2 | passed; accuracy coverage is only one fixture |
| MiniCPM-o | 6/6 candidate + deferred ASR | passed for current cases |
| Llama-MoE-ASR | 3/3 GPU | passed on GPU; NPU not run on this host |
| Whisper-ASR | 2/2 accuracy; 50/50 perf | **partial**: accuracy passed, performance RTF gate failed |
| PersonaPlex | quality pass, perf 4/8 | **failed** at C4 MemoryManager/WebSocket path |
| Lance | 9/9 candidate | **partial**: VL judge failed T2V and editing; T2I passed |
| Cosmos3 Edge/Nano | 13/13 contract | **partial**: all generated-video semantic judges failed |
| OpenVLA | 2/2 contract | contract-only pass; no LIBERO/parity/perf benchmark |
| SmolVLA | 1/1 contract | contract-only pass; no SO100/parity/perf benchmark |

## Failures and incomplete gates

This section is the explicit red/incomplete list. A model not listed here may
have passed its current cases, but that still does not imply every planned
modality task is benchmark-ready. The complete 93-task plan is maintained in
[EXAMPLE_BENCHMARK_COVERAGE.md](EXAMPLE_BENCHMARK_COVERAGE.md).

| Example | Failing or incomplete gate | Required next evidence |
|---|---|---|
| DeepSeek-V2 | Five deployment shapes completed, but GSM8K spread was 0.06 versus the 0.05 bootstrap limit. | Re-run the same 100 IDs from a clean SHA; diagnose per-sample topology differences, then promote separate topology baselines. |
| Qwen3-TTS | One of 16 performance WAVs repeatedly scored 0.7222 below the 0.8 ASR floor; a later green sample set does not erase it. | Retain at least 100 generations and gate intelligibility distribution, naturalness, and voice identity where applicable. |
| LongCat-LION | Two 100-sample raw-audio datasets produced deterministic empty decode failures in the chunk path. | Fix chunk audio decode, re-run LibriSpeech and FLEURS, then add raw image/video and interrupt rollback baselines. |
| Whisper-ASR | Both 100-sample accuracy datasets passed, but the fixed-audio performance RTF gate failed. | Re-run N50/C8/W4 after profiling the RTF regression; do not promote the current performance capture. |
| PersonaPlex | Quality passed, but C4 performance completed only 4/8 because of MemoryManager/WebSocket failures. | Fix the C4 path and re-run the same workload with all eight requests and ASR judge. |
| Lance | Candidate protocol cases completed, but Qwen-VL rejected text-to-video and editing semantics; only text-to-image passed. | Keep the failed media, improve generation/edit semantics, and re-run with conditioning media visible to the judge. |
| Cosmos3 | Edge/Nano contract requests completed, but all eight generated-video semantic judgments scored zero. | Add VBench/VBench2 prompt evaluation, reference/parity where available, and temporal-consistency judging before any accuracy claim. |
| OpenVLA / SmolVLA | Real-checkpoint HTTP contracts passed, but there is no policy accuracy or controlled performance result. | Add reference action parity plus LIBERO/SO100 evaluation and latency/throughput on the same observations. |
| HunyuanImage-3 | Current cases and VL judges passed, but generation performance is C2, below the repository C4 benchmark policy. | Add a C4-capable profile or explicitly justify a resource-bound exception, then capture an active baseline. |
| All examples | No required accuracy/performance run has an active promoted baseline (`0/41`). | Run from clean source, pass synchronized judges and static tests, review decisions, then use the protected baseline commit flow. |

## DeepSeek-V2-Lite-Chat

Artifact root: `artifacts/ci/deepseek-chat-topologies-8-20260821`.

All 14 cases completed, including 100 GSM8K and 100 MMLU-Pro examples for each
of the five deployment shapes. The pipeline verdict is nevertheless **failed**:
the GSM8K spread is 0.06, above the declared 0.05 bootstrap consistency limit.
The gate was not relaxed.

| Deployment | GSM8K | MMLU-Pro | Stress req/s | output tok/s | TTFT p50 ms | TPOT p50 ms |
|---|---:|---:|---:|---:|---:|---:|
| non-PD | 0.71 | 0.25 | n/a | n/a | n/a | n/a |
| local 1P1D | 0.71 | 0.27 | 7.128 | 912.40 | 171.53 | 6.24 |
| remote P1D1 | 0.65 | 0.30 | 2.7695 | 174.86 | 459.00 | 50.91 |
| remote P1D2 | 0.68 | 0.25 | 3.1032 | 195.93 | 363.94 | 13.52 |
| remote P2D1 | 0.66 | 0.29 | 5.7211 | 361.22 | 173.57 | 12.95 |

P2D1 was also low on the preceding run, so this is not treated as a transient
score. Each topology may retain its own provisional baseline, but the first
cross-topology identity baseline cannot be promoted. The two remote stages
that briefly exceeded the old 30-second Ray-client shutdown window were fully
released later; the exact owned-port wait is now 60 seconds.

Reproduction uses the checked artifact-scoped pipeline configuration and an
existing SSH key/agent. Do not put a password in the command or artifact:

```bash
export OMNI_FLOW_BENCHMARK_DATA_ROOT=/path/to/benchmark-data
export OMNI_FLOW_DEEPSEEK_MODEL_ROOT=/path/to/DeepSeek-V2-Lite-Chat
export DEEPSEEK_CI_MODEL_REVISION=85864749cd611b4353ce1decdb286193298f64c7
export OMNI_CI_IB_DEVICE=mlx5_5

bash omni_flow/ci/run_ci.sh local examples \
  --config artifacts/ci/deepseek-remote-preflight-20260820/pipeline.yaml \
  --run-id deepseek-chat-topologies-rerun \
  --model deepseek_v2_llm_only \
  --suite deterministic_accuracy \
  --suite local_pd_concurrency \
  --suite remote_pd_p1d1 \
  --suite remote_pd_p1d2 \
  --suite remote_pd_p2d1 \
  --continue-on-failure --baseline-mode capture --allow-dirty-capture
```

## LongCat-Next

Artifact roots:

- `artifacts/ci/longcat-next-image-quality-green-20260821`
- `artifacts/ci/longcat-next-remaining-deferred-20260821`
- `artifacts/ci/judge-vl-priority-20260821/evaluations-final.json`
- `artifacts/ci/judge-asr-priority-20260821/evaluations-final.json`

The image-quality suite passed 3/3 cases. VoiceBench MMSU ran 100/100 requests
at concurrency 4 and scored 0.52; plaque-language direct accuracy scored 1.0;
the image+audio+text functional chain passed. VoiceBench also recorded 3.319
req/s, TTFT p50 847.43 ms, TPOT p50 22.47 ms, and E2E p50 1047.30 ms.

The prior identical VoiceBench attempt scored 0.61. The 0.09 variation is kept
as a stability finding; neither score is silently selected as an authoritative
baseline.

Combined performance passed 16 requests at concurrency 4:

- throughput 1.2137 req/s;
- TTFT p50/p95 804.83/1148.72 ms;
- TPOT p50/p95 9.33/10.00 ms;
- request E2E p50 3194.94 ms.

Generated-media candidates also passed their protocol, shape, decoding, and
file checks. Image generation used 2 measured requests and voice clone used 2;
these are bring-up workloads, not the required 100-sample regression sets.
Image generation p50 was 20.444 s at 0.04869 req/s. Voice clone p50 was 4.296 s
at 0.2321 req/s, with audio RTF p50 0.667.

The separate judges ran only after the candidate service stopped:

| Candidate set | Artifacts | Judge score | Result |
|---|---:|---:|---|
| image generation functional | 1 image | 0.70 | passed |
| image generation performance | 2 images | 0.80 | passed |
| voice clone functional | 1 WAV | 1.00 CER score | passed |
| voice clone performance | 2 WAVs | 1.00 CER score | passed |

Reproduce the candidate phase with:

```bash
export OMNI_FLOW_BENCHMARK_DATA_ROOT=/path/to/benchmark-data
export OMNI_FLOW_LONGCATNEXT_MODEL_ROOT=/path/to/LongCat-Next
export LONGCAT_NEXT_CI_MODEL_REVISION=mm_lite-20260320-125433-index-7a68be6ac4e85fb9c0bf0993646d878828641369e2fff258452c352a3919ca72
export OMNI_CI_VISION_JUDGE_REVISION=0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
export OMNI_CI_ASR_JUDGE_REVISION=7278e1e70fe206f11671096ffdd38061171dd6e5

bash omni_flow/ci/run_ci.sh local examples \
  --run-id longcat-next-candidate-rerun \
  --model longcat_next --defer-judges --continue-on-failure \
  --baseline-mode capture --allow-dirty-capture
```

## HunyuanImage-3

Artifact roots:

- `artifacts/ci/hunyuan-full-deferred-20260821`
- `artifacts/ci/judge-vl-priority-20260821/evaluations-final.json`

All four suites and five cases completed candidate execution. The top-level
candidate verdict is **planned**, not failed and not final-passed, because its
blocking Qwen-VL evaluation was deliberately deferred.

| Workload | Measured count/concurrency | Candidate performance | Qwen-VL score |
|---|---|---|---:|
| rural image understanding | 1/C1 | direct score 1.0 | n/a |
| two-image edit functional | 1/C1 | 55.91 s E2E, 1.97 MB | 1.00 |
| two-image edit load | 4/C1 | p50 41.45 s, 0.02411 req/s | 1.00 |
| four-step T2I load | 8/C2 | p50 21.245 s, 0.09392 req/s | 0.70 |
| 30-step T2I quality | 1/C1 | generated and decoded | 0.70 |

The judge processed 14 Hunyuan images across four media cases and passed all
of them. The edit judge received both conditioning images; it did not judge the
output without the requested source context.

Reproduce the candidate phase with:

```bash
export OMNI_FLOW_HUNYUAN3_MODEL_ROOT=/path/to/HunyuanImage-3-Instruct
export HUNYUAN_IMAGE3_CI_MODEL_REVISION=2ec2c78bee7d4b94157341fba86c4c2c7b1858b2
export HUNYUAN_IMAGE3_CI_IB_DEVICE=mlx5_0
export OMNI_CI_VISION_JUDGE_REVISION=0c351dd01ed87e9c1b53cbc748cba10e6187ff3b

bash omni_flow/ci/run_ci.sh local examples \
  --run-id hunyuan-candidate-rerun \
  --model hunyuan_image3_e2e --defer-judges --continue-on-failure \
  --baseline-mode capture --allow-dirty-capture
```

## Qwen3-VL-8B-Instruct

Artifact root: `artifacts/ci/qwen3-vl-full-2-20260821`.

All three suites and all seven benchmark cases passed. The three dataset-backed
accuracy cases each used 100 measured samples. The fixed-fixture performance
cases are kept separate from dataset-backed latency because their visual cost
distributions are materially different.

| Workload | Count/concurrency | Accuracy | Throughput | TTFT p50/p95 | E2E p50/p95 |
|---|---:|---:|---:|---:|---:|
| RealWorldQA test | 100/C8 | 0.69 | 0.03777 req/s | 209.48/242.61 s | 209.51/243.42 s |
| MathVision testmini | 100/C4 | 0.28 | 0.09557 req/s | 29.74/93.88 s | 37.13/95.05 s |
| MMMU validation, single image | 100/C4 | 0.38 | 0.04777 req/s | 18.31/289.32 s | 18.37/289.34 s |
| fixed image performance | 32/C8, W4 | n/a | 8.4748 req/s | 310.96/460.49 ms | request p50/p95 867.39/1017.83 ms |
| fixed video performance | 16/C4, W2 | n/a | 8.3775 req/s | 205.24/221.92 ms | request p50/p95 466.56/467.01 ms |

The RealWorldQA, MathVision, and MMMU requests all completed without transport
errors. MathVision parse rate was 0.86 and MMMU parse rate was 0.75. Real-world
images exposed a reproducible vision-side bottleneck: dynamic batching remained
at `batch_size=1`; the worst MMMU request reached 325.7 seconds E2E, including
226.2 seconds of vision forward time and 98.8 seconds of queue wait. The fixed
image/video performance fixtures do not reproduce this cost and therefore must
not be used as a substitute for dataset-backed latency baselines.

Reproduce with:

```bash
export OMNI_FLOW_BENCHMARK_DATA_ROOT=/path/to/benchmark-data
export OMNI_FLOW_MODEL_ROOT=/path/to/Qwen3-VL-8B-Instruct
export QWEN3_VL_CI_MODEL_REVISION=0c351dd01ed87e9c1b53cbc748cba10e6187ff3b

bash omni_flow/ci/run_ci.sh local examples \
  --run-id qwen3-vl-full-rerun --model qwen3_vl \
  --continue-on-failure --baseline-mode capture --allow-dirty-capture
```

## Qwen3-TTS-12Hz-1.7B-CustomVoice

Candidate artifact roots:

- `artifacts/ci/qwen3-tts-deferred-3-20260821`
- `artifacts/ci/qwen3-tts-perf-rerun-20260821`

Judge artifact roots:

- `artifacts/ci/qwen3-tts-asr-judge-20260821`
- `artifacts/ci/qwen3-tts-asr-judge-rerun-20260821`

Both candidate suites passed protocol, WAV decoding, and media validation. The
quality sample transcribed exactly and received ASR score 1.0. The first
performance run measured 16 requests at C4 after two warmups: 1.3907 req/s,
E2E p50/p95 2.293/4.293 seconds, TTFA p50/p95 1.351/2.719 seconds, and audio RTF
p50/p95 0.541/0.823.

The first ASR judge pass exposed a real stochastic-quality failure: 15 of 16
performance WAVs transcribed exactly, while one scored 0.7222 and failed the
per-artifact 0.8 floor. A same-identity rerun generated a new set of 16 WAVs
and passed all of them; its minimum score was 0.9444. The rerun measured 1.5974
req/s, E2E p50/p95 1.773/3.632 seconds, and audio RTF p50/p95 0.477/0.862.
The later unified ASR batch re-evaluated the original candidate and again found
a 0.7222 performance artifact while the quality artifact remained 1.0. Both red
and green runs are retained; the green rerun does not erase either reproduced
failure. At least 100 retained generations are still required before promoting
a quality distribution baseline.

The first judge invocation was intentionally retained as a transport-failure
artifact: Python `urllib` sent localhost traffic through the configured Squid
proxy and received HTTP 503. The successful judge runs explicitly unset all
proxy variables and set both `NO_PROXY` and `no_proxy` for localhost.

## Qwen3-ASR-1.7B

Artifact root: `artifacts/ci/qwen3-asr-full-20260821`.

Both suites and all three benchmark cases passed. LibriSpeech test-clean used
100 fixed, speaker-balanced samples at C4 and measured WER 2.158% (score
0.9784) and CER 0.681% (score 0.9932). FLEURS used 100 English/Mandarin samples
at C4 and scored 0.9441: English WER score 0.9574 and Mandarin CER score 0.9308.
All 200 requests completed and parsed successfully.

The fixed-audio performance workload passed N50/C8/W4 at 12.5417 req/s. TTFT
p50/p95 was 149.48/247.41 ms, TPOT p50/p95 was 4.11/5.92 ms/token, and audio
RTF p50/p95 was 0.0282/0.0342. Dataset latency remains separate: LibriSpeech
TTFT p50 was 164.94 ms but p99 was 70.97 seconds, while FLEURS TTFT p50/p95 was
185.70/311.72 ms. The LibriSpeech long tail must remain visible in its own
workload baseline.

Reproduce with:

```bash
export OMNI_FLOW_BENCHMARK_DATA_ROOT=/path/to/benchmark-data
export OMNI_FLOW_MODEL_ROOT=/path/to/Qwen3-ASR-1.7B
export QWEN3_ASR_CI_MODEL_REVISION=7278e1e70fe206f11671096ffdd38061171dd6e5

bash omni_flow/ci/run_ci.sh local examples \
  --run-id qwen3-asr-full-rerun --model qwen3_asr \
  --continue-on-failure --baseline-mode capture --allow-dirty-capture
```

## Qwen3-Omni-30B-A3B-Instruct

Artifact roots:

- `artifacts/ci/qwen3-omni-full-deferred-rerun-20260821`
- `artifacts/ci/qwen3-omni-perf-fullprefill-20260821`
- retained diagnosis runs:
  `artifacts/ci/qwen3-omni-perf-chunkfix-2-20260821` and
  `artifacts/ci/qwen3-omni-perf-chunkfix-3-20260821`

The quality suite passed all three cases. VoiceBench MMSU completed 100/100
requests at concurrency 4 and scored 0.80 (80/100). The image+audio two-round
session and the synthetic image+audio+video request both passed, including
generated WAV validation. VoiceBench recorded 0.2410 req/s; its TTFT p50 was
397.05 ms, but p95 was 107.66 seconds because several early audio-encoder
shapes compiled during the measured run. That cold compile tail is retained
and must not be presented as steady-state latency.

The first performance attempts exposed a reproducible bridge failure at C4:
the pinned SGLang runtime chunked each approximately 4,007-token prompt at a
4,096-token prefill budget and only returned the final chunk's FULL hidden
rows. The Thinker-to-Talker bridge then saw `63 < 4007` (or, under a different
packing, `3942 < 4007`). An attempted scheduler-side accumulator was rejected
after real execution proved the intermediate FULL rows were never transported;
the shared SGLang tree was restored without that incomplete patch.

The model-level fix sets the Thinker prefill budget to 16,384 tokens, enough
for the four-request workload in one batch, and keeps cross-session radix reuse
disabled because bridge history is session scoped. The final real rerun passed
warmup plus all 16 measured requests at concurrency 4; the formerly stable red
request IDs 3, 7, and 11 all passed.

| Workload | Count/concurrency | Result | Performance |
|---|---:|---|---|
| VoiceBench MMSU | 100/C4 | 0.80 accuracy, 100/100 transport success | 0.2410 req/s; TTFT p50/p95 0.397/107.66 s |
| image+audio session | 1/C1 | passed | first round 66.37 s cold, second round 9.71 s |
| all-input functional | 1/C1 | passed | generated text and decodable audio |
| all-input performance | 16/C4, W1 | 16/16 candidate passed | 0.06252 req/s; E2E p50/p95 57.02/78.27 s |

The final performance pipeline verdict was initially `planned`, rather than
final-passed, because its blocking Qwen3-ASR media judge was deliberately
deferred until the candidate released both GPUs. The later batch judge checked
all 16 retained performance WAVs plus the two quality WAV sets and passed all
three cases at score 1.0. Evidence:
`artifacts/ci/judge-asr-batch-20260821/evaluations-final.json`.

Reproduce the performance candidate with:

```bash
export OMNI_FLOW_BENCHMARK_DATA_ROOT=/path/to/benchmark-data
export OMNI_FLOW_MODEL_ROOT=/path/to/Qwen3-Omni-30B-A3B-Instruct
export QWEN3_OMNI_CI_MODEL_REVISION=26291f793822fb6be9555850f06dfe95f2d7e695
export OMNI_CI_ASR_JUDGE_REVISION=7278e1e70fe206f11671096ffdd38061171dd6e5
export QWEN3_OMNI_CI_PERF_REQUESTS=16
export QWEN3_OMNI_CI_PERF_CONCURRENCY=4

bash omni_flow/ci/run_ci.sh local examples \
  --run-id qwen3-omni-perf-rerun --model qwen3_omni \
  --suite combined_perf --defer-judges \
  --baseline-mode capture --allow-dirty-capture
```

## LongCat-LION-0.1-Lite

Artifact roots:

- `artifacts/ci/longcat-lion-all-20260821`
- `artifacts/ci/longcat-lion-audio-rerun-20260821`

The full run executed six suites and ten benchmark cases. Eight passed: raw
audio and synthetic-video functional chains, RealWorldQA chunk accuracy, raw
image/audio segmented requests, mixed prefill/decode interrupt recovery, text
stream performance, and text quality. The two 100-sample audio accuracy cases
failed because each retained one deterministic empty decode; the rerun
reproduced the same two sample IDs and did not turn the red result green.

| Workload | Count/concurrency | Result | Quality/performance |
|---|---:|---|---|
| RealWorldQA chunk image | 100/C4 | passed twice | score 0.61, rerun 0.63; first-run 2.514 req/s |
| LibriSpeech chunk audio | 100/C4 | failed twice, 99/100 | WER score 0.7084, rerun 0.7161 |
| FLEURS EN/ZH chunk audio | 100/C4 | failed twice, 99/100 | score 0.7263, rerun 0.7226 |
| mixed interrupt/rollback | 4 interrupt confirmations | passed | interrupt and rollback success 1.0; recovery p50/p95 814.75/891.95 ms |
| text stream load | 32/C4, W2 | passed | 0.5051 req/s; TTFT p50/p95 120.15/186.28 ms; TPOT 8.51/9.19 ms/token |

The LibriSpeech failure is always `1221-135766-0006` (11.415 seconds) and the
FLEURS failure is always `zh:10651933140664828475` (12.62 seconds). Longer
19--25 second samples passed, so the evidence does not support a generic audio
length limit. Both failures are `final chunk produced no decoded output text`.
Their stable IDs across fresh service starts point to deterministic model/chunk
content behavior, not a transient concurrency collision. The CI correctly
keeps the suite red because a dataset accuracy run may not silently omit a
sample.

The interrupt workload produced two prefill and two decode interrupt successes,
64 output tokens in each recovery decode, TTFT mean 102.73 ms, TPOT mean 7.98
ms/token, and rollback-recovery mean 817.86 ms. The fixed text stream workload
generated 128 tokens for every request; its protocol E2E p50/p95 was
1.215/1.330 seconds, while the outer request process duration was
7.887/8.128 seconds. Both windows are retained rather than conflated.

Reproduce the complete flow with:

```bash
export OMNI_FLOW_BENCHMARK_DATA_ROOT=/path/to/benchmark-data
bash omni_flow/ci/run_ci.sh longcat-lion all longcat-lion-all-rerun
```

Reproduce only the three 100-sample chunk accuracy cases with:

```bash
export OMNI_FLOW_BENCHMARK_DATA_ROOT=/path/to/benchmark-data
bash omni_flow/ci/run_ci.sh longcat-lion accuracy longcat-lion-audio-rerun
```

## Fish-Speech-S2-Pro

Artifact roots:

- `artifacts/ci/fish-speech-full-deferred-20260821`
- `artifacts/ci/judge-asr-batch-20260821/evaluations-final.json`

Both candidate suites passed. The performance workload completed 16 measured
requests at C4 after two warmups: 2.8023 req/s, E2E p50/p95
1.012/1.615 seconds, TTFA p50/p95 0.744/1.335 seconds, and audio RTF p50/p95
0.371/0.592. The quality and performance retained WAV sets were judged only
after the candidate stopped; both received ASR roundtrip score 1.0. This
validates intelligibility for the fixed Chinese text, not naturalness or a
100-sample TTS distribution.

## Bagel

Artifact root: `artifacts/ci/bagel-full-20260821`.

Both suites passed. The beach-image direct fixture scored 1.0. The fixed image
understanding workload completed 24 requests at C4 with 0.7711 req/s, TTFT
p50/p95 1.225/3.625 seconds, TPOT p50/p95 49.44/99.97 ms/token, and request
duration p50 3.871 seconds. Accuracy still consists of one curated fixture, so
it does not meet the 100-sample or two-dataset requirement.

## MiniCPM-o-4.5

Artifact roots:

- `artifacts/ci/minicpmo-full-deferred-2-20260821`
- `artifacts/ci/judge-asr-batch-20260821/evaluations-final.json`

The example used an external isolated Python 3.12 environment at
`/path/to/minicpmo-venv`;
the repository and shared interpreter were not modified. All six candidate
cases passed. VoiceBench MMSU ran 100 samples at C4 and scored 0.63; the beach
fixture scored 1.0. Image+audio performance completed 12/C4 at 0.4857 req/s,
E2E p50 7.928 seconds, TTFT p50 338.29 ms and TPOT p50 7.47 ms/token. Video
performance completed 8/C4 at 0.9385 req/s, E2E p50 3.771 seconds, TTFT p50
250.27 ms and TPOT p50 9.18 ms/token. The deferred ASR judge passed all four
generated-audio cases at score 1.0.

## Llama-MoE-ASR (GPU)

Artifact root: `artifacts/ci/llama-moe-asr-gpu-full-20260821`.

All three GPU cases passed. LibriSpeech test-clean used 100 samples at C4 and
scored 0.98465 WER / 0.99447 CER. FLEURS used 100 samples at C4 and scored
0.91667. The fixed performance workload completed 50/C8/W4 at 14.7436 req/s;
TTFT p50/p95 was 209.69/276.73 ms, TPOT p50/p95 2.88/3.98 ms/token and RTF p50
0.0304. NPU suites were not selected on this GPU-only host.

## Whisper-large-v3-turbo

Artifact roots:

- `artifacts/ci/whisper-dual-6-20260821`
- `artifacts/ci/whisper-perf-standard-20260821`

The two dataset accuracy cases passed: LibriSpeech 100/C4 scored 0.96835 WER
and 0.98436 CER; FLEURS EN/ZH 100/C4 scored 0.92982. The standard performance
run completed all four warmups and all 50 measured requests at C8. The request
case itself passed, but the suite correctly failed its blocking RTF contract:
audio RTF p50 was 5.8798 against a maximum 2.0. Throughput was only 0.10663
req/s, request E2E p50/p95 70.080/100.747 seconds, TTFT p50/p95
23.803/72.628 seconds and TPOT p50/p95 161.42/10885.98 ms/token. The earlier C1
diagnostic failed only because warmup was incorrectly overridden below the
declared minimum; this standard run is the authoritative failure evidence.

## PersonaPlex

Artifact roots:

- `artifacts/ci/personaplex-full-deferred-2-20260821`
- `artifacts/ci/judge-asr-batch-20260821/evaluations-final.json`

The spoken-reply quality request passed and its four retained WAVs received ASR
score 1.0. The C4 performance suite failed: warmup succeeded and the first four
of eight measured requests completed, but the remaining four closed before
WebSocket flush. The service log records 35-second MemoryManager
`get_global_params` / `append_to_global_parameters` timeouts. Successful
requests had E2E p50 39.582 seconds, TTFA p50 441.20 ms and audio RTF p50
2.852; partial aggregates are diagnostic only and must not become a passing
performance baseline.

## Lance

Artifact roots:

- `artifacts/ci/lance-full-c4-deferred-20260821`
- `artifacts/ci/judge-vl-batch-20260821/evaluations-final.json`

All five suites and all nine candidate cases passed protocol, decode, shape and
log validation. Unlike the historical C1/C2 smoke, every measured workload was
run at concurrency 4:

| Workload | Count/C | Throughput | E2E p50/p95 | Judge |
|---|---:|---:|---:|---|
| image edit | 8/C4 | 0.5203 req/s | 7.677/7.827 s | 0.0, failed |
| video edit | 8/C4 | 0.0650 req/s | 59.479/74.824 s | 0.0, failed |
| four-step T2I | 8/C4 | 0.7867 req/s | 4.297/6.026 s | 0.8, passed |
| video understanding | 8/C4 | 0.4826 req/s | 7.576/13.008 s | n/a |

The beach direct score was 1.0 and synthetic video understanding passed. The
deferred judge evaluated 35 Lance/Cosmos media artifacts in total. For Lance,
only four-step T2I passed; text-to-video and both functional/performance editing
sets scored 0.0. Therefore the generated files are valid but most requested
semantics are not certified.

## Cosmos3 Edge and Nano

Artifact roots:

- `artifacts/ci/cosmos3-full-deferred-20260821`
- `artifacts/ci/judge-vl-batch-20260821/evaluations-final.json`

Edge completed 7/7 contracts and Nano completed 6/6: T2V, I2V, image/video
policy, image/video forward dynamics, plus Edge inverse dynamics. Action shapes
and video decoding were valid. All eight generated-video judge cases across
Edge and Nano scored 0.0 for prompt alignment/temporal behavior. The current
result is consequently a service-contract pass but a semantic-generation
failure. VBench prompts are received and pinned, but the VBench evaluator and a
batched production workload remain planned; no Cosmos accuracy or performance
baseline was captured.

## OpenVLA and SmolVLA

Artifact root: `artifacts/ci/vla-contracts-20260821`.

OpenVLA vanilla, OpenVLA-OFT and SmolVLA each passed one real-checkpoint HTTP
contract. The returned action shapes were 1x7, 8x7 and 50x6 respectively. These
three results prove only graph/request/action-decoder integration. They do not
run BridgeData, LIBERO, SO100 or a monolithic reference parity check, and they
contain no controlled latency/concurrency benchmark. VLA therefore remains
functionally reachable but not accuracy- or performance-ready.

## Batched judge summary

- Vision: `artifacts/ci/judge-vl-batch-20260821/evaluations-final.json` contains
  14 cases / 35 artifacts: 1 passed and 13 failed.
- ASR: `artifacts/ci/judge-asr-batch-20260821/evaluations-final.json` contains
  12 cases / 76 artifacts: 11 passed and 1 failed.

The ASR failure is Qwen3-TTS performance score 0.7222; the quality set remained
1.0. This independently reproduces the earlier stochastic TTS quality issue.
Neither a later green sample nor an earlier green sample is allowed to erase
the red distributions.

## Reproduce the deferred judge phase

First stop the candidate. Start Qwen3-VL on the local judge endpoint, then run:

```bash
python3 omni_flow/examples/benchmark/run_deferred_judges.py \
  --run-root artifacts/ci/hunyuan-candidate-rerun \
  --run-root artifacts/ci/longcat-next-candidate-rerun \
  --kind vision --endpoint http://127.0.0.1:8181/request \
  --protocol omniflow \
  --model-revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
  --tag vl-rerun --output artifacts/ci/judge-vl-rerun/evaluations-final.json
```

Stop Qwen3-VL, start Qwen3-ASR, and run:

```bash
python3 omni_flow/examples/benchmark/run_deferred_judges.py \
  --run-root artifacts/ci/longcat-next-candidate-rerun \
  --kind asr --endpoint http://127.0.0.1:8181/request \
  --protocol omniflow \
  --model-revision 7278e1e70fe206f11671096ffdd38061171dd6e5 \
  --tag asr-rerun --output artifacts/ci/judge-asr-rerun/evaluations-final.json
```

## Baseline status and remaining gates

The current worktree is dirty. Capture mode therefore wrote hash-addressed
provisional evidence and did not promote source baselines. Current active
baseline count is zero across all 18 example catalogs. The catalog validator
reports 18 provisional entries and 12 planned entries; coverage maps those
catalog records to 26 provisional and 15 missing required run/workload
identities. These 2026-08-21 deferred reports predate the authenticated
request/evaluator/retained-manifest contract and therefore cannot be attached
retroactively; they remain evidence rather than promoted baselines. New runs
can retain unpublished candidates and use `--finalize-deferred-judges` after
the external judges finish.

The following work remains mandatory before calling the full chain complete:

1. Generate and retain the same 100 sample IDs for both the baseline and test
   generation sets. Today's generated-image/audio workloads contain only
   1/2/4/8 measured artifacts.
2. Run order-balanced A/B and B/A pairwise judging for all 100 pairs. The only
   accepted decisions are `A`, `B`, and `A==B`; first-position bias must remain
   around 50%/50%.
3. Raise every covered performance workload to measured concurrency >= 4.
   Hunyuan edit is C1 and T2I is C2 today.
4. Resolve the DeepSeek cross-topology accuracy spread or explicitly complete
   bootstrap review before using separate topology baselines.
5. Repeat from one clean exact Git SHA in update mode, run the separate complete
   static test command, and use the protected explicit baseline commit flow.

Until those five gates close, these artifacts are reproducible real-run
evidence, not authoritative promoted baselines.
