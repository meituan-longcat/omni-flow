# Example benchmark run results — 2026-08-20

This report records real model executions on the shared two-H20 host. It is an
evidence index, not an authoritative regression baseline. The checkout was
dirty while the examples were being repaired, so runs used candidate capture
semantics and no promoted baseline was written.

The strict coverage report currently loads 18 model manifests, contains 92
capability tasks, and has zero strict issues. It is intentionally incomplete:
baseline readiness is 0/25 required covered accuracy/performance workloads
(11 provisional and 14 missing; 0 active).

## Direct-label accuracy and performance

| Example / deployment | Accuracy result | Main measured performance | Evidence |
|---|---|---|---|
| DeepSeek-V2-Lite-Chat non-PD | GSM8K-100 0.69 | quality path only | `artifacts/ci/deepseek-chat-fullchain2-20260820` |
| DeepSeek local 1P1D | GSM8K-100 0.74 | 7.919 req/s; 1013.68 tok/s; TTFT p50/p95 176.38/194.01 ms; TPOT 5.52/6.23 ms | `artifacts/ci/deepseek-chat-fullchain2-20260820` |
| DeepSeek remote 1P1D | GSM8K-100 0.71 | 6.715 req/s; 423.96 tok/s; TTFT 459.63/596.78 ms; TPOT 10.81/12.10 ms | `artifacts/ci/deepseek-chat-p1d1a-20260820` |
| DeepSeek remote 1P2D | GSM8K-100 0.72 | 7.362 req/s; 464.81 tok/s; TTFT 251.38/435.67 ms; TPOT 12.07/13.26 ms | `artifacts/ci/deepseek-chat-p1d2d-20260820` |
| DeepSeek remote 2P1D | GSM8K-100 0.66 and 0.68 at C8; 0.72 at deterministic C1 | 65/65 stress requests; 7.846 req/s; 495.37 tok/s; TTFT p50/p95 215.36/368.23 ms; TPOT 12.14/13.41 ms | `artifacts/ci/deepseek-p2d1-final-20260820` |
| Qwen3-ASR | LibriSpeech fixed-16 WER score 0.993846; CER score 1.0 | 11.528 req/s; RTF 0.0316/0.0377; TTFT 197.87/230.62 ms; TPOT 3.87/6.23 ms | `artifacts/ci/qwen3-asr-fullchain-20260820` |
| Qwen3-VL | beach fixture 1.0; RealWorldQA-100 0.68 | image 8.491 req/s, video 6.255 req/s; image TTFT p50 295.25 ms, video 188.54 ms | `artifacts/ci/qwen3-vl-fullchain-20260820` |
| LongCat-Next core | plaque language 1.0; combined image/audio/text passed | repeat: 1.169 req/s; TTFT p50/p95 859.93/1092.52 ms; TPOT p50/p95 9.45/10.08 ms | `artifacts/ci/longcat-next-bootstrap-compare-20260820` |
| LongCat-Lion stream | text, audio, video and mixed prefill/decode interrupt recovery passed | 0.500 req/s and 119.51 tok/s in the retained stream run | `artifacts/ci/longcat-lion-full-stream-20260819-1` |
| LongCat-Lion chunk | RealWorldQA-100 0.59; LibriSpeech WER/CER scores 0.670769/0.681787 | dataset accuracy path | `artifacts/ci/longcat-lion-chunk-accuracy-20260819-4` |
| Llama-MoE-ASR GPU | LibriSpeech WER/CER scores 0.990769/0.999313 | 11.950 req/s; RTF p50 0.0308; TTFT p50 217.45 ms; TPOT p50 2.66 ms | `artifacts/ci/llama-moe-asr-fullchain-20260820` |
| Bagel | beach image understanding 1.0 | 0.845 req/s; TTFT p50 1761.93 ms; TPOT p50 57.40 ms | `artifacts/ci/bagel-quality-cpu-bundle-20260820`, `artifacts/ci/bagel-perf-cpu-bundle-20260820` |

DeepSeek's first baseline bootstrap did not pass the required cross-topology
identity gate: 0.69, 0.74, 0.71, 0.72 and the 2P1D results are not identical
per-sample results. The 2P1D topology itself is now closed: its 65/65 C8 data
flow stress run exercised two TP1 prefill replicas and one TP2 decode replica,
including 252 remote copies and 126 receiver permutations, with no fatal log
match. C8 GSM8K accuracy varied from 0.66 to 0.68; a deterministic C1 rerun
reached 0.72. This demonstrates batching nondeterminism rather than topology
identity, so the individual topology results are retained as evidence but no
cross-topology accuracy baseline was promoted. SSH used the existing agent/key;
credentials were not copied into commands or artifacts.

## Generated audio and multimodal candidates

Candidate generation and media decoding passed for the following paths. Their
second-phase ASR results are retained separately so judge latency never enters
candidate performance timing.

| Example | Candidate result | Deferred judge result | Evidence |
|---|---|---|---|
| Fish-Speech | 2.827 req/s; RTF p50 0.388; TTFA p50 723.43 ms | ASR passed | `artifacts/ci/fish-fullchain-deferred-20260820`, `artifacts/ci/judge-asr-batch-20260820` |
| Qwen3-TTS | 1.190 req/s; RTF p50 0.684; TTFA p50 1632.51 ms | quality sample passed; performance set failed because 14/16 outputs did not satisfy the intended text | `artifacts/ci/qwen3-tts-candidate-20260820`, `artifacts/ci/judge-asr-batch-20260820` |
| Qwen3-Omni | image/audio and all-input requests passed; direct score 1.0 | ASR passed | `artifacts/ci/qwen3-omni-quality-cardinality-final-20260820`, `artifacts/ci/judge-asr-batch-20260820` |
| PersonaPlex | 0.05536 req/s; TTFA p50 405.98 ms; audio RTF p50 2.561 | ASR passed | `artifacts/ci/personaplex-perf-two-contexts-20260820`, `artifacts/ci/judge-asr-batch-20260820` |
| MiniCPM-o 4.5 | image/audio/text 0.480 req/s; video 0.763 req/s | ASR passed | `artifacts/ci/minicpmo-perf-cache-lock-20260820`, `artifacts/ci/judge-asr-batch-20260820` |

The complete ASR batch contains 15 cases: 14 passed and the Qwen3-TTS
performance case failed. It is not an accuracy baseline until the required
100-sample retained baseline/candidate A/B+B/A comparison exists.

## Image/video generation judgements

The first broad Qwen3-VL deferred batch evaluated 12 existing generated-media
cases: 5 passed and 7 failed. That batch exposed the Hunyuan folded-YAML command
bug and the LongCat-Next performance prompt-forwarding bug; the failing outputs
were not accepted as baselines. See
`artifacts/ci/judge-vl-batch-20260820/evaluations-final.json`.

After both defects were fixed, the priority candidate and its independent
repeat each passed all six selected vision cases with identical aggregate
scores: Hunyuan edit functional/performance 1.0, Hunyuan four-step T2I 0.7,
Hunyuan 30-step quality T2I 0.7, and LongCat-Next functional/performance
sailboat generation 0.7. The repeat report is
`artifacts/ci/judge-vl-bootstrap-compare-20260820/evaluations-final.json`.
LongCat-Next voice-clone functional/performance also repeated at ASR score 1.0
for all three retained audio artifacts; see
`artifacts/ci/judge-asr-bootstrap-compare-20260820/evaluations-final.json`.

These are absolute semantic checks, not the requested 100-sample pairwise
regression gate. The pairwise implementation is order-balanced and accepts
only `A`, `B`, or `A==B`; a byte-identical Qwen3-VL smoke produced `A==B` in
both directions with first-position rate 0.5, but it is only a protocol check.

## VLA real-checkpoint functional coverage

All three public VLA service paths now run real checkpoints and produce
canonical, finite action artifacts with exact declared shapes:

| Path | Input contract | Output | Result |
|---|---|---|---|
| OpenVLA vanilla | text + one image + state | `[1,7]` | passed — `artifacts/ci/openvla-vanilla-fullchain-2-20260820` |
| OpenVLA-OFT | text + two cameras + 8-D state | `[8,7]` | passed — `artifacts/ci/openvla-oft-fullchain-1-20260820` |
| SmolVLA | text + three cameras + 6-D state + 10-step diffusion | `[50,6]` | passed — `artifacts/ci/smolvla-fullchain-1-20260820` |

This closes functional serving coverage only. Accuracy remains planned until
pinned Bridge/LIBERO/SO100 observations are compared against monolithic
reference actions or simulator rollout success rates. Performance also remains
planned until a controlled observation corpus and warmup policy are added.

## Cosmos3 world-model coverage

Both variants ran their full public graph contracts with real checkpoints:

- Edge: seven cases passed (`text_to_video`, `image_to_video`, image/video
  policy, inverse dynamics, image/video forward dynamics) in
  `artifacts/ci/cosmos3-edge-temporal-1-20260820`.
- Nano: six cases passed (the same set without inverse dynamics) in
  `artifacts/ci/cosmos3-nano-temporal-1-20260820`.
- Policy/inverse action outputs were exact `[16,14]` tensors.
- T2V was upgraded from the diagnostic 1-frame output to 17 frames, 4 steps,
  64x64, and is rejected if fewer than 17 frames are decoded.

The independent Qwen3-VL judge found that service correctness does not imply
semantic quality. Edge and Nano T2V both scored 0 on prompt alignment, visual
quality and temporal consistency. Across the six remaining generated outputs,
only the two zero-action image-forward frames passed; both I2V outputs failed
to move the object and both video-forward outputs repeated the first source
frame. Reports are in
`artifacts/ci/cosmos3-vl-judge-20260820/evaluations.json` and
`evaluations-remaining.json`.

Therefore Cosmos policy/action functional rows are covered, the two
image-forward smoke rows are covered, and T2V/I2V/video-forward quality remains
planned. VBench's pinned 946 prompts are available, but a batched adapter and
the full VBench dimension evaluator are still required before accuracy or
performance baselines can be created.

## Known failures and unsupported environments

- Whisper quality passed, but the real C8 performance suite failed its declared
  RTF thresholds. The threshold was not relaxed.
- Lance request paths and media validity passed after the CPU output-bundle
  fix, but several edit/video semantic judges failed; those suites remain
  failed/planned rather than being converted into performance baselines.
- Qwen3-TTS performance semantics failed 14/16 ASR checks.
- NPU suites were not run because this host has no NPU.
- DeepSeek remote 2P1D is complete; future reruns still require the existing
  SSH key/agent and reachable remote inventory, but never embed credentials in
  CI commands or artifacts.

## Baseline and reproduction policy

`artifacts/` is required as run-owned evidence: it retains immutable request
outputs, canonical media, logs, summaries, judge responses, and provisional
baseline candidates. It should not be committed as source and can be rotated
only after the evidence referenced by a promoted baseline is preserved.

Current strict baseline readiness is 0 active out of 25 required covered runs.
No dirty-tree candidate was promoted. To create authoritative baselines, rerun
an exact clean source SHA in update mode, complete all blocking judges, run the
separate static `tests` command, and use the guarded baseline commit command.
Static tests were intentionally paused during this model-execution phase; only
targeted contract tests for defects found by real runs were executed.

The immutable provisional evidence bundle for the three priority examples is
`artifacts/ci/priority-baseline-bootstrap-20260820/manifest.json`. It contains
98 hash-addressed files (34,794,474 bytes), records source-state digest
`d6ab2d77b0a382f1d8ce8ecded4a614ac041850f9cc128b5ee64bd58df935506`,
and deliberately excludes the LongCat-Next performance images produced before
the prompt-forwarding fix. This bundle is suitable for a dirty-tree repeat
comparison, but it is explicitly `authoritative: false` and cannot bypass the
clean-source promotion gate.

The independent repeat is summarized by
`artifacts/ci/priority-baseline-compare-20260820/report.json`: bundle integrity
is 98/98, five performance workloads pass all 42 configured comparison checks,
and all eight absolute judge metrics retain their candidate scores. Hunyuan
edit p50 changed 41.249 to 41.681 seconds; Hunyuan T2I p50 improved 21.045 to
18.241 seconds. LongCat combined throughput changed 1.2221 to 1.1686 req/s,
image generation 0.04870 to 0.04846 req/s, and voice clone 0.25115 to 0.23360
req/s; all remain inside their declared ratio and absolute-slack policies.
The repeat evidence itself is copied into a second immutable closure described
by `artifacts/ci/priority-baseline-compare-20260820/repeat-manifest.json`
(72 files, 21,558,292 bytes, all hashes verified).

This is deliberately not described as an exact-source promotion run. Hunyuan
and LongCat captured dirty source-state digests `6567c490...` and `4f074f1e...`
respectively because documentation/helper work continued between runs. Their
runtime model/config identities were stable and the comparison is useful
provisional evidence, but authoritative repeatability still requires both runs
to originate from one clean exact Git SHA.

## Priority repeat commands

Candidate execution and judge execution are deliberately separate. Replace
only the model roots/revisions with exact locally verified identities:

```bash
export HUNYUAN_IMAGE3_CI_MODEL_REVISION=2ec2c78bee7d4b94157341fba86c4c2c7b1858b2
export HUNYUAN_IMAGE3_CI_IB_DEVICE=mlx5_0
bash omni_flow/ci/run_ci.sh local examples \
  --run-id hunyuan-bootstrap-compare-20260820 \
  --model hunyuan_image3_e2e --baseline-mode capture \
  --allow-dirty-capture --defer-judges --continue-on-failure

export LONGCAT_NEXT_CI_MODEL_REVISION=mm_lite-20260320-125433-index-7a68be6ac4e85fb9c0bf0993646d878828641369e2fff258452c352a3919ca72
bash omni_flow/ci/run_ci.sh local examples \
  --run-id longcat-next-bootstrap-compare-20260820 \
  --model longcat_next --baseline-mode capture \
  --allow-dirty-capture --defer-judges --continue-on-failure
```

Stop the candidate service before starting the judge. With Qwen3-VL serving on
the local OmniFlow endpoint, the retained image batch is reproducible with:

```bash
python3 omni_flow/examples/benchmark/run_deferred_judges.py \
  --run-root artifacts/ci/hunyuan-bootstrap-compare-20260820 \
  --run-root artifacts/ci/longcat-next-bootstrap-compare-20260820 \
  --kind vision --endpoint http://127.0.0.1:8181/request \
  --protocol omniflow \
  --model-revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
  --tag vl-bootstrap \
  --output artifacts/ci/judge-vl-bootstrap-compare-20260820/evaluations-final.json
```

After stopping Qwen3-VL and starting Qwen3-ASR on the same endpoint, run:

```bash
python3 omni_flow/examples/benchmark/run_deferred_judges.py \
  --run-root artifacts/ci/longcat-next-bootstrap-compare-20260820 \
  --kind asr --endpoint http://127.0.0.1:8181/request \
  --protocol omniflow \
  --model-revision 7278e1e70fe206f11671096ffdd38061171dd6e5 \
  --tag asr-bootstrap \
  --output artifacts/ci/judge-asr-bootstrap-compare-20260820/evaluations-final.json
```

The helper verifies every retained file's size and SHA-256 before sending it,
requires the requested judge revision to equal the revision captured by the
candidate run, writes per-case and aggregate reports atomically, and exits
nonzero on any blocking judge failure. These commands reproduce the provisional
flow; authoritative update/commit still requires a clean exact source SHA and
the guarded static-test gate.
