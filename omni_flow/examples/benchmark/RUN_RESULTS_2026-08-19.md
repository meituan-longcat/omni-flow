# Example benchmark run results — 2026-08-19

This report records real local model runs on two NVIDIA H20 GPUs. It is an
evidence index, not an authoritative regression baseline: the repository had
uncommitted changes throughout the run, so CI used `--baseline-mode capture
--allow-dirty-capture`. The resulting immutable captures are catalogued as
`provisional`; every example-owned `active` list remains empty. A clean,
exact-SHA rerun is required before promotion.

## Baseline-eligible captures

| Example / workload | Result | Main measurements | Run artifact |
|---|---:|---|---|
| DeepSeek-V2 local 1P1D | passed | 7.031 req/s; 899.91 tok/s; TTFT p50/p95 174.54/192.27 ms; TPOT p50/p95 6.71/7.08 ms | `artifacts/ci/baseline-fill-20260819-deepseek-1` |
| Qwen3-ASR LibriSpeech test-clean fixed-16 | passed | WER score 0.993846; CER score 1.000000 | `artifacts/ci/baseline-fill-20260819-qwen3-asr-quality-1` |
| Qwen3-VL synthetic-video load | passed | 6.385 req/s; TTFT p50/p95 192.50/221.82 ms; TPOT p50/p95 6.22/6.61 ms | `artifacts/ci/baseline-fill-20260819-qwen3-vl-perf-1` |
| Llama-MoE-ASR GPU LibriSpeech test-clean fixed-16 | passed | WER score 0.990769; CER score 0.999313 | `artifacts/ci/baseline-fill-20260819-llama-asr-quality-1` |
| Whisper-ASR LibriSpeech test-clean fixed-16 | passed | WER score 0.984615; CER score 0.994502 | `artifacts/ci/baseline-fill-20260819-whisper-quality-3` |
| LongCat-Lion text streaming | passed | 0.500 req/s; 119.51 tok/s p50; TTFT p50/p95 115.86/283.04 ms; TPOT p50/p95 8.37/9.77 ms | `artifacts/ci/baseline-fill-20260819-longcat-lion-perf-1` |
| LongCat-Lion chunked image/audio accuracy | passed | RealWorldQA-100 accuracy 0.59; LibriSpeech fixed-16 WER/CER 0.32923/0.31821 | `artifacts/ci/longcat-lion-chunk-accuracy-20260819-4` |
| Lance synthetic-video input | passed | 0.760 req/s; 35.33 tok/s p50; TTFT p50/p95 273.72/718.05 ms; TPOT p50/p95 28.31/29.01 ms | `artifacts/ci/baseline-fill-20260819-lance-video-perf-2` |

The eight captures above are referenced, with SHA-256 hashes for the pipeline
summary, aggregate and evaluator/regression evidence, from each example's
`ci/baselines/index.json`. Catalog validation with `--require-artifacts`
reported zero missing files and zero errors. The LongCat chunk run additionally
retains all 100 RealWorldQA and 16 LibriSpeech per-sample predictions as JSONL;
the catalog entry points to the immutable aggregate and evaluator evidence.

## Additional passing evidence

These runs are useful measurements, but their current strict coverage tier is
planned or only one workload inside the suite is baseline-eligible. They must
not be promoted under a different capability label.

| Example / workload | Quality or performance result | Run artifact |
|---|---|---|
| Qwen3-ASR fixed audio performance | 12.401 req/s; RTF p50/p95 0.0292/0.0331; TTFT p50 162.04 ms; TPOT p50 3.99 ms | `artifacts/ci/baseline-fill-20260819-qwen3-asr-perf-1` |
| Qwen3-VL beach fixture + RealWorldQA-100 | direct score 1.0; RealWorldQA score 0.68 | `artifacts/ci/baseline-fill-20260819-qwen3-vl-quality-1` |
| Qwen3-VL image workload | 8.497 req/s; TTFT p50 292.56 ms; TPOT p50 8.11 ms | `artifacts/ci/baseline-fill-20260819-qwen3-vl-perf-1` |
| LongCat-Next image/combined functional | language direct score 1.0; combined request passed | `artifacts/ci/baseline-fill-20260819-longcat-next-quality-3` |
| LongCat-Next combined load | 1.182 req/s; TTFT p50 789.46 ms; TPOT p50 9.48 ms | `artifacts/ci/baseline-fill-20260819-longcat-next-perf-1` |
| Llama-MoE-ASR fixed audio performance | 12.255 req/s; RTF p50 0.0301; TTFT p50 181.72 ms; TPOT p50 2.79 ms | `artifacts/ci/baseline-fill-20260819-llama-asr-perf-1` |
| Whisper-ASR fixed audio performance | 12.172 req/s; RTF p50 0.0352; TTFT p50 295.21 ms; TPOT p50 9.65 ms | `artifacts/ci/baseline-fill-20260819-whisper-perf-1` |
| Qwen3-ASR complete local pass | LibriSpeech score WER 0.993846/CER 1.0; 11.956 req/s; TTFT p50/p95 195.37/307.85 ms; TPOT p50/p95 3.52/5.80 ms | `artifacts/ci/fullchain-qwen3-asr-20260819-2` |
| Qwen3-VL complete local pass | fixture 1.0; RealWorldQA-100 0.68; image/video 8.735/6.380 req/s | `artifacts/ci/fullchain-qwen3-vl-20260819-1` |
| LongCat-Next no-judge pass | language 1.0; combined 1.223 req/s; TTFT p50/p95 774.72/946.48 ms; TPOT p50/p95 9.27/10.01 ms | `artifacts/ci/fullchain-longcat-next-20260819-1` |
| Qwen3-VL deferred pairwise smoke | byte-identical image: forward/reverse both `A==B`; consistency 1.0; first-position rate 0.5 | `artifacts/ci/judge-smoke-qwen3-vl-20260819-1` |

Warmups are excluded from every reported performance distribution. Generated
media warmups are likewise excluded from judge and manual-review lists.

## Failures and blocked captures

- DeepSeek-V2 GSM8K completed 100 requests but scored 0.0 because the deployed
  checkpoint was the Base model rather than the required Chat/Instruct model.
  Every response hit the 128-token cap without a parseable final answer. No
  accuracy candidate was created; non-PD and all PD topology runs remain
  paused until the replacement Chat checkpoint is available.
- Fish-Speech, Qwen3-TTS, Hunyuan generation, Lance generation/editing,
  LongCat-Next generation and MiniCPM-o speech-output gates have not yet been
  rerun with their second-phase judges, so they remain blocked rather than
  falsely passed. The local judge protocol itself is now proven: after the
  Qwen3-VL no-judge suites passed and released the GPUs, the example was
  restarted as an OmniFlow judge and compared a retained byte-identical image
  pair in both orders. Both responses were `A==B`, physical consistency was
  1.0 and first-position selection was 0.5. The report retains content hashes,
  prompts and raw responses. This one-sample protocol smoke is not a 100-sample
  model-quality baseline.
- The Llama-MoE-ASR NPU accuracy baseline needs an NPU host and was not run on
  this GPU machine.
- OpenVLA, SmolVLA and Cosmos currently declare preflight-only contract suites.
  Their parity/success-rate datasets and evaluators remain planned, so no
  service smoke is presented as an accuracy benchmark.

## DeepSeek topology baseline expansion

The manifest now defines five independent GSM8K and baseline identities:
non-PD, single-host 1P1D, and the two-host/four-GPU P1D1, P1D2 and P2D1
layouts. The remote layouts respectively mean `1×TP2 -> 1×TP2`,
`1×TP2 -> 2×TP1`, and `2×TP1 -> 1×TP2`; preflight requires exactly two free
GPUs per host and readiness requires the exact live replica count.

The first clean baseline run is an all-or-nothing bootstrap: all five paths
must evaluate the same pinned 100 GSM8K sample IDs and agree exactly on the
reference, parsed answer, and correctness bit. Subsequent runs compare each
deployment against its own promoted accuracy/performance baseline. No new
topology score is recorded in this document yet: the current shell lacks the
required remote inventory, known-hosts file and SSH identity, so the remote
service was not started and no result was fabricated.

## Runtime defects found by the real runs

Two issues were fixed and then closed by full reruns:

1. LongCat-Next published CUDA vision embeddings through the default CPU output
   declaration and had no GPU tmp pool. Its vision hook now explicitly declares
   the encoder device and the resource profile supplies the matching fixed GPU
   tmp pool. The quality and performance suites both passed afterward.
2. Lance returned a mixed CUDA/CPU vision bundle (`image_emb` plus
   `vit_grid_thw`) even though its cross-role design intentionally exposes a
   CPU shared tmp pool. The split hook now materializes and declares both
   outputs on CPU; 70 focused tests and the real video-input rerun passed.

LongCat-Lion exposed three additional integration defects before its complete
rerun passed: the chunk Triton request parser omitted `vision_count`; temporary
FLAC inputs lost their media suffix; and the host did not provide `ffmpeg`.
The request contract now forwards the extra count field, media materialization
preserves deterministic suffixes, and FLAC-to-PCM conversion uses the declared
`soundfile` dependency. The final evidence consists of:

- `artifacts/ci/longcat-lion-full-stream-20260819-1`: all four streaming suites
  and five cases passed, including mixed prefill/decode interrupt rollback.
- `artifacts/ci/longcat-lion-chunk-20260819-8`: fixed-fixture chunk image and
  audio requests passed through the real two-GPU Triton service.
- `artifacts/ci/longcat-lion-chunk-accuracy-20260819-4`: pinned RealWorldQA-100
  and LibriSpeech fixed-16 accuracy benchmarks passed, with 116/116 requests.

No secondary model judge is needed for these LongCat gates: the generated
artifact is text and both datasets provide direct labels. Generated audio,
image, and video suites elsewhere still require the configured ASR/VL judges.

The CI deployment log gate also now snapshots logs before expected shutdown.
This preserves startup/request traceback detection while preventing Ray's
normal SIGTERM/SystemExit cleanup trace from turning a passing Whisper request
into a false failure; 38 focused log/cleanup tests and the Whisper rerun passed.

## Reproduction and promotion

Use an exact model revision and a unique run id for each suite:

```bash
bash omni_flow/ci/run_ci.sh local examples \
  --run-id <unique-run-id> \
  --model <example> --suite <suite> \
  --baseline-mode capture --allow-dirty-capture
```

For authoritative state, first commit or otherwise produce a clean exact-SHA
worktree, configure all required external judges, then run `examples` in
`update` mode, run the separate `tests` command, and use the guarded
`--commit-baselines --tests-run-id ...` flow. Promotion remains strict Pareto:
all declared blocking metrics must be present, no metric may regress, and at
least one must improve. The command never pushes.
