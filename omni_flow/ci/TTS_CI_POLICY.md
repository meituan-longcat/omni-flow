# TTS CI initial acceptance policy

This policy applies to Qwen3-TTS and Fish Speech while their quality and
performance baselines are being calibrated.

- Seed-TTS-Eval and FLEURS each run all 128 fixed samples, split evenly between
  English and Chinese, in streaming and non-streaming modes. Generation and
  standalone round-trip cases run at concurrency 4. Higher concurrency must be
  validated separately.
- Audio must be decodable, non-empty, non-silent, and use the expected sample
  rate and channel count. Duration is limited to 0.1-120 seconds, silence to
  99.5%, and clipping to 10%.
- Blocking smoke and round-trip ASR checks use an absolute score floor of 0.60
  and permit at most 15% relative regression. Fixed-dataset ASR and
  pairwise evaluations remain report-only until their baselines are calibrated.
- Initial performance comparisons permit up to 50% latency regression or
  throughput loss. Missing matching baselines are recorded and never promoted
  automatically. Results at concurrency 4 must not be compared directly with
  historical concurrency-32 baselines.
- Successful benchmark output retains a measured-only
  `generated_samples.jsonl` containing each sample ID, language, reference, and
  audio artifact. Warmup samples are excluded.

A report may claim complete quality evaluation only after all deferred ASR
judges have finished successfully.
