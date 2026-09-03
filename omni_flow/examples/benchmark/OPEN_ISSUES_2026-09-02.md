# Open CI issues — 2026-09-02

This file records unresolved findings from the `quick` PersonaPlex and
Qwen3-Omni CI runs.  A green retry must not replace these findings without a
reproducible fix and a fresh baseline captured under the same generation
policy.

## PersonaPlex

- Candidate execution is stable after propagating the graph-declared global
  parameter recomputability into `MemoryManager`: run
  `artifacts/ci/quick-persona-qwen-capfix-20260902-r4` completed all four
  PersonaPlex suites at their declared concurrent workload without the former
  KV-capacity/offload timeout.
- Audio precision is still unstable.  In that run, audio A/B sample 3 scored
  `0.309090909` against the blocking ASR floor `0.35`.  Rejudging the retained
  WAV alone reproduced the same result, so judge concurrency is not the cause.
- The isolated rerun
  `artifacts/ci/quick-personaplex-audioab-diagnostic-20260902-r6` failed a
  different sample (sample 2, `0.346153846 < 0.35`).  Release attempts also
  varied (`0.322` in r4 and `0.439` in r5).
- The suite named `audio_ab_quality` currently has only an absolute ASR
  evaluator.  It has neither a PersonaPlex pairwise baseline nor an A/B + B/A
  pairwise evaluator, so it cannot detect or remove judge position bias.
- PersonaPlex text/audio sampling is unseeded per request (text temperature
  `0.7`, top-k `25`; DepFormer audio temperature `0.8`, top-k `250`, sampling
  enabled).  The failing sample changes across concurrent runs while outputs
  remain decodable and session IDs remain distinct.  This points to stochastic
  generation/RNG consumption, not the resolved KV-capacity failure.

Required follow-up:

1. Add a fixed, distinct seed for every sample and make the seed mapping part
   of workload/baseline identity without enabling deterministic CUDA kernels.
2. Add a true order-balanced PersonaPlex pairwise evaluator and baseline.
3. Recapture precision and performance baselines at the declared concurrency;
   do not accept a retry-only pass or reduce concurrency.

Until those steps pass, do not promote PersonaPlex `quick` performance.

## Qwen3-Omni

- Run `artifacts/ci/quick-persona-qwen-capfix-20260902-r4` completed all eight
  candidate suites.  Its absolute ASR gate nevertheless failed sample 14 at
  `0.44117647 < 0.70`; rejudging the retained audio alone reproduced the score.
- The isolated run
  `artifacts/ci/quick-persona-qwen-audioab-diagnostic-20260902-r5` failed a
  different sample (sample 12, `0.6875 < 0.70`).  Release attempts likewise
  varied before the final passing attempt.
- Pairwise judging already evaluates both physical orders
  `baseline_candidate` and `candidate_baseline`.  The diagnostic reported
  order consistency `1.0` and position bias `0.0`, confirming that judge
  position bias is removed for this evaluator.
- That same diagnostic recorded a candidate loss rate of `0.125`, above the
  configured maximum `0.0625`, but the pairwise evaluator is currently
  non-blocking.  Thus an absolute-ASR failure can coexist with a report that
  does not block on the pairwise regression.
- The Thinker is effectively deterministic, but Talker sampling remains
  stochastic (`temperature=0.7`, `top_p=0.9`, `top_k=30`).  The CI client does
  not pass the Talker seed accepted by the runtime.  The changing failed sample
  under concurrency is therefore consistent with unpinned Talker RNG state.

Required follow-up:

1. Pass a fixed, distinct Talker seed per sample and include its mapping in
   workload/baseline identity; regenerate the pairwise baseline with the same
   mapping.
2. Decide whether the order-balanced pairwise regression is a blocking gate.
3. Add a naturalness evaluator; ASR intelligibility alone is incomplete TTS
   precision coverage.
4. Recapture precision and performance baselines at declared concurrency; do
   not select a lucky retry.

Until this policy is resolved, retain the promoted combined-quality evidence
but do not promote Qwen3-Omni `quick` performance.
