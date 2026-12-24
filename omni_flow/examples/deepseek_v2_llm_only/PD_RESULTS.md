# DeepSeek-V2-Lite Two-Node PD Qualification History (2026-08-16 — 2026-08-17)

> Consolidated from the historical strict-mode qualification records (`PD_RESULTS_2026-08-16.md` and `PD_RESULTS_2026-08-17.md`). All measurements belong to the frozen two-node H20 + Mooncake 0.3.5 + isolated Redis qualification environment below and are **not** a real Diffusion GPU PD qualification.
>
> **Superseded implementation note (2026-08-17)**: References to `PageFillRegistry` / owner-follower prefix flights in the 2026-08-16 runs reflect that frozen revision; the current LLM backend uses independent private admission converging via MM canonical publish, while MM `UploadPresenceRegistry` deduplicates L2/L3/remote uploads.

## 1. 2026-08-16 Strict-Mode Qualification Ladder (Both TP Directions)

| Run | Topology | Result | Key Finding / Gate |
| --- | --- | --- | --- |
| `deepseek-p1d2-real6` | P TP1 → D TP2 | FAIL (diagnosis) | Exposed free-slot waiter bug and recursive cancellation path |
| `deepseek-p1d2-real7` | P TP1 → D TP2 | PASS (historical) | 65/65 requests, semantic probe, strict metadata & remote copy passed |
| `deepseek-p2d1-real8` (cold / warm) | P TP2 → D TP1 | PASS cold / FAIL warm | Cold 65/65 + receiver permutation passed; warm replay exposed concurrent SGLang terminal-barrier assertion |
| `deepseek-p2d1-real9` | P TP2 → D TP1 | PASS | Cold 65/65 + immediate warm 65/65; terminal-barrier fix validated |
| `deepseek-p1d2-real10` | P TP1 → D TP2 | PASS | Cold 65/65 + immediate warm 65/65; replica-aware receiver fan-out validated |
| `perf-v3-p1d2-after8` | P TP1 → D TP2 | PASS | Post-refactor batch-publish/admission/cache passed 65/65 with strict metadata & safe watermark |
| `perf-v3-p2d1-after1` | P TP2 → D TP1 | FAIL (diagnosis) | 107-page preload exposed whole-batch fixed-staging self-wait and 5s IPC timeout truncation |
| `perf-v3-p2d1-after3` | P TP2 → D TP1 | PASS | Capacity-derived preload waves + aligned IPC deadline passed cold/warm/65-req stress |
| `refactor-common-p1d2-20260816-a` | P TP1 → D TP2 | PASS | Final common-interface fresh-service cold 65/65 + warm 65/65 with remote/fan-out gate |
| `refactor-common-p2d1-20260816-a` | P TP2 → D TP1 | PASS | Final common-interface fresh-service cold 65/65 + warm 65/65 with remote/gather gate |

## 2. 2026-08-17 Unified History/KV Contract Qualification

**Frozen environment**: 2× H20 per host (`mlx5_5` / `mlx5_1`), Ray 2.55.1, Torch 2.9.1, Mooncake 0.3.5, isolated Redis (`offload_metadata_strict=true`, safe-only watermark enabled), 64 × 64 MiB Mooncake MR probe cleanly registered & released, 90s continuous stability gate passed before each run (`OMNI_FLOW_PD_REQUESTS=65`, `CONCURRENCY=8`, `MAX_NEW_TOKENS=64`).

| Artifact / Topology / Window | Result | req/s | Wall s / approx tok/s | TTFT p50 / p95 (ms) | TPOT p50 / p95 (ms) | E2E p50 / p95 (ms) | Remote / Receiver Rows |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hkv1a` / P1D2 / cold | 65/65, `real_correct=true` | 4.81 | 13.51 / 307.90 | 432.05 / 1763.02 | 11.00 / 45.55 | 1167.62 / 4665.39 | 148 / 148 |
| `hkv1a` / P1D2 / warm | 65/65, `real_correct=true` | 6.95 | 9.35 / 445.08 | 382.85 / 671.51 | 10.65 / 11.81 | 1093.73 / 1411.93 | 0 / 0 |
| `hkv2a` / P2D1 / cold | 65/65, `real_correct=true` | 4.70 | 13.82 / 301.08 | 421.50 / 1596.37 | 13.52 / 34.91 | 1332.95 / 3831.21 | 134 / 134 |
| `hkv2a` / P2D1 / warm | 65/65, `real_correct=true` | 5.90 | 11.02 / 377.65 | 426.92 / 557.51 | 12.71 / 14.79 | 1286.19 / 1388.03 | 0 / 0 |

## 3. Safety & Evidence Boundaries

- All 4 windows completed 4,160 output tokens and 65/65 requests with `fatal=0`, `scan_errors=0`, `strict_config=true`, zero staging quarantine, unknown completion, strict-ACK failure, offload timeout, or worker/GPU failure.
- Cold remote rows represent logical transfer batches (74 P1D2 batches = 148 provider+requester rows; 67 P2D1 batches = 134 rows). Warm zero remote rows confirms scoped resident-prefix reuse.
- Watermark boundary: `watermark_offload_enabled=true` coexisted safely with strict traffic, but `watermark_offload.count=0` across all 4 windows — these runs do **not** certify active watermark victim eviction (`copy → fence → strict withdraw ACK`).
- Reproduction uses `run_pd.sh` and `PD_RESULT_TEMPLATE.md` as documented in [`PD.md`](PD.md).
