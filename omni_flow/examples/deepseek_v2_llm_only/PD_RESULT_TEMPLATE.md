# PD result record

Copy this file to `runs/<run-id>/RESULT.md` after each topology. Do not mark a
case passed from throughput alone; fill every required gate from the generated
JSON/log artifacts.

## Run identity

| field | value |
|---|---|
| date/time (Asia/Shanghai) | TODO |
| run id | TODO |
| git commit/runtime digest | TODO |
| topology | `p1d1` / `p1d2` / `p2d1` |
| prefill host / replicas × TP / NIC / GID | `10.245.0.216` / TODO / `mlx5_5` / `7` |
| decode host / replicas × TP / NIC / GID | `33.29.16.119` / TODO / `mlx5_1` / `11` |
| Ray address | `10.245.0.216:6380` |
| Redis address | `10.245.0.216:17379` |
| model | `/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/DeepSeek-V2-Lite` |
| strict metadata | `true` on prefill and decode |
| watermark offload | TODO |
| request count / concurrency | TODO / TODO |

## Required gates

| gate | result | artifact/evidence |
|---|---|---|
| preflight `success=true` | TODO | `preflight.json` |
| native Mooncake child import on both nodes | TODO | `existing_ray_native_runtime` |
| full 4 GiB / 64 MiB MR footprint on both nodes | TODO | `full_footprint_mr_probe` |
| 512 MiB shm reserve and zero probe residue | TODO | MR `shm_*` + `cleanup` fields |
| launcher complete; Entry + both compute roles ready | TODO | `service_readiness.json` |
| mixed workload completed | TODO | `benchmark.json` |
| real semantic request contains `北京` | TODO | `summary.real_correct` |
| no request/backend/MM/transfer error | TODO | benchmark + `analysis.json` |
| remote-copy evidence observed | TODO | `evidence.remote_copy` |
| TP transform/permutation evidence observed | TODO | sender/receiver evidence |
| strict ACK/reconciliation has no timeout/failure | TODO | analysis + service log |
| no stale provider or slot/page mismatch | TODO | analysis fatal counts |
| clean run-scoped shutdown | TODO | `state.final.env`, cleanup JSON |

Overall result: **TODO: PASS / FAIL / BLOCKED**

## Client metrics

| metric | avg | p50 | p95 | p99 |
|---|---:|---:|---:|---:|
| TTFT ms | TODO | TODO | TODO | TODO |
| TPOT ms | TODO | TODO | TODO | TODO |
| E2E ms | TODO | TODO | TODO | TODO |

| throughput metric | value |
|---|---:|
| successful requests/s | TODO |
| approximate output tokens/s | TODO |
| requested / claimed / completed / failed | TODO |
| wall time s | TODO |

## Phase attribution

Record values from the timeline/diagnostic logs when present. Use `N/A
(missing instrumentation)` instead of guessing.

| phase | avg/p95 or observation | bottleneck? |
|---|---|---|
| request admission queue | TODO | TODO |
| prefill engine TTFT | TODO | TODO |
| KV publish/flush | TODO | TODO |
| subscription snapshot/notify | TODO | TODO |
| remote-copy enqueue → admission | TODO | TODO |
| staging reserve wait | TODO | TODO |
| sender transform | TODO | TODO |
| RDMA copy/completion | TODO | TODO |
| receiver permutation | TODO | TODO |
| strict Redis ACK/reconciliation | TODO | TODO |
| decode KV-ready wait | TODO | TODO |
| decode engine TPOT | TODO | TODO |

Primary bottleneck conclusion: TODO

Evidence supporting the conclusion: TODO

Alternative hypotheses ruled out: TODO

## Failures and interventions

| timestamp | symptom | first causal error | action | rerun id |
|---|---|---|---|---|
| TODO | TODO | TODO | TODO | TODO |

Do not erase a failed run. Preserve its directory and link the next run so the
performance/correctness progression remains auditable.

## Artifact inventory

- `preflight.json`: TODO
- frozen `graph_pd_simple.py`, `config_pd.yaml`, `resource_pd.yaml`: TODO
- `logs/service.log`: TODO
- `service_readiness.json`: TODO
- `logs/roles/`: TODO
- `benchmark.json`: TODO
- `analysis.json`: TODO
- timeline start/stop report inside benchmark JSON: TODO
- `state.final.env` and run-scoped cleanup reports: TODO
