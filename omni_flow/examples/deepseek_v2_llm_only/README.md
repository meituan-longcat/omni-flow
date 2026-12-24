# DeepSeek-V2 LLM Only Example

This example demonstrates how to run DeepSeek-V2-Lite in Omni-Flow, covering three typical deployment patterns:

1. **Single-node single-GPU** — LLM + Entry share the same GPU; the minimal runnable demo.
2. **Single-node PD disaggregation** — Two GPUs on one machine, with `llm_prefill` and `llm` each occupying one GPU, to validate P/D disaggregation + direct KV transfer.
3. **Multi-node PD disaggregation** — Prefill and Decode land on two separate machines, using a Ray cluster + RDMA for KV transfer.

> For the full environment setup, refer to the Quick Start in the project root [`README.md`](../../../README.md) (Docker, dependency install, Redis). All commands below are run from the **project root**.

### Serving backend

fails at startup. Historical failures have not been reclassified as passes.

## File Overview

| File | Purpose |
|------|------|
| `graph_simple.py`     | Default single-node graph: full input IDs → LLM, KV cache only |
| `graph.py`            | Legacy single-node history/embedding control-flow graph |
| `graph_pd_simple.py`  | Default KV-only PD graph with explicit sampled-token handoff |
| `config_simple.yaml`  | Default KV-only runtime parameters |
| `config.yaml`         | Legacy history/embedding runtime parameters |
| `resource.yaml`       | Single-node resource topology (1 GPU) |
| `resource_1node.yaml` | Single-node PD resource topology (two GPUs on one host, `placement_strategy: PACK`) |
| `resource_2node.yaml` | Multi-node PD resource topology (uses `label_selector` to pin prefill/decode to different Ray nodes) |
| `start.sh`            | Single-node launch entry point |
| `start_pd_1node.sh`   | Single-node PD launch entry point |
| `start_pd_2node.sh`   | Multi-node PD launch entry point (head machine) |
| `start_ray_cluster.sh`| Bring up a two-node Ray cluster (head / worker) |
| `run_pd.sh`         | Owned P1D1/P1D2/P2D1 lifecycle; topology and hosts are launch parameters |
| `benchmark_pd.py`   | Shared concurrent PD stress/correctness client |
| `resource_pd.yaml`  | Shared cross-host PD resource template |
| `request.sh`          | Single request |
| `request_concurrent.sh` | Concurrent requests within the same session, to validate register blocking |
| `request_multi_round.sh` | Multi-round requests, to validate KV prefix reuse |

---

## 1. Single-node Single-GPU

The simplest form: run Entry (HTTP server) and LLM (SGLang backend) together on a single GPU.
The default `graph_simple.py` does not persist `history_info`; every request
must therefore carry the complete OpenAI `messages` conversation. Repeated
prefixes are still reused through `kv_cache`.

### Start the service

```bash
OMNI_FLOW_MODEL_ROOT=DeepSeek-V2-Lite LOG_FILE=omni-flow.log \
bash omni_flow/examples/deepseek_v2_llm_only/start.sh
```

To run the legacy history/embedding graph instead:

```bash
GRAPH_CONFIG=omni_flow/examples/deepseek_v2_llm_only/graph.py \
CONFIG_PATH=omni_flow/examples/deepseek_v2_llm_only/config.yaml \
bash omni_flow/examples/deepseek_v2_llm_only/start.sh
```

Key configuration:
- Uses `resource.yaml`, a single `decode_group`, 1 GPU, 4GB HBM.
- Entry HTTP server listens on `127.0.0.1:8181`.
- Redis must be running beforehand (see the root README §3); the script connects to `127.0.0.1:6379` by default.

### Send requests

```bash
# Single request
bash omni_flow/examples/deepseek_v2_llm_only/request.sh

# Multi-round (same session, to validate prefix cache reuse)
bash omni_flow/examples/deepseek_v2_llm_only/request_multi_round.sh

# Concurrent within the same session (to validate the GC_QUEUE blocking mechanism)
bash omni_flow/examples/deepseek_v2_llm_only/request_concurrent.sh
```

Requests go to `http://127.0.0.1:8181/v1/chat/completions`; `metadata.session_id` determines prefix cache and KV cache reuse across the same session.

### Stress test
```bash
# Single-round requests
python omni_flow/examples/deepseek_v2_llm_only/request_concurrent.py --mode single --sessions 64 --concurrency 16
```
```bash
# Two-round requests
python omni_flow/examples/deepseek_v2_llm_only/request_concurrent.py --mode multi --sessions 64 --concurrency 16 --rounds 2
```

---

## 2. Single-node PD Disaggregation (Two GPUs)

On the same machine, split Prefill and Decode onto two GPUs, using a shared MemoryManager for direct KV transfer, to validate the main P/D disaggregation flow.

### Start the service

```bash
OMNI_FLOW_MODEL_ROOT=DeepSeek-V2-Lite LOG_FILE=omni-flow.log \
bash omni_flow/examples/deepseek_v2_llm_only/start_pd_1node.sh
```

Key configuration (`resource_1node.yaml`):
- A single `decode_group` contains both the `llm` and `llm_prefill` roles, each occupying one GPU (`cuda:0` / `cuda:1`).
- `placement_strategy: PACK`: forces both bundles to land on the same physical node so they share the same MemoryManager (see `BUG_PD_KV_SYNC_DEADLOCK.md` Plan B).
- KV-pool page_count sync: the KV cache LevelStorage on the MM side waits until both sides have registered `proposed` before returning `profile_max_num_token`, avoiding the case where the earlier side reads a stale value to compute `max_total_num_tokens` and causes slot misalignment. The expected member count is derived automatically at launch (from the roles sharing each MM) and injected as `OMNI_FLOW_KV_SYNC_EXPECTED_AUTO`.
- If the local RDMA NIC is not `mlx5_7`, run `export OMNI_FLOW_IB_DEVICE=<your NIC>` before starting.

### Send requests

Same as the single-node case; requests go to the Entry on the head machine (still `127.0.0.1:8181`):

```bash
bash omni_flow/examples/deepseek_v2_llm_only/request.sh
bash omni_flow/examples/deepseek_v2_llm_only/request_multi_round.sh
```

---

## 3. Multi-node PD Disaggregation (Two Machines)

Prefill runs on one machine (head) and Decode runs on another (worker); KV is transferred across machines via RDMA. Requirements: the two machines must be network-reachable, share a mounted model directory, and both be able to reach Redis.

### 1. Start Redis

On the head machine (example: `10.10.10.10`):

```bash
bash omni_flow/deploy/start_redis.sh
# Or use an existing Redis cluster: export REDIS_HOST/REDIS_PORT
```

`start_pd_2node.sh` connects to `10.10.10.10:6379` by default; if the actual IP differs, edit the script or override via environment variables.

### 2. Bring up the Ray cluster

Head machine (labeled with `omni_flow.role=prefill`):

```bash
bash omni_flow/examples/deepseek_v2_llm_only/start_ray_cluster.sh head
# The output prints the head IP, e.g. 10.10.10.10:6380
```

Worker machine (labeled with `omni_flow.role=decode`):

```bash
RAY_HEAD_IP=10.10.10.10 bash omni_flow/examples/deepseek_v2_llm_only/start_ray_cluster.sh worker
```

Verify the topology:

```bash
bash omni_flow/examples/deepseek_v2_llm_only/start_ray_cluster.sh status
# You should see 2 nodes, labeled role=prefill and role=decode respectively
```

Stop (run on the corresponding machine):

```bash
bash omni_flow/examples/deepseek_v2_llm_only/start_ray_cluster.sh stop
```

### 3. Start the service (on the head machine)

Open `omni_flow/examples/deepseek_v2_llm_only/start_pd_2node.sh` and set the Redis host to the head IP:
```bash
    --redis-host      10.10.10.10 \
    --redis-port      6379 \
```
Start the service:
```bash
OMNI_FLOW_MODEL_ROOT=DeepSeek-V2-Lite LOG_FILE=omni-flow.log \
bash omni_flow/examples/deepseek_v2_llm_only/start_pd_2node.sh
```

Key configuration (`resource_2node.yaml`):
- `decode_group.label_selector.omni_flow.role: decode` → deployed on the worker machine, `disaggregation_ib_device: mlx5_7` (the NIC that can be opened inside the worker container).
- `prefill_group.label_selector.omni_flow.role: prefill` → deployed on the head machine, `disaggregation_ib_device: mlx5_7`.
- Entry is placed inside `prefill_group` (a CPU-only role, deployed on bundle-0 per schema §4.5), so the 8181 HTTP port is exposed on the head machine.
- If the NIC names differ between the two machines, adjust `disaggregation_ib_device` for the prefill and decode groups separately.

### 4. Send requests (from the head machine, or anywhere that can reach head:8181)

```bash
# If request.sh is run on the head machine, simply:
bash omni_flow/examples/deepseek_v2_llm_only/request.sh

# From another machine:
curl -X POST http://10.10.10.10:8181/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"name":"send_request","meta":{"session_id":"s1"},"input_params":{"input_request":{"messages":[{"role":"user","content":"introduce yourself"}],"raw_text":true,"sampling_params":{"max_new_tokens":32}}}}'
```

## CI accuracy and topology matrix

The initial CI baseline evaluates the same pinned 100-item GSM8K slice with
temperature zero on all five deployment paths:

| suite | deployment |
|---|---|
| `deterministic_accuracy` | non-PD, one GPU |
| `local_pd_concurrency` | single-host prefill 1×TP1 + decode 1×TP1 |
| `remote_pd_p1d1` | two hosts, prefill 1×TP1 + decode 1×TP1 |
| `remote_pd_p1d2` | two hosts, prefill 1×TP1 + decode 2×TP1 |
| `remote_pd_p2d1` | two hosts, prefill 2×TP1 + decode 1×TP1 |

Bootstrap promotion requires exact agreement of every sample ID, reference,
parsed answer, and correctness bit across all five paths. After that one-time
cross-topology gate, accuracy and performance are compared with each suite's
own promoted baseline so a topology-specific regression cannot be hidden by
another topology.

The two-host harness is example-owned because its graph, model probes,
topologies, and correctness checks are DeepSeek-specific:

```bash
source omni_flow/examples/deepseek_v2_llm_only/pd.env.example
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh preflight p1d1
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh start p1d1 <short-run-id>
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh benchmark
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh analyze
bash omni_flow/examples/deepseek_v2_llm_only/run_pd.sh stop
```

Replace `p1d1` with `p1d2` or `p2d1` to cover the other TP1 replica layouts.

The SGLang 0.5.22 candidate also accepts `<prefill>_to_<decode>` with sides
`single`, `tp2`, `dpa2`, `pp2`, and `cp2`. The 21 additional combinations contain
at least one PP, attention-DP, or CP side. Each host needs at most two GPUs.
The original topology port blocks stay unchanged; CP cases append new blocks.

| Side preset | Pipeline stages | Launch TP | Attention DP | Phase-specific CP | GPUs |
|---|---:|---:|---:|---:|---:|
| `single` | 1 | 1 | 1 | 1 | 1 |
| `tp2` | 1 | 2 | 1 | 1 | 2 |
| `dpa2` | 1 | 2 | 2 | 1 | 2 |
| `pp2` | 2 | 1 | 1 | 1 | 2 |
| `cp2` | 1 | 2 | 1 | 2 | 2 |

Attention DP partitions launch TP; it is distinct from framework replicas and
SGLang's independent `dp_size`, which stays one. On the producer, `cp2` means
`attn_cp_size=2`, `enable_prefill_cp=true`, `cp_strategy=zigzag`. The official
experimental MLA prefill-CP path requires bundled FA3 and engine batch size one;
only this preset changes those two producer settings. Client workloads and
accuracy/performance gates retain their original values. On the consumer,
`cp2` means `dcp_size=2`; prefill explicitly resets DCP to one rather than
inheriting it. Prefill CP and decode CP are separate protocols.

The runnable high-risk CI entries cover attention-DP↔attention-DP,
CP↔attention-DP, and CP↔CP, with separate service lifecycles and unchanged
release workloads. PP↔attention-DP, PP↔PP and CP↔PP remain explicit planned
coverage with preflight-only suites: external-MM pipeline admission,
cancellation and physical completion are still gated. Their runtime assertions
and release workloads remain declared for future qualification; preflight
success does not count as model or KV-state coverage. Qualification is tracked
per backend, topology and exact source revision; the full matrix is not yet
qualified. Passing CPU configuration/layout tests is insufficient: DCP token-strided storage, canonical global positions,
reshard receipts, publication ACKs, cancellation drain, and capacity recovery
must be checked on actual native resource snapshots and real requests. A
successful output alone does not qualify the KV protocol. Same-host PP2×CP2
or attention-DP2×CP2 requires more than two devices and is outside this matrix.

The harness owns only marker-recorded Redis, Ray, service, shared-memory, and
temporary paths and refuses to adopt stale or unrelated processes.

The launcher enables Timeline and MM diagnostics by default for protocol
qualification. For a separate performance run, it honors
`OMNI_FLOW_TIMELINE_ENABLED=false`, `OMNI_FLOW_REQUEST_TIMELINE_ENABLED=false`,
`OMNI_FLOW_MM_RPC_DIAGNOSTICS=0`, `OMNI_FLOW_MM_RPC_SLOW_LOG=0`, and
`OMNI_FLOW_TRANSFER_DIAGNOSTICS=0`. Use the standalone `benchmark_client.py`
for that measurement. The harness `benchmark` command still requires its
Timeline/layout/transfer evidence; disabling probes does not waive those checks.
Run protocol qualification separately and keep the same workload and disabled
probe settings on both sides of a performance comparison.


### Official SGLang aligned baseline (2026-08-28)

The following DeepSeek-V2-Lite reference was captured with the unmodified
official SGLang source at commit
`1264a2e9f2cb7b0d7bda5a7d1802dd9d82fc45d2`.

Every topology used TP1 and fixed dispatch order. GSM8K and MMLU-Pro each ran
512 requests at concurrency 8. The performance workload was deliberately
aligned with the Omni-Flow local workload: the same
`benchmark_client.py` prompt, 128 output tokens, 8 prewarmup requests,
5 excluded warmup requests, and 512 measured requests at concurrency 8. This
replaces the earlier non-comparable SGLang capture that used a roughly 6.8K
token synthetic prefix and only 64 output tokens.

| Topology | GSM8K | MMLU-Pro | Perf req/s | Output tok/s | TTFT avg ms | TTFT p95 ms | TPOT avg ms | TPOT p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| no-PD | 0.3476562 | 0.2617188 | 11.760 | 1505.34 | 58.46 | 82.87 | 4.89 | 5.16 |
| local 1P1D | 0.3300781 | 0.2753906 | 8.632 | 1104.83 | 91.56 | 104.28 | 6.57 | 6.80 |
| two-node 1P1D | 0.3417969 | 0.2714844 | 8.491 | 1086.88 | 93.38 | 106.69 | 6.68 | 6.96 |
| two-node 1P2D | 0.3339844 | 0.2558594 | 9.589 | 1227.42 | 92.08 | 144.45 | 5.82 | 6.08 |
| two-node 2P1D | 0.3339844 | 0.2539062 | 8.388 | 1073.68 | 90.01 | 104.03 | 6.80 | 7.08 |

### Review qualification, 2026-10-22

two-host `dpa2_to_dpa2` native client-state and physical-drain probe (eight
cases), all 128 GSM8K and 128 MMLU-Pro requests with unchanged accuracy gates
(46 and 33 correct), and eight transfer diagnostics with 24 observed remote
copies. SGLang `acc3fae` passed `cp2_to_dpa2` with the same eight state cases,
37/128 GSM8K, 35/128 MMLU-Pro, and 27 remote copies. These checks do not by
themselves certify all KV receipt, rank-coverage or numerical properties.

The separate simple-prompt semantic diagnostic still fails 9/15 cases on both
TTFT gate also remains failing on candidate and baseline. Neither threshold
nor baseline was relaxed. The SGLang `dpa2_to_dpa2` rerun on worker49 passed
all eight state cases, GSM8K 39/128 and MMLU-Pro 34/128 with all 256 requests
completed, and eight transfer diagnostics with 38 observed remote copies and
no fatal errors. The earlier remote-node heartbeat failure is retained in the
