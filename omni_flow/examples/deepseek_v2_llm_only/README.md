# DeepSeek-V2 LLM Only Example

This example demonstrates how to run DeepSeek-V2-Lite in Omni-Flow, covering three typical deployment patterns:

1. **Single-node single-GPU** — LLM + Entry share the same GPU; the minimal runnable demo.
2. **Single-node PD disaggregation** — Two GPUs on one machine, with `llm_prefill` and `llm` each occupying one GPU, to validate P/D disaggregation + direct KV transfer.
3. **Multi-node PD disaggregation** — Prefill and Decode land on two separate machines, using a Ray cluster + RDMA for KV transfer.

> For the full environment setup, refer to the Quick Start in the project root [`README.md`](../../../README.md) (Docker, dependency install, Redis). All commands below are run from the **project root**.

## File Overview

| File | Purpose |
|------|------|
| `graph.py`            | Single-node (non-PD) control-flow graph, Entry → LLM |
| `graph_pd.py`         | PD-disaggregated control-flow graph, Entry → LLM_Prefill → LLM(decode) |
| `config.yaml`         | Runtime parameters (model path, TP, page_size, max_running_requests, etc.) |
| `resource.yaml`       | Single-node resource topology (1 GPU) |
| `resource_1node.yaml` | Single-node PD resource topology (two GPUs on one host, `placement_strategy: PACK`) |
| `resource_2node.yaml` | Multi-node PD resource topology (uses `label_selector` to pin prefill/decode to different Ray nodes) |
| `start.sh`            | Single-node launch entry point |
| `start_pd_1node.sh`   | Single-node PD launch entry point |
| `start_pd_2node.sh`   | Multi-node PD launch entry point (head machine) |
| `start_ray_cluster.sh`| Bring up a two-node Ray cluster (head / worker) |
| `request.sh`          | Single request |
| `request_concurrent.sh` | Concurrent requests within the same session, to validate register blocking |
| `request_multi_round.sh` | Multi-round requests, to validate KV prefix reuse |

---

## 1. Single-node Single-GPU

The simplest form: run Entry (HTTP server) and LLM (SGLang backend) together on a single GPU.

### Start the service

```bash
OMNI_FLOW_MODEL_ROOT=DeepSeek-V2-Lite LOG_FILE=omni-flow.log \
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

Requests go directly to `http://127.0.0.1:8181/request`; the `session_id` in the body determines prefix cache and KV cache reuse across the same session.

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
curl -X POST http://10.10.10.10:8181/request \
  -H "Content-Type: application/json" \
  -d '{"name":"send_request","meta":{"session_id":"s1"},"input_params":{"input_request":{"messages":[{"role":"user","content":"introduce yourself"}],"raw_text":true,"sampling_params":{"max_new_tokens":32}}}}'
```

