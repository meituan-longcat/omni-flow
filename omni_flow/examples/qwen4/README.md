# Qwen4-35B-A3B Disaggregated EPD Example

This example deploys **Qwen4-35B-A3B** (hybrid GDN linear attention + QSA compressed sparse full attention + CPU-offloaded PLE/OE over-embedding + external Vision Encoder) on OmniFlow with:

- **Two resource group types** (`prefill_group` + `decode_group`), each carrying an independent `entry` + `vision_encoder` per host (4 hosts = 4× Entry + 4× Vision Encoder).
- **CPU-pinned PLE/OE table** (`ple_offload_embedding: true`, `ple_offload_backend: pinned`), keeping the ~38 GiB n-gram over-embedding table in exact-size pinned host RAM while GPU weights (~65 GiB) are shared across dynamic role conversions via Data Flow.
- **Concise EPD graphs**:
  - `graph_epd.py`: Vision Encoder -> Prefill -> Decode.
  - `graph_epd_cache_aware.py`: Zero-hop Rust local image metadata (`entry.cache_route` with `modality_meta_mode="local_rust"` -> parallel `vision_encoder.encode` + short/long Prefill split (`llm_prefill` / `llm_prefill_long`)) -> Decode (`llm`).
  - `graph_epd_cache_aware_inspect.py`: Explicit two-stage Vision Encoder (`vision_encoder.inspect_meta` -> `entry.cache_route` -> parallel `encode` + short/long Prefill split) -> Decode (`llm`), for video / remote HTTP(S) URLs / encoder-side custom sampling.
- **WebUI integration**: `webui/model.yaml` registers `qwen4-35b-a3b` for OpenAI Vision Chat and live `/api/resources` backpressure & dynamic role conversion.

## CI Suites (`ci/ci.yaml`)

- `linear_state` (`native_tp2`): 6 real-checkpoint linear-state + QSA + PLE functional cases (`restore`, `capture`, `pressure`, and `_mtp` variants).
- `http_smoke` (`http_tp2`): single-node TP2 + EAGLE MTP OpenAI HTTP graph smoke.
- `pd_http_smoke` (`http_pd_1p1d`): single-node 1P1D + EAGLE MTP disaggregated PD smoke.
- `epd_cache_aware_smoke` (`http_epd_cache_aware_1node`): single-node 2-GPU EPD + Vision Encoder + Cache-Aware multimodal & secondary-unavailable long->short Prefill fallback smoke.
- `remote_pd_2node_smoke` (`remote_pd_2node_1p1d`) & `remote_pd_2node_dcp2_smoke` (`remote_pd_2node_dcp2`, skipped in `omni_flow/ci/pipeline.yaml` pending SGLang QSA/EAGLE `DCP>1` support): 2-host cross-node PD (1P1D and heterogeneous TP1->TP2 `DCP=2`).
- `remote_epd_4node_cache_aware` (`remote_epd_4node_short_long`): 4-host 8-GPU disaggregated EPD with 4 Entries, 4 Vision Encoders, Short/Long Prefill split, and Decode.

## Launching

Set `OMNI_FLOW_MODEL_ROOT` to the Qwen4-35B-A3B checkpoint directory and launch via the generic CLI or `omni_flow/ci/pd/cluster_verify.py`:

```bash
export OMNI_FLOW_MODEL_ROOT=/path/to/Qwen4-35B-A3B
bash omni_flow/deploy/launch/start.sh \
  --graph-config omni_flow/examples/qwen4/graph_epd_cache_aware.py \
  --resource-config omni_flow/examples/qwen4/resource_4node_short_long_epd.yaml \
  --config-path omni_flow/examples/qwen4/config_epd_cache_aware.yaml \
  --enable-resource-conversion
```
