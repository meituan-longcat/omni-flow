# DeepSeek-V4.1-Flash Disaggregated EPD Example

Full **Encoder / Prefill / Decode (EPD)** disaggregated graph for DeepSeek-V4.1-Flash with SGLang and cache-aware routing.

## Architecture & Files

- `graph_epd.py`: Standard EPD graph using `KeyedLoadBalance(input_key_name="image_url")` on `vision_encoder` for URL-keyed encoder cache affinity, and `SessionLoadBalance()` paired with `scheduling.prefix_affinity` on `llm_prefill` / `llm`.
- `graph_epd_cache_aware.py`: Cache-aware EPD variant routing prefill/decode replicas using KV macro-page hit probes.
- `resource_epd.yaml`: Resource group (`deepseek_v41_epd_group`) declaring `vision_encoder` (layer 0), `llm_prefill` & `llm` (layer 1 co-located with KV barrier), `cache_affinity` scheduling parameters, and shared Memory Manager capacities.
- `configs/sglang_epd.yaml`: SGLang backend configuration.
- `native_entry/`: Rust request parser crate (`deepseek_v41_flash`) linked via `examples/native_bundle`.
- `role_impl/`: Vision encoder hook (`vision_encoder.py`, `vision_model.py`), split LLM modeling (`modeling/deepseek_v41_split.py`), and `DeepseekV41LlmBackend` (`llm_backend.py`).
- `webui/model.yaml`: WebUI model catalog served by `entry.py`.

## Launch

```bash
export OMNI_FLOW_MODEL_ROOT=/path/to/deepseek-v41-flash
# Serving engine (default: sglang)
export OMNI_FLOW_LLM_ENGINE=sglang
bash omni_flow/examples/deepseek_v41_flash/start_epd.sh --foreground
```

## Tests

```bash
pytest --noconftest omni_flow/examples/deepseek_v41_flash/tests/test_epd_contract.py
```
