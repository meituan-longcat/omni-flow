# Unified LLM-Only Example (Data Flow + SGLang)

Shared LLM-only example directory covering three KV/sparse-state architectures with a single `entry.py`, `graph.py`, `graph_pd.py`, and CI harness:

- `gemma4_e4b_it` (`google/gemma-4-E4B-it`): Sliding Window Attention (SWA) + full attention.
- `qwen3_6` (`Qwen/Qwen3.6-35B-A3B`): Linear/Mamba state + full attention.
- `qwen3_4b` / `qwen3_8b` (`Qwen/Qwen3-4B` / `Qwen/Qwen3-8B`): Dense full attention.
- `deepseek_v2` (`deepseek-ai/DeepSeek-V2-Lite-Chat`): Dense MLA with `recompute_tail_tokens: 128`.

## Launch

```bash
# Single-role (default: gemma4_e4b_it)
OMNI_FLOW_LLM_PROFILE=gemma4_e4b_it bash omni_flow/examples/llm_only/start.sh --foreground

# 1P1D prefill/decode
OMNI_FLOW_LLM_PROFILE=gemma4_e4b_it bash omni_flow/examples/llm_only/start_pd.sh --foreground

```

Switch `OMNI_FLOW_LLM_PROFILE` to another listed profile to test its model and
KV/state architecture.
Set `OMNI_FLOW_CONFIG_PATH` to reuse a profile's model root selection with a
different backend/deployment configuration.

