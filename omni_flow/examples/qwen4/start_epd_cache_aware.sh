#!/usr/bin/env bash
set -euo pipefail
example_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$example_dir/../../.."
export OMNI_FLOW_LLM_ENGINE=sglang
export OMNI_FLOW_MODEL_ROOT="${OMNI_FLOW_MODEL_ROOT:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-efficient-llm/hewenlong02/qwen4/huggingface.co/Qwen/Qwen4-35B-A3B}"
export OMNI_FLOW_TOKENIZER_PATH="${OMNI_FLOW_TOKENIZER_PATH:-$OMNI_FLOW_MODEL_ROOT/tokenizer-compat}"
RESOURCE_CONFIG="${OMNI_FLOW_RESOURCE_CONFIG:-$example_dir/resource_epd_1node.yaml}"
GRAPH_CONFIG="${OMNI_FLOW_GRAPH_CONFIG:-$example_dir/graph_epd_cache_aware.py}"
CONFIG_PATH="${OMNI_FLOW_CONFIG_PATH:-$example_dir/config_epd_cache_aware.yaml}"
GROUP_ARGS=()
if [[ "$RESOURCE_CONFIG" == "$example_dir/resource_epd_1node.yaml" ]]; then
  GROUP_ARGS=(--resource-group epd_group)
fi
exec bash omni_flow/deploy/launch/start.sh \
  --graph-config "$GRAPH_CONFIG" \
  --resource-config "$RESOURCE_CONFIG" \
  --config-path "$CONFIG_PATH" \
  "${GROUP_ARGS[@]}" "$@"
