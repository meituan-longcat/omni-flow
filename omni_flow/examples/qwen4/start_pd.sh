#!/usr/bin/env bash
set -euo pipefail
example_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$example_dir/../../.."
export OMNI_FLOW_LLM_ENGINE=sglang
export OMNI_FLOW_DECODE_TP="${OMNI_FLOW_DECODE_TP:-1}"
export OMNI_FLOW_PREFILL_TP="${OMNI_FLOW_PREFILL_TP:-1}"
export OMNI_FLOW_MODEL_ROOT="${OMNI_FLOW_MODEL_ROOT:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-efficient-llm/hewenlong02/qwen4/huggingface.co/Qwen/Qwen4-35B-A3B}"
export OMNI_FLOW_GP_NAMESPACE="${OMNI_FLOW_GP_NAMESPACE:-qwen4_3tier_macro}"
export OMNI_FLOW_SSD_TIER_PATH="${OMNI_FLOW_SSD_TIER_PATH:-/tmp/omni-flow-qwen4-ssd-tier}"
mkdir -p "$OMNI_FLOW_SSD_TIER_PATH"
RESOURCE_CONFIG="${OMNI_FLOW_RESOURCE_CONFIG:-$example_dir/resource_pd.yaml}"
CONFIG_PATH="${OMNI_FLOW_CONFIG_PATH:-$example_dir/config_pd.yaml}"
exec bash omni_flow/deploy/launch/start.sh \
  --graph-config "$example_dir/graph_pd.py" \
  --resource-config "$RESOURCE_CONFIG" \
  --config-path "$CONFIG_PATH" \
  --resource-group decode_group "$@"
