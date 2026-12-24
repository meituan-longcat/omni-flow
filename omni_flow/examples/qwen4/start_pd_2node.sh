#!/usr/bin/env bash
set -euo pipefail
example_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$example_dir/../../.."
export OMNI_FLOW_LLM_ENGINE=sglang
export OMNI_FLOW_MODEL_ROOT="${OMNI_FLOW_MODEL_ROOT:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-efficient-llm/hewenlong02/qwen4/huggingface.co/Qwen/Qwen4-35B-A3B}"
export OMNI_FLOW_PD_DECODE_GROUP="${OMNI_FLOW_PD_DECODE_GROUP:-decode_group}"
export OMNI_FLOW_PD_PREFILL_GROUP="${OMNI_FLOW_PD_PREFILL_GROUP:-prefill_group}"
export OMNI_FLOW_DECODE_REPLICAS="${OMNI_FLOW_DECODE_REPLICAS:-1}"
export OMNI_FLOW_PREFILL_REPLICAS="${OMNI_FLOW_PREFILL_REPLICAS:-1}"
export OMNI_FLOW_DECODE_TP="${OMNI_FLOW_DECODE_TP:-1}"
export OMNI_FLOW_PREFILL_TP="${OMNI_FLOW_PREFILL_TP:-1}"
export OMNI_FLOW_DECODE_DCP="${OMNI_FLOW_DECODE_DCP:-1}"
export OMNI_FLOW_PREFILL_DCP="${OMNI_FLOW_PREFILL_DCP:-1}"
export OMNI_FLOW_GP_NAMESPACE="${OMNI_FLOW_GP_NAMESPACE:-qwen4-pd-2node}"
export DECODE_MC_GID_INDEX="${DECODE_MC_GID_INDEX:-7}"
export PREFILL_MC_GID_INDEX="${PREFILL_MC_GID_INDEX:-7}"
export ENTRY_PORT="${ENTRY_PORT:-8181}"
exec bash omni_flow/deploy/launch/start.sh \
  --graph-config "$example_dir/graph_pd.py" \
  --resource-config "$example_dir/resource_pd_2node.yaml" \
  --config-path "$example_dir/config_pd_2node.yaml" "$@"
