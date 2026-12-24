#!/usr/bin/env bash
set -euo pipefail
example_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$example_dir/../../.."
export OMNI_FLOW_LLM_ENGINE=sglang
export OMNI_FLOW_MODEL_ROOT="${OMNI_FLOW_MODEL_ROOT:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-efficient-llm/hewenlong02/qwen4/huggingface.co/Qwen/Qwen4-35B-A3B}"
exec bash omni_flow/deploy/launch/start.sh \
  --graph-config "$example_dir/graph.py" \
  --resource-config "$example_dir/resource.yaml" \
  --config-path "$example_dir/config.yaml" \
  --resource-group decode_group "$@"
