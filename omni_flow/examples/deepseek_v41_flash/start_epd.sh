#!/usr/bin/env bash
set -euo pipefail

example_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$example_dir/../../.."

export OMNI_FLOW_LLM_ENGINE="${OMNI_FLOW_LLM_ENGINE:-sglang}"
export OMNI_FLOW_ENTRY_PORT="${OMNI_FLOW_ENTRY_PORT:-8181}"
: "${OMNI_FLOW_MODEL_ROOT:?set OMNI_FLOW_MODEL_ROOT to a DeepSeek-V4.1-Flash checkpoint}"

case "${OMNI_FLOW_LLM_ENGINE}" in
  sglang)
    engine_config="$example_dir/configs/sglang_epd.yaml"
    ;;
  *)
    echo "Unsupported OMNI_FLOW_LLM_ENGINE=${OMNI_FLOW_LLM_ENGINE}; expected sglang" >&2
    exit 2
    ;;
esac

exec bash omni_flow/deploy/launch/start.sh \
  --graph-config "$example_dir/graph_epd.py" \
  --resource-config "$example_dir/resource_epd.yaml" \
  --config-path "$engine_config" \
  --resource-group deepseek_v41_epd_group \
  "$@"
