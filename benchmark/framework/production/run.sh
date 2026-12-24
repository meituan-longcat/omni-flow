#!/usr/bin/env bash
# Thin entry into the original production launcher; it owns all resource drain.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${PRODUCTION_ENV:?matching frozen Python/native environment required}"
plan="${PRODUCTION_PLAN_DIR:?prepare_config.py output required}"
plugin="${PRODUCTION_PLUGIN_DIR:?pip --target installed plugin required}"
source_dir="${OMNI_FLOW_SOURCE_DIR:?matching frozen source required}"
python "$here/validate_config.py" --plan "$plan" --source "$source_dir" --plugin "$plugin" \
  --verify-writes "${PRODUCTION_VERIFY_WRITES:-false}" \
  --trace-batches "${PRODUCTION_TRACE_BATCHES:-false}" \
  --diagnostics "${PRODUCTION_DIAGNOSTICS:-false}"
if [[ "${PRODUCTION_DIAGNOSTICS:-false}" == true ]]; then
  # MM actors inherit launcher diagnostics separately from role env_vars.
  # Enable the same existing probes in both participants for causal joining.
  export OMNI_FLOW_FIRST_OUTPUT_DIAGNOSTICS=1
  export OMNI_FLOW_HISTORY_STAGE_DIAGNOSTICS=1
  export OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS=1
  export OMNI_FLOW_MM_RPC_DIAGNOSTICS=1
  export OMNI_FLOW_RPC_STAGE_DIAGNOSTICS=lifecycle
fi
export SGLANG_PLUGINS=omni_production_mask
export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=rust
export OMNI_PRODUCTION_MASK_CONFIG="$plan/mask-contract.json"
export PYTHONPATH="$plugin${PYTHONPATH:+:$PYTHONPATH}"
export CONFIG_PATH="$plan/config.yaml" RESOURCE_CONFIG="$plan/resource.yaml"
export GRAPH_CONFIG
GRAPH_CONFIG="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["graph"])' "$plan/plan.json")"
export LOG_FILE="${PRODUCTION_LOG:?explicit owned launch log required}"
exec bash "$source_dir/omni_flow/examples/deepseek_v2_llm_only/start.sh" "$@"
