#!/usr/bin/env bash
# Same production deployment/drain, explicit numerical-only native substitution.
set -euo pipefail
source "${PRODUCTION_ENV:?matching frozen Python/native environment required}"
plan="${NATIVE_PLAN_DIR:?native prepare_config.py output required}"
source_dir="${OMNI_FLOW_SOURCE_DIR:?matching frozen source required}"
export CONFIG_PATH="$plan/config.yaml" RESOURCE_CONFIG="$plan/resource.yaml" GRAPH_CONFIG="$plan/graph.py"
export LOG_FILE="${PRODUCTION_LOG:?explicit owned launch log required}"
export OMNI_FLOW_MODEL_ROOT
OMNI_FLOW_MODEL_ROOT="$(python -c 'import json,sys; import yaml; p=json.load(open(sys.argv[1])); c=yaml.safe_load(open(p["config"])); print(c["llm"]["backend_params"]["model_path"])' "$plan/plan.json")"
export OMNI_FLOW_MODEL_HIDDEN_SIZE
OMNI_FLOW_MODEL_HIDDEN_SIZE="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["native_mock"]["hidden_size"])' "$plan/plan.json")"
unset SGLANG_PLUGINS SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND OMNI_PRODUCTION_MASK_CONFIG SGLANG_EXTERNAL_MODEL_PACKAGE OMNI_FLOW_ARCHITECTURES
export OMNI_FLOW_SHM_PREFIX="${OMNI_FLOW_SHM_PREFIX:?explicit isolated shared-memory prefix required}"
export OMNI_FLOW_LLM_CPU_AFFINITY="${OMNI_FLOW_LLM_CPU_AFFINITY:-}"
export OMNI_FLOW_MM_CPU_AFFINITY="${OMNI_FLOW_MM_CPU_AFFINITY:-}"
export OMNI_FLOW_ENTRY_CPU_AFFINITY="${OMNI_FLOW_ENTRY_CPU_AFFINITY:-}"
export OMNI_FLOW_LLM_OMP_NUM_THREADS="${OMNI_FLOW_LLM_OMP_NUM_THREADS:-1}"
cd "$source_dir"
exec bash omni_flow/deploy/launch/start.sh --graph-config "$GRAPH_CONFIG" \
    --resource-config "$RESOURCE_CONFIG" --config-path "$CONFIG_PATH" \
    --resource-group decode_group --redis-host "${REDIS_HOST:-127.0.0.1}" \
    --redis-port "${REDIS_PORT:-6379}" --foreground "$@" > "$LOG_FILE" 2>&1
