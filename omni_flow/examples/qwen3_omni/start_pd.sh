#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export QWEN3_OMNI_GRAPH_CONFIG="${QWEN3_OMNI_GRAPH_CONFIG:-${SCRIPT_DIR}/graph_pd.py}"
export QWEN3_OMNI_RESOURCE_CONFIG="${QWEN3_OMNI_RESOURCE_CONFIG:-${SCRIPT_DIR}/resource_pd.yaml}"
export QWEN3_OMNI_CONFIG_PATH="${QWEN3_OMNI_CONFIG_PATH:-${SCRIPT_DIR}/config_pd.yaml}"
exec bash "${SCRIPT_DIR}/start.sh" "$@"
