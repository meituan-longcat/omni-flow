#!/bin/bash
set -eu
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"
source omni_flow/deploy/create_env.sh
export OMNI_FLOW_MODEL_ROOT="${OMNI_FLOW_MODEL_ROOT}"
export OMNI_FLOW_MOT_OUTPUT_DIR="${OMNI_FLOW_MOT_OUTPUT_DIR:-${SCRIPT_DIR}/output}"
export OMNI_FLOW_WEBUI_CONFIG="${OMNI_FLOW_WEBUI_CONFIG:-${SCRIPT_DIR}/webui/model.yaml}"
export OMNI_FLOW_LOG_DIR="${OMNI_FLOW_LOG_DIR:-${HOME}/.omni-flow/log}"
export OMNI_FLOW_SHM_PREFIX="${OMNI_FLOW_SHM_PREFIX:-/dev/shm/omni_flow_${USER}_bagel}"
LOG_FILE="${LOG_FILE:-${SCRIPT_DIR}/omni_flow.log}"
LOG_DIR="$(dirname "${LOG_FILE}")"
if [[ ! -d "${OMNI_FLOW_MODEL_ROOT}" ]]; then
  echo "BAGEL model directory does not exist: ${OMNI_FLOW_MODEL_ROOT}" >&2
  exit 1
fi
if ! "${PYTHON:-python3}" -c 'from flash_attn import flash_attn_varlen_func' >/dev/null 2>&1; then
  echo "BAGEL requires flash-attn; install the repository-local cp312/cu128 wheel first." >&2
  exit 1
fi
mkdir -p "${OMNI_FLOW_MOT_OUTPUT_DIR}"
mkdir -p "${OMNI_FLOW_SHM_PREFIX}"
mkdir -p "${LOG_DIR}"
echo "BAGEL launcher log: ${LOG_FILE}"
echo "BAGEL role logs: ${OMNI_FLOW_LOG_DIR}"
echo "BAGEL shared memory: ${OMNI_FLOW_SHM_PREFIX}"
exec bash omni_flow/deploy/launch/start.sh \
  --graph-config omni_flow/examples/bagel_pipeline/graph_generate.py \
  --graph-config omni_flow/examples/bagel_pipeline/graph_understand.py \
  --resource-config omni_flow/examples/bagel_pipeline/resource.yaml \
  --config-path omni_flow/examples/bagel_pipeline/config.yaml \
  --resource-group bagel_group --redis-host "${REDIS_HOST:-127.0.0.1}" --redis-port "${REDIS_PORT:-6379}" \
  --foreground "$@" > "${LOG_FILE}" 2>&1
