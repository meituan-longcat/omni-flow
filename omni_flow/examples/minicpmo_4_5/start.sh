#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

: "${OMNI_FLOW_MODEL_ROOT:=/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/models/openbmb/MiniCPM-o-4_5}"
: "${OMNI_FLOW_MODEL_HIDDEN_SIZE:=4096}"
: "${LOG_FILE:=${SCRIPT_DIR}/omni_flow.log}"
: "${OMNI_FLOW_SHM_PREFIX:=/dev/shm/omni_flow_${USER}_minicpmo_4_5}"
: "${OMNI_FLOW_TMPDIR:=/tmp/of_m45_${USER}}"
mkdir -p "${OMNI_FLOW_SHM_PREFIX}"
mkdir -p "${OMNI_FLOW_TMPDIR}"
export OMNI_FLOW_MODEL_ROOT OMNI_FLOW_MODEL_HIDDEN_SIZE OMNI_FLOW_SHM_PREFIX
export OMNI_FLOW_DAEMON_LOG_FILE="${LOG_FILE}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
# Ray uses TMPDIR for Unix sockets, whose paths must stay below 108 bytes.
# Keep Ray logs/object-store spill files on local disk rather than consuming
# the bounded /dev/shm pool reserved for Omni Flow tensor IPC.
export TMPDIR="${OMNI_FLOW_TMPDIR}"

if [[ ! -f "${OMNI_FLOW_MODEL_ROOT}/config.json" ]]; then
  echo "MiniCPM-o split roles require a local checkpoint: ${OMNI_FLOW_MODEL_ROOT}" >&2
  exit 2
fi

echo "MiniCPM-o model: ${OMNI_FLOW_MODEL_ROOT}"
echo "Python: $(command -v python3)"
echo "Shared memory: ${OMNI_FLOW_SHM_PREFIX}"
echo "Log: ${LOG_FILE}"
bash omni_flow/deploy/launch/start.sh \
  --graph-config "${SCRIPT_DIR}/graph.py" \
  --resource-config "${RESOURCE_CONFIG:-${SCRIPT_DIR}/resource.yaml}" \
  --config-path "${SCRIPT_DIR}/config.yaml" \
  --resource-group minicpmo_4_5_group \
  --foreground \
  "$@" >"${LOG_FILE}" 2>&1
