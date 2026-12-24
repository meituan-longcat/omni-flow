#!/bin/bash
set -eu
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

export OMNI_FLOW_MODEL_ROOT="${OMNI_FLOW_MODEL_ROOT:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/models/MiniMaxAI/MiniMax-H3}"
export OMNI_FLOW_MOT_OUTPUT_DIR="${OMNI_FLOW_MOT_OUTPUT_DIR:-${SCRIPT_DIR}/output}"
export OMNI_FLOW_LOG_DIR="${OMNI_FLOW_LOG_DIR:-${HOME}/.omni-flow/log}"
export OMNI_FLOW_SHM_PREFIX="${OMNI_FLOW_SHM_PREFIX:-/dev/shm/omni_flow_${USER}_minimax_h3}"
export OMNI_FLOW_SHARED_WEIGHT="${OMNI_FLOW_SHARED_WEIGHT:-1}"
export OMNI_FLOW_H3_VARIANT="${OMNI_FLOW_H3_VARIANT:-fl2va}"
export OMNI_FLOW_H3_TP_SIZE="${OMNI_FLOW_H3_TP_SIZE:-1}"
# A remote decode/mux role can be locally idle while the next semantic chunk
# is still denoising.  Keep it alive for the same upper bound used by the H3
# distributed request instead of the control-flow default (30 seconds).
export __OMNI_FLOW_REMOTE_CONTEXT_IDLE_TTL_SEC__="${OMNI_FLOW_H3_REMOTE_CONTEXT_IDLE_TTL_SEC:-1800}"
LOG_FILE="${LOG_FILE:-${SCRIPT_DIR}/omni_flow.log}"

if [[ "${OMNI_FLOW_H3_VARIANT}" != "fl2va" && "${OMNI_FLOW_H3_VARIANT}" != "ref2va" ]]; then
  echo "OMNI_FLOW_H3_VARIANT must be fl2va or ref2va" >&2
  exit 1
fi
if [[ "${OMNI_FLOW_H3_TP_SIZE}" != "1" && "${OMNI_FLOW_H3_TP_SIZE}" != "2" ]]; then
  echo "OMNI_FLOW_H3_TP_SIZE must be 1 or 2" >&2
  exit 1
fi
if [[ "${OMNI_FLOW_H3_VARIANT}" == "ref2va" ]]; then
  PARTITION="Ref2VA"
  CONFIG_PATH="omni_flow/examples/minimax_h3_pipeline/config_ref2va.yaml"
else
  PARTITION="FL2VA"
  CONFIG_PATH="omni_flow/examples/minimax_h3_pipeline/config.yaml"
fi
RESOURCE_PATH="omni_flow/examples/minimax_h3_pipeline/resource.yaml"
if [[ "${OMNI_FLOW_H3_TP_SIZE}" == "2" ]]; then
  RESOURCE_PATH="omni_flow/examples/minimax_h3_pipeline/resource_tp2.yaml"
  if [[ "${OMNI_FLOW_H3_VARIANT}" == "ref2va" ]]; then
    CONFIG_PATH="omni_flow/examples/minimax_h3_pipeline/config_ref2va_tp2.yaml"
  else
    CONFIG_PATH="omni_flow/examples/minimax_h3_pipeline/config_tp2.yaml"
  fi
fi
CONFIG_PATH="${OMNI_FLOW_H3_CONFIG_PATH:-${CONFIG_PATH}}"
RESOURCE_PATH="${OMNI_FLOW_H3_RESOURCE_PATH:-${RESOURCE_PATH}}"

DIT_COMPONENT="transformer_ref"
if [[ "${OMNI_FLOW_H3_VARIANT}" == "fl2va" ]]; then
  DIT_COMPONENT="transformer"
fi

for path in "${OMNI_FLOW_MODEL_ROOT}/${DIT_COMPONENT}" \
            "${OMNI_FLOW_MODEL_ROOT}/${PARTITION}/text_encoder" \
            "${OMNI_FLOW_MODEL_ROOT}/${PARTITION}/video_vae" \
            "${OMNI_FLOW_MODEL_ROOT}/${PARTITION}/audio_vae"; do
  if [[ ! -d "${path}" ]]; then
    echo "MiniMax-H3 component is missing: ${path}" >&2
    exit 1
  fi
done
mkdir -p "${OMNI_FLOW_MOT_OUTPUT_DIR}" "${OMNI_FLOW_SHM_PREFIX}" "$(dirname "${LOG_FILE}")"
source omni_flow/deploy/create_env.sh

exec bash omni_flow/deploy/launch/start.sh \
  --graph-config omni_flow/examples/minimax_h3_pipeline/graph_generate.py \
  --resource-config "${RESOURCE_PATH}" \
  --config-path "${CONFIG_PATH}" \
  --resource-group minimax_h3_group \
  --redis-host "${REDIS_HOST:-127.0.0.1}" \
  --redis-port "${REDIS_PORT:-6379}" \
  --foreground "$@" > "${LOG_FILE}" 2>&1
