#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"
source omni_flow/deploy/create_env.sh

export OMNI_FLOW_MODEL_ROOT="${OMNI_FLOW_MODEL_ROOT:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/models/openvla/openvla-7b}"
export OMNI_FLOW_OPENVLA_ASSETS="${OMNI_FLOW_OPENVLA_ASSETS:-${OMNI_FLOW_MODEL_ROOT}}"
export OMNI_FLOW_OPENVLA_SGLANG_CONFIG="${OMNI_FLOW_OPENVLA_SGLANG_CONFIG:-${SCRIPT_DIR}/sglang_config.json}"
: "${OMNI_FLOW_MODEL_ROOT:?set the local OpenVLA checkpoint directory}"
test -f "${OMNI_FLOW_MODEL_ROOT}/model.safetensors.index.json" || {
  echo "missing OpenVLA checkpoint index: ${OMNI_FLOW_MODEL_ROOT}/model.safetensors.index.json" >&2
  exit 1
}
test -f "${OMNI_FLOW_OPENVLA_ASSETS}/tokenizer.model" || {
  echo "missing OpenVLA tokenizer: ${OMNI_FLOW_OPENVLA_ASSETS}/tokenizer.model" >&2
  exit 1
}
test -f "${OMNI_FLOW_OPENVLA_SGLANG_CONFIG}" || {
  echo "missing OpenVLA SGLang config: ${OMNI_FLOW_OPENVLA_SGLANG_CONFIG}" >&2
  exit 1
}
export SGLANG_EXTERNAL_MODEL_PACKAGE="${SGLANG_EXTERNAL_MODEL_PACKAGE:-omni_flow.examples.openvla.role_impl.sglang_models}"
export OMNI_FLOW_SHM_PREFIX="${OMNI_FLOW_SHM_PREFIX:-/dev/shm/omni_flow_${USER}_openvla}"
mkdir -p "${OMNI_FLOW_SHM_PREFIX}"

LOG_FILE="${LOG_FILE:-${SCRIPT_DIR}/omni_flow.log}"
exec bash omni_flow/deploy/launch/start.sh \
  --graph-config omni_flow/examples/openvla/graph.py \
  --resource-config omni_flow/examples/openvla/resource.yaml \
  --config-path omni_flow/examples/openvla/config.yaml \
  --resource-group openvla_group \
  --foreground \
  "$@" > "${LOG_FILE}" 2>&1
