#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"
source omni_flow/deploy/create_env.sh

export OMNI_FLOW_MODEL_ROOT="${OMNI_FLOW_MODEL_ROOT:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/models/lerobot/smolvla_base}"
export OMNI_FLOW_SMOLVLM_ROOT="${OMNI_FLOW_SMOLVLM_ROOT:-${OMNI_FLOW_MODEL_ROOT}/smolvlm2_500m}"
export OMNI_FLOW_SMOLVLA_SGLANG_CONFIG="${OMNI_FLOW_SMOLVLA_SGLANG_CONFIG:-${SCRIPT_DIR}/sglang_config.json}"
: "${OMNI_FLOW_MODEL_ROOT:?set the local SmolVLA policy directory}"
: "${OMNI_FLOW_SMOLVLM_ROOT:?set a local SmolVLM2-500M processor/config directory}"

test -f "${OMNI_FLOW_MODEL_ROOT}/model.safetensors"
for asset in config.json vocab.json merges.txt added_tokens.json; do
    test -f "${OMNI_FLOW_SMOLVLM_ROOT}/${asset}"
done
test -f "${OMNI_FLOW_SMOLVLA_SGLANG_CONFIG}"
export OMNI_FLOW_SHM_PREFIX="${OMNI_FLOW_SHM_PREFIX:-/dev/shm/omni_flow_${USER}_smolvla}"
mkdir -p "${OMNI_FLOW_SHM_PREFIX}"

LOG_FILE="${LOG_FILE:-${SCRIPT_DIR}/omni_flow.log}"
exec bash omni_flow/deploy/launch/start.sh \
  --graph-config omni_flow/examples/smolvla/graph.py \
  --resource-config omni_flow/examples/smolvla/resource.yaml \
  --config-path omni_flow/examples/smolvla/config.yaml \
  --resource-group smolvla_group \
  --foreground \
  "$@" > "${LOG_FILE}" 2>&1
