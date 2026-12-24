#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

export OMNI_FLOW_MODEL_ROOT="${OMNI_FLOW_MODEL_ROOT:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/models/Qwen/Qwen3-ASR-1.7B}"
export OMNI_FLOW_ARCHITECTURES=Qwen3ASRSplitForConditionalGeneration
export OMNI_FLOW_SHARED_WEIGHT=0
export OMNI_FLOW_FORCED_ALIGNER_ENABLED="${OMNI_FLOW_FORCED_ALIGNER_ENABLED:-1}"
export OMNI_FLOW_FORCED_ALIGNER_MODEL_ROOT="${OMNI_FLOW_FORCED_ALIGNER_MODEL_ROOT:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-efficient-llm/wangxinyu102/downloads/models/Qwen3-ForcedAligner-0.6B}"
CONFIG_PATH="${OMNI_FLOW_ASR_CONFIG_PATH:-${SCRIPT_DIR}/config.yaml}"
PYTHON_BIN="${OMNI_FLOW_PYTHON_BIN:-${OMNI_CI_PYTHON:-python3}}"

# --check validates files without starting Ray, Redis, or GPU workers.
if [[ "${1:-}" == "--check" ]]; then
  "${PYTHON_BIN}" "${SCRIPT_DIR}/prepare_start.py" --config "${CONFIG_PATH}"
  exit 0
fi

RUNTIME_CONFIG="$(mktemp "${TMPDIR:-/tmp}/qwen3-asr-config.XXXXXX.yaml")"
trap 'rm -f -- "${RUNTIME_CONFIG}"' EXIT
"${PYTHON_BIN}" "${SCRIPT_DIR}/prepare_start.py" \
  --config "${CONFIG_PATH}" --output "${RUNTIME_CONFIG}"

source omni_flow/deploy/create_env.sh
export OMNI_FLOW_SHM_PREFIX="${OMNI_FLOW_SHM_PREFIX:-/dev/shm/omni_flow_${USER}_qwen3_asr}"
mkdir -p "${OMNI_FLOW_SHM_PREFIX}"
LOG_FILE="${LOG_FILE:-omni_flow/examples/qwen3_asr/omni_flow.log}"
mkdir -p "$(dirname "${LOG_FILE}")"
export OMNI_FLOW_DAEMON_LOG_FILE="${LOG_FILE}"
echo "LOG_FILE: $(realpath -m "${LOG_FILE}")"

bash omni_flow/deploy/launch/start.sh \
  --graph-config omni_flow/examples/qwen3_asr/graph.py \
  --resource-config "${OMNI_FLOW_ASR_RESOURCE_CONFIG:-${SCRIPT_DIR}/resource.yaml}" \
  --config-path "${RUNTIME_CONFIG}" \
  --resource-group asr_group \
  --redis-host "${REDIS_HOST:-127.0.0.1}" \
  --redis-port "${REDIS_PORT:-6379}" \
  --foreground \
  "$@" > "${LOG_FILE}" 2>&1
