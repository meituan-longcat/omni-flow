#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
DEFAULT_MODEL_ROOT="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/models/kyutai/moshiko-pytorch-bf16"

usage() {
  cat <<EOF
Usage:
  bash ${BASH_SOURCE[0]} [launcher options]
  bash ${BASH_SOURCE[0]} /path/to/personaplex-7b-v1 [launcher options]
  OMNI_FLOW_MODEL_ROOT=/path/to/personaplex-7b-v1 bash ${BASH_SOURCE[0]}

Environment:
  OMNI_FLOW_MODEL_ROOT   Checkpoint directory (default: ${DEFAULT_MODEL_ROOT})
  OMNI_FLOW_ENTRY_HOST   Entry bind host (default: 0.0.0.0)
  OMNI_FLOW_ENTRY_PORT   Entry port (default: 8181)
  LOG_FILE               service log (default: ${SCRIPT_DIR}/omni_flow.log)

The remaining arguments are forwarded to omni_flow/deploy/launch/start.sh.
EOF
}

case "${1:-}" in
  -h|--help)
    usage
    exit 0
    ;;
  --stop|--status)
    cd "${PROJECT_ROOT}"
    exec bash omni_flow/deploy/launch/start.sh "$@"
    ;;
esac

if [[ -n "${1:-}" && "${1}" != -* ]]; then
  export OMNI_FLOW_MODEL_ROOT="$(cd "${1}" 2>/dev/null && pwd)" || {
    echo "Error: model directory does not exist: ${1}" >&2
    exit 2
  }
  shift
fi

: "${OMNI_FLOW_MODEL_ROOT:=${DEFAULT_MODEL_ROOT}}"

MODEL_ROOT="$(cd "${OMNI_FLOW_MODEL_ROOT}" 2>/dev/null && pwd)" || {
  echo "Error: model directory does not exist: ${OMNI_FLOW_MODEL_ROOT}" >&2
  exit 2
}
SOURCE_MODEL_ROOT="${MODEL_ROOT}"

required_files=(
  "tokenizer_spm_32k_3.model"
  "tokenizer-e351c8d8-checkpoint125.safetensors"
)
for relative_path in "${required_files[@]}"; do
  if [[ ! -f "${MODEL_ROOT}/${relative_path}" ]]; then
    echo "Error: PersonaPlex checkpoint is missing ${relative_path}" >&2
    exit 2
  fi
done

if ! compgen -G "${MODEL_ROOT}/model*.safetensors" >/dev/null; then
  echo "Error: no model*.safetensors weights found in ${MODEL_ROOT}" >&2
  exit 2
fi
if [[ ! -d "${MODEL_ROOT}/voices" && ! -f "${MODEL_ROOT}/voices.tgz" ]]; then
  echo "Voice prompts: not bundled; using the checkpoint's fixed Moshiko voice"
fi

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
# Realtime PersonaPlex advances every 80 ms. Generic per-request INFO logs are
# therefore per-frame hot-path I/O rather than useful request summaries.
: "${OMNI_FLOW_LOG_LEVEL:=WARNING}"
export OMNI_FLOW_LOG_LEVEL
: "${OMNI_FLOW_RUNTIME_DIR:=${OMNI_FLOW_SHM_PREFIX:-/dev/shm/omni-flow-$(id -u)}}"
# SGLang creates Unix-domain IPC sockets below TMPDIR. CI's run-owned shared
# memory directory includes the human-readable run/model/stage identity and can
# exceed Linux sockaddr_un.sun_path (107 bytes) before tempfile adds its leaf.
# CI already owns a short, collision-resistant RAY_TMPDIR and removes it at the
# deployment boundary, so reuse a child of that directory for process-local
# sockets. Standalone launches retain the runtime-local default.
if [[ -n "${RAY_TMPDIR:-}" ]]; then
  export TMPDIR="${RAY_TMPDIR}/personaplex-tmp"
else
  export TMPDIR="${OMNI_FLOW_RUNTIME_DIR}/tmp"
fi
mkdir -p "${TMPDIR}"
: "${OMNI_FLOW_SHM_PREFIX:=${OMNI_FLOW_RUNTIME_DIR}/buffers}"
mkdir -p "${OMNI_FLOW_SHM_PREFIX}"
export OMNI_FLOW_SHM_PREFIX

# Raw Kyutai PyTorch checkpoints do not contain Hugging Face config.json, but
# SGLang resolves AutoConfig before applying json_model_override_args. Build a
# lightweight runtime view with symlinked weights instead of modifying the
# checkpoint directory supplied by the user.
if [[ ! -f "${SOURCE_MODEL_ROOT}/config.json" ]]; then
  MODEL_ROOT="${OMNI_FLOW_RUNTIME_DIR}/model"
  mkdir -p "${MODEL_ROOT}"
  while IFS= read -r -d '' source_item; do
    item_name="${source_item##*/}"
    [[ "${item_name}" == "config.json" ]] && continue
    ln -sfn "${source_item}" "${MODEL_ROOT}/${item_name}"
  done < <(find "${SOURCE_MODEL_ROOT}" -mindepth 1 -maxdepth 1 -print0)
  install -m 0644 "${SCRIPT_DIR}/model_config.json" "${MODEL_ROOT}/config.json"
  echo "Model config: using runtime HF adapter ${MODEL_ROOT}"
fi
export OMNI_FLOW_SOURCE_MODEL_ROOT="${SOURCE_MODEL_ROOT}"
export OMNI_FLOW_MODEL_ROOT="${MODEL_ROOT}"
: "${OMNI_FLOW_PERSONAPLEX_HISTORY_PAGE_COUNT:=16384}"
: "${OMNI_FLOW_ENTRY_HOST:=0.0.0.0}"
: "${OMNI_FLOW_ENTRY_PORT:=8181}"
: "${LOG_FILE:=${SCRIPT_DIR}/omni_flow.log}"
export OMNI_FLOW_ENTRY_HOST OMNI_FLOW_ENTRY_PORT OMNI_FLOW_PERSONAPLEX_HISTORY_PAGE_COUNT
export OMNI_FLOW_DAEMON_LOG_FILE="${LOG_FILE}"

cd "${PROJECT_ROOT}"
echo "PersonaPlex model: ${OMNI_FLOW_SOURCE_MODEL_ROOT}"
echo "Realtime API: ws://${OMNI_FLOW_ENTRY_HOST}:${OMNI_FLOW_ENTRY_PORT}/v1/realtime"
echo "WebUI config: http://127.0.0.1:${OMNI_FLOW_ENTRY_PORT}/webui/config"
echo "Log: ${LOG_FILE}"

exec bash omni_flow/deploy/launch/start.sh \
  --graph-config "${SCRIPT_DIR}/graph.py" \
  --resource-config "${RESOURCE_CONFIG:-${SCRIPT_DIR}/resource.yaml}" \
  --config-path "${SCRIPT_DIR}/config.yaml" \
  --resource-group personaplex_group \
  --redis-host "${REDIS_HOST:-127.0.0.1}" \
  --redis-port "${REDIS_PORT:-6379}" \
  --foreground \
  "$@" >"${LOG_FILE}" 2>&1
