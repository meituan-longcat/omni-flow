#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
usage: start_service.sh --runtime <omni-flow|sglang|sglang-omni|vllm-omni> \
  [--model <checkpoint-or-HF-id>] [--example <example-name>] \
  [--served-model <id>] \
  [--host <host>] [--port <port>] [-- extra launcher arguments]

For OmniFlow, --example is also required and names an omni_flow/examples
directory such as qwen3_vl. Its --model is optional: when omitted, the selected
example's start.sh uses its own default model path. SGLang, SGLang-Omni and
vLLM-Omni require --model.

Use start_service.sh --list-models to list OmniFlow examples with start.sh.
EOF
}

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "${SCRIPT_DIR}/../../.." && pwd)

if [[ "${1:-}" == "--list-models" ]]; then
  find "${REPO_ROOT}/omni_flow/examples" -mindepth 2 -maxdepth 2 \
    -type f -name start.sh -printf '%h\n' | sed 's#.*/##' | sort
  exit 0
fi

RUNTIME=
MODEL=
EXAMPLE=
SERVED_MODEL=
HOST=0.0.0.0
PORT=
EXTRA=()
while (( $# > 0 )); do
  case "$1" in
    --runtime) RUNTIME=${2:?}; shift 2 ;;
    --model) MODEL=${2:?}; shift 2 ;;
    --example) EXAMPLE=${2:?}; shift 2 ;;
    --served-model) SERVED_MODEL=${2:?}; shift 2 ;;
    --host) HOST=${2:?}; shift 2 ;;
    --port) PORT=${2:?}; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "${RUNTIME}" ]]; then
  usage
  exit 2
fi
if [[ ! "${RUNTIME}" =~ ^(omni-flow|sglang|sglang-omni|vllm-omni)$ ]]; then
  echo "unsupported runtime: ${RUNTIME}" >&2
  exit 2
fi
if [[ -n "${MODEL}" && -z "${SERVED_MODEL}" ]]; then
  SERVED_MODEL=${MODEL%/}
  SERVED_MODEL=${SERVED_MODEL##*/}
fi

case "${RUNTIME}" in
  omni-flow)
    if [[ -z "${EXAMPLE}" ]]; then
      echo "--example is required for OmniFlow" >&2
      exit 2
    fi
    PORT=${PORT:-8181}
    START_SCRIPT="${REPO_ROOT}/omni_flow/examples/${EXAMPLE}/start.sh"
    if [[ ! -f "${START_SCRIPT}" ]]; then
      echo "OmniFlow example has no start.sh: ${START_SCRIPT}" >&2
      exit 2
    fi
    echo "[start] runtime=omni-flow example=${EXAMPLE} model=${MODEL:-start.sh default} port=${PORT}"
    echo "[benchmark] --backend openai --url http://127.0.0.1:${PORT}/v1/chat/completions"
    if [[ -n "${MODEL}" ]]; then
      export OMNI_FLOW_MODEL_ROOT="${MODEL}"
    fi
    export HOST PORT
    cd "${REPO_ROOT}"
    exec bash "${START_SCRIPT}" "${EXTRA[@]}"
    ;;
  sglang)
    if [[ -z "${MODEL}" ]]; then
      echo "--model is required for SGLang" >&2
      exit 2
    fi
    PORT=${PORT:-30000}
    echo "[start] runtime=sglang model=${MODEL} port=${PORT}"
    echo "[benchmark] --backend openai --served-model ${SERVED_MODEL} --url http://127.0.0.1:${PORT}/v1/chat/completions"
    exec python3 -m sglang.launch_server --model-path "${MODEL}" \
      --served-model-name "${SERVED_MODEL}" --host "${HOST}" --port "${PORT}" \
      "${EXTRA[@]}"
    ;;
  sglang-omni)
    if [[ -z "${MODEL}" ]]; then
      echo "--model is required for SGLang-Omni" >&2
      exit 2
    fi
    PORT=${PORT:-8000}
    echo "[start] runtime=sglang-omni model=${MODEL} port=${PORT}"
    echo "[benchmark] --backend openai --served-model ${SERVED_MODEL} --url http://127.0.0.1:${PORT}/v1/chat/completions"
    exec sgl-omni serve --model-path "${MODEL}" --model-name "${SERVED_MODEL}" \
      --host "${HOST}" --port "${PORT}" "${EXTRA[@]}"
    ;;
  vllm-omni)
    if [[ -z "${MODEL}" ]]; then
      echo "--model is required for vLLM-Omni" >&2
      exit 2
    fi
    PORT=${PORT:-8091}
    echo "[start] runtime=vllm-omni model=${MODEL} port=${PORT}"
    echo "[benchmark] --backend openai --served-model ${SERVED_MODEL} --url http://127.0.0.1:${PORT}/v1/chat/completions"
    exec vllm serve "${MODEL}" --omni --served-model-name "${SERVED_MODEL}" \
      --host "${HOST}" --port "${PORT}" "${EXTRA[@]}"
    ;;
esac
