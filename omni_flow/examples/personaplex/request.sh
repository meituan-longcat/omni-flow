#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

ARGS=(
  --url "${URL:-ws://127.0.0.1:${OMNI_FLOW_ENTRY_PORT:-8181}/v1/realtime}"
  --output "${OUTPUT_WAV:-personaplex_reply.wav}"
  --persona "${PERSONA:-You are a helpful, natural spoken-dialogue assistant.}"
  --voice "${VOICE:-NATF2.pt}"
  --tail-seconds "${TAIL_SECONDS:-5}"
)

if [[ -n "${INPUT_WAV:-}" ]]; then
  ARGS+=(--input "${INPUT_WAV}")
elif [[ -n "${1:-}" && "${1}" != -* ]]; then
  ARGS+=(--input "$1")
  shift
fi

exec python3 "${SCRIPT_DIR}/request.py" "${ARGS[@]}" "$@"
