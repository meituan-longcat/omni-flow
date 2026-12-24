#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:?model is required}"
AUDIO_INPUT="${2:?audio path is required}"
LANGUAGE="${3:-}"
HOST="${OMNI_FLOW_ENTRY_HOST:-127.0.0.1}"
PORT="${OMNI_FLOW_ENTRY_PORT:-8181}"

case "${AUDIO_INPUT}" in
  file://*) AUDIO_INPUT="${AUDIO_INPUT#file://}" ;;
  http://*|https://*|data:*)
    echo "Audio Transcriptions uploads require a local audio file" >&2
    exit 2
    ;;
esac
if [[ ! -f "${AUDIO_INPUT}" ]]; then
  echo "audio file not found: ${AUDIO_INPUT}" >&2
  exit 1
fi

args=(
  --fail-with-body --silent --show-error
  -X POST "http://${HOST}:${PORT}/v1/audio/transcriptions"
  -F "file=@${AUDIO_INPUT}"
  -F "model=${MODEL}"
  -F "response_format=json"
  -F "temperature=${OMNI_FLOW_ASR_TEMPERATURE:-0}"
)
if [[ -n "${LANGUAGE}" && "${LANGUAGE,,}" != "auto" ]]; then
  args+=(-F "language=${LANGUAGE}")
fi
curl "${args[@]}"
printf '\n'
