#!/bin/bash
# Smoke test for the Qwen3-ASR HTTP endpoint.
# Usage: bash request.sh [audio-path-or-url] [language]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
DEFAULT_AUDIO="${PROJECT_ROOT}/omni_flow/examples/longcat_next/assets/aud_qa.wav"
PROTOCOL_VALIDATOR="${SCRIPT_DIR}/../tools/asr_stream_protocol.py"

AUDIO_INPUT="${1:-${DEFAULT_AUDIO}}"
LANGUAGE="${2:-${OMNI_FLOW_ASR_LANGUAGE:-en}}"
HOST="${OMNI_FLOW_ENTRY_HOST:-127.0.0.1}"
PORT="${OMNI_FLOW_ENTRY_PORT:-8181}"
MAX_NEW_TOKENS="${OMNI_FLOW_ASR_MAX_NEW_TOKENS:-256}"

case "${AUDIO_INPUT}" in
  file://*|http://*|https://*|data:*)
    AUDIO_URL="${AUDIO_INPUT}"
    ;;
  *)
    if [ ! -f "${AUDIO_INPUT}" ]; then
      echo "audio file not found: ${AUDIO_INPUT}" >&2
      exit 1
    fi
    AUDIO_PATH="$(cd "$(dirname "${AUDIO_INPUT}")" && pwd)/$(basename "${AUDIO_INPUT}")"
    AUDIO_URL="file://${AUDIO_PATH}"
    ;;
esac

SESSION_ID="qwen3-asr-test-$(date +%s)-$$"

curl --fail-with-body --no-buffer --silent --show-error \
  -X POST "http://${HOST}:${PORT}/request" \
  -H 'Content-Type: application/json' \
  -d @- <<EOF | "${OMNI_CI_PYTHON:-python3}" "${PROTOCOL_VALIDATOR}"
{
  "name": "send_request",
  "meta": {"session_id": "${SESSION_ID}"},
  "input_params": {
    "input_request": {
      "messages": [
        {"role": "user", "content": [
          {"type": "audio_url", "audio_url": {"url": "${AUDIO_URL}"}}
        ]}
      ],
      "language": "${LANGUAGE}",
      "sampling_params": {
        "temperature": 0.01,
        "max_new_tokens": ${MAX_NEW_TOKENS},
        "top_p": 1.0,
        "top_k": 1,
        "repetition_penalty": 1.0,
        "skip_special_tokens": true
      },
      "input_extra_infos": {}
    }
  }
}
EOF
