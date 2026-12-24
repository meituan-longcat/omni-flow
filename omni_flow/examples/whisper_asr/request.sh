#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
AUDIO="${1:-${PROJECT_ROOT}/omni_flow/examples/longcat_next/assets/aud_qa.wav}"
LANGUAGE="${2:-${OMNI_FLOW_ASR_LANGUAGE:-en}}"
exec bash "${SCRIPT_DIR}/../tools/request_transcription.sh" whisper-asr-chat "${AUDIO}" "${LANGUAGE}"
