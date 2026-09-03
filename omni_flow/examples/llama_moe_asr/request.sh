#!/bin/bash
# 测试 LlamaMoE-ASR HTTP 接口
# 用法: bash request.sh /path/to/test.wav

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROTOCOL_VALIDATOR="${SCRIPT_DIR}/../tools/asr_stream_protocol.py"

AUDIO_PATH="${1:?usage: bash request.sh /path/to/test.wav}"
HOST="${OMNI_FLOW_ENTRY_HOST:-127.0.0.1}"
PORT="${OMNI_FLOW_ENTRY_PORT:-8181}"

if [ ! -f "${AUDIO_PATH}" ]; then
  echo "audio file not found: ${AUDIO_PATH}" >&2
  exit 1
fi

# 直接传 file:// 让 audio_encoder 内部加载;
# 也可改成 data:audio/wav;base64,XXX 在 body 中嵌入。
SESSION_ID="asr-test-$(date +%s)"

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
          {"type": "audio_url", "audio_url": {"url": "file://${AUDIO_PATH}"}}
        ]}
      ],
      "sampling_params": {
        "temperature": 0.0,
        "max_new_tokens": 512,
        "top_p": 1.0,
        "top_k": 1,
        "repetition_penalty": 1.0,
        "stop_token_ids": [2],
        "skip_special_tokens": true
      },
      "input_extra_infos": {}
    }
  }
}
EOF
