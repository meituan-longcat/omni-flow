#!/bin/bash
# 音频理解 smoke：音频 + 文 → 文。
#
# 走 OpenAI messages 协议（新分支 PreprocessMixin._parse_request 期望格式）：
# 音频项约定 type 为 "audio_url" / "input_audio" / "audio" 之一，url 子字段
# 支持几种载荷形式（LongcatNextAudioRole._resolve_audio_to_path 支持）：
#   - 直接路径: "/abs/path/x.wav" 或 "file:///abs/path/x.wav"
#   - 旧版 OmniMMProcessor JSON: '{"path":"/abs/path/x.wav"}'
#   - "data:audio/wav;base64,..." (写到 /tmp 临时文件)
#   - "http(s)://..." (下载到 /tmp 临时文件)
#
# 默认走"直接路径"形式（最简单），跟旧分支 request_aud.sh 同款的测试音频。

set -e

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AUDIO_PATH="${AUDIO_PATH:-${_SCRIPT_DIR}/../assets/aud_qa.wav}"

if [ ! -f "${AUDIO_PATH}" ]; then
    echo "[request_aud.sh] audio not found: ${AUDIO_PATH}" >&2
    echo "[request_aud.sh] export AUDIO_PATH=/path/to/your/audio.wav 再跑" >&2
    exit 1
fi

# PROMPT="${PROMPT:-将语音转录为文本。}"

python3 "${_SCRIPT_DIR}/../../tools/openai_chat_client.py" \
  --url "${OMNI_CI_SERVICE_ENDPOINT:-http://127.0.0.1:8181/v1/chat/completions}" <<EOF
{
  "name": "send_request",
  "meta": { "session_id": "${SESSION_ID:-aud-$(date +%s%N)}" },
  "input_params": {
    "input_request": {
      "messages": [
        {
          "role": "user",
          "content": [
            {"type": "audio_url", "audio_url": {"url": "${AUDIO_PATH}"}}
          ]
        }
      ],
      "sampling_params": {
        "max_new_tokens": 128,
        "temperature": 0.0,
        "top_p": 1,
        "top_k": 1
      }
    }
  },
  "timeout": 600
}
EOF
echo
