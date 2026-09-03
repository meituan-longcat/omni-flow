#!/bin/bash
# LongCat-Next 复合模态 smoke：同一轮发送图像 + 音频 + 文本，验证两个
# encoder 的输出能够一起进入 LLM。路径由 actor 所在本机直接读取，避免把
# 大型 base64 数据放进 shell 参数。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMG_PATH="${IMG_PATH:-${SCRIPT_DIR}/../assets/image_test.png}"
AUDIO_PATH="${AUDIO_PATH:-${SCRIPT_DIR}/../assets/aud_qa.wav}"
PROMPT="${PROMPT:-请先描述图片中的内容，再转录音频，并分别标注图片和音频的答案。}"
SESSION_ID="${SESSION_ID:-composite-$(date +%s%N)}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"

for media_path in "${IMG_PATH}" "${AUDIO_PATH}"; do
    if [ ! -f "${media_path}" ]; then
        echo "[request_composite.sh] media not found: ${media_path}" >&2
        exit 1
    fi
done

TMPFILE="$(mktemp /tmp/longcat_composite_XXXXXX.json)"
trap 'rm -f -- "${TMPFILE}"' EXIT

SESSION_ID="${SESSION_ID}" IMG_PATH="${IMG_PATH}" AUDIO_PATH="${AUDIO_PATH}" \
PROMPT="${PROMPT}" MAX_NEW_TOKENS="${MAX_NEW_TOKENS}" \
python3 - "${TMPFILE}" <<'PY'
import json
import os
import sys

payload = {
    "name": "send_request",
    "meta": {"session_id": os.environ["SESSION_ID"]},
    "input_params": {
        "input_request": {
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": os.environ["IMG_PATH"]}},
                    {"type": "audio_url", "audio_url": {"url": os.environ["AUDIO_PATH"]}},
                    {"type": "text", "text": os.environ["PROMPT"]},
                ],
            }],
            "sampling_params": {
                "max_new_tokens": int(os.environ["MAX_NEW_TOKENS"]),
                "temperature": 0.0,
                "top_p": 1,
                "top_k": 1,
            },
        }
    },
    "timeout": 900,
}
with open(sys.argv[1], "w", encoding="utf-8") as output:
    json.dump(payload, output, ensure_ascii=False)
PY

curl --fail-with-body --no-buffer --silent --show-error \
    -X POST http://127.0.0.1:8181/request \
    -H "Content-Type: application/json" \
    --data-binary "@${TMPFILE}" | \
    python3 "${SCRIPT_DIR}/../../tools/omniflow_stream_protocol.py"
echo
