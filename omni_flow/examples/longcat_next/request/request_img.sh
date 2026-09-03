#!/bin/bash
# 图像理解 smoke：图 + 文 → 文。
#
# 走 OpenAI messages 协议（新分支 PreprocessMixin._parse_request 期望格式）：
# content 是 list[{type, ...}]，图像项 {"type":"image_url","image_url":{"url":"..."}}。
#
# 这里 url 直接传**绝对路径**而不是 base64 data URI——base64 大图展开会让
# JSON 过长（curl -d "$(...)" 走命令行参数有 ~2MB 上限，base64 后几百 KB
# 的图就超了）。LongcatNextVisionRole._decode_image 支持 /abs/path 和
# file:///abs/path 两种形式，会直接 PIL.Image.open 路径。
#
# sglang chat_template 渲染时按 messages.content 顺序插入 longcat
# image_pad_token_id (131108) 占位序列；PreprocessMixin._split_prompt_ids_into_runs
# 按此 id 切出 image run，把 image_url 的 url payload 透传到 vision_role.encode。

set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMG_PATH="${IMG_PATH:-${_SCRIPT_DIR}/../assets/image_test.png}"

if [ ! -f "${IMG_PATH}" ]; then
    echo "[request_img.sh] image not found: ${IMG_PATH}" >&2
    echo "[request_img.sh] export IMG_PATH=/path/to/your/image.{png,jpg} 再跑" >&2
    exit 1
fi

PROMPT="${PROMPT:-识别一下里面出现的所有文字}"

TMPFILE=$(mktemp /tmp/request_img_XXXXXX.json)
trap 'rm -f "${TMPFILE}"' EXIT

cat > "${TMPFILE}" <<EOF
{
  "name": "send_request",
  "meta": { "session_id": "${SESSION_ID:-img-$(date +%s%N)}" },
  "input_params": {
    "input_request": {
      "messages": [
        {
          "role": "user",
          "content": [
            {"type": "text", "text": "${PROMPT}"},
            {"type": "image_url", "image_url": {"url": "${IMG_PATH}"}}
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

curl --fail-with-body --no-buffer --silent --show-error \
  -X POST http://127.0.0.1:8181/request \
  -H "Content-Type: application/json" \
  --data-binary @"${TMPFILE}" | \
  python3 "${_SCRIPT_DIR}/../../tools/omniflow_stream_protocol.py"
echo
