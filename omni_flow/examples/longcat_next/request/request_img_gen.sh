#!/bin/bash
# 图像生成（Image Gen）smoke：文字 prompt → 生成图像。
#
# 目标 prompt（chat_template 渲染后）：
#   <longcat_user>A photorealistic young East Asian woman standing on a beach, holding a blackboard in both hands.
#   The blackboard displays the exact handwritten text: "LongCat-Next". Gentle sea breeze, natural sunlight,
#   soft waves and shoreline in the background, casual summer clothing, realistic skin texture,
#   sharp focus, coastal atmosphere.
#   <longcat_assistant><longcat_img_token_size>18 18</longcat_img_token_size><longcat_img_start>
#


set -e

PORT="${PORT:-8181}"
SESSION_ID="${SESSION_ID:-imggen-$(date +%s%N)}"

PROMPT="${PROMPT:->A photorealistic young East Asian woman standing on a beach, holding a blackboard in both hands.The blackboard displays the exact handwritten text: \"LongCat-Next\". Gentle sea breeze, natural sunlight, soft waves and shoreline in the background, casual summer clothing, realistic skin texture, sharp focus, coastal atmosphere.<longcat_img_start>}"

# 对 PROMPT 里的双引号做 JSON 转义，避免破坏 JSON 结构
PROMPT_JSON=$(printf '%s' "${PROMPT}" | sed 's/\\/\\\\/g; s/"/\\"/g')

curl -sN -X POST "http://127.0.0.1:${PORT}/request" \
  -H "Content-Type: application/json" \
  -d "$(cat <<EOF
{
  "name": "send_request",
  "meta": { "session_id": "${SESSION_ID}" },
  "input_params": {
    "input_request": {
      "messages": [
        {
          "role": "user",
          "content": "${PROMPT_JSON}"
        }
      ],
      "sampling_params": {
        "max_new_tokens": 324,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1
      },
      "input_extra_infos": {
        "gen_image": true,
        "token_w": 18,
        "token_h": 18,
        "cfg_scale": 1.8,
        "multi_sampling_params": {
          "temperature": 0.5,
          "top_p": 0.75,
          "top_k": 1024,
          "repetition_penalty": 1.0
        }
      }
    }
  },
  "timeout": 600
}
EOF
)"
echo
