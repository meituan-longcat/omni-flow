#!/bin/bash
# LongcatNext 多轮请求测试：同一 session_id 连续发两个请求，服务端复用前轮 KV cache。
# 用于验证 history_input_ids 通道（sample 出口 setdefault → 远端 output_tensors →
# 回写 history_info → patch_req_info 装填下轮 recv_req.input_ids）多轮下 IDS 真值
# 正确传递（若被写坏成 zero，第二轮 prefix 匹配 / decode 会崩或输出乱码）。
#
# 用法：
#   bash omni_flow/examples/longcat_next/request/request_multi_round.sh
#   SESSION_ID=my-session bash omni_flow/examples/longcat_next/request/request_multi_round.sh

set -e

URL="http://127.0.0.1:8181/request"
SESSION_ID="${SESSION_ID:-multi-round-$(date +%s%N)}"

ROUND0_TEXT="给我一个随机素数"
ROUND1_TEXT="总结一下刚才的对话"

echo "===== ROUND 0 (session=$SESSION_ID) ====="
echo "prompt: $ROUND0_TEXT"

curl -sN -X POST "$URL" \
  -H "Content-Type: application/json" \
  -d "$(cat <<EOF
{
  "name": "send_request",
  "meta": { "session_id": "$SESSION_ID" },
  "input_params": {
    "input_request": {
      "messages": [
        {
          "role": "user",
          "content": [
            {"type": "text", "text": "$ROUND0_TEXT"}
          ]
        }
      ],
      "sampling_params": {
        "max_new_tokens": 32,
        "temperature": 0.0
      }
    }
  },
  "timeout": 600
}
EOF
)"
echo
echo

echo "===== ROUND 1 (session=$SESSION_ID) ====="
echo "prompt: $ROUND1_TEXT"

curl -sN -X POST "$URL" \
  -H "Content-Type: application/json" \
  -d "$(cat <<EOF
{
  "name": "send_request",
  "meta": { "session_id": "$SESSION_ID" },
  "input_params": {
    "input_request": {
      "messages": [
        {
          "role": "user",
          "content": [
            {"type": "text", "text": "$ROUND1_TEXT"}
          ]
        }
      ],
      "sampling_params": {
        "max_new_tokens": 128,
        "temperature": 0.0
      }
    }
  },
  "timeout": 600
}
EOF
)"
echo
