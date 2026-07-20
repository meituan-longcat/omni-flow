#!/bin/bash
# LongcatNext smoke test：纯文本请求，验证 entry → llm 拓扑跑通。
#
# 用法：
#   bash omni_flow/examples/longcat_next/request.sh
#   SESSION_ID=my-session bash omni_flow/examples/longcat_next/request.sh

set -e

curl -sN -X POST http://127.0.0.1:8181/request \
  -H "Content-Type: application/json" \
  -d "$(cat <<EOF
{
  "name": "send_request",
  "meta": { "session_id": "${SESSION_ID:-text-$(date +%s%N)}" },
  "input_params": {
    "input_request": {
      "messages": [
        {
          "role": "user",
          "content": [
            {"type": "text", "text": "你是什么模型"}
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
