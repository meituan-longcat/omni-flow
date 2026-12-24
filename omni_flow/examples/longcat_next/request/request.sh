#!/bin/bash
# LongcatNext smoke test：纯文本请求，验证 entry → llm 拓扑跑通。
#
# 用法：
#   bash omni_flow/examples/longcat_next/request.sh
#   SESSION_ID=my-session bash omni_flow/examples/longcat_next/request.sh

set -e

python3 omni_flow/examples/tools/openai_chat_client.py \
  --url "${OMNI_CI_SERVICE_ENDPOINT:-http://127.0.0.1:8181/v1/chat/completions}" <<EOF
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
echo
