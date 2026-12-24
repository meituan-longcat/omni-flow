#!/bin/bash
# 同 session 并发发起两个 graph_call,验证 register 阻塞机制(GC_QUEUE_BLOCKED 日志).
# 服务启动后(参考 start.sh)直接执行: bash request_concurrent.sh

SESSION_ID="${SESSION_ID:-concurrent-test}"

python3 omni_flow/examples/tools/openai_chat_client.py \
  --url http://127.0.0.1:8181/v1/chat/completions <<EOF &
{
  "name": "send_request",
  "meta": {
    "session_id": "${SESSION_ID}"
  },
  "input_params": {
    "input_request": {
        "messages": [
            {"role": "user", "content": "introduce yourself:"}
        ],
        "raw_text": true,
        "sampling_params": {
            "max_new_tokens": 16
        }
    }
  }
}
EOF

# 让两个请求紧挨着发出,确保第二个发出时第一个尚未结束
sleep 0.05

python3 omni_flow/examples/tools/openai_chat_client.py \
  --url http://127.0.0.1:8181/v1/chat/completions <<EOF &
{
  "name": "send_request",
  "meta": {
    "session_id": "${SESSION_ID}"
  },
  "input_params": {
    "input_request": {
        "messages": [
            {"role": "user", "content": ".\n what is 2+2:"}
        ],
        "raw_text": true,
        "sampling_params": {
            "max_new_tokens": 16
        }
    }
  }
}
EOF

wait
echo ""
echo "concurrent done. session_id=${SESSION_ID}"
echo "查看排队日志: grep 'GC_QUEUE_' /tmp/omni-flow/user-\$(id -u)/roles/entry_replica*_rank*.log | tail"
