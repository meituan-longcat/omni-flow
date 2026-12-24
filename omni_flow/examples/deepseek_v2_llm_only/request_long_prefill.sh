#!/bin/bash
# 长 prefill 压测：构造一个很长的 prompt（默认约数千~上万 token），让 prefill 前向
# 足够长，从而在日志里观测到「逐层发布与前向计算重叠」——后台 worker 的
# wait_kv_layer 真正逐层阻塞、随 set_kv_buffer 逐层推进，而不是一次性 27/27 瞬间完成。
#
# 用法：
#   bash omni_flow/examples/deepseek_v2_llm_only/request_long_prefill.sh [REPEAT]
#   REPEAT 控制重复次数（默认 200，约 1.2万+ token）；调大可逼近/超过 32k。
#
# 观测（发完后看服务日志 omni_flow*.log）：
#   [kv-publish] enqueue prefill ... layer_gen=N        # forward 开始入队
#   [kv-publish-worker] done ... published=27/27         # 逐层发完（无 cancelled 即正常）
#   长 prefill 下 worker elapsed_ms 会明显 > 短请求，且与前向时间重叠。
#
# 注意（chunked prefill）：server 端 chunked_prefill_size 默认 512。若 prompt 超过它，
# prefill 会被切成多个 chunk，每个 chunk 是一次独立 forward、各自 reset 逐层 generation。
# 逐层信号只在**单个 chunk 内**成立；跨 chunk 时 worker 会因 generation 翻篇而放弃剩余
# 逐层发布，由 forward 完成后的 finalize 同步兜底（正确性不受影响，但逐层 overlap 只覆盖
# 首个 chunk）。要观测**整段**长 prefill 的逐层 overlap，可把 server 的
# --chunked-prefill-size 调大到覆盖整个 prompt（或用不触发 chunk 的长度）。

set -u
URL="http://127.0.0.1:8181/v1/chat/completions"
SESSION_ID="long-prefill-$(date +%s)"
REPEAT="${1:-200}"

# 基础段落（约 60 token），重复 REPEAT 次拼成长 prompt。
BLOCK="In the year 2150, climate disasters had reshaped the world. Most paper books were gone, destroyed by floods and fires, as digital screens took over. In the ruins of an old city, a hidden library remained, guarded by Professor Elias, who refused to let knowledge die. "

LONG_MESSAGE=""
for _ in $(seq 1 "$REPEAT"); do
  LONG_MESSAGE="${LONG_MESSAGE}${BLOCK}"
done
LONG_MESSAGE="${LONG_MESSAGE}Summarize the passage above in one sentence."

echo "REPEAT=${REPEAT}  approx_chars=${#LONG_MESSAGE}  (~$(( ${#LONG_MESSAGE} / 4 )) tokens)"

# Round 0：长 prefill，只出 1 个 token（专注 prefill 阶段）。
python3 omni_flow/examples/tools/openai_chat_client.py --url "$URL" <<EOF | head -c 400
{
  "name": "send_request",
  "meta": { "session_id": "$SESSION_ID" },
  "input_params": {
    "input_request": {
        "messages": [ {"role": "user", "content": "$LONG_MESSAGE"} ],
        "raw_text": true,
        "sampling_params": {
            "max_new_tokens": 1,
            "temperature": 0,
            "top_k": 1,
            "ignore_eos": true
        }
    }
  }
}
EOF
echo
echo "=== round0 (long prefill) sent ==="

# Round 1：同 session 追加一小段，复用 round0 的长 KV prefix（触发发布→预取链路）。
FOLLOWUP="${LONG_MESSAGE} Now list three reasons paper books still matter."
curl -sS -X POST "$URL" \
  -H "Content-Type: application/json" \
  -d @- <<EOF | head -c 400
{
  "name": "send_request",
  "meta": { "session_id": "$SESSION_ID" },
  "input_params": {
    "input_request": {
        "messages": [ {"role": "user", "content": "$FOLLOWUP"} ],
        "raw_text": true,
        "sampling_params": {
            "max_new_tokens": 64,
            "temperature": 0,
            "top_k": 1,
            "ignore_eos": true
        }
    }
  }
}
EOF
echo
echo "=== round1 (prefix reuse) sent ==="
