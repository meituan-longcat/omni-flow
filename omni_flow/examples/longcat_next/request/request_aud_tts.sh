#!/bin/bash
# 音频合成（TTS）smoke：参考音频 + 文字 → 合成音频。
#
# 目标 prompt（chat_template 渲染后）：
#   <longcat_system>Replicate the voice in the audio clip to formulate an answer.
#       <longcat_audio_start><longcat_audio_end>
#   <longcat_user>用这个声音合成以下内容：明天的meeting在三楼的Conference Room举行。
#   <longcat_assistant><longcat_audiogen_start>
#
# 构造原理
# --------
# 1. system 消息用 content list，包含文字 + audio_url chunk：
#    - _process_messages_via_sglang 把 audio_url 提取到 audio_data[0]，
#      供 audio_encoder 编码参考音色
#    - normalize_messages_for_chat_template 把 audio_url chunk 替换成
#      <longcat_audio_start><longcat_audio_end> marker 字符串
#    - chat_template 渲染 system: <longcat_system> + content 字符串
#
# 2. user 消息用纯字符串，末尾追加 <longcat_audiogen_start>：
#    - chat_tmp.jinja 检测到最后一条 user 消息 content 以 <longcat_audiogen_start>
#      结尾，将其移到 <longcat_assistant> 之后（generation prompt 特殊处理）
#    - 最终渲染：<longcat_user>...<longcat_assistant><longcat_audiogen_start>
#
# 环境变量
# --------
#   SPK_PATH        : 参考音色 wav 文件路径（default: nmm_ensemble example spk_syn.wav）
#   SESSION_ID      : 会话 ID（default: tts-<timestamp>）
#   PORT            : 服务端口（default: 8181）
#
# 调试 prompt
# -----------
#   export OMNI_FLOW_LOG_GENERATE_PROMPT=1  # 在 llm 进程日志里打印实际 prompt 文本

set -e

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPK_PATH="${SPK_PATH:-${_SCRIPT_DIR}/../assets/spk_syn.wav}"
PORT="${PORT:-8181}"
if [ ! -f "${SPK_PATH}" ]; then
    echo "[request_aud_tts.sh] speaker audio not found: ${SPK_PATH}" >&2
    echo "[request_aud_tts.sh] export SPK_PATH=/path/to/spk_syn.wav 再跑" >&2
    exit 1
fi

curl -sN -X POST "http://127.0.0.1:${PORT}/request" \
  -H "Content-Type: application/json" \
  -d "$(cat <<EOF
{
  "name": "send_request",
  "meta": { "session_id": "${SESSION_ID:-tts-$(date +%s%N)}" },
  "input_params": {
    "input_request": {
      "messages": [
        {
          "role": "system",
          "content": [
            {
              "type": "text",
              "text": "Replicate the voice in the audio clip to formulate an answer."
            },
            {
              "type": "audio_url",
              "audio_url": { "url": "${SPK_PATH}" }
            }
          ]
        },
        {
          "role": "user",
          "content": "用这个声音合成以下内容：明天的meeting在三楼的Conference Room举行。<longcat_audiogen_start>"
        }
      ],
      "sampling_params": {
        "max_new_tokens": 512,
        "temperature": 0.2,
        "top_p": 0.85,
        "top_k": 20,
        "repetition_penalty": 1.1
      },
      "input_extra_infos": {
        "gen_audio": true,
        "delay": 0,
        "multi_sampling_params": {
          "temperature": 0.5,
          "top_p": 0.85,
          "top_k": 5,
          "repetition_penalty": 1.3
        }
      }
    }
  },
  "timeout": 600
}
EOF
)"
echo
