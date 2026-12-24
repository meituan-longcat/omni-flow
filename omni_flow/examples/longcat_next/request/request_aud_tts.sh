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

set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPK_PATH="${SPK_PATH:-${_SCRIPT_DIR}/../assets/spk_syn.wav}"
PORT="${PORT:-8181}"
SESSION_ID="${SESSION_ID:-tts-$(date +%s%N)}"
MAX_NEW_TOKENS="${LONGCAT_NEXT_TTS_MAX_NEW_TOKENS:-2048}"
if [[ ! "${MAX_NEW_TOKENS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "LONGCAT_NEXT_TTS_MAX_NEW_TOKENS must be a positive integer" >&2
    exit 2
fi
REQUEST_ID="${OMNI_STRESS_REQUEST_ID:-0}"
if [[ ! "${REQUEST_ID}" =~ ^[0-9]+$ ]]; then
    echo "OMNI_STRESS_REQUEST_ID must be a non-negative integer" >&2
    exit 2
fi
SEED_CATALOG="${LONGCAT_NEXT_TTS_SEED_CATALOG:-${_SCRIPT_DIR}/../ci/cases/tts_sampling_seeds.txt}"
if [ ! -f "${SEED_CATALOG}" ]; then
    echo "TTS seed catalog is missing: ${SEED_CATALOG}" >&2
    exit 2
fi
SEED_COUNT="$(awk 'NF {count++} END {print count+0}' "${SEED_CATALOG}")"
if [ "${SEED_COUNT}" -lt 1 ]; then
    echo "TTS seed catalog is empty: ${SEED_CATALOG}" >&2
    exit 2
fi
SEED_INDEX="$((REQUEST_ID % SEED_COUNT + 1))"
CATALOG_SEED="$(awk -v target="${SEED_INDEX}" 'NF {seen++; if (seen == target) {print; exit}}' "${SEED_CATALOG}")"
SAMPLING_SEED="${LONGCAT_NEXT_TTS_SAMPLING_SEED:-${CATALOG_SEED}}"
if [[ ! "${SAMPLING_SEED}" =~ ^[0-9]+$ ]] \
    || [ "${#SAMPLING_SEED}" -gt 19 ] \
    || { [ "${#SAMPLING_SEED}" -eq 19 ] \
        && [[ "${SAMPLING_SEED}" > "9223372036854775807" ]]; }; then
    echo "TTS sampling seed must be an integer in [0, 2^63): ${SAMPLING_SEED}" >&2
    exit 2
fi
PROMPT_CATALOG="${LONGCAT_NEXT_TTS_PROMPT_CATALOG:-}"
TTS_TEXT="${LONGCAT_NEXT_TTS_TEXT:-明天的meeting在三楼的Conference Room举行。}"
if [ -n "${PROMPT_CATALOG}" ]; then
    if [ ! -f "${PROMPT_CATALOG}" ]; then
        echo "TTS prompt catalog is missing: ${PROMPT_CATALOG}" >&2
        exit 2
    fi
    PROMPT_COUNT="$(awk 'NF {count++} END {print count+0}' "${PROMPT_CATALOG}")"
    if [ "${PROMPT_COUNT}" -lt 1 ]; then
        echo "TTS prompt catalog is empty: ${PROMPT_CATALOG}" >&2
        exit 2
    fi
    PROMPT_INDEX="$((REQUEST_ID % PROMPT_COUNT + 1))"
    TTS_TEXT="$(awk -v target="${PROMPT_INDEX}" 'NF {seen++; if (seen == target) {print; exit}}' "${PROMPT_CATALOG}")"
fi
TTS_TEXT_JSON=$(printf '%s' "${TTS_TEXT}" | sed 's/\\/\\\\/g; s/"/\\"/g')
if [ ! -f "${SPK_PATH}" ]; then
    echo "[request_aud_tts.sh] speaker audio not found: ${SPK_PATH}" >&2
    echo "[request_aud_tts.sh] export SPK_PATH=/path/to/spk_syn.wav 再跑" >&2
    exit 1
fi

PAYLOAD_FILE="$(mktemp /tmp/longcat_tts_XXXXXX.json)"
trap 'rm -f -- "${PAYLOAD_FILE}"' EXIT
cat >"${PAYLOAD_FILE}" <<EOF
{
  "name": "send_request",
  "meta": { "session_id": "${SESSION_ID}" },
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
          "content": "用这个声音合成以下内容：${TTS_TEXT_JSON}<longcat_audiogen_start>"
        }
      ],
      "sampling_params": {
        "max_new_tokens": ${MAX_NEW_TOKENS},
        "temperature": 0.2,
        "top_p": 0.85,
        "top_k": 20,
        "repetition_penalty": 1.1,
        "sampling_seed": ${SAMPLING_SEED}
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

CLIENT_ARGS=(
  --url "${OMNI_CI_SERVICE_ENDPOINT:-http://127.0.0.1:${PORT}/v1/chat/completions}"
  --payload "${PAYLOAD_FILE}"
  --media-kind audio
)
if [ -n "${OUTPUT_MEDIA:-}" ]; then
  CLIENT_ARGS+=(--output-media "${OUTPUT_MEDIA}")
fi
if [ -n "${RESULT_JSON:-}" ]; then
  CLIENT_ARGS+=(--result-json "${RESULT_JSON}")
fi
if [[ -n "${OMNI_FLOW_EXPORT_REQUEST:-}" ]]; then
  CLIENT_ARGS+=(--export-plan "$OMNI_FLOW_EXPORT_REQUEST")
fi
python3 "${_SCRIPT_DIR}/media_client.py" "${CLIENT_ARGS[@]}"
if [ -n "${OUTPUT_MEDIA:-}" ] && [ -n "${PROMPT_CATALOG}" ]; then
  PROMPT_RECORD="${LONGCAT_NEXT_TTS_PROMPT_RECORD:-$(dirname "${OUTPUT_MEDIA}")/prompt.txt}"
  printf '%s\n' "${TTS_TEXT}" >"${PROMPT_RECORD}"
fi
