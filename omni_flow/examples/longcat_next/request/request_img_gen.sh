#!/bin/bash
# 图像生成（Image Gen）：文字 prompt → 生成图像。
# 默认按 OMNI_STRESS_REQUEST_ID 从 CI 固定 prompt 目录中选择一条；显式
# 设置 PROMPT 时仍可覆盖。提交给模型前统一追加 <longcat_img_start>。


set -euo pipefail

PORT="${PORT:-8181}"
SESSION_ID="${SESSION_ID:-imggen-$(date +%s%N)}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROMPT_CATALOG="${LONGCAT_NEXT_IMAGE_PROMPT_CATALOG:-${SCRIPT_DIR}/../ci/cases/image_generation_prompts.txt}"
REQUEST_ID="${OMNI_STRESS_REQUEST_ID:-0}"
if [[ ! "${REQUEST_ID}" =~ ^[0-9]+$ ]]; then
  echo "OMNI_STRESS_REQUEST_ID must be a non-negative integer" >&2
  exit 2
fi
# Keep each sample stable across C8 scheduling changes while retaining a
# distinct random stream per catalog entry. Callers can still override it.
SAMPLING_SEED="${LONGCAT_NEXT_SAMPLING_SEED:-$((424242 + REQUEST_ID))}"
if [[ ! "${SAMPLING_SEED}" =~ ^[0-9]+$ ]]; then
  echo "LONGCAT_NEXT_SAMPLING_SEED must be a non-negative integer" >&2
  exit 2
fi

if [ -z "${PROMPT:-}" ]; then
  if [ ! -f "${PROMPT_CATALOG}" ]; then
    echo "image prompt catalog is missing: ${PROMPT_CATALOG}" >&2
    exit 2
  fi
  PROMPT_COUNT="$(awk 'NF {count++} END {print count+0}' "${PROMPT_CATALOG}")"
  if [ "${PROMPT_COUNT}" -lt 1 ]; then
    echo "image prompt catalog is empty: ${PROMPT_CATALOG}" >&2
    exit 2
  fi
  PROMPT_INDEX="$((REQUEST_ID % PROMPT_COUNT + 1))"
  REFERENCE_PROMPT="$(awk -v target="${PROMPT_INDEX}" 'NF {seen++; if (seen == target) {print; exit}}' "${PROMPT_CATALOG}")"
else
  REFERENCE_PROMPT="${PROMPT%<longcat_img_start>}"
fi
PROMPT="${REFERENCE_PROMPT}<longcat_img_start>"

# 对 PROMPT 里的双引号做 JSON 转义，避免破坏 JSON 结构
PROMPT_JSON=$(printf '%s' "${PROMPT}" | sed 's/\\/\\\\/g; s/"/\\"/g')

PAYLOAD_FILE="$(mktemp /tmp/longcat_imggen_XXXXXX.json)"
trap 'rm -f -- "${PAYLOAD_FILE}"' EXIT
cat >"${PAYLOAD_FILE}" <<EOF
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
        "top_k": 1,
        "sampling_seed": ${SAMPLING_SEED}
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

CLIENT_ARGS=(
  --url "${OMNI_CI_SERVICE_ENDPOINT:-http://127.0.0.1:${PORT}/v1/chat/completions}"
  --payload "${PAYLOAD_FILE}"
  --media-kind image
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
python3 "${SCRIPT_DIR}/media_client.py" "${CLIENT_ARGS[@]}"
if [ -n "${OUTPUT_MEDIA:-}" ]; then
  PROMPT_RECORD="${PROMPT_RECORD:-$(dirname "${OUTPUT_MEDIA}")/prompt.txt}"
  printf '%s\n' "${REFERENCE_PROMPT}" >"${PROMPT_RECORD}"
fi
