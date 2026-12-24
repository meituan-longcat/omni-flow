#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

IMAGE="${1:-${IMAGE_URL:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/omni-flow3/omni_flow/examples/qwen3_vl/demo.jpeg}}"
PROMPT="${PROMPT:-请简短描述图片中的内容。}"
URL="${URL:-http://127.0.0.1:8181/v1/chat/completions}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
TIMEOUT="${TIMEOUT:-300}"

exec python3 "${SCRIPT_DIR}/request.py" \
  --url "${URL}" \
  --image "${IMAGE}" \
  --prompt "${PROMPT}" \
  --max-new-tokens "${MAX_NEW_TOKENS}" \
  --timeout "${TIMEOUT}" \
  --require-output
