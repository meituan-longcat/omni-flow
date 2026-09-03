#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

IMAGE="${1:-${IMAGE_URL:-${SCRIPT_DIR}/demo.jpeg}}"
PROMPT="${PROMPT:-请简短描述图片中的内容。}"
URL="${URL:-http://127.0.0.1:8181/request}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
TIMEOUT="${TIMEOUT:-300}"

exec python3 "${SCRIPT_DIR}/request.py" \
  --url "${URL}" \
  --image "${IMAGE}" \
  --prompt "${PROMPT}" \
  --max-new-tokens "${MAX_NEW_TOKENS}" \
  --timeout "${TIMEOUT}" \
  --require-output
