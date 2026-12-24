#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${MINICPMO45_ENDPOINT:=http://127.0.0.1:8183/v1/chat/completions}"
: "${GRADIO_HOST:=0.0.0.0}"
: "${GRADIO_PORT:=7862}"
ARGS=(--endpoint "${MINICPMO45_ENDPOINT}" --host "${GRADIO_HOST}" --port "${GRADIO_PORT}")
if [[ -n "${GRADIO_SSL_CERTFILE:-}" && -n "${GRADIO_SSL_KEYFILE:-}" ]]; then
  ARGS+=(--ssl-certfile "${GRADIO_SSL_CERTFILE}" --ssl-keyfile "${GRADIO_SSL_KEYFILE}")
fi
exec python3.12 "${HERE}/gradio_demo.py" "${ARGS[@]}"
