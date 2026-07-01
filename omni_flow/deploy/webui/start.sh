#!/usr/bin/env bash
# Start omni-flow webui (FastAPI + custom HTML/JS UI).
#
# Env:
#   OMNI_BACKEND_URL   default http://127.0.0.1:8181
#   OMNI_WEBUI_HOST    default 0.0.0.0
#   OMNI_WEBUI_PORT    default 7860

set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
HOST="${OMNI_WEBUI_HOST:-0.0.0.0}"
PORT="${OMNI_WEBUI_PORT:-7860}"
PY="${PYTHON:-python3}"

cd "$HERE/../../.."  # repo root, so `omni_flow.deploy.webui.server` is importable

exec "$PY" -m uvicorn omni_flow.deploy.webui.server:app \
    --host "$HOST" \
    --port "$PORT" \
    --log-level info
