#!/usr/bin/env bash
# Start omni-flow webui (FastAPI + custom HTML/JS UI).
#
# Env:
#   OMNI_BACKEND_URL   default http://127.0.0.1:8181
#   OMNI_WEBUI_HOST    default 0.0.0.0
#   OMNI_WEBUI_PORT    default 7860
#   OMNI_WEBUI_PROXY_ALLOWED_HOSTS  comma-separated allowed hosts/host:port/CIDR/*.suffix
#                                   (default: 127.0.0.1,localhost,::1 + OMNI_BACKEND_URL host)
#   OMNI_WEBUI_ENTRY_ALLOWED_HOSTS  optional narrower allowlist for POST/PUT /api/entry
#   OMNI_WEBUI_ALLOW_ENTRY_SWITCH   default 1; set to 0 to pin Entry URL at runtime
#   OMNI_WEBUI_AUTH_TOKEN           optional bearer/header token for shared deployments
#   OMNI_WEBUI_ENABLE_GRADIO  set to 1 for the optional /gradio fallback
#   LOG_FILE           default omni_flow/deploy/webui/omni_flow_webui.log
#   PID_FILE           default omni_flow/deploy/webui/omni_flow_webui.pid
#   OMNI_WEBUI_ARTIFACT_ROOTS      path-separated decoder output roots;
#                                  example */output directories are automatic

set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
HOST="${OMNI_WEBUI_HOST:-0.0.0.0}"
PORT="${OMNI_WEBUI_PORT:-7860}"
PY="${PYTHON:-python3}"
LOG_FILE="${LOG_FILE:-${HERE}/omni_flow_webui.log}"
PID_FILE="${PID_FILE:-${HERE}/omni_flow_webui.pid}"

cd "$HERE/../../.."  # repo root, so `omni_flow.deploy.webui.server` is importable

if ! "$PY" -c 'import websockets' >/dev/null 2>&1; then
    echo "WebUI realtime requires the declared 'websockets' dependency." >&2
    echo "Install project dependencies with: $PY -m pip install -e ." >&2
    exit 2
fi

process_exists() {
    local pid="$1"
    [[ -n "${pid}" ]] && ps -p "${pid}" -o pid= >/dev/null 2>&1
}

stop_webui_process() {
    local pid="$1"
    if ! kill "${pid}" 2>/dev/null; then
        echo "Cannot stop WebUI PID ${pid}; it may belong to another user" >&2
        return 1
    fi
    for _attempt in $(seq 1 50); do
        if ! process_exists "${pid}"; then
            return 0
        fi
        sleep 0.1
    done
    echo "WebUI PID ${pid} did not stop" >&2
    return 1
}

running_pid=""
if [[ -f "${PID_FILE}" ]]; then
    running_pid="$(tr -dc '0-9' < "${PID_FILE}")"
    running_cmd=""
    if [[ -n "${running_pid}" ]]; then
        running_cmd="$(ps -p "${running_pid}" -o args= 2>/dev/null || true)"
    fi
    if [[ -z "${running_pid}" ]] \
        || ! process_exists "${running_pid}" \
        || [[ "${running_cmd}" != *"uvicorn omni_flow.deploy.webui.server:app"* ]]; then
        rm -f "${PID_FILE}"
        running_pid=""
    fi
fi

if [[ -z "${running_pid}" ]]; then
    running_pid="$(pgrep -f "uvicorn omni_flow.deploy.webui.server:app.*--port ${PORT}([[:space:]]|$)" 2>/dev/null | head -n 1 || true)"
fi

case "${1:-}" in
  --status)
    if [[ -n "${running_pid}" ]]; then
        echo "WebUI is running (PID ${running_pid})"
        echo "LOG_FILE: $(realpath -m "${LOG_FILE}")"
    else
        echo "WebUI is stopped"
    fi
    exit 0
    ;;
  --stop)
    if [[ -z "${running_pid}" ]]; then
        echo "WebUI is not running"
        exit 0
    fi
    if ! stop_webui_process "${running_pid}"; then
        echo "WebUI is still running (PID ${running_pid}); PID file retained" >&2
        exit 1
    fi
    rm -f "${PID_FILE}"
    echo "WebUI stopped (PID ${running_pid})"
    exit 0
    ;;
  --foreground)
    exec "$PY" -m uvicorn omni_flow.deploy.webui.server:app \
      --host "$HOST" --port "$PORT" --log-level info
    ;;
  "") ;;
  *)
    echo "usage: $0 [--foreground|--status|--stop]" >&2
    exit 2
    ;;
esac

if [[ -n "${running_pid}" ]]; then
    echo "Stopping existing WebUI (PID ${running_pid})"
    if ! stop_webui_process "${running_pid}"; then
        echo "Existing WebUI was not replaced" >&2
        exit 1
    fi
    rm -f "${PID_FILE}"
fi

mkdir -p "$(dirname "${LOG_FILE}")" "$(dirname "${PID_FILE}")"
nohup "$PY" -m uvicorn omni_flow.deploy.webui.server:app \
    --host "$HOST" \
    --port "$PORT" \
    --log-level info > "${LOG_FILE}" 2>&1 < /dev/null &
webui_pid=$!
echo "${webui_pid}" > "${PID_FILE}"
probe_host="${HOST}"
if [[ "${probe_host}" == "0.0.0.0" || "${probe_host}" == "::" ]]; then
    probe_host="127.0.0.1"
fi
started=false
for _attempt in $(seq 1 200); do
    if ! process_exists "${webui_pid}"; then
        break
    fi
    if "$PY" -c 'import sys, urllib.request; urllib.request.urlopen("http://%s:%s/api/entry" % (sys.argv[1], sys.argv[2]), timeout=0.25).read(1)' "${probe_host}" "${PORT}" >/dev/null 2>&1; then
        started=true
        break
    fi
    sleep 0.1
done
if [[ "${started}" != "true" ]]; then
    rm -f "${PID_FILE}"
    echo "WebUI failed readiness check; check $(realpath -m "${LOG_FILE}")" >&2
    exit 1
fi
echo "WebUI started in background (PID ${webui_pid})"
echo "URL: http://${HOST}:${PORT}/"
echo "LOG_FILE: $(realpath -m "${LOG_FILE}")"
