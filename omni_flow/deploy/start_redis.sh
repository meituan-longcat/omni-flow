#!/usr/bin/env bash
# Compatibility entry point; standalone provisioning lives in the shared manager.
set -euo pipefail
export OMNI_FLOW_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${OMNI_FLOW_PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
exec bash "${OMNI_FLOW_PROJECT_ROOT}/omni_flow/utils/redis_management/start_standalone.sh" "$@"
