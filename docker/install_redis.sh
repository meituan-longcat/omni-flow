#!/usr/bin/env bash
# Compatibility entry point; Redis provisioning belongs to its management library.
set -euo pipefail
export OMNI_FLOW_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "${OMNI_FLOW_PROJECT_ROOT}/omni_flow/utils/redis_management/install.sh" "$@"
