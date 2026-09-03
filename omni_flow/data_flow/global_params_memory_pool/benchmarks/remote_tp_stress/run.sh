#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../../.." && pwd)"

cd "${REPO_ROOT}"
# Keep stdout machine-readable JSON; environment diagnostics remain visible on
# stderr and the complete summary can additionally be persisted with --output.
source "${REPO_ROOT}/omni_flow/deploy/create_env.sh" >&2
exec "${PYTHON}" -m \
  omni_flow.data_flow.global_params_memory_pool.benchmarks.remote_tp_stress.benchmark "$@"
