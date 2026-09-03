#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../../.." && pwd)"

cd "${REPO_ROOT}"
source "${REPO_ROOT}/omni_flow/deploy/create_env.sh"
exec "${PYTHON}" -m \
  omni_flow.data_flow.global_params_memory_pool.benchmarks.global_params_transfer_stress.benchmark "$@"
