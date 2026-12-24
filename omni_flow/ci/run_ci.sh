#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPOSITORY_ROOT=$(cd -- "${SCRIPT_DIR}/../.." && pwd)
export OMNI_CI_REPO_ROOT=${OMNI_CI_REPO_ROOT:-$REPOSITORY_ROOT}

usage() {
  cat <<'EOF'
Usage:
  bash omni_flow/ci/run_ci.sh release [run-id] [pipeline options]
  bash omni_flow/ci/run_ci.sh examples [pipeline options]
  bash omni_flow/ci/run_ci.sh tests [pipeline options]
  bash omni_flow/ci/run_ci.sh device --backend npu --artifact-dir ABSOLUTE_PATH [--soak] [--stress-seconds N]

release executes the full local example tasks. Accuracy runs collect
performance metrics from the same measured requests. tests runs
the repository's CPU-only basic functional/unit checks.
device executes the native Data Flow device gate (CUDA or NPU) and optional
3-tier CPU/SSD + RDMA + layerwise + chaos soak. Use
`--backend npu|cuda --artifact-dir <ABSOLUTE_PATH> [--soak] [--stress-seconds N]`.
EOF
}

die() {
  echo "[omni-ci] ERROR: $*" >&2
  exit 2
}

python_bin=${OMNI_CI_PYTHON:-python3}
command -v "$python_bin" >/dev/null || die "Python was not found: $python_bin"

run_profile() {
  local profile=$1
  shift
  local run_id="examples-${profile}-$(date +%Y%m%d-%H%M%S)"
  if [[ $# -gt 0 && $1 != -* ]]; then
    run_id=$1
    shift
  fi
  [[ $run_id =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$ ]] \
    || die "unsafe run id: $run_id"
  local argument
  for argument in "$@"; do
    [[ $argument != --continue-on-failure ]] \
      || die "$profile is fail-fast; --continue-on-failure is not supported"
  done

  command -v timeout >/dev/null || die "GNU timeout is required"
  local deadline
  deadline=${OMNI_CI_RELEASE_TIMEOUT:-4h}
  exec timeout --foreground --signal=INT --kill-after=120s "$deadline" \
    "$python_bin" -m omni_flow.ci.pipeline examples \
      --run-id "$run_id" \
      --tier manual \
      --deployment-strategy local \
      --workload-profile "$profile" \
      "$@"
}

command_name=${1:-help}
shift || true
case "$command_name" in
  release) run_profile "$command_name" "$@" ;;
  examples|tests) exec "$python_bin" -m omni_flow.ci.pipeline "$command_name" "$@" ;;
  device) exec bash "$SCRIPT_DIR/device_gate.sh" "$@" ;;
  help|-h|--help) usage ;;
  *) die "unknown command: $command_name (expected release, examples, tests, or device)" ;;
esac
