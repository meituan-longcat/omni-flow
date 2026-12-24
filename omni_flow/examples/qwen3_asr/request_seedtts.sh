#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-${OMNI_CI_PYTHON:-python3}}"
HOST="${HOST:-${OMNI_FLOW_ENTRY_HOST:-127.0.0.1}}"
PORT="${PORT:-${OMNI_FLOW_ENTRY_PORT:-8181}}"
DATASET="${DATASET:-zhaochenyang20/seed-tts-eval-arrow}"
DATASET_HUB="${DATASET_HUB:-huggingface}"
DATASET_OFFLINE="${DATASET_OFFLINE:-1}"
DATASET_SUBSET="${DATASET_SUBSET:-default}"
DATASET_SPLIT="${DATASET_SPLIT:-${LANGUAGE:-en}}"
REQUESTS="${REQUESTS:-${MAX_SAMPLES:-20}}"
CONCURRENCY="${CONCURRENCY:-${CONCURRENCIES:-4}}"
REPEATS="${REPEATS:-1}"
WARMUP="${WARMUP:-0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
TIMEOUT="${TIMEOUT:-600}"
AUDIO_TRANSPORT="${AUDIO_TRANSPORT:-file-url}"
OUTPUT="${OUTPUT:-${PROJECT_ROOT}/qwen3-asr-seedtts.json}"

DATA_ROOT="${DATA_ROOT:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-efficient-llm/wangxinyu102/downloads/datasets}"
AUDIO_DIR="${AUDIO_DIR-${DATA_ROOT}/seedtts/${DATASET_SPLIT}/audio}"
# Set AUDIO_DIR="" to load --dataset/--meta instead of an exported directory.

ARGS=(
  --benchmark seedtts
  --host "${HOST}"
  --port "${PORT}"
  --dataset "${DATASET}"
  --dataset-hub "${DATASET_HUB}"
  --dataset-subset "${DATASET_SUBSET}"
  --dataset-split "${DATASET_SPLIT}"
  --lang "${LANGUAGE:-en}"
  --max-samples "${REQUESTS}"
  --concurrencies "${CONCURRENCY}"
  --repeats "${REPEATS}"
  --warmup-requests "${WARMUP}"
  --max-new-tokens "${MAX_NEW_TOKENS}"
  --timeout "${TIMEOUT}"
  --temperature "${TEMPERATURE:-0.01}"
  --stream
  --latency-output
  --output "${OUTPUT}"
  --audio-transport
  "${AUDIO_TRANSPORT}"
)

if [ -n "${AUDIO_DIR:-}" ]; then
  ARGS+=(--audio-dir "${AUDIO_DIR}")
fi

case "${DATASET_OFFLINE}" in
  1|true|TRUE|yes|YES)
    ARGS+=(--dataset-offline)
    ;;
  0|false|FALSE|no|NO)
    ARGS+=(--no-dataset-offline)
    ;;
  *)
    echo "DATASET_OFFLINE must be one of: 1, 0, true, false, yes, no" >&2
    exit 2
    ;;
esac

case "${RETURN_TIMESTAMPS:-1}" in
  1|true|TRUE|yes|YES) ARGS+=(--return-timestamps) ;;
  0|false|FALSE|no|NO) ARGS+=(--no-return-timestamps) ;;
  *) echo "RETURN_TIMESTAMPS must be a boolean (1/0, true/false, yes/no)" >&2; exit 2 ;;
esac

cd "${PROJECT_ROOT}"
exec "${PYTHON_BIN}" omni_flow/examples/qwen3_asr/benchmark_asr_seedtts.py \
  "${ARGS[@]}" "$@"
