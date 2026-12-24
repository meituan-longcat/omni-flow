#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON_BIN="${PYTHON:-python3}"
SPAWN_COMPAT_DIR="${SCRIPT_DIR}/spawn_compat"

PIP_DOWNLOAD_ARGS=(--timeout 120 --retries 10)

if ! command -v sox >/dev/null 2>&1; then
  bash "${SCRIPT_DIR}/install_sox.sh"
fi

# setup.py owns common audio dependencies and the ONNX runtime.
PYTHON="${PYTHON_BIN}" bash "${PROJECT_ROOT}/docker/pip_install.sh" \
  "${PIP_DOWNLOAD_ARGS[@]}" --no-deps qwen-tts==0.1.1

PYTHONPATH="${SPAWN_COMPAT_DIR}:${PROJECT_ROOT}:${PYTHONPATH:-}" \
  "${PYTHON_BIN}" - <<'PY'
from omni_flow.examples.qwen3_tts.compat import (
    apply_qwen_tts_transformers_compatibility_patches,
)

apply_qwen_tts_transformers_compatibility_patches()
import qwen_tts

required = ("Qwen3TTSModel", "Qwen3TTSTokenizer")
missing = [name for name in required if not hasattr(qwen_tts, name)]
if missing:
    raise RuntimeError(f"qwen_tts is missing required exports: {missing}")
print("Qwen3-TTS Transformers 5.x compatibility probe passed.")
PY
