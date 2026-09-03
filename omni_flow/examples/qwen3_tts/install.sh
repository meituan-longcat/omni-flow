#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON_BIN="${PYTHON:-python3}"
SPAWN_COMPAT_DIR="${SCRIPT_DIR}/spawn_compat"

PIP_DOWNLOAD_ARGS=(--timeout 120 --retries 10)

if ! command -v sox >/dev/null 2>&1; then
  echo "The system sox binary is required. Install it before Qwen3-TTS." >&2
  exit 1
fi

# Keep the SGLang/Transformers/protobuf stack intact. The runtime image uses
# NumPy 2.x, so ONNX Runtime 1.17.x cannot be used: its extension was built
# against NumPy 1.x and fails at import with ``_ARRAY_API not found``. Install
# a NumPy-2-compatible wheel without dependency re-resolution so pip cannot
# replace protobuf or other shared packages underneath Ray.
"${PYTHON_BIN}" -m pip install "${PIP_DOWNLOAD_ARGS[@]}" sox einops flatbuffers
"${PYTHON_BIN}" -m pip install "${PIP_DOWNLOAD_ARGS[@]}" --no-deps \
  onnxruntime==1.29.0
"${PYTHON_BIN}" -m pip install "${PIP_DOWNLOAD_ARGS[@]}" --no-deps qwen-tts==0.1.1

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
