#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON_BIN="${PYTHON:-python3}"



PIP_DOWNLOAD_ARGS=(--timeout 120 --retries 10)

# Common audio/configuration dependencies are declared by setup.py.
# Preserve protobuf 6.x. The installation gate checks this exact upstream
# metadata exception with real audio/TensorBoard protobuf roundtrips.
PYTHON="${PYTHON_BIN}" bash "${PROJECT_ROOT}/docker/pip_install.sh" "${PIP_DOWNLOAD_ARGS[@]}" --no-deps \
  descript-audiotools==0.7.2 \
  descript-audio-codec==1.0.0

echo "NOTE: upstream protobuf<3.20 metadata is preserved; docker/check_dependencies.py validates the compatibility exception."

PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}" "${PYTHON_BIN}" - <<'PY'
import grpc
import numpy
import ray
from google.protobuf.internal import builder
from hydra.utils import instantiate
from omegaconf import OmegaConf
from audiotools.ml import BaseModel
from dac.model.base import CodecMixin

from omni_flow.examples.fish_speech_s2_pro.runtime.fish_speech.models.dac import (
    modded_dac,
)

assert instantiate is not None
assert OmegaConf is not None
assert BaseModel is not None
assert CodecMixin is not None
assert modded_dac.DAC is not None
assert builder is not None
print(
    "Fish Speech S2-Pro dependency probe passed: "
    f"ray={ray.__version__}, numpy={numpy.__version__}, grpcio={grpc.__version__}"
)
PY
