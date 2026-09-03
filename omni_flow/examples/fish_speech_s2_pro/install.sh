#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON_BIN="${PYTHON:-python3}"



PIP_DOWNLOAD_ARGS=(--timeout 120 --retries 10)

# Foundational packages are owned by the existing OmniFlow/SGLang environment.
# Do not list them as direct pip requirements: even without --upgrade, pip may
# replace an installed compatible version with the newest release (notably
# protobuf). The Descript packages are installed --no-deps below because their
# protobuf<3.20 metadata is stale and incompatible with modern Ray/ONNX stacks.
"${PYTHON_BIN}" -m pip install "${PIP_DOWNLOAD_ARGS[@]}" \
  hydra-core==1.3.2 \
  omegaconf==2.3.0 \
  "argbind>=0.3.7" \
  einops \
  soundfile \
  pyloudnorm \
  importlib-resources \
  scipy \
  julius \
  ffmpy \
  ipython \
  rich \
  matplotlib \
  "librosa>=0.11.0" \
  pystoi \
  torch-stoi \
  flatten-dict \
  markdown2 \
  randomname \
  tensorboard==2.14.1 \
  tqdm

"${PYTHON_BIN}" -m pip install "${PIP_DOWNLOAD_ARGS[@]}" --no-deps \
  descript-audiotools==0.7.2 \
  descript-audio-codec==1.0.0

echo "NOTE: descript-audiotools has stale protobuf<3.20 package metadata."
echo "      OmniFlow intentionally preserves the host framework's protobuf."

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
