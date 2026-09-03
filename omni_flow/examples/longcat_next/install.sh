#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

# Use the same interpreter and user-site ordering as start.sh.
source "${PROJECT_ROOT}/omni_flow/deploy/create_env.sh"

EXPECTED_TORCH="2.9.1+cu128"
TORCH_BEFORE=$("${PYTHON}" -c 'import torch; print(torch.__version__)')
if [[ "${TORCH_BEFORE}" != "${EXPECTED_TORCH}" ]]; then
    echo "错误: 需要 torch ${EXPECTED_TORCH}，当前为 ${TORCH_BEFORE}；未执行安装。" >&2
    exit 1
fi

# Versions verified on Python 3.12 with NumPy 2.4.6. --no-deps prevents pip
# from resolving or changing torch and other packages in the SGLang image.
"${PYTHON}" -m pip install --user --no-deps \
    "antlr4-python3-runtime==4.9.3" \
    "audioread==3.1.0" \
    "joblib==1.5.3" \
    "lazy-loader==0.4" \
    "librosa==0.11.0" \
    "llvmlite==0.49.0" \
    "narwhals==2.24.0" \
    "numba==0.67.0" \
    "omegaconf==2.3.0" \
    "pooch==1.9.0" \
    "scikit-learn==1.9.0" \
    "soundfile==0.13.1" \
    "soxr==1.0.0" \
    "threadpoolctl==3.6.0"

FLASH_ATTN_WHL="flash_attn-2.7.4.post1+cu128torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
FLASH_ATTN_URL="https://s3plus.sankuai.com/mtcv-model/${FLASH_ATTN_WHL}"
FLASH_ATTN_PATH="${SCRIPT_DIR}/${FLASH_ATTN_WHL}"

if [[ ! -f "${FLASH_ATTN_PATH}" ]]; then
    wget -O "${FLASH_ATTN_PATH}" "${FLASH_ATTN_URL}"
else
    echo "[longcat_next] ${FLASH_ATTN_WHL} 已存在，跳过下载"
fi

"${PYTHON}" -m pip install --user "${FLASH_ATTN_PATH}" \
    --no-build-isolation --no-cache-dir --no-deps

TORCH_AFTER=$("${PYTHON}" -c 'import torch; print(torch.__version__)')
if [[ "${TORCH_AFTER}" != "${TORCH_BEFORE}" ]]; then
    echo "错误: torch 版本意外变化: ${TORCH_BEFORE} -> ${TORCH_AFTER}" >&2
    exit 1
fi

"${PYTHON}" - <<'PY'
import flash_attn
import librosa
import omegaconf
import torch
from flash_attn import flash_attn_varlen_func
from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input

print(f"torch={torch.__version__}")
print(f"flash-attn={flash_attn.__version__}")
print(f"librosa={librosa.__version__}")
print(f"omegaconf={omegaconf.__version__}")
print("LongcatNext dependency imports OK")
PY
