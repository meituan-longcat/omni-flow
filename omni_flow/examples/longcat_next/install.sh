#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

# Use the same interpreter and user-site ordering as start.sh.
source "${PROJECT_ROOT}/omni_flow/deploy/create_env.sh"

# Preserve the selected runtime; validate the extension on CUDA below instead
# of rejecting compatible Torch builds by their CUDA wheel suffix.
TORCH_BEFORE=$("${PYTHON}" -c 'import torch; print(torch.__version__)')

# Common audio/configuration dependencies are declared by setup.py.
FLASH_ATTN_WHL="flash_attn-2.7.4.post1+cu128torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
FLASH_ATTN_URL="${OMNI_FLOW_WHEEL_MIRROR_URL:-https://github.com/Dao-AILab/flash-attention/releases/download}/${FLASH_ATTN_WHL}"
FLASH_ATTN_PATH="${SCRIPT_DIR}/${FLASH_ATTN_WHL}"

if [[ ! -f "${FLASH_ATTN_PATH}" ]]; then
    wget -O "${FLASH_ATTN_PATH}" "${FLASH_ATTN_URL}"
else
    echo "[longcat_next] ${FLASH_ATTN_WHL} 已存在，跳过下载"
fi

"${PYTHON}" -m pip install "${FLASH_ATTN_PATH}" \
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

if torch.cuda.is_available():
    q = torch.randn(8, 2, 64, device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor([0, 4, 8], device="cuda", dtype=torch.int32)
    output = flash_attn_varlen_func(q, q, q, cu, cu, 4, 4, causal=True)
    torch.cuda.synchronize()
    assert output.shape == q.shape and torch.isfinite(output).all()
    print("LongcatNext FlashAttention CUDA execution OK")
else:
    print("LongcatNext FlashAttention CUDA execution skipped: no CUDA device")

print(f"torch={torch.__version__}")
print(f"flash-attn={flash_attn.__version__}")
print(f"librosa={librosa.__version__}")
print(f"omegaconf={omegaconf.__version__}")
print("LongcatNext dependency imports OK")
PY
