# syntax=docker/dockerfile:1.7
# CUDA 12.9 source-build candidate; GPU acceptance is a separate step.
ARG BASE_IMAGE=nvidia/cuda:12.9.0-devel-ubuntu22.04
FROM ${BASE_IMAGE}
USER root
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]

ARG SGLANG_REPO=https://github.com/meituan-longcat/omni-flow-sglang.git
ARG SGLANG_REF=master
ARG SGLANG_VERSION=1.0.0
ARG APEX_COMMIT=575968bc1f9127ccd61003a681472a83af4ff1a1
ARG DEEP_EP_COMMIT=8fe7c01e2bc1026be37eea496e5b33969b945ea8
ARG DEEP_GEMM_COMMIT=d66c3ada7739c496c23638f93e0b3b3ec761adf0
ARG FLASH_MLA_COMMIT=3e081494e0c286ae03ff34f5cd2e033f390763ef
ARG SGL_FA3_COMMIT=3763ec0236950c0f419f5f342d3b18eaeb0e19cc
ARG TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;10.0;12.0+PTX"
ARG DEEP_EP_CUDA_ARCH_LIST="9.0;10.0;12.0"
ARG FLASH_ATTN_CUDA_ARCHS="80;86;89;90;100;120"
ARG DATA_FLOW_CUDA_ARCHS="80 86 89 90 100 120"
ARG MAX_JOBS=12
ARG PYTHON_VERSION=3.12
ARG RUST_VERSION=1.100.0
ARG REDIS_VERSION=8.10.3
ARG REDIS_SHA256=edde778f6bdee7581e42fc139ca9e07e2822212092f7501f99989656e3629d02
ARG MICROMAMBA_VERSION=2.10.0
ARG MICROMAMBA_SHA256=9a97976244929bbae28fb1fae504e74a3e7e6d1932870e3a03321f01b7fbd07b
# Explicit defaults also work with builders that do not forward host proxies.
# Build arguments are overridable and are not persisted as runtime ENV.
ARG http_proxy=""
ARG https_proxy=""
ARG HTTP_PROXY=""
ARG HTTPS_PROXY=""
ARG no_proxy=localhost,127.0.0.1
ARG NO_PROXY=localhost,127.0.0.1
ENV OMNI_FLOW_REALTIME_MEDIA_MANIFEST=/opt/omni-media/manifest.json \
    CUDA_HOME=/usr/local/cuda \
    CUDAToolkit_ROOT=/usr/local/cuda \
    CUDACXX=/usr/local/cuda/bin/nvcc \
    RUSTUP_TOOLCHAIN=${RUST_VERSION} \
    CC=/opt/sglang-cu129/bin/x86_64-conda-linux-gnu-cc \
    CXX=/opt/sglang-cu129/bin/x86_64-conda-linux-gnu-c++ \
    CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=/opt/sglang-cu129/bin/x86_64-conda-linux-gnu-cc \
    NVCC_CCBIN=/opt/sglang-cu129/bin/x86_64-conda-linux-gnu-c++ \
    CUDAHOSTCXX=/opt/sglang-cu129/bin/x86_64-conda-linux-gnu-c++ \
    CPATH=/opt/sglang-cu129/targets/x86_64-linux/include:/opt/sglang-cu129/include:/opt/sglang-cu129/include/torch/csrc/api/include:/usr/local/cuda/include:/usr/local/cuda/include/cccl \
    PATH=/usr/local/cuda/bin:/opt/sglang-cu129/bin:/opt/omni-flow/redis/usr/bin:/root/.cargo/bin:${PATH} \
    TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas \
    LD_LIBRARY_PATH=/opt/omni-flow-native/lib:/opt/omni-media-runtime/lib:/opt/sglang-cu129/lib:/opt/sglang-cu129/targets/x86_64-linux/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH} \
    PYTHONNOUSERSITE=1 \
    SSL_CERT_FILE=/etc/pki/tls/cert.pem \
    OMNI_FLOW_NATIVE_LIBSTDCXX=/opt/sglang-cu129/lib/libstdc++.so.6 \
    PYTHONPYCACHEPREFIX=/tmp/omni-flow-python-cache \
    PYTHONPATH="" \
    OMNI_FLOW_LLM_PYTHON=/usr/local/bin/omni-llm-python \
    EP_NCCL_ROOT_DIR=/opt/sglang-cu129 \
    SGLANG_SOURCE_DIR=/workspace/sglang \
    SGLANG_JIT_CACHE_DIR=/tmp/sglang-jit-cache \
    TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor-cache \
    FLASHINFER_WORKSPACE_BASE=/tmp/flashinfer-workspace \
    RAY_enable_worker_prestart=0 \
    RAY_prestart_worker_first_driver=0 \
    OMNI_FLOW_REDIS_HOME=/opt/omni-flow/redis \
    REDIS_SERVER_BIN=/opt/omni-flow/redis/usr/bin/redis-server \
    OMNI_FLOW_V2_DAEMON=/usr/local/bin/omni-data-flow-v2 \
    OMNI_FLOW_NATIVE_LIBRARY=/usr/local/lib/omni-flow/omni_flow_data_flow_v2_native.so \
    OMNI_FLOW_V2_TRANSFER_LIBRARY=/opt/omni-flow-transfer/install/lib/libtransfer_engine.so \
    OMNI_FLOW_VERIFY_REMOTE_BYTES=0 \
    OMNI_FLOW_DATA_FLOW_KERNEL_LIBRARY=/workspace/omni-flow/omni_flow/data_flow/kernels/tensor_kernels.so

# Native compilation prerequisites belong to the image, not to a preconfigured host.
# Keep the MTOS RDMA headers/providers together; do not substitute CUDA 13 wheels.
RUN dnf install -y gcc gcc-c++ make git curl tar gzip bzip2 xz patch \
       ca-certificates openssl-devel numactl-devel rdma-core-devel zlib-devel libarchive \
       gperftools-devel pkgconf-pkg-config lld \
    && dnf clean all

# Prefer upstream dependency pins and official source tags throughout this file.
# CUDA 12.9 exception: this Torch build comes from conda-forge, not the official
# PyTorch wheel index. Keep SGLang's required 2.14.1 version; rebuild its native
# extensions from official sources against this ABI and the base CUDA toolkit.
# Keep the serving base image, but isolate the required Torch 2.14.1/cu129 stack.
RUN nvcc --version | grep 'release 12.9' \
    && curl --fail --location --show-error --retry 5 --connect-timeout 30 \
       "https://conda.anaconda.org/conda-forge/linux-64/micromamba-${MICROMAMBA_VERSION}-0.tar.bz2" -o /tmp/micromamba.tar.bz2 \
    && echo "${MICROMAMBA_SHA256}  /tmp/micromamba.tar.bz2" | sha256sum -c - \
    && tar -xjf /tmp/micromamba.tar.bz2 -C /usr/local/bin --strip-components=1 bin/micromamba \
    && rm /tmp/micromamba.tar.bz2 \
    && micromamba --no-rc create -y -p /opt/sglang-cu129 \
       --override-channels -c conda-forge --strict-channel-priority \
       "python=${PYTHON_VERSION}" 'pytorch=2.14.1=cuda129_generic_py312*' \
       gxx_linux-64=14 cmake=4.4.5 ninja pip numpy pkg-config elfutils ripgrep \
       'ffmpeg>=8,<10' sox=14.4.2 libjpeg-turbo libpng libheif libnvjpeg=12.4.0.76 \
       libcublas-dev=12.9.2.10 libcusparse-dev=12.5.10.65 libcusolver-dev=11.7.5.82 \
       libcurand-dev=10.3.10.19 libcufft-dev=11.4.1.4 libnvjpeg-dev=12.4.0.76 \
    && micromamba --no-rc clean --all --yes

# Verify the nvcc host compiler, Torch headers and media runtime without a GPU.
RUN <<'CHECK_CUDA_TOOLCHAIN'
set -euo pipefail
compiler_probe=$(mktemp -d /tmp/omni-cuda-host-compiler.XXXXXX)
trap 'rm -rf "$compiler_probe"' EXIT
cat > "$compiler_probe/bit_cast.cu" <<'CU'
#include <bit>
#include <cstdint>
#include <torch/version.h>
static_assert(std::bit_cast<std::uint32_t>(1.0f) == 0x3f800000u);
CU
"$CUDACXX" -std=c++20 --gpu-architecture=compute_90 \
    -c "$compiler_probe/bit_cast.cu" -o "$compiler_probe/bit_cast.o"
python - <<'PY'
import ctypes
ctypes.CDLL('libstdc++.so.6')
ctypes.CDLL('libnvjpeg.so.12')
PY
{ "$CXX" --version; "$CUDACXX" --version; } > /opt/omni-cuda-toolchain.txt
CHECK_CUDA_TOOLCHAIN

# The build platform supplies Git authentication and trusted host keys.
# Use its existing credentials; no BuildKit-only SSH/secret mounts (Kaniko).
RUN mkdir -p /workspace/sglang \
    && git -C /workspace/sglang init \
    && git -C /workspace/sglang remote add origin "${SGLANG_REPO}" \
    && git -C /workspace/sglang fetch --depth=1 origin "${SGLANG_REF}" \
    && git -C /workspace/sglang checkout --detach FETCH_HEAD \
    && git -C /workspace/sglang rev-parse HEAD

RUN <<'BUILD_SGLANG'
# Full dependency build candidate, not a claim of CUDA 12.9 CI acceptance.
set -euo pipefail
export MAX_JOBS="${MAX_JOBS:-4}" CARGO_BUILD_JOBS="${MAX_JOBS:-4}"
export CMAKE_BUILD_PARALLEL_LEVEL="${MAX_JOBS:-4}"
export CC=/opt/sglang-cu129/bin/x86_64-conda-linux-gnu-cc
export CXX=/opt/sglang-cu129/bin/x86_64-conda-linux-gnu-c++
export CUDAHOSTCXX="$CXX" CUDACXX="$CUDA_HOME/bin/nvcc"
export CUDAToolkit_ROOT="$CUDA_HOME"
export CMAKE_ARGS="-DCUDAToolkit_ROOT=$CUDA_HOME -DCMAKE_CUDA_COMPILER=$CUDACXX"
# Some serving bases carry cuBLAS runtime libraries without development
# headers; the conda-forge CUDA 12.9 -dev packages above provide matching
# headers under /opt/sglang-cu129/targets/x86_64-linux/include.
for header in cublas.h cublasLt.h cublas_api.h cublas_v2.h; do
    test -r "/opt/sglang-cu129/targets/x86_64-linux/include/$header" || test -r "$CUDA_HOME/include/$header"
done
sha256sum /opt/sglang-cu129/targets/x86_64-linux/include/cublas*.h > /opt/cublas-header-sha256.txt
export CPATH="/opt/sglang-cu129/targets/x86_64-linux/include:$CUDA_HOME/include:$CUDA_HOME/include/cccl${CPATH:+:$CPATH}"
# Verify the headers are usable by the same nvcc path as FlashInfer JIT.
(
    cublas_probe=$(mktemp -d /tmp/omni-cublas-headers.XXXXXX)
    trap 'rm -rf "$cublas_probe"' EXIT
    cat > "$cublas_probe/check.cu" <<'CUBLAS_CPP'
#include <cublasLt.h>
#include <cublas_v2.h>
extern "C" int omni_cublas_header_version() { return CUBLAS_VERSION; }
CUBLAS_CPP
    "$CUDA_HOME/bin/nvcc" -std=c++17 -c "$cublas_probe/check.cu" -o "$cublas_probe/check.o"
)
# Conda Torch installs C++ headers outside site-packages/torch/include.
# torch-sys also needs these paths when compiling SGLang's Rust extensions.
export CPATH="$(python -c 'from torch.utils.cpp_extension import include_paths; print(":".join(include_paths()))'):$CPATH"
export CMAKE_PREFIX_PATH=/opt/sglang-cu129:/opt/sglang-cu129/targets/x86_64-linux
export CMAKE_INCLUDE_PATH=/opt/sglang-cu129/targets/x86_64-linux/include:/opt/sglang-cu129/include
export CMAKE_LIBRARY_PATH=/opt/sglang-cu129/targets/x86_64-linux/lib:/opt/sglang-cu129/lib
export PKG_CONFIG_PATH=/opt/sglang-cu129/lib/pkgconfig
export CPPFLAGS="-I/opt/sglang-cu129/targets/x86_64-linux/include -I/opt/sglang-cu129/include ${CPPFLAGS:-}"
export LDFLAGS="-L/opt/sglang-cu129/lib -L/opt/sglang-cu129/targets/x86_64-linux/lib -Wl,-rpath,/opt/sglang-cu129/lib -Wl,-rpath,/opt/sglang-cu129/targets/x86_64-linux/lib ${LDFLAGS:-}"
export LIBRARY_PATH="/opt/sglang-cu129/lib:/opt/sglang-cu129/targets/x86_64-linux/lib:$CUDA_HOME/lib64/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;8.6;8.9;9.0;10.0;12.0+PTX}"
export PIP_INDEX_URL=https://pypi.org/simple
export PIP_CONSTRAINT=/opt/sglang-cu129-constraints.txt
mkdir -p /opt/sglang-wheels /workspace/sglang-build
python - <<'PY'
import re, sys
from pathlib import Path
import torch
upstream_python = re.search(r'^ARG PYTHON_VERSION=([0-9.]+)$', Path('/workspace/sglang/docker/Dockerfile').read_text(), re.M)[1]
assert tuple(map(int, upstream_python.split('.'))) == sys.version_info[:2], upstream_python
assert torch.__version__.split('+')[0] == '2.14.1', torch.__version__
assert torch.version.cuda == '12.9', torch.version.cuda
PY
cat > "$PIP_CONSTRAINT" <<'EOF'
torch==2.14.1
torchvision==0.29.1+cu129
torchaudio==2.11.0+cu129
torchcodec==0.17.0+cu129
mooncake-transfer-engine==0.3.14
sglang-kernel==0.4.11
sgl-deep-ep==0.1.2.post1+cu129
sgl-deep-gemm==0.2.9+cu129
sgl-fa3==0.1.0
sgl-flash-mla==1.0.5+cu129
cuda-python>=12.0,<=12.9.9
cuda-bindings>=12.0,<=12.9.11
flashinfer-python==0.7.4
flashinfer-cubin==0.7.4
flashinfer-jit-cache==0.7.4
nvidia-cutlass-dsl==4.8.0
nvidia-cutlass-dsl-libs-cu12==4.8.0
nvidia-cudnn-frontend==1.32.0
# Block CUDA 13 packages so the CUDA 12.9 runtime stays pure.
nvidia-cutlass-dsl-libs-cu13<0
nvidia-cublas<0
nvidia-cuda-runtime<0
nvidia-cuda-nvrtc<0
nvidia-cudnn-cu13<0
nvidia-nccl-cu13<0
nvidia-nvshmem-cu13<0
# The serving base's Triton r23.02 Python backend uses NumPy 1.x. These
# upstream releases also satisfy OmniFlow's protobuf <7 runtime contract.
numpy==1.26.4
pyarrow==25.0.1
datasets==5.2.0
scipy==1.17.1
ml-dtypes==0.5.4
protobuf>=6.33.5,<7
grpcio-health-checking==1.81.1
grpcio-reflection==1.81.1
ray==2.60.0
tokenizers==0.23.2
transformers==5.19.0
# OmniFlow additions; exact SGLang requirements above retain priority.
torchao==0.18.0
certifi==2026.10.23
redis==8.1.0
accelerate==1.12.0
hydra-core==1.3.8
omegaconf==2.3.0
qwen-vl-utils==0.0.14
librosa==0.11.0
opencv-python-headless==4.11.0.86
tritonclient==2.74.0
# Supplementary stable releases resolved with the SGLang pins and NumPy ABI.
pydantic==2.14.3
pydantic_core==2.50.4
msgpack==1.2.4
click==8.5.1
pytest==9.2.0
pytest-asyncio==1.5.0
pyzmq==27.3.0
diffusers==0.43.0
av==19.0.2
trimesh==5.2.1
fastapi==0.163.1
websockets==17.4
python-multipart==0.0.33
gradio==6.32.0
onnxruntime==1.32.0
ipython==9.18.1
flatten-dict==0.6.0
grpcio==1.85.1
python-rapidjson==1.26
brotli==1.2.1
EOF
python -m pip install --no-cache-dir --upgrade 'pip==26.3' 'setuptools==84.2.1' 'wheel==0.48.0' 'setuptools-rust==1.13.0' \
    'setuptools-scm>=8' 'scikit-build-core==1.1.2' 'maturin==1.16.0' 'pybind11==3.0.4' packaging 'ninja==1.13.2' \
    'apache-tvm-ffi==0.1.11' pillow 'nvshmem4py-cu12' 'cuda-python<=12.9.9,>=12.0' build
if ! command -v rustup >/dev/null; then
    curl --proto '=https' --tlsv1.2 -fsSL \
        https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init \
        -o /tmp/rustup-init
    chmod +x /tmp/rustup-init
    /tmp/rustup-init -y --profile minimal --default-toolchain "$RUSTUP_TOOLCHAIN"
    rm /tmp/rustup-init
fi
rustup toolchain install "$RUSTUP_TOOLCHAIN" --profile minimal

fetch_source() {
    local name="$1" repository="$2" revision="$3"
    git init "/workspace/sglang-build/$name"
    git -C "/workspace/sglang-build/$name" remote add origin "$repository"
    git -C "/workspace/sglang-build/$name" fetch --depth=1 origin "$revision"
    git -C "/workspace/sglang-build/$name" checkout --detach FETCH_HEAD
    git -C "/workspace/sglang-build/$name" submodule update --init --recursive --depth=1
    printf '%s %s\n' "$name" "$(git -C "/workspace/sglang-build/$name" rev-parse HEAD)" \
        >> /opt/sglang-source-revisions.txt
}
build_wheel() {
    local source="$1"
    shift
    python -m pip wheel --verbose --no-deps --no-build-isolation "$source" "$@" -w /opt/sglang-wheels
}

# Build against this Torch/CUDA pair; do not reuse CUDA 13 native wheels.
fetch_source vision https://github.com/pytorch/vision.git v0.29.1
FORCE_CUDA=1 BUILD_VERSION=0.29.1+cu129 build_wheel /workspace/sglang-build/vision
fetch_source audio https://github.com/pytorch/audio.git v2.11.0
BUILD_VERSION=2.11.0+cu129 build_wheel /workspace/sglang-build/audio
fetch_source torchcodec https://github.com/pytorch/torchcodec.git v0.17.0
ENABLE_CUDA=1 BUILD_AGAINST_ALL_FFMPEG_FROM_S3=1 BUILD_VERSION=0.17.0+cu129 \
    build_wheel /workspace/sglang-build/torchcodec
fetch_source DeepEP https://github.com/sgl-project/DeepEP.git "${DEEP_EP_COMMIT}"
fetch_source DeepGEMM https://github.com/sgl-project/DeepGEMM.git "${DEEP_GEMM_COMMIT}"
fetch_source FlashMLA https://github.com/sgl-project/FlashMLA.git "${FLASH_MLA_COMMIT}"
fetch_source sgl-flash-attn https://github.com/sgl-project/sgl-flash-attn.git "${SGL_FA3_COMMIT}"

# These tags contain the implementation. Package it under SGLang's distribution
# names, recording cu129 as a local version; never relabel a CUDA 13 binary.
python - <<'PY'
from pathlib import Path
root = Path('/workspace/sglang-build/DeepEP')
(root / 'setup.py').rename(root / '_original_setup.py')
(root / 'setup.py').write_text(
    'import runpy, setuptools\n'
    '_setup = setuptools.setup\n'
    'def setup(**kwargs):\n'
    "    kwargs.update(name='sgl-deep-ep', version='0.1.2.post1+cu129')\n"
    '    return _setup(**kwargs)\n'
    'setuptools.setup = setup\n'
    'runpy.run_path("_original_setup.py", run_name="__main__")\n'
)
PY
TORCH_CUDA_ARCH_LIST="${DEEP_EP_CUDA_ARCH_LIST}" build_wheel /workspace/sglang-build/DeepEP

# sgl-deep-gemm==0.2.9 uses the pure TORCH_LIBRARY extension via build_sgl_deep_gemm.sh.
printf '0.2.9+cu129\n' > /workspace/sglang-build/DeepGEMM/sgl_deep_gemm/VERSION
bash /workspace/sglang-build/DeepGEMM/build_sgl_deep_gemm.sh
cp /workspace/sglang-build/DeepGEMM/dist/sgl_deep_gemm-*.whl /opt/sglang-wheels/

# sgl-flash-mla==1.0.5 (all upstream SMs: sm_90a, sm_100a, sm_103a) with minimal CUDA 12.9 compat guards.
python - <<'PY'
from pathlib import Path
root = Path('/workspace/sglang-build/FlashMLA')
(root / 'flash_mla/VERSION').write_text('1.0.5+cu129\n')
setup_py = root / 'setup.py'
s = setup_py.read_text()
s = s.replace('assert major > 13 or (major == 13 and minor >= 1),', 'assert major >= 12,')
s = s.replace('"--compress-mode=size",', '')
setup_py.write_text(s)
kernel = root / 'csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/kernel.cuh'
k = kernel.read_text()
k = k.replace('static_assert(CLUSTER_SIZE == 1);', 'static_assert(Q_SRC != QSource::HalfBuffer || CLUSTER_SIZE == 1);')
old_cvt = 'asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(pair) : "r"(*(const uint32_t*)(cached_q + i)));'
new_cvt = (
    '#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))\n'
    f'                    {old_cvt}\n'
    '#else\n'
    '                    float2 _qf = __bfloat1622float2(*(const __nv_bfloat162*)(cached_q + i));\n'
    '                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(pair) : "f"(_qf.x), "f"(_qf.y));\n'
    '#endif'
)
assert old_cvt in k
kernel.write_text(k.replace(old_cvt, new_cvt, 1))
PY
build_wheel /workspace/sglang-build/FlashMLA

# sgl-fa3==0.1.0 (upstream multi-SM defaults: sm_80, sm_86, sm_90a).
SETUPTOOLS_SCM_PRETEND_VERSION=0.1.0 CMAKE_ARGS="$CMAKE_ARGS" \
    build_wheel /workspace/sglang-build/sgl-flash-attn/sgl_fa3 \
    --config-settings=build-dir=/tmp/sglang-fa3-build

# One CUDA-flavour adaptation, applied before resolving dependencies AND building
# the wheel so METADATA agrees with the actual installation.
python - <<'PY'
from pathlib import Path
import tomllib
root = Path('/workspace/sglang/python')
p = root / 'pyproject.toml'
s = p.read_text()
for before, after in {
    'cuda-python>=13.0': 'cuda-python>=12.0,<=12.9.9',
    'flashinfer_python[cu13]==0.7.4': 'flashinfer_python==0.7.4',
    'humming-kernels[cu13]': 'humming-kernels',
    'nvidia-cutlass-dsl[cu13]': 'nvidia-cutlass-dsl',
    'nvshmem4py-cu13': 'nvshmem4py-cu12',
}.items():
    assert before in s, before
    s = s.replace(before, after)
p.write_text(s)
skip_prefixes = (
    'sglang-kernel==', 'sgl-deep-ep==', 'sgl-deep-gemm==', 'sgl-fa3==', 'sgl-flash-mla==',
    'torch==', 'torchvision', 'torchaudio==', 'torchcodec==', 'flashinfer_python',
)
deps = tomllib.loads((root / 'pyproject.toml').read_text())['project']['dependencies']
runtime_deps = [d for d in deps if not any(d.startswith(p) for p in skip_prefixes)]
runtime_deps.extend([
    'nvidia-cutlass-dsl-libs-cu12==4.8.0',
    'cuda-tile>=1.4.0',
    'nccl-extensions>=0.1.0',
    'nccl4py>=0.4.1',
    'ray==2.60.0',
    'tabulate',
    'mooncake-transfer-engine==0.3.14',
])
Path('/opt/sglang-runtime-requirements.txt').write_text('\n'.join(runtime_deps) + '\n')
PY
python -m pip install --no-deps /opt/sglang-wheels/*.whl
python -m pip install --no-cache-dir --no-deps 'nvidia-cudnn-frontend==1.32.0' 'flashinfer-python==0.7.4'
python -m pip install --no-cache-dir -r /opt/sglang-runtime-requirements.txt
python -m pip install --no-cache-dir --no-deps 'flashinfer-cubin==0.7.4' --index-url https://flashinfer.ai/whl
python -m pip install --no-cache-dir 'flashinfer-jit-cache==0.7.4' --index-url https://flashinfer.ai/whl/cu129 --extra-index-url https://pypi.org/simple

# The default environment also serves callers of the flash_attn Python API.
# Build the official FA2 source against Torch 2.14/CUDA 12.9; C++20 is required
# by this Torch's headers. Target Hopper by default, overridable at build time.
curl --fail --location --show-error --retry 5 \
    https://files.pythonhosted.org/packages/6c/b1/b77625e3d11260d2bd6a4fc249a4be9a3da97ff848e2222e810c4f0e0211/flash_attn-2.8.3.post2.tar.gz -o /tmp/flash-attn.tar.gz
echo 'd0f9f0b08a986cdeadbffcf5ec8b3a8f514366c68ad1853d3ab061bc83cc340b  /tmp/flash-attn.tar.gz' | sha256sum -c -
mkdir -p /workspace/sglang-build/flash-attn
tar -xzf /tmp/flash-attn.tar.gz -C /workspace/sglang-build/flash-attn --strip-components=1
python - <<'PY'
from pathlib import Path
p = Path('/workspace/sglang-build/flash-attn/setup.py')
s = p.read_text()
assert '-std=c++17' in s
p.write_text(s.replace('-std=c++17', '-std=c++20'))
PY
FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS="$FLASH_ATTN_CUDA_ARCHS" NVCC_THREADS=2 \
    build_wheel /workspace/sglang-build/flash-attn
python -m pip install --no-deps /opt/sglang-wheels/flash_attn-*.whl
python -c 'from flash_attn import flash_attn_varlen_func'

# Preserve Apex RMSNorm reduction semantics in the default environment. Build
# official source against this Torch/CUDA ABI instead of reusing a Torch 2.9
# build. Optional contrib extensions are not required for these operators.
fetch_source apex https://github.com/NVIDIA/apex.git "$APEX_COMMIT"
APEX_CPP_EXT=1 APEX_CUDA_EXT=1 build_wheel /workspace/sglang-build/apex
python -m pip install --no-deps /opt/sglang-wheels/apex-*.whl
python -c 'import fused_layer_norm_cuda; from apex.normalization import FusedRMSNorm'

# sglang-kernel==0.4.11 (all upstream SMs: sm_80/86/89/90a/100f/120a).
# FA3 and FlashMLA are built as dedicated sgl-fa3 and sgl-flash-mla wheels above.
CMAKE_ARGS="$CMAKE_ARGS -DSGL_KERNEL_COMPILE_THREADS=2" \
    build_wheel /workspace/sglang/python/sglang/kernels/aot \
        --config-settings=build-dir=/tmp/sglang-aot-build
python -m pip install --no-deps /opt/sglang-wheels/sglang_kernel-*.whl
cd /workspace/sglang
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG="${SGLANG_VERSION}" SGLANG_BUILD_RUST_EXTS=all \
    build_wheel /workspace/sglang/python
python -m pip install --no-deps /opt/sglang-wheels/sglang-*.whl
# Shared diffusion INT8/FP8 tensor-subclass quantization runs in the default env.
# Optional quantization imports must use this Torch/CUDA ABI too.
fetch_source torchao https://github.com/pytorch/ao.git v0.18.0
build_wheel /workspace/sglang-build/torchao
python -m pip install --no-deps /opt/sglang-wheels/torchao-*.whl
python -c 'import torchao; from torchao.quantization import quantize_'
sha256sum /opt/sglang-wheels/*.whl > /opt/sglang-wheel-sha256.txt
micromamba --no-rc list -p /opt/sglang-cu129 --explicit > /opt/sglang-conda-explicit.txt
rm -rf /opt/sglang-wheels /workspace/sglang-build /tmp/sglang-aot-build /tmp/sglang-fa3-build
BUILD_SGLANG

# Application changes reuse the completed toolchain/kernel layer. The checkout
# is the single authority for application requirements and native interfaces.
WORKDIR /workspace/omni-flow
COPY . .
RUN <<'BUILD_OMNI'
set -euo pipefail
export PIP_CONSTRAINT=/opt/sglang-cu129-constraints.txt
export CARGO_BUILD_JOBS="$MAX_JOBS" MAX_JOBS="$MAX_JOBS"
export OMNI_FLOW_BUILD_JOBS="$MAX_JOBS" CMAKE_BUILD_PARALLEL_LEVEL="$MAX_JOBS"
export PKG_CONFIG_PATH="/opt/sglang-cu129/lib/pkgconfig:/usr/lib64/pkgconfig:/usr/share/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
# Match the installed Torch pybind registry ABI for the collective bridge.
export OMNI_FLOW_PYBIND11_INCLUDE_DIR="$(python -c 'import pybind11; print(pybind11.get_include())')"
ln -s /workspace/sglang sglang
python - <<'PY'
import ast
from pathlib import Path
from packaging.requirements import Requirement
tree = ast.parse(Path('/workspace/omni-flow/setup.py').read_text())
calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
         and isinstance(n.func, ast.Name) and n.func.id == 'setup']
assert len(calls) == 1
deps = ast.literal_eval(next(k.value for k in calls[0].keywords if k.arg == 'install_requires'))
# Mooncake is already constrained by the validated CUDA 12 environment.
deps = [d for d in deps if Requirement(d).name != 'mooncake-transfer-engine']
Path('/opt/omni-runtime-requirements.txt').write_text('\n'.join(deps) + '\n')
PY
python -m pip install --upgrade -r /opt/omni-runtime-requirements.txt
# TEN's published Linux binary requires the LLVM 14 compatibility symbols.
# Keep this prefix isolated from the compiler toolchain and verify every archive.
python docker/install_media_runtime.py --prefix /opt/omni-media-runtime --cache /opt/omni-media-downloads
export LD_LIBRARY_PATH="/opt/omni-media-runtime/lib:$LD_LIBRARY_PATH"
python -m pip install 'silero-vad==6.2.3' 'ten-vad==1.0.6.9'
python -c 'import ctypes; ctypes.CDLL("libc++.so.1"); from ten_vad import TenVad; vad = TenVad(256, 0.5)'
python -m pip install 'zstandard==0.25.0'
python docker/build_realtime_media.py --prefix /opt/omni-media --build-dir /tmp/omni-media-build --cache /opt/omni-media-downloads
# Official example packages; preserve the Torch/Transformers versions selected
# above, as the repository's example installers do.
python -m pip install 's3tokenizer==0.3.0'
python -m pip install --no-deps 'stepaudio2-minicpmo==0.1.1' \
    'descript-audiotools==0.7.2' 'descript-audio-codec==1.0.0' 'qwen-tts==0.1.1'
python -c 'from stepaudio2 import Token2wav; import s3tokenizer; import audiotools; import dac'
python -m pip install 'tritonclient[grpc]==2.74.0'
# Preserve upstream METADATA and reuse the installer's runtime-checked policy.
python docker/check_dependencies.py
python -m pip install --no-deps -e .
export CARGO_TARGET_DIR=/tmp/omni-flow-native-build
export OMNI_FLOW_NATIVE_WHEEL_DIR=/opt/omni-flow-wheels
export OMNI_FLOW_BUILD_TORCH_COLLECTIVE=1
export OMNI_FLOW_TORCH_PREFIX=/opt/sglang-cu129
export OMNI_FLOW_TORCH_COLLECTIVE_INSTALL_DIR=/opt/omni-flow-native/lib
bash docker/build_native.sh all
python -m pip install --no-deps /opt/omni-flow-wheels/*.whl
for binary in omni-data-flow-v2 omni-data-flow-v2-client omni-data-flow-v2-transfer-probe; do
    install -m 0755 "$CARGO_TARGET_DIR/daemon-release/$binary" "/usr/local/bin/$binary"
done
for binary in omni-benchmark-client omni-framework-benchmark; do
    install -m 0755 "$CARGO_TARGET_DIR/release/$binary" "/usr/local/bin/$binary"
done
python omni_flow/data_flow/kernels/build_kernels.py --arch "$DATA_FLOW_CUDA_ARCHS"
python - <<'VERIFY_KERNEL_ABI'
import ctypes, os
library = ctypes.CDLL(os.environ['OMNI_FLOW_DATA_FLOW_KERNEL_LIBRARY'])
library.kvbm_kernels_is_stub_build.restype = ctypes.c_bool
assert not library.kvbm_kernels_is_stub_build(), 'GPU image contains stub kernels'
assert library.omni_flow_byte_scatter_v1
VERIFY_KERNEL_ABI
bash omni_flow/data_flow/scripts/build_transfer_engine.sh /opt/omni-flow-transfer
sha256sum "$OMNI_FLOW_V2_TRANSFER_LIBRARY" \
    omni_flow/data_flow/scripts/mooncake-*.patch > /opt/omni-flow-transfer-sha256.txt
OMNI_FLOW_REDIS_VERSION="$REDIS_VERSION" OMNI_FLOW_REDIS_SHA256="$REDIS_SHA256" bash docker/install_redis.sh
# Install/repair the Python backend as well as the Triton clients.
TRITON_FORCE_REINSTALL=1 PYTHON_BIN="$(command -v python)" bash docker/install_triton_server.sh
# Includes the repository-owned, file-backed Ray startup contract. Cluster
# credentials are supplied at launch time and are never embedded in the image.
python docker/verify_env.py
python - <<'PY_NATIVE'
import omni_flow.control_flow._native
import omni_flow_data_flow_v2_native as sdk
assert hasattr(sdk, 'NativeCollectiveGroup'), 'GPU SDK requires matched collective capability'
from omni_flow_preprocess_rust import FrozenTokenizer
import omni_flow_data_flow_v2_native
import omni_flow_client_native
import omni_qwen3_vl_input_native
import omni_qwen3_omni_input_native
import omni_xiaomei_input_native
import omni_hunyuan_generate_native
import omni_smolvla_input_native
import omni_openvla_input_native
import omni_bagel_input_native
import omni_lance_input_native
import omni_longcat_next_input_native
import omni_whisper_input_native
import omni_minicpmo_bridge_native
import omni_personaplex_generate_native
# Native integration harnesses require an explicit extension file, including
# when a wheel wraps its ABI-tagged extension in a Python package.
import os
from pathlib import Path
native = getattr(omni_flow_data_flow_v2_native, "omni_flow_data_flow_v2_native", omni_flow_data_flow_v2_native)
library = Path(native.__file__).resolve(strict=True)
assert library.suffix == ".so" and callable(native.Client)
binding = Path(os.environ["OMNI_FLOW_NATIVE_LIBRARY"])
binding.parent.mkdir(parents=True, exist_ok=True)
binding.symlink_to(library)
assert binding.resolve(strict=True) == library
PY_NATIVE
python -m pip freeze > /opt/sglang-pip-freeze.txt
rpm -qa --qf '%{NAME}-%{VERSION}-%{RELEASE}.%{ARCH}\n' | sort > /opt/omni-system-rpm-versions.txt
git -C /workspace/sglang diff > /opt/sglang-cu129-source.patch
git -C /workspace/sglang rev-parse HEAD >> /opt/sglang-source-revisions.txt
python - <<'PY'
import importlib.metadata as m
files = [str(f) for f in m.files('sglang-kernel')]
for component in ['common_ops', 'infllm_ops']:
    assert any(component in f and f.endswith('.so') for f in files), component
for pkg in ['sgl-fa3', 'sgl-flash-mla', 'sgl-deep-ep', 'sgl-deep-gemm']:
    assert m.version(pkg), pkg
print('Native artifacts present; GPU imports and execution still require validation.')
# Python 3.12 / Transformers infer absent top-level metadata by stat-ing all
# package files. Materialize the exact standard-library result once at install
# time, so workers on shared filesystems do not repeat that scan on every spawn.
from pathlib import Path
before = m.packages_distributions()
for dist in m.distributions():
    if dist.read_text('top_level.txt'):
        continue
    names = sorted(m._top_level_inferred(dist))
    target = Path(dist._path) / 'top_level.txt'
    if names and target.parent.is_dir():
        target.write_text('\n'.join(names) + '\n')
assert before == m.packages_distributions(), 'installed package mapping changed'
PY
sha256sum /opt/omni-flow-wheels/*.whl > /opt/omni-flow-wheel-sha256.txt
rm -rf "$CARGO_TARGET_DIR" /opt/omni-flow-wheels
rm -rf /tmp/omni-media-build /opt/omni-media-downloads
python - <<'VERIFY_INSTALLED_COLLECTIVE'
import ctypes
library = ctypes.CDLL('/opt/omni-flow-native/lib/libomni_torch_collective.so')
library.omni_torch_collective_v1.restype = ctypes.c_void_p
assert library.omni_torch_collective_v1(), 'installed collective ABI is unavailable'
VERIFY_INSTALLED_COLLECTIVE
BUILD_OMNI

# Workers use the image's default Python. An explicit runtime override may
# select another interpreter; normalize inherited CPython identity before exec.
RUN <<'INSTALL_LLM_LAUNCHER'
set -euo pipefail
cat > /usr/local/bin/omni-llm-python <<'SH'
#!/usr/bin/env bash
set -euo pipefail
unset PYTHONHOME PYTHONEXECUTABLE __PYVENV_LAUNCHER__
interpreter="${OMNI_FLOW_PYTHON_BIN:-$(command -v python3)}"
interpreter="$(command -v "$interpreter")"
test -x "$interpreter"
base_prefix="$("$interpreter" -c 'import sys; print(sys.base_prefix)')"
libraries="$(dirname "$(dirname "$interpreter")")/lib:$base_prefix/lib"
export PYTHONNOUSERSITE=1
export PATH="$(dirname "$interpreter"):$PATH"
export LD_LIBRARY_PATH="$libraries${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMNI_FLOW_PYTHON_BIN="$interpreter" PYTHON="$interpreter" PYTHONEXECUTABLE="$interpreter"
exec "$interpreter" "$@"
SH
chmod 0755 /usr/local/bin/omni-llm-python
bash -n /usr/local/bin/omni-llm-python
PYTHONEXECUTABLE=/invalid/inherited/python __PYVENV_LAUNCHER__=/invalid/inherited/python \
    PYTHONHOME=/invalid/inherited /usr/local/bin/omni-llm-python -c \
    'import sys, torch; assert sys.version_info[:2] == (3, 12); assert torch.__version__.split("+")[0] == "2.14.1"'
INSTALL_LLM_LAUNCHER

# Preserve the base image's entrypoint. Its launcher must source this file if it
# resets PATH or uses an absolute Python path (not validated by image creation).
RUN mkdir -p /etc/sglang /etc/security/limits.d \
    && printf '%s\n' \
       'export PATH=/usr/local/cuda/bin:/opt/sglang-cu129/bin:/opt/omni-flow/redis/usr/bin:/root/.cargo/bin:$PATH' \
       'export CUDA_HOME=/usr/local/cuda' \
       'export CUDAToolkit_ROOT=$CUDA_HOME CUDACXX=$CUDA_HOME/bin/nvcc' \
       'export CC=/opt/sglang-cu129/bin/x86_64-conda-linux-gnu-cc' \
       'export CXX=/opt/sglang-cu129/bin/x86_64-conda-linux-gnu-c++' \
       'export NVCC_CCBIN=$CXX CUDAHOSTCXX=$CXX' \
       'export CPATH=/opt/sglang-cu129/targets/x86_64-linux/include:/opt/sglang-cu129/include:/opt/sglang-cu129/include/torch/csrc/api/include:/usr/local/cuda/include:/usr/local/cuda/include/cccl' \
       'export TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas' \
       'export PYTHONNOUSERSITE=1' \
       'export LD_LIBRARY_PATH=/opt/omni-flow-native/lib:/opt/omni-media-runtime/lib:/opt/sglang-cu129/lib:/opt/sglang-cu129/targets/x86_64-linux/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}' \
       'export EP_NCCL_ROOT_DIR=/opt/sglang-cu129' \
       'export OMNI_FLOW_LLM_PYTHON=/usr/local/bin/omni-llm-python' \
       'export SGLANG_SOURCE_DIR=/workspace/sglang' \
       > /etc/sglang/sglang.env \
    && cp /etc/sglang/sglang.env /opt/sglang-cu129/.env \
    && printf '* soft memlock unlimited\n* hard memlock unlimited\n' \
       > /etc/security/limits.d/99-rdma.conf
WORKDIR /workspace/omni-flow
