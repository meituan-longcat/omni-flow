#!/usr/bin/env bash
set -euo pipefail
: "${OMNI_FLOW_REALTIME_MEDIA_BUILD_DIR:?explicit standalone build output required}"
: "${OMNI_FLOW_REALTIME_MEDIA_INSTALL_DIR:?explicit deployed component prefix required}"
: "${OMNI_FLOW_ONNXRUNTIME_INCLUDE_DIR:?official matching ONNX Runtime C API headers required}"
: "${OMNI_FLOW_TEN_VAD_INCLUDE_DIR:?official matching TEN VAD C API header required}"
: "${OMNI_FLOW_TORCH_PREFIX:?matching LibTorch installation prefix required}"
: "${OMNI_FLOW_CXX11_ABI:?explicit deployed LibTorch CXX11 ABI (0 or 1) required}"
source_dir=$(cd "$(dirname "$0")" && pwd -P)
# Resolve every dependency from the current environment on each invocation.
# CMAKE_PREFIX_PATH alone does not replace cached Torch_DIR/Protobuf_DIR.
# Keep compiled objects for incremental builds; CMake regenerates their flags.
rm -f -- "$OMNI_FLOW_REALTIME_MEDIA_BUILD_DIR/CMakeCache.txt"
cmake_args=()
if [[ -n ${CUDAToolkit_ROOT:-${CUDA_HOME:-}} ]]; then
  cmake_args+=("-DCUDAToolkit_ROOT=${CUDAToolkit_ROOT:-$CUDA_HOME}")
fi
cmake -S "$source_dir" -B "$OMNI_FLOW_REALTIME_MEDIA_BUILD_DIR" \
  "${cmake_args[@]}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$OMNI_FLOW_TORCH_PREFIX${CMAKE_PREFIX_PATH:+;$CMAKE_PREFIX_PATH}" \
  -DOMNI_ORT_INCLUDE_DIR="$OMNI_FLOW_ONNXRUNTIME_INCLUDE_DIR" \
  -DOMNI_TEN_INCLUDE_DIR="$OMNI_FLOW_TEN_VAD_INCLUDE_DIR" \
  -DOMNI_CXX11_ABI="$OMNI_FLOW_CXX11_ABI" \
  -DCMAKE_INSTALL_PREFIX="$OMNI_FLOW_REALTIME_MEDIA_INSTALL_DIR"
# Reuse the enclosing build budget, never spawn a second compile fanout.
cmake --build "$OMNI_FLOW_REALTIME_MEDIA_BUILD_DIR" --parallel "${OMNI_FLOW_BUILD_JOBS:-1}"
cmake --install "$OMNI_FLOW_REALTIME_MEDIA_BUILD_DIR"
