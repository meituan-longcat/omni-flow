#!/usr/bin/env bash
# Isolated native SDK build. No sudo, pip, Python ABI or system installation.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
sdk_root=${1:?Usage: bash build_transfer_engine.sh NEW_ABSOLUTE_DIRECTORY}
[[ "$sdk_root" == /* && ! -e "$sdk_root" ]] || { echo "SDK directory must be absolute and new" >&2; exit 2; }
mkdir -m 700 "$sdk_root"
sdk_prefix="$sdk_root/install"
. "$script_dir/../../../docker/build_env.sh"
sdk_jobs=${OMNI_FLOW_V2_BUILD_JOBS:-$OMNI_FLOW_BUILD_JOBS}
sdk_source_cache=${OMNI_FLOW_V2_SOURCE_CACHE:-}
sdk_backend=${OMNI_FLOW_TRANSFER_BACKEND:-cuda}
case "$sdk_backend" in
    cuda)
        sdk_accel_args=(-DUSE_CUDA=ON -DWITH_NVIDIA_PEERMEM=ON)
        sdk_cuda_root=${CUDAToolkit_ROOT:-${CUDA_HOME:-}}
        if [[ -n "$sdk_cuda_root" ]]; then
            sdk_accel_args+=("-DCUDAToolkit_ROOT=$sdk_cuda_root")
        fi
        ;;
    npu|cpu)
        sdk_accel_args=(-DUSE_CUDA=OFF -DWITH_NVIDIA_PEERMEM=OFF)
        ;;
    *)
        echo "Unsupported OMNI_FLOW_TRANSFER_BACKEND=$sdk_backend (expected cuda, npu, or cpu)" >&2
        exit 2
        ;;
esac
[[ -z "$sdk_source_cache" || ( "$sdk_source_cache" == /* && -d "$sdk_source_cache" ) ]] || exit 2
[[ "$sdk_jobs" =~ ^[1-9][0-9]*$ ]] || exit 2
export CMAKE_PREFIX_PATH="$sdk_prefix${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
fetch() {
    local name=$1 repository=$2 version=$3
    mkdir "$sdk_root/$name"
    if [[ -n "$sdk_source_cache" && -f "$sdk_source_cache/$name.tar.gz" ]]; then
        cp -- "$sdk_source_cache/$name.tar.gz" "$sdk_root/$name.tar.gz"
    else
        curl --fail --location --retry 2 --connect-timeout 10 --max-time 180 \
            "https://codeload.github.com/$repository/tar.gz/$version" \
            -o "$sdk_root/$name.tar.gz"
    fi
    (cd "$sdk_root" && awk -v archive="$name.tar.gz" '$2 == archive' "$script_dir/sdk-sources.sha256" | sha256sum --check --strict -)
    sha256sum "$sdk_root/$name.tar.gz" >> "$sdk_root/sources.sha256"
    tar -xzf "$sdk_root/$name.tar.gz" --strip-components=1 -C "$sdk_root/$name"
}
build() {
    local name=$1
    shift
    cmake -S "$sdk_root/$name" -B "$sdk_root/build-$name" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
        -DCMAKE_C_FLAGS=--sysroot=/ -DCMAKE_CXX_FLAGS=--sysroot=/ \
        -DCMAKE_INSTALL_PREFIX="$sdk_prefix" \
        -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
        -DCMAKE_INSTALL_RPATH="$sdk_prefix/lib" "$@"
    cmake --build "$sdk_root/build-$name" -j "$sdk_jobs"
    cmake --install "$sdk_root/build-$name"
}
fetch gflags gflags/gflags refs/tags/v2.2.2
build gflags -DBUILD_SHARED_LIBS=ON -DBUILD_TESTING=OFF
fetch glog google/glog refs/tags/v0.6.0
build glog -DBUILD_SHARED_LIBS=ON -DBUILD_TESTING=OFF -DWITH_GFLAGS=OFF
fetch jsoncpp open-source-parsers/jsoncpp refs/tags/1.9.5
build jsoncpp -DBUILD_SHARED_LIBS=ON -DJSONCPP_WITH_TESTS=OFF -DJSONCPP_WITH_POST_BUILD_UNITTEST=OFF
fetch yaml jbeder/yaml-cpp refs/tags/0.8.0
build yaml -DYAML_BUILD_SHARED_LIBS=ON -DYAML_CPP_BUILD_TESTS=OFF -DYAML_CPP_BUILD_TOOLS=OFF
fetch ylt alibaba/yalantinglibs 7801bc9ad9021781f15217552214e325a1cf7373
build ylt -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARK=OFF -DBUILD_UNIT_TESTS=OFF
fetch mooncake kvcache-ai/Mooncake refs/tags/v0.3.14
patch --batch --forward --fuzz=0 -d "$sdk_root/mooncake" -p1 < "$script_dir/mooncake-0.3.14-native-only.patch"
patch --batch --forward --fuzz=0 -d "$sdk_root/mooncake" -p1 < "$script_dir/mooncake-0.3.14-completion-abi.patch"
patch --batch --forward --fuzz=0 -d "$sdk_root/mooncake" -p1 < "$script_dir/mooncake-0.3.14-transport-startup.patch"
patch --batch --forward --fuzz=0 -d "$sdk_root/mooncake" -p1 < "$script_dir/mooncake-0.3.14-slice-accounting.patch"
# Descriptor equality compares fields unused by other transport protocols.
patch --batch --forward --fuzz=0 -d "$sdk_root/mooncake" -p1 < "$script_dir/mooncake-0.3.14-buffer-defaults.patch"
# This native-host SDK uses the installed CUDA/verbs/NUMA development files,
# including when CC/CXX select a Conda compiler with an isolated default sysroot.
cmake -S "$sdk_root/mooncake/mooncake-transfer-engine" -B "$sdk_root/build-mooncake" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_INSTALL_PREFIX="$sdk_prefix" \
    -DCMAKE_C_FLAGS=--sysroot=/ -DCMAKE_CXX_FLAGS="--sysroot=/ -I$sdk_prefix/include" \
    -DFETCHCONTENT_SOURCE_DIR_YALANTINGLIBS="$sdk_root/ylt" \
    -DCMAKE_INSTALL_RPATH="$sdk_prefix/lib" -DBUILD_SHARED_LIBS=ON \
    -DBUILD_EXAMPLES=OFF -DBUILD_UNIT_TESTS=OFF -DBUILD_BENCHMARK=OFF -DWITH_RUST_EXAMPLE=OFF -DUSE_TENT=OFF \
    -DUSE_HTTP=OFF -DUSE_ETCD=OFF -DUSE_REDIS=OFF \
    -DWITH_METRICS=OFF -DUSE_TCP=ON -DUSE_EVENT_DRIVEN_COMPLETION=OFF \
    "${sdk_accel_args[@]}"
cmake --build "$sdk_root/build-mooncake" --target transfer_engine -j "$sdk_jobs"
cmake --install "$sdk_root/build-mooncake"
# Linker stubs cannot provide a physical CUDA completion fence at runtime.
if readelf -d "$sdk_prefix/lib/libtransfer_engine.so" | rg '(RPATH|RUNPATH).*[/]stubs([/:\]]|$)'; then
    echo "CUDA stub directory in native SDK runtime search path" >&2; exit 1
fi
# Test the SDK's actual TLS cache, with a deliberate-leak LSan positive control.
"${CXX:-c++}" --sysroot=/ -std=c++20 -g -fsanitize=address -fno-omit-frame-pointer -pthread \
    -I"$sdk_prefix/include" -I"$sdk_prefix/include/jsoncpp" \
    "$script_dir/../tests/support/native_slice_cache.cpp" \
    -L"$sdk_prefix/lib" -Wl,-rpath,"$sdk_prefix/lib" -ltransfer_engine -lglog \
    -o "$sdk_root/native-slice-cache-test"
sdk_test_library_path=${LD_LIBRARY_PATH:-}
# The cache test is CPU-only. GPU-less image builders can resolve the driver's
# SONAME through the toolkit stub; this path is never installed or used by IO CI.
if ldd "$sdk_prefix/lib/libtransfer_engine.so" | rg -q 'libcuda\.so\.1 => not found'; then
    sdk_cuda_stub=$(sed -n 's/^CUDA_cuda_driver_LIBRARY:FILEPATH=//p' "$sdk_root/build-mooncake/CMakeCache.txt")
    [[ "$sdk_cuda_stub" == */stubs/libcuda.so && -f "$sdk_cuda_stub" ]] || exit 1
    mkdir "$sdk_root/cache-test-stubs"
    ln -s "$sdk_cuda_stub" "$sdk_root/cache-test-stubs/libcuda.so.1"
    sdk_test_library_path="$sdk_root/cache-test-stubs${sdk_test_library_path:+:$sdk_test_library_path}"
fi
LD_LIBRARY_PATH="$sdk_test_library_path" ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
    "$sdk_root/native-slice-cache-test" > "$sdk_root/slice-cache-test.log" 2>&1
if LD_LIBRARY_PATH="$sdk_test_library_path" ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 "$sdk_root/native-slice-cache-test" --leak \
    > "$sdk_root/slice-cache-positive-control.log" 2>&1; then
    echo "Slice leak positive control was not detected" >&2; exit 1
fi
rg -q 'LeakSanitizer: detected memory leaks' "$sdk_root/slice-cache-positive-control.log"
if [[ -d "$sdk_root/cache-test-stubs" ]]; then
    rm "$sdk_root/cache-test-stubs/libcuda.so.1"
    rmdir "$sdk_root/cache-test-stubs"
fi
nm -D "$sdk_prefix/lib/libtransfer_engine.so" | rg ' T (createTransferEngine|submitTransfer|registerLocalMemory)$'
if nm -D "$sdk_prefix/lib/libtransfer_engine.so" | rg ' U (_?Py[A-Za-z_]|PyExc_)'; then
    echo "Unexpected Python dependency in native SDK" >&2
    exit 1
fi
echo "Native SDK: $sdk_prefix/lib/libtransfer_engine.so"
