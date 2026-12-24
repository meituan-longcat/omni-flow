/*
 * Versioned accelerator-neutral C ABI for Data Flow V2 tensor copy/reshard
 * kernel libraries (`tensor_kernels.so`).
 *
 * Both CUDA (`tensor_kernels.cu`) and future AscendC NPU kernel builds export
 * this exact C ABI so Rust `memory::backends::device::{kernel, batch_copy}`
 * loads them through `dlopen`/`dlsym` without backend-specific symbol names.
 */
#ifndef OMNI_FLOW_DATA_FLOW_TENSOR_KERNELS_ABI_H
#define OMNI_FLOW_DATA_FLOW_TENSOR_KERNELS_ABI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OMNI_FLOW_KERNELS_ABI_VERSION_V1 1u

typedef int omni_device_status_t;
typedef void* omni_device_stream_t;

typedef struct OmniByteCopyV1 {
  uint64_t source;
  uint64_t target;
  size_t bytes;
} OmniByteCopyV1;

typedef struct OmniStridedCopyV1 {
  uint64_t src;
  uint64_t dst;
  size_t src_stride;
  size_t dst_stride;
  size_t row_bytes;
  size_t num_rows;
} OmniStridedCopyV1;

uint32_t omni_flow_kernels_abi_version_v1(void);
const char* omni_flow_kernels_backend_kind_v1(void);
bool kvbm_kernels_is_stub_build(void);
bool kvbm_kernels_has_memcpy_batch_async(void);

omni_device_status_t kvbm_kernels_memcpy_batch(
    const void* const* src_ptrs,
    void* const* dst_ptrs,
    size_t size_per_copy,
    size_t num_copies,
    int mode,
    omni_device_stream_t stream);

omni_device_status_t omni_flow_byte_scatter_v1(
    const void* descriptors,
    size_t count,
    omni_device_stream_t stream);

omni_device_status_t omni_flow_strided_copy_v1(
    const void* descriptors,
    size_t count,
    omni_device_stream_t stream);

#ifdef __cplusplus
}
#endif

#endif
