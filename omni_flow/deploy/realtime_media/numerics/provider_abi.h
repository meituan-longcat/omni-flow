#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Stable native numerical ABI. All returned handles are owned by the original
// Rust Compute instance. No callbacks, Python, session table or executor here.
uint32_t omni_rt_abi_version(void);
const char* omni_rt_build_description(void);
void* omni_rt_assets_create(const char* ort_library, const char* ten_library,
                           const char* onnx, const char* jit, int torch_threads,
                           char* error, size_t capacity);
void omni_rt_assets_destroy(void* assets);
// backend 1=Silero ONNX, 2=Silero JIT, 3=TEN. Error kind:
// 1=load/OS, 2=runtime, 3=invalid configuration, 4=original TEN assertion.
// 5 with a NONNULL result transfers a partially created detector whose cleanup
// is unconfirmed. It must remain with the original instance owner; no fallback.
void* omni_rt_detector_create(void* assets, uint32_t backend, float threshold,
                             uint32_t* kind, char* error, size_t capacity);
int omni_rt_probability(void* detector, const uint8_t* pcm, size_t bytes,
                        double* value, char* error, size_t capacity);
int omni_rt_reset(void* detector, char* error, size_t capacity);
// Failure leaves the original detector owned; caller must quarantine it.
int omni_rt_detector_destroy(void* detector, char* error, size_t capacity);
#ifdef __cplusplus
}
#endif
