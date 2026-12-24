#ifndef OMNI_TORCH_COLLECTIVE_ABI_H
#define OMNI_TORCH_COLLECTIVE_ABI_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define OMNI_TORCH_COLLECTIVE_ABI 1u
#define OMNI_TORCH_GATHER_U8 1u
#define OMNI_TORCH_MAX_I64 2u
#define OMNI_TORCH_MAX_FRAME_BYTES (32u*1024u*1024u)
/* Result bytes are borrowed only during done(). 0 = physical success;
 * 1 = rejected before work; 2 = physical completion unconfirmed. Unknown
 * retains native work/tensors/group; neither side may destroy/abort the group. */
typedef void (*OmniTorchDone)(void*, uint32_t, const uint8_t*, size_t);
typedef struct OmniTorchCollectiveV1 {
  uint32_t version;
  uint32_t struct_size;
  uint64_t torch_abi;
  uint64_t max_frame_bytes;
  /* Startup only: original PyObject* with GIL held. Keeps native intrusive
   * references, not the Python wrapper. rank/size are original group ranks. */
  void* (*bind)(void*, int64_t, int64_t, char*, size_t);
  void (*release)(void*);
  /* Copies input before returning; always consumes done/context exactly once.
   * Runtime submission and completion never acquire GIL or call Python. */
  void (*submit)(void*, uint32_t, const uint8_t*, size_t, void*, OmniTorchDone);
} OmniTorchCollectiveV1;
const OmniTorchCollectiveV1* omni_torch_collective_v1(void);
#ifdef __cplusplus
}
#endif
#endif
