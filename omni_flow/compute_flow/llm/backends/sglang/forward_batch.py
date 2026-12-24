# SPDX-License-Identifier: Apache-2.0
"""SGLang numerical batch views over the existing native resource owner."""
from __future__ import annotations
import torch
from omni_flow.compute_flow.llm.resident_forward_spec import (
    ForwardSpec, _prepare_batch_tensors, forward_layout,
)


def _kernel_slot_ids(slot_ids, provider):
    """Translate MM actor token slots to SGLang's dummy-page-offset address space."""
    # The provider exposes physical addressing metadata under this name.
    # Native MM slots already include the reserved page (offset zero).
    allocator = getattr(provider, "token_to_kv_pool_allocator", None)
    if allocator is None:
        allocator = getattr(provider, "kv_allocator", None)
    dummy_pages = int(getattr(allocator, "dummy_page_offset", 0) or 0)
    page_size = int(getattr(allocator, "page_size", 1) or 1)
    if dummy_pages:
        return slot_ids + dummy_pages * page_size
    return slot_ids


def _request_row_offset(provider):
    pool = provider.req_to_token_pool
    offset = getattr(pool, "reserved_row_count", 0)
    if type(offset) is not int or offset < 0:
        raise ValueError("invalid declared SGLang request-row reservation")
    return offset


def _build_forward_batch(spec: ForwardSpec, input_ids, slot_ids, provider, device, prepared_tensors=None):
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode, CaptureHiddenMode

    # Parent/MM slots are relative to the real KV region. SGLang reserves one
    # or more leading dummy pages, normally translated by OmniKVAllocator; this
    # Scheduler-bypass path must perform the same translation explicitly.
    slot_ids = _kernel_slot_ids(slot_ids, provider)
    fmode = ForwardMode.EXTEND if spec.forward_mode == "extend" else ForwardMode.DECODE
    cmode = CaptureHiddenMode.FULL if spec.capture_hidden_mode == "all" else CaptureHiddenMode.LAST

    tensors = prepared_tensors if prepared_tensors is not None else _prepare_batch_tensors(forward_layout(spec), device)
    offset = _request_row_offset(provider)
    if provider.req_to_token_pool is not None:
        capacity = provider.req_to_token_pool.req_to_token.shape[0]
        if any(row + offset >= capacity for row in spec.req_pool_indices):
            raise ValueError("logical request rows exceed the non-reserved SGLang pool")
    if offset:
        tensors = dict(tensors)
        tensors["req_pool_indices"] = tensors["req_pool_indices"] + offset
    req_pool_cpu = [int(row) + offset for row in spec.req_pool_indices]
    batch = ForwardBatch(
        forward_mode=fmode,
        batch_size=spec.batch_size,
        input_ids=input_ids,
        out_cache_loc=slot_ids,
        seq_lens_sum=int(sum(spec.seq_lens)),
        return_logprob=False,
        capture_hidden_mode=cmode,
        extend_num_tokens=sum(spec.extend_seq_lens),
        extend_start_loc=torch.cumsum(tensors["extend_seq_lens"], dim=0, dtype=torch.int32) - tensors["extend_seq_lens"],
        **tensors,
    )
    batch.extend_seq_lens_cpu = [int(x) for x in spec.extend_seq_lens]
    batch.extend_prefix_lens_cpu = [int(x) for x in spec.extend_prefix_lens]
    batch.req_pool_indices_cpu = torch.tensor(req_pool_cpu, dtype=torch.int32)
    return batch


def _write_req_to_token(spec, fb, prefix_slot_ids, provider) -> None:
    """Populate ``req_to_token`` for prefix-KV reuse (worker-side).

    The backbone bypasses sglang's Scheduler, so ``req_to_token`` — the
    per-request map from logical token position → KV-pool slot id that the
    attention kernel reads to gather prefix K/V — is never written by the
    normal ``prepare_for_extend`` pipeline. With ``prefix_len == 0`` that's
    fine (nothing to gather). When a row carries a non-zero prefix we must
    fill, per request row ``r`` at ``req_pool_indices[r]``:

      * ``[0:prefix_len]``        ← ``prefix_slot_ids`` slice for this row
      * ``[prefix_len:seq_len]``  ← ``out_cache_loc`` slice (the freshly
                                     allocated extend slots, == fb.out_cache_loc)

    ``prefix_slot_ids`` is the flat per-row concatenation of resident
    prefix slot ids (length == sum(extend_prefix_lens)); ``fb.out_cache_loc``
    is the flat per-row concatenation of extend slot ids (length ==
    sum(extend_seq_lens)). Both are sliced by walking the per-row lengths.

    No-op when every ``extend_prefix_lens`` is 0 (guarded by the caller).
    """
    req_to_token = provider.req_to_token_pool.req_to_token
    out_cache_loc = fb.out_cache_loc
    device = req_to_token.device
    if prefix_slot_ids is not None:
        prefix_slot_ids = _kernel_slot_ids(
            prefix_slot_ids.to(device, non_blocking=True), provider
        )
    expected_prefix_slots = sum(int(x) for x in spec.extend_prefix_lens)
    actual_prefix_slots = (
        int(prefix_slot_ids.numel()) if prefix_slot_ids is not None else 0
    )
    if actual_prefix_slots != expected_prefix_slots:
        raise RuntimeError(
            "[backbone] prefix slot count mismatch: "
            f"expected={expected_prefix_slots}, actual={actual_prefix_slots}"
        )
    out_cache_loc = out_cache_loc.to(device, non_blocking=True)
    expected_extend_slots = sum(int(x) for x in spec.extend_seq_lens)
    if int(out_cache_loc.numel()) != expected_extend_slots:
        raise RuntimeError(
            "[backbone] extend slot count mismatch: "
            f"expected={expected_extend_slots}, actual={int(out_cache_loc.numel())}"
        )

    prefix_off = 0  # cursor into the flat prefix_slot_ids
    extend_off = 0  # cursor into the flat out_cache_loc
    for r in range(spec.batch_size):
        prefix_len = int(spec.extend_prefix_lens[r])
        extend_len = int(spec.extend_seq_lens[r])
        req_idx = int(spec.req_pool_indices[r]) + _request_row_offset(provider)
        if req_idx >= int(req_to_token.shape[0]):
            raise RuntimeError(
                f"[backbone] req_pool_indices[{r}]={req_idx} is out of range"
            )
        if prefix_len + extend_len > int(req_to_token.shape[1]):
            raise RuntimeError(
                f"[backbone] row {r} length exceeds req_to_token capacity: "
                f"prefix_len={prefix_len}, extend_len={extend_len}, "
                f"total_len={prefix_len + extend_len}, "
                f"capacity={int(req_to_token.shape[1])}"
            )
        if prefix_len > 0:
            if prefix_slot_ids is None:
                raise RuntimeError(
                    f"[backbone] row {r} has prefix_len={prefix_len} but no "
                    "prefix_slot_ids supplied"
                )
            req_to_token[req_idx, :prefix_len] = prefix_slot_ids[
                prefix_off : prefix_off + prefix_len
            ]
        req_to_token[req_idx, prefix_len : prefix_len + extend_len] = (
            out_cache_loc[extend_off : extend_off + extend_len]
        )
        prefix_off += prefix_len
        extend_off += extend_len
