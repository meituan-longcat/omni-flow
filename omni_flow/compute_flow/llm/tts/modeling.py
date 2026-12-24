"""Shared model-side helpers for autoregressive TTS feedback."""

from __future__ import annotations

from typing import Any

import torch

from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_EMBS_KEY

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _hash_audio_code_rows_kernel(
        SEMANTIC_PTR,
        CODES_PTR,
        OUT_PTR,
        B,
        stride_c_row,
        CODEBOOKS: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= B:
            return
        mod = 2147483647
        val = (tl.load(SEMANTIC_PTR + row).to(tl.int64) + 2) % mod
        val = tl.where(val < 0, val + mod, val)
        base = CODES_PTR + row * stride_c_row
        for c in tl.static_range(CODEBOOKS):
            col = tl.load(base + c).to(tl.int64)
            val = (val * 1000003 + col + 2) % mod
            val = tl.where(val < 0, val + mod, val)
        tl.store(OUT_PTR + row, val.to(tl.int32))


def hash_audio_code_rows(
    semantic_ids: torch.Tensor, audio_codes: torch.Tensor
) -> torch.Tensor:
    """Build one content hash per autoregressive audio feedback row.

    A semantic token alone does not identify the next TTS model input: the
    feedback embedding also contains every residual/VQ codebook.  Folding all
    codebooks prevents external prefix cache hits from aliasing acoustically
    different feedback states which happen to share a semantic token.
    """
    if audio_codes.ndim != 2:
        raise ValueError("audio_codes must have shape [batch, codebooks]")
    semantic_ids = semantic_ids.reshape(-1)
    if int(semantic_ids.shape[0]) != int(audio_codes.shape[0]):
        raise ValueError("semantic IDs do not match audio code batch")

    num_codebooks = int(audio_codes.shape[1])
    if (
        _HAS_TRITON
        and semantic_ids.is_cuda
        and audio_codes.is_cuda
        and semantic_ids.device == audio_codes.device
        and num_codebooks > 0
    ):
        sem = semantic_ids.reshape(-1).contiguous()
        codes = audio_codes.contiguous()
        batch_size = int(codes.shape[0])
        out = torch.empty((batch_size, 1), dtype=torch.int32, device=codes.device)
        if batch_size > 0:
            _hash_audio_code_rows_kernel[(batch_size,)](
                sem, codes, out, batch_size, codes.stride(0), CODEBOOKS=num_codebooks
            )
        return out

    modulus = 2_147_483_647
    value = torch.remainder(semantic_ids.to(torch.int64) + 2, modulus)
    for column in audio_codes.to(torch.int64).unbind(dim=1):
        value = torch.remainder(value * 1_000_003 + column + 2, modulus)
    return value.to(torch.int32).reshape(-1, 1)


def mask_finished_audio_codes(
    audio_codes: torch.Tensor, finished: torch.Tensor
) -> torch.Tensor:
    """Replace every codebook value for finished batch rows with ``-1``.

    Use an elementwise mask rather than boolean advanced-index assignment.
    The latter dispatches a scatter kernel and is unsafe when ``audio_codes``
    is a view returned by a nested CUDA Graph under overlap scheduling.
    """
    if audio_codes.ndim != 2:
        raise ValueError("audio_codes must have shape [batch, codebooks]")
    finished = finished.reshape(-1)
    if finished.dtype != torch.bool:
        raise ValueError("finished must be a boolean tensor")
    if int(finished.shape[0]) != int(audio_codes.shape[0]):
        raise ValueError("finished mask does not match audio code batch")
    return audio_codes.masked_fill(finished.unsqueeze(1), -1)


def combine_decode_feedback_embeddings(
    codec_feedback: torch.Tensor,
    trailing_text_hidden: list[torch.Tensor],
    generation_steps: list[int],
    pad_embeddings: list[torch.Tensor],
) -> torch.Tensor:
    """Add the per-request text stream to autoregressive codec feedback.

    TTS decoders commonly feed the embeddings of the generated codec groups
    back into the language backbone. Models such as Qwen3-TTS additionally
    require the aligned text embedding at every generation step. Trailing
    text has a different length for every request, so selection happens by
    batch row before the fixed-width result is written to RequestCache.
    """
    if codec_feedback.ndim != 2:
        raise ValueError("codec_feedback must have shape [batch, hidden]")
    batch_size = int(codec_feedback.shape[0])
    if not (
        len(trailing_text_hidden)
        == len(generation_steps)
        == len(pad_embeddings)
        == batch_size
    ):
        raise ValueError("TTS feedback metadata does not match decode batch")
    text_rows = []
    hidden_size = int(codec_feedback.shape[1])
    for trailing, step, pad in zip(
        trailing_text_hidden, generation_steps, pad_embeddings
    ):
        if trailing.ndim != 2 or int(trailing.shape[1]) != hidden_size:
            raise ValueError(
                "trailing_text_hidden must have shape [steps, hidden]"
            )
        pad = pad.reshape(-1)
        if int(pad.numel()) != hidden_size:
            raise ValueError("TTS pad embedding hidden size mismatch")
        step = int(step)
        if step < 0:
            raise ValueError("TTS generation step must be non-negative")
        text_rows.append(trailing[step] if step < len(trailing) else pad)

    text_feedback = torch.stack(text_rows, dim=0).to(
        device=codec_feedback.device, dtype=codec_feedback.dtype
    )
    return codec_feedback + text_feedback


def resolve_decode_feedback_embeddings(
    input_ids: torch.Tensor,
    forward_batch: Any,
    *,
    hidden_size: int,
    input_embeds: torch.Tensor | None = None,
) -> torch.Tensor:
    """Resolve one cached feedback embedding for every TTS decode row.

    SGLang ``input_ids`` contain sampled codec IDs.  They must not be reused as
    row IDs for a small staging embedding indexed by decode batch position.
    """
    if input_embeds is not None:
        return input_embeds

    cache_inputs = getattr(forward_batch, "request_cache_input", {}) or {}
    feedback = cache_inputs.get(SEQUENCE_INPUT_EMBS_KEY)
    if feedback is None:
        raise RuntimeError(
            "TTS decode requires input_embs from OmniFlow RequestCache"
        )

    expected_shape = (input_ids.numel(), int(hidden_size))
    if tuple(feedback.shape) != expected_shape:
        raise RuntimeError(
            "TTS decode feedback shape mismatch: "
            f"got {tuple(feedback.shape)}, expected {expected_shape}"
        )
    return feedback
