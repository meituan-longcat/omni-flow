"""MiniCPM-o codec sampling rules from the official 4.5 model contract."""

from __future__ import annotations

import torch


REPETITION_WINDOW = 16
CODEC_EOS_ID = 6561


def max_audio_tokens(
    condition_tokens: int,
    *,
    max_position_embeddings: int,
    history_tokens: int = 0,
) -> int:
    """Use every valid Talker position instead of truncating at 2048 frames.

    MiniCPM-o's reference non-streaming helper defaults
    ``tts_max_new_tokens`` to 2048.  At 25 codec frames per second that is an
    81.92 second safety cap, not an EOS derived from the generated text.  A
    longer, otherwise valid story is therefore cut at exactly 1:22.

    The Talker has its own 4096-position context.  Its safe AR budget is the
    remaining context after any retained Talker history and the complete
    Thinker conditioning sequence (text plus its EOS/audio-BOS bridge).
    """

    condition_tokens = int(condition_tokens)
    history_tokens = max(0, int(history_tokens))
    context_tokens = int(max_position_embeddings)
    if condition_tokens < 0:
        raise ValueError("condition_tokens must be >= 0")
    # SGLang's request validator requires prompt + completion to stay
    # *strictly* below context_length. Reserve the terminal position instead
    # of handing it a completion budget that lands exactly on the boundary.
    available = context_tokens - history_tokens - condition_tokens - 1
    if available <= 0:
        raise ValueError(
            "MiniCPM Talker context is exhausted before audio generation: "
            f"context={context_tokens} history={history_tokens} "
            f"conditioning={condition_tokens}"
        )
    return available


def apply_repetition_penalty(
    logits: torch.Tensor,
    history: torch.Tensor,
    *,
    penalty: float,
    window_size: int = REPETITION_WINDOW,
) -> torch.Tensor:
    """Apply MiniCPM's frequency-aware penalty over the recent codec window."""

    if penalty == 1.0 or history.numel() == 0:
        return logits
    recent = history.reshape(-1)[-int(window_size) :].to(
        device=logits.device, dtype=torch.long
    )
    frequency = torch.bincount(recent, minlength=logits.shape[-1]).to(
        dtype=logits.dtype
    )
    alpha = torch.as_tensor(penalty, device=logits.device, dtype=logits.dtype).pow(
        frequency
    )
    return torch.where(logits < 0, logits * alpha, logits / alpha)


def apply_top_k_top_p(
    logits: torch.Tensor,
    *,
    top_k: int,
    top_p: float,
    min_tokens_to_keep: int = 3,
) -> torch.Tensor:
    """Match the official TopP-then-TopK warper order and candidate floor."""

    result = logits.clone()
    if 0.0 < float(top_p) < 1.0:
        ordered, indexes = torch.sort(result, descending=False, dim=-1)
        remove = torch.softmax(ordered, dim=-1).cumsum(dim=-1) <= 1.0 - float(top_p)
        remove[..., -int(min_tokens_to_keep) :] = False
        result.masked_fill_(remove.scatter(-1, indexes, remove), float("-inf"))
    if int(top_k) > 0:
        keep = min(result.shape[-1], max(int(top_k), int(min_tokens_to_keep)))
        threshold = torch.topk(result, keep, dim=-1).values[..., -1, None]
        result.masked_fill_(result < threshold, float("-inf"))
    return result


__all__ = [
    "CODEC_EOS_ID",
    "REPETITION_WINDOW",
    "apply_repetition_penalty",
    "apply_top_k_top_p",
    "max_audio_tokens",
]
