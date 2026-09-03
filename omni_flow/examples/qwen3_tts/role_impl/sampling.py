"""Qwen3-TTS semantic/subtalker sampling streams."""

from omni_flow.compute_flow.llm.tts.sampling import (
    SAMPLING_SEED_MASK,
    derive_sampling_seed,
)


def derive_qwen3_tts_sampling_seeds(seed: int) -> tuple[int, int]:
    if isinstance(seed, bool) or isinstance(seed, float) and not seed.is_integer():
        raise ValueError("Qwen3-TTS seed must be an integer")
    try:
        normalized = int(seed) & SAMPLING_SEED_MASK
    except (TypeError, ValueError) as exc:
        raise ValueError("Qwen3-TTS seed must be an integer") from exc
    return (
        derive_sampling_seed("qwen3-tts", normalized, "semantic"),
        derive_sampling_seed("qwen3-tts", normalized, "subtalker"),
    )


__all__ = ["derive_qwen3_tts_sampling_seeds"]
