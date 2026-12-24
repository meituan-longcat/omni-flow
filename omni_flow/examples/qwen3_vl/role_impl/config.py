"""Lightweight Qwen3-VL configuration adapters used by the example."""

from __future__ import annotations

from typing import Any, Tuple

DEEPSTACK_EMBEDS_KEY = "input_deepstack_embeds"


def decoder_hidden_and_deepstack_size(config: Any) -> Tuple[int, int]:
    """Return decoder width and packed deepstack width for a Qwen3-VL config."""

    text_config = getattr(config, "text_config", config)
    vision_config = config.vision_config
    hidden_size = int(text_config.hidden_size)
    deepstack_count = len(vision_config.deepstack_visual_indexes or [])
    return hidden_size, hidden_size * deepstack_count


def promote_text_config_fields(config: Any) -> Any:
    """Expose decoder fields while preserving outer VL-specific settings.

    Transformers stores Qwen3-VL decoder settings under ``text_config``, while
    SGLang's Qwen3-VL decoder currently reads both ``config.hidden_size`` and
    ``config.vision_config`` from the same object. Promote only missing text
    fields onto the outer config so both interfaces remain available.
    """

    text_config = getattr(config, "text_config", None)
    if text_config is None:
        return config
    text_values = (
        text_config.to_dict()
        if hasattr(text_config, "to_dict")
        else vars(text_config)
    )
    for name, value in text_values.items():
        if not hasattr(config, name):
            setattr(config, name, value)
    return config


__all__ = ["decoder_hidden_and_deepstack_size", "promote_text_config_fields"]
