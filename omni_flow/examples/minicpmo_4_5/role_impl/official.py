"""Resolve MiniCPM-o components from the official checkpoint remote code.

``trust_remote_code`` resolves the classes shipped with the configured OpenBMB
checkpoint, which is the source of truth for model-specific tensor and
preprocessing contracts.
"""

from __future__ import annotations

import importlib
from functools import lru_cache
from typing import Any


def ensure_official_remote_code_compat() -> None:
    """Avoid a false FlashAttention2-positive from an incomplete installation."""

    import transformers.utils

    try:
        import flash_attn
    except ImportError:
        return
    if not all(
        hasattr(flash_attn, name)
        for name in ("flash_attn_func", "flash_attn_varlen_func")
    ):
        # OpenBMB's official NaViT module gates its optional imports through
        # this Transformers probe.  A namespace-only flash_attn distribution
        # makes the probe return true even though neither kernel is present.
        transformers.utils.is_flash_attn_2_available = lambda: False


@lru_cache(maxsize=4)
def official_config(model_path: str) -> Any:
    from transformers import AutoConfig

    ensure_official_remote_code_compat()
    return AutoConfig.from_pretrained(model_path, trust_remote_code=True)


@lru_cache(maxsize=4)
def official_modeling_module(model_path: str):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    config = official_config(model_path)
    auto_map = dict(getattr(config, "auto_map", None) or {})
    class_ref = auto_map.get("AutoModel") or auto_map.get("AutoModelForCausalLM")
    if not class_ref:
        raise RuntimeError(
            "MiniCPM-o checkpoint config must expose AutoModel remote code"
        )
    model_class = get_class_from_dynamic_module(class_ref, model_path)
    return importlib.import_module(model_class.__module__)


def official_component(model_path: str, name: str):
    module = official_modeling_module(model_path)
    value = getattr(module, name, None)
    if value is None:
        raise RuntimeError(
            f"official MiniCPM-o checkpoint does not expose component {name!r}"
        )
    return value


__all__ = [
    "ensure_official_remote_code_compat",
    "official_component",
    "official_config",
    "official_modeling_module",
]
