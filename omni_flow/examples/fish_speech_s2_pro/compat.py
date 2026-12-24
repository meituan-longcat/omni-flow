# SPDX-License-Identifier: Apache-2.0
"""Process-local Transformers registration for Fish Speech S2-Pro."""

from __future__ import annotations

from omni_flow.compute_flow.llm.tts.spawn_compat import configure_spawn_sitecustomize


def configure_fish_speech_spawn_compat() -> str:
    """Make spawned SGLang interpreters register Fish configs at startup."""
    return configure_spawn_sitecustomize(__file__)


def register_fish_speech_hf_configs() -> None:
    """Register Fish configs before SGLang asks AutoConfig to read a checkpoint."""
    from transformers import AutoConfig

    from omni_flow.examples.fish_speech_s2_pro.runtime.fish_speech.models.text2semantic.configuration import (
        FishQwen3Config,
        FishQwen3OmniConfig,
    )

    for model_type, config_class in (
        ("fish_qwen3", FishQwen3Config),
        ("fish_qwen3_omni", FishQwen3OmniConfig),
    ):
        try:
            AutoConfig.register(model_type, config_class)
        except ValueError:
            # Registration is process-local and idempotent. Transformers raises
            # when the same model type is already present.
            pass
