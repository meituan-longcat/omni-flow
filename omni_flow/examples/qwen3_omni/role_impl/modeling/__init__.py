"""SGLang model registry entries for Qwen3-Omni Thinker and Talker."""

from .thinker import OmniQwen3OmniThinkerForCausalLM
from .talker import OmniQwen3OmniTalkerForCausalLM

EntryClass = [
    OmniQwen3OmniThinkerForCausalLM,
    OmniQwen3OmniTalkerForCausalLM,
]

__all__ = [
    "EntryClass",
    "OmniQwen3OmniTalkerForCausalLM",
    "OmniQwen3OmniThinkerForCausalLM",
]
