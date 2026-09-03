"""Qwen3-TTS request preparation without an external scheduler package."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from omni_flow.examples.qwen3_tts.request import (
    Qwen3TtsRequest,
    Qwen3TtsTaskType,
)


QWEN3_TTS_TASK_BASE = "base"
QWEN3_TTS_TASK_CUSTOM_VOICE = "custom_voice"
QWEN3_TTS_TASK_VOICE_DESIGN = "voice_design"


@dataclass(frozen=True)
class Qwen3TTSState:
    text: str
    task_type: str
    language: str
    voice: str | None
    instructions: str | None
    ref_audio: Any = None
    ref_text: str | None = None
    x_vector_only_mode: bool = False
    non_streaming_mode: bool = True


def build_qwen3_tts_state(request: Qwen3TtsRequest) -> Qwen3TTSState:
    task_map = {
        Qwen3TtsTaskType.BASE: QWEN3_TTS_TASK_BASE,
        Qwen3TtsTaskType.CUSTOM_VOICE: QWEN3_TTS_TASK_CUSTOM_VOICE,
        Qwen3TtsTaskType.VOICE_DESIGN: QWEN3_TTS_TASK_VOICE_DESIGN,
    }
    task_type = task_map[request.task_type]
    reference = request.references[0] if request.references else None
    non_streaming = bool(
        request.extra.get(
            "non_streaming_mode",
            task_type != QWEN3_TTS_TASK_BASE,
        )
    )
    return Qwen3TTSState(
        text=request.text,
        task_type=task_type,
        language=request.language or "Auto",
        voice=request.voice,
        instructions=request.instructions,
        ref_audio=reference.audio if reference is not None else None,
        ref_text=reference.text if reference is not None else None,
        x_vector_only_mode=request.x_vector_only_mode,
        non_streaming_mode=non_streaming,
    )


def build_instruct_ids(wrapper: Any, instructions: str | None):
    if not instructions:
        return None
    if hasattr(wrapper, "_build_instruct_text"):
        text = wrapper._build_instruct_text(instructions)
    else:
        text = f"<|im_start|>user\n{instructions}<|im_end|>\n"
    return wrapper._tokenize_texts([text])[0]


def encode_voice_reference(wrapper: Any, state: Qwen3TTSState):
    with torch.no_grad():
        items = wrapper.create_voice_clone_prompt(
            ref_audio=state.ref_audio,
            ref_text=state.ref_text,
            x_vector_only_mode=state.x_vector_only_mode,
        )
    if len(items) != 1:
        raise ValueError("Qwen3-TTS expects exactly one voice-clone prompt")
    return wrapper._prompt_items_to_voice_clone_prompt(items), items[0].ref_text


def validate_model_task(model: Any, state: Qwen3TTSState) -> None:
    model_type = str(getattr(model, "tts_model_type", "base") or "base")
    model_type = model_type.replace("-", "_").strip().lower()
    aliases = {"customvoice": "custom_voice", "voicedesign": "voice_design"}
    model_type = aliases.get(model_type, model_type)
    if model_type != state.task_type:
        raise ValueError(
            f"Qwen3-TTS {model_type} checkpoint does not support {state.task_type}"
        )
