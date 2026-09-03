import pytest

from omni_flow.compute_flow.llm.tts.request import TtsRequestValidationError
from omni_flow.examples.qwen3_tts.request import (
    Qwen3TtsMode,
    Qwen3TtsTaskType,
    build_qwen3_tts_params,
    normalize_qwen3_tts_request,
)


def test_qwen_modes_and_defaults() -> None:
    custom = normalize_qwen3_tts_request({"input": " hello "})
    assert custom.mode is Qwen3TtsMode.CUSTOM_VOICE
    assert custom.task_type is Qwen3TtsTaskType.CUSTOM_VOICE
    assert custom.voice == "Vivian"
    base = normalize_qwen3_tts_request(
        {"input": "hello", "ref_audio": "voice.wav", "ref_text": "prompt"}
    )
    assert base.mode is Qwen3TtsMode.BASE
    assert base.references[0].text == "prompt"
    design = normalize_qwen3_tts_request(
        {"input": "hello", "task_type": "voice_design", "instructions": " warm "}
    )
    assert design.mode is Qwen3TtsMode.VOICE_DESIGN
    assert design.instructions == "warm"


def test_qwen_params_only_send_xvector_for_base() -> None:
    custom = normalize_qwen3_tts_request({"input": "x"})
    base = normalize_qwen3_tts_request(
        {"input": "x", "ref_audio": "voice.wav", "ref_text": "prompt"}
    )
    assert "x_vector_only_mode" not in build_qwen3_tts_params(custom)
    assert build_qwen3_tts_params(base)["x_vector_only_mode"] is False


@pytest.mark.parametrize(
    "payload,message",
    [
        ({"input": "x", "task_type": "Base"}, "reference audio"),
        ({"input": "x", "task_type": "VoiceDesign"}, "instructions"),
        ({"input": "x", "x_vector_only_mode": True}, "only valid"),
    ],
)
def test_qwen_validation(payload, message) -> None:
    with pytest.raises(TtsRequestValidationError, match=message):
        normalize_qwen3_tts_request(payload)
