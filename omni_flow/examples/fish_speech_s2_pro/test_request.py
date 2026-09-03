import pytest

from omni_flow.compute_flow.llm.tts.request import TtsRequestValidationError
from omni_flow.examples.fish_speech_s2_pro.request import (
    normalize_fish_speech_request,
)


def test_fish_text_and_clone_modes() -> None:
    assert normalize_fish_speech_request({"input": "hello"}).mode == "fish_text"
    cloned = normalize_fish_speech_request(
        {
            "input": "hello",
            "references": [
                {"audio_path": "a.wav", "text": "A"},
                {"audio": "b.wav", "transcript": "B"},
            ],
        }
    )
    assert cloned.mode == "fish_voice_clone"
    assert [ref.text for ref in cloned.references] == ["A", "B"]


def test_fish_clone_requires_transcripts() -> None:
    with pytest.raises(TtsRequestValidationError, match="audio and text"):
        normalize_fish_speech_request({"input": "x", "ref_audio": "a.wav"})


def test_fish_rejects_qwen_request_controls() -> None:
    with pytest.raises(TtsRequestValidationError, match="only valid for Qwen3-TTS"):
        normalize_fish_speech_request({"input": "x", "x_vector_only_mode": True})
