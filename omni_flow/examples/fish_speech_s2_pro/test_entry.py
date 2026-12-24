from omni_flow.examples.fish_speech_s2_pro.entry import FishSpeechS2ProEntry
from omni_flow.compute_flow.entry.entry import _native_speech_config
from omni_flow.control_flow import native


def segments(body, text):
    entry = object.__new__(FishSpeechS2ProEntry)
    policy = native().RustImplementation("entry.speech_request", _native_speech_config(entry))
    return [part["input"] for part in policy.transform({**body, "input": text})["segments"]]


def test_fish_unconditioned_text_stays_in_one_generation() -> None:
    body = {"split_granularity": "sentence", "max_segment_chars": 4}
    assert segments(body, "第一句。第二句。") == ["第一句。第二句。"]


def test_fish_conditioned_text_may_use_explicit_segmentation() -> None:
    body = {
        "split_granularity": "sentence",
        "max_segment_chars": 0,
        "references": [{"audio_path": "voice.wav", "text": "reference"}],
    }
    assert segments(body, "第一句。第二句。") == [
        "第一句。",
        "第二句。",
    ]
