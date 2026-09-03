from omni_flow.examples.fish_speech_s2_pro.entry import FishSpeechS2ProEntry


def test_fish_unconditioned_text_stays_in_one_generation() -> None:
    entry = object.__new__(FishSpeechS2ProEntry)
    body = {"split_granularity": "sentence", "max_segment_chars": 4}
    assert entry.split_request_text(body, "第一句。第二句。") == ["第一句。第二句。"]


def test_fish_conditioned_text_may_use_explicit_segmentation() -> None:
    entry = object.__new__(FishSpeechS2ProEntry)
    body = {
        "split_granularity": "sentence",
        "max_segment_chars": 0,
        "references": [{"audio_path": "voice.wav", "text": "reference"}],
    }
    assert entry.split_request_text(body, "第一句。第二句。") == [
        "第一句。",
        "第二句。",
    ]
