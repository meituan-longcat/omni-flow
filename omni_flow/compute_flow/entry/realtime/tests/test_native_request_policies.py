"""Model-owned request policies preserve the realtime graph protocol."""
import pytest
from omni_flow.control_flow import native


@pytest.mark.parametrize("prefill", [False, True])
@pytest.mark.parametrize("base,committed", [(0, 0), (12, 12), (12, 20)])
def test_qwen_realtime_request_history_and_prefill(prefill, base, committed):
    policy = native().RustImplementation("qwen3_omni.realtime_request", {})
    content = [{"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64,AA=="}},
               {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}}]
    value = {"content": content, "instructions": "system", "base_step": base,
             "prefill_only": prefill, "committed_step": committed, "committed_token_id": 42,
             "codec_chunk_frames": 5, "sampling": {"temperature": 0.3, "regex": "[a-z]+"},
             "talker_sampling": {"top_k": 10}, "model": "test", "voice": "Ethan"}
    result = policy.transform(value)
    assert result["messages"][-1] == {"role": "user", "content": content}
    assert len(result["messages"]) == (2 if base == 0 else 1)
    assert result["sampling_params"]["max_new_tokens"] == (0 if prefill else 2048)
    assert result["sampling_params"]["regex"] == "[a-z]+"
    assert result["step"] == base
    extra = result["input_extra_infos"]
    assert extra["realtime_previous_token_id"] == (42 if base == committed else None)
    assert extra["audio_enabled"] is not prefill
    assert extra["talker_sampling_params"] == {"top_k": 10}
    assert value["sampling"] == {"temperature": 0.3, "regex": "[a-z]+"}


@pytest.mark.parametrize("prefill", [False, True])
@pytest.mark.parametrize("include", [False, True])
@pytest.mark.parametrize("official", [None, {"role": "system", "content": "official"}])
def test_minicpm_realtime_request_media_order_and_talker_reset(prefill, include, official):
    policy = native().RustImplementation("minicpmo.realtime_request", {})
    image = {"type": "image_url", "image_url": {"url": "image"}}
    audio = {"type": "audio_url", "audio_url": {"url": "audio"}}
    result = policy.transform({"images": [image], "audio": audio, "include_system": include,
        "system_message": official, "instructions": "fallback", "reference_audio": "reference",
        "base_step": 20, "prefill_only": prefill, "sampling": {"temperature": 0.2}, "model": "test"})
    assert result["messages"][-1]["content"] == [image, audio]
    if include:
        assert result["messages"][0] == (official or {"role": "system", "content": "fallback"})
    else:
        assert len(result["messages"]) == 1
    assert result["step"] == 20
    assert result["talker_step"] == 0
    assert result["sampling_params"]["max_new_tokens"] == (0 if prefill else 512)
    assert result["input_extra_infos"] == {"realtime": True, "realtime_prefill": prefill,
        "history_continuation": not include, "video_frames": 1, "reference_audio": "reference"}


@pytest.mark.parametrize("rate", [8000, 16000, 24000, 48000])
@pytest.mark.parametrize("pcm", [b"", b"\x00\x80\xff\x7f", b"\x12\x34" * 1024])
def test_native_realtime_media_matches_standard_wav(rate, pcm):
    import base64
    import io
    import wave
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(pcm)
    expected = output.getvalue()
    assert native().audio_wav_bytes(pcm, rate) == expected
    images = [b"\xff\xd8first\xff\xd9", b"\xff\xd8second\xff\xd9"]
    media = native().realtime_media(pcm, rate, images)
    assert base64.b64decode(media["audio"]["audio_url"]["url"].split(",", 1)[1]) == expected
    assert [base64.b64decode(item["image_url"]["url"].split(",", 1)[1]) for item in media["images"]] == images


def test_native_wav_rejects_invalid_pcm_contract():
    for pcm, rate in [(b"x", 16000), (b"", 0), (b"", 2**32 - 1)]:
        with pytest.raises(ValueError):
            native().audio_wav_bytes(pcm, rate)
