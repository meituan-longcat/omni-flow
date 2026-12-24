from __future__ import annotations

import pytest

from omni_flow.examples.minicpmo_4_5.role_impl.request import (
    build_prompt_layout,
    content_hash,
    messages_with_sentinels,
    normalize_chat_request,
)


class _Tokenizer:
    unk_token_id = 128244

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize,
        add_generation_prompt,
        use_tts_template,
        enable_thinking,
    ):
        assert tokenize is False and add_generation_prompt is True
        assert enable_thinking is False
        return (
            "".join(f"<{item['role']}>{item['content']}" for item in messages)
            + "<assistant>"
            + ("<|tts_bos|>" if use_tts_template else "")
        )

    def encode(self, text, *, add_special_tokens=False):
        assert add_special_tokens is False
        return [1000 + ord(char) for char in text]


def test_sentinels_preserve_cross_modality_order_and_reference_audio():
    messages = [
        {
            "role": "system",
            "content": [
                {"type": "audio_url", "audio_url": {"url": "ref.wav", "id": "reference:v1"}},
                {"type": "text", "text": "voice"},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "a.jpg"}},
                {"type": "text", "text": "then"},
                {"type": "video_url", "video_url": {"url": "v.mp4"}},
                {"type": "audio_url", "audio_url": {"url": "question.wav"}},
            ],
        },
    ]
    layout = build_prompt_layout(_Tokenizer(), messages, audio_enabled=True)
    assert [item.modality for item in layout.media] == [
        "audio",
        "image",
        "video",
        "audio",
    ]
    assert layout.reference_audio == {"url": "ref.wav", "id": "reference:v1"}
    assert len(layout.offsets) == 4
    assert all(layout.input_ids[offset] == 128244 for offset in layout.offsets)
    assert layout.input_ids[-1] != 128244


def test_text_only_layout_does_not_append_tts_suffix():
    layout = build_prompt_layout(
        _Tokenizer(), [{"role": "user", "content": "hello"}], audio_enabled=False
    )
    assert not layout.media
    assert not layout.offsets


def test_realtime_history_continuation_closes_previous_assistant_turn():
    tokenizer = _Tokenizer()
    layout = build_prompt_layout(
        tokenizer,
        [{"role": "user", "content": "next"}],
        audio_enabled=True,
        history_continuation=True,
    )
    prefix = tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
    assert layout.input_ids[: len(prefix)] == prefix


def test_request_defaults_and_sampling_aliases():
    request = normalize_chat_request(
        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 17}
    )
    assert request["modalities"] == ["text", "audio"]
    assert request["sampling_params"]["max_new_tokens"] == 17
    assert request["sampling_params"]["sampling_seed"] == 42
    assert "seed" not in request["sampling_params"]
    assert request["input_extra_infos"]["audio_enabled"] is True


def test_request_preserves_only_supported_native_tts_sampling():
    request = normalize_chat_request(
        {
            "messages": [{"role": "user", "content": "hi"}],
            "tts_sampling_params": {
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "repetition_penalty": 1.1,
                "win_size": 16,
                "min_p": 0.01,
                "tau_r": 0.1,
                "seed": 7,
            },
            "codec_chunk_frames": 25,
        }
    )
    extra = request["input_extra_infos"]
    assert extra["tts_sampling_params"]["temperature"] == 0.7
    assert extra["tts_sampling_params"]["min_p"] == 0.01
    assert extra["tts_sampling_params"]["seed"] == 7
    assert extra["codec_chunk_frames"] == 25

    with pytest.raises(ValueError, match="unsupported tts_sampling_params"):
        normalize_chat_request(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "tts_sampling_params": {"do_sample": True},
            }
        )


def test_content_hash_covers_modality_and_payload():
    assert content_hash("same", modality="image") != content_hash(
        "same", modality="audio"
    )
    assert content_hash("a", modality="image") != content_hash("b", modality="image")
    assert content_hash("a", modality="image") == content_hash("a", modality="image")


def test_invalid_modality_fails_fast():
    with pytest.raises(ValueError, match="unsupported output modality"):
        normalize_chat_request(
            {"messages": [{"role": "user", "content": "hi"}], "modalities": ["video"]}
        )


def test_message_parser_rejects_missing_media_payload():
    with pytest.raises(ValueError, match="missing its payload"):
        messages_with_sentinels([{"role": "user", "content": [{"type": "image_url"}]}])


def test_tool_history_survives_media_sentinel_conversion():
    call = {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": {"city": "北京"}}}
    messages = [
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_1", "name": "lookup", "content": "sunny"},
    ]
    rendered, media = messages_with_sentinels(messages)
    assert not media
    assert rendered[0]["tool_calls"] == [call]
    assert rendered[1] == messages[1]
