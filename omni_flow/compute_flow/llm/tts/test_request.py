import json

import pytest

from omni_flow.compute_flow.llm.tts.request import (
    TtsRequestValidationError,
    parse_tts_request,
)


def test_common_request_parses_transport_sampling_and_references() -> None:
    request = parse_tts_request(
        json.dumps(
            {
                "input": " one. two. ",
                "ref_audio": "voice.wav",
                "ref_text": "reference",
                "stream": True,
                "response_format": "pcm",
                "stream_format": "ndjson",
                "token_count": 12,
                "split_granularity": "sentence",
            }
        ),
        model_family="test_tts",
    )
    assert request.text == "one. two."
    assert request.model_family == "test_tts"
    assert request.references[0].text == "reference"
    assert request.stream_format == "json"
    assert request.sampling.duration_tokens == 12


def test_common_request_does_not_embed_audio_in_aux_spec() -> None:
    request = parse_tts_request(
        {"input": "x", "ref_audio": b"large-audio", "ref_text": "x"},
        model_family="test_tts",
    )
    spec = request.to_aux_spec()
    assert b"large-audio" not in repr(spec).encode()
    assert spec["reference_count"] == 1


def test_common_request_validates_cross_field_contracts() -> None:
    with pytest.raises(TtsRequestValidationError, match="requires response_format"):
        parse_tts_request(
            {"input": "x", "stream": True, "response_format": "wav"},
            model_family="test_tts",
        )
    with pytest.raises(TtsRequestValidationError, match="conflict"):
        parse_tts_request(
            {"input": "x", "token_count": 3, "duration_tokens": 4},
            model_family="test_tts",
        )
    with pytest.raises(TtsRequestValidationError, match="unknown"):
        parse_tts_request(
            {"input": "x", "typo": 1},
            model_family="test_tts",
            strict=True,
        )
