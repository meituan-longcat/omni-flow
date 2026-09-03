from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.llm.tts.modeling import (
    combine_decode_feedback_embeddings,
    hash_audio_code_rows,
    mask_finished_audio_codes,
    resolve_decode_feedback_embeddings,
)
from omni_flow.compute_flow.llm.tts.test_support import (
    complete_tts_request_cache_config,
)
from omni_flow.compute_flow.utils.gen_page_ids import HISTORY_INPUT_EMBS_KEY


def _batch(feedback=None):
    cache = {} if feedback is None else {HISTORY_INPUT_EMBS_KEY: feedback}
    return SimpleNamespace(request_cache_input=cache)


def test_decode_uses_request_cache_feedback_instead_of_semantic_token_ids():
    input_ids = torch.tensor([2150, 2047])
    feedback = torch.randn(2, 4)

    result = resolve_decode_feedback_embeddings(
        input_ids, _batch(feedback), hidden_size=4
    )

    assert result is feedback


def test_decode_keeps_explicit_input_embeddings():
    explicit = torch.randn(2, 4)

    result = resolve_decode_feedback_embeddings(
        torch.tensor([2150, 2047]),
        _batch(),
        hidden_size=4,
        input_embeds=explicit,
    )

    assert result is explicit


def test_finished_audio_codes_use_row_mask_without_mutating_graph_view():
    graph_output = torch.arange(24, dtype=torch.int64).reshape(3, 8)
    original = graph_output.clone()

    result = mask_finished_audio_codes(graph_output, torch.tensor([False, True, False]))

    torch.testing.assert_close(result[0], original[0])
    torch.testing.assert_close(result[1], torch.full((8,), -1, dtype=torch.int64))
    torch.testing.assert_close(result[2], original[2])
    torch.testing.assert_close(graph_output, original)


def test_audio_feedback_hash_covers_every_codebook():
    semantic = torch.tensor([11, 11])
    codes = torch.tensor([[11, 2, 3], [11, 2, 4]])

    result = hash_audio_code_rows(semantic, codes)

    assert result.shape == (2, 1)
    assert result.dtype == torch.int32
    assert int(result[0]) != int(result[1])


def test_decode_rejects_missing_request_cache_feedback():
    with pytest.raises(RuntimeError, match="requires history_input_embs"):
        resolve_decode_feedback_embeddings(
            torch.tensor([2150]), _batch(), hidden_size=4
        )


def test_decode_rejects_misaligned_request_cache_feedback():
    with pytest.raises(RuntimeError, match="feedback shape mismatch"):
        resolve_decode_feedback_embeddings(
            torch.tensor([2150, 2047]), _batch(torch.randn(1, 4)), hidden_size=4
        )


def test_decode_feedback_adds_request_local_trailing_text_by_step():
    codec = torch.tensor([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]])
    trailing = [
        torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        torch.tensor([[5.0, 6.0]]),
        torch.tensor([[7.0, 8.0]]),
    ]
    pads = [
        torch.tensor([101.0, 102.0]),
        torch.tensor([103.0, 104.0]),
        torch.tensor([105.0, 106.0]),
    ]

    result = combine_decode_feedback_embeddings(
        codec, trailing, generation_steps=[1, 0, 4], pad_embeddings=pads
    )

    torch.testing.assert_close(
        result,
        torch.tensor([[13.0, 24.0], [35.0, 46.0], [155.0, 166.0]]),
    )


def test_decode_feedback_rejects_batch_metadata_mismatch():
    with pytest.raises(ValueError, match="metadata does not match"):
        combine_decode_feedback_embeddings(
            torch.zeros(2, 4),
            [torch.zeros(1, 4)],
            generation_steps=[0, 0],
            pad_embeddings=[torch.zeros(4), torch.zeros(4)],
        )


def _tts_schema_backend(*, audio_code_width=10):
    from omni_flow.compute_flow.llm.tts.backend import TtsSglangBackend

    backend = object.__new__(TtsSglangBackend)
    backend.history_input_ids_key = "history_input_ids"
    backend.history_input_hash_ids_key = "history_input_hash_ids"
    backend.history_input_embs_key = "history_input_embs"
    backend.audio_code_width = audio_code_width
    return backend


def test_tts_request_cache_schema_includes_token_and_embedding_feedback():
    backend = _tts_schema_backend(audio_code_width=10)
    config = complete_tts_request_cache_config(
        hidden_size=2560, audio_code_width=10
    )
    expected = {key: list(value) for key, value in config.items()}

    backend._configure_request_cache_config(
        config, model_hidden_size=2560, model_dtype="bfloat16"
    )

    assert config == expected


@pytest.mark.parametrize(
    "feedback",
    [
        None,
        [],
        ["audio_codes"],
        ["history_input_embs", "audio_codes"],
    ],
    ids=("missing", "empty", "different-field", "extra-field"),
)
def test_tts_request_cache_schema_requires_exact_explicit_feedback(feedback):
    backend = _tts_schema_backend(audio_code_width=10)
    config = complete_tts_request_cache_config(
        hidden_size=2560, audio_code_width=10
    )
    if feedback is None:
        config.pop("request_cache_feedback_names")
    else:
        config["request_cache_feedback_names"] = feedback

    with pytest.raises(ValueError, match="request_cache_feedback_names"):
        backend._configure_request_cache_config(
            config, model_hidden_size=2560, model_dtype="bfloat16"
        )


def test_tts_request_cache_schema_is_idempotent_for_exact_feedback():
    backend = _tts_schema_backend(audio_code_width=10)
    config = complete_tts_request_cache_config(
        hidden_size=2560, audio_code_width=10
    )
    expected = {key: list(value) for key, value in config.items()}

    for _ in range(2):
        backend._configure_request_cache_config(
            config, model_hidden_size=2560, model_dtype="bfloat16"
        )

    assert config == expected


def test_tts_schema_checks_raw_authoring_before_framework_history_injection():
    backend = _tts_schema_backend(audio_code_width=10)
    runtime_config = complete_tts_request_cache_config(
        hidden_size=2560, audio_code_width=10
    )
    authored = complete_tts_request_cache_config(
        hidden_size=2560, audio_code_width=10
    )
    authored["request_cache_name_dtype_dim"].remove(
        "history_input_hash_ids,int32,1"
    )
    authored["request_cache_output_names"].remove("history_input_hash_ids")
    backend._authored_tts_request_cache_config = authored

    with pytest.raises(ValueError, match="history_input_hash_ids"):
        backend._configure_request_cache_config(
            runtime_config, model_hidden_size=2560, model_dtype="bfloat16"
        )


def test_tts_request_cache_schema_allows_predeclared_model_specific_fields():
    backend = _tts_schema_backend(audio_code_width=16)
    config = complete_tts_request_cache_config(
        hidden_size=1024, audio_code_width=16
    )
    config["request_cache_name_dtype_dim"].append(
        "talker_mrope_positions,int64,3"
    )
    config["request_cache_input_names"].append("talker_mrope_positions")
    config["request_cache_output_names"].append("talker_mrope_positions")
    expected = {key: list(value) for key, value in config.items()}

    backend._configure_request_cache_config(
        config, model_hidden_size=1024, model_dtype="bfloat16"
    )

    assert config == expected


@pytest.mark.parametrize(
    "defect",
    [
        "missing-layout-section",
        "missing-input-section",
        "missing-output-section",
        "missing-server-section",
        "missing-history-layout",
        "missing-input-field",
        "missing-output-field",
        "missing-audio-layout",
        "missing-audio-output",
        "missing-audio-server-output",
        "embedding-dtype-mismatch",
        "embedding-dim-mismatch",
        "audio-dtype-mismatch",
        "audio-dim-mismatch",
    ],
)
def test_tts_request_cache_schema_rejects_incomplete_or_mismatched_layout(defect):
    backend = _tts_schema_backend(audio_code_width=10)
    config = complete_tts_request_cache_config(
        hidden_size=2560, audio_code_width=10
    )

    if defect == "missing-layout-section":
        config.pop("request_cache_name_dtype_dim")
    elif defect == "missing-input-section":
        config.pop("request_cache_input_names")
    elif defect == "missing-output-section":
        config.pop("request_cache_output_names")
    elif defect == "missing-server-section":
        config.pop("request_cache_server_output_names")
    elif defect == "missing-history-layout":
        config["request_cache_name_dtype_dim"].remove(
            "history_input_hash_ids,int32,1"
        )
    elif defect == "missing-input-field":
        config["request_cache_input_names"].remove("history_input_embs")
    elif defect == "missing-output-field":
        config["request_cache_output_names"].remove("history_input_hash_ids")
    elif defect == "missing-audio-layout":
        config["request_cache_name_dtype_dim"].remove("audio_codes,int64,10")
    elif defect == "missing-audio-output":
        config["request_cache_output_names"].remove("audio_codes")
    elif defect == "missing-audio-server-output":
        config["request_cache_server_output_names"].remove("audio_codes")
    elif defect == "embedding-dtype-mismatch":
        config["request_cache_name_dtype_dim"][2] = (
            "history_input_embs,float16,2560"
        )
    elif defect == "embedding-dim-mismatch":
        config["request_cache_name_dtype_dim"][2] = (
            "history_input_embs,bfloat16,2559"
        )
    elif defect == "audio-dtype-mismatch":
        config["request_cache_name_dtype_dim"][3] = "audio_codes,int32,10"
    elif defect == "audio-dim-mismatch":
        config["request_cache_name_dtype_dim"][3] = "audio_codes,int64,9"

    with pytest.raises(ValueError):
        backend._configure_request_cache_config(
            config, model_hidden_size=2560, model_dtype="bfloat16"
        )
