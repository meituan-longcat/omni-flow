"""Model-side feedback computation; bridge ownership is tested through native services."""
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from omni_flow.examples.qwen3_omni.role_impl.modeling.talker import (
    OmniQwen3OmniTalkerForCausalLM, _ThinkerEmbeddingRows,
)
from omni_flow.examples.qwen3_omni.role_impl.layout import (
    TALKER_CODEC_TOKEN_IDS_KEY, TALKER_INPUT_FEEDBACK, TALKER_INPUT_HIDDEN,
    TALKER_INPUT_MODE_KEY, TALKER_INPUT_TEXT, TALKER_INPUT_TEXT_CODEC,
    TALKER_THINKER_HIDDEN_KEY, TALKER_THINKER_TOKEN_IDS_KEY,
)

def test_thinker_embedding_rows_use_official_scalar_indexing(tmp_path):
    weights = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    shard = "model.safetensors"
    save_file({"thinker.model.embed_tokens.weight": weights}, tmp_path / shard)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "thinker.model.embed_tokens.weight": shard,
                }
            }
        ),
        encoding="utf-8",
    )
    source = _ThinkerEmbeddingRows(str(tmp_path))

    # SGLang can temporarily expose -1 as its future-token reference.  The
    # official scalar safetensors lookup resolves it to the final row.
    actual = source.get(torch.tensor([2, -1, 2]))

    assert torch.equal(actual, weights[[2, -1, 2]])
    with pytest.raises(IndexError, match="invalid Thinker embedding row 6"):
        source.get(torch.tensor([6]))


def test_segment_text_feedback_is_request_local_and_final_injects_one_tts_eos():
    model = object.__new__(OmniQwen3OmniTalkerForCausalLM)
    object.__setattr__(
        model,
        "root_config",
        SimpleNamespace(
            im_end_token_id=99,
            tts_eos_token_id=100,
            tts_pad_token_id=101,
        ),
    )
    object.__setattr__(model, "_thinker_rows", lambda ids: ids.float().view(-1, 1))
    object.__setattr__(model, "text_projection", lambda rows: rows + 100)
    object.__setattr__(
        model,
        "_tts_special_embeddings",
        lambda: (torch.tensor([10.0]), torch.tensor([20.0]), torch.tensor([30.0])),
    )
    request = SimpleNamespace(
        rid="request",
        input_extra_infos={"omni_flow": {
            "bridge_sequence_no": 1, "bridge_generation_id": "generation",
            "bridge_is_final": True, "talker_input_ids": [1, 2, 99],
        }},
    )

    rows = [
        model._request_text_feedback(request, step)[0].item()
        for step in range(3)
    ]

    assert rows == [101.0, 102.0, 20.0]
    assert model._live_codec_eos_allowed(request) is True


def test_segment_text_feedback_is_idempotent_for_replayed_generation_steps():
    model = object.__new__(OmniQwen3OmniTalkerForCausalLM)
    object.__setattr__(
        model,
        "root_config",
        SimpleNamespace(
            im_end_token_id=99,
            tts_eos_token_id=100,
            tts_pad_token_id=101,
        ),
    )
    object.__setattr__(model, "_thinker_rows", lambda ids: ids.float().view(-1, 1))
    object.__setattr__(model, "text_projection", lambda rows: rows + 100)
    object.__setattr__(
        model,
        "_tts_special_embeddings",
        lambda: (torch.tensor([10.0]), torch.tensor([20.0]), torch.tensor([30.0])),
    )
    request = SimpleNamespace(
        rid="request",
        input_extra_infos={"omni_flow": {
            "bridge_sequence_no": 1, "bridge_generation_id": "generation",
            "bridge_is_final": True, "talker_input_ids": [1, 2],
        }},
    )

    # Chunked prefill can replay sample() at one cache position. The replay
    # must select the same conditioning row instead of consuming the next one.
    rows = [
        model._request_text_feedback(request, step)[0].item()
        for step in (0, 0, 1, 1, 2, 2, 3)
    ]

    assert rows == [101.0, 101.0, 102.0, 102.0, 20.0, 20.0, 30.0]
    assert model._live_codec_eos_allowed(request) is True


def test_chunked_prefill_sample_does_not_advance_real_generation_step():
    model = object.__new__(OmniQwen3OmniTalkerForCausalLM)
    req = SimpleNamespace(
        input_extra_infos={
            "omni_flow": {
                "qwen3_omni_talker_mrope_decode_base": [10, 20, 30]
            }
        },
        output_ids=[],
        inflight_middle_chunks=2,
    )
    batch = SimpleNamespace(reqs=[req])
    packed = torch.zeros(1, 3, dtype=torch.long)

    first = model._positions_for_sample(batch, packed)
    req.inflight_middle_chunks = 1
    second = model._positions_for_sample(batch, packed)
    req.inflight_middle_chunks = 0
    real_first = model._positions_for_sample(batch, packed)
    real_second = model._positions_for_sample(batch, packed)

    expected_first = torch.tensor([[10, 20, 30]])
    torch.testing.assert_close(first, expected_first)
    torch.testing.assert_close(second, expected_first)
    torch.testing.assert_close(real_first, expected_first)
    torch.testing.assert_close(real_second, torch.tensor([[11, 21, 31]]))


def test_talker_projects_typed_prompt_history_inside_model_forward():
    model = object.__new__(OmniQwen3OmniTalkerForCausalLM)
    object.__setattr__(model, "config", SimpleNamespace(hidden_size=2))
    object.__setattr__(
        model,
        "_thinker_rows",
        lambda ids: ids.float().reshape(-1, 1).expand(-1, 2),
    )
    object.__setattr__(model, "text_projection", lambda rows: rows + 100)
    object.__setattr__(model, "hidden_projection", lambda rows: rows + 200)
    object.__setattr__(
        model,
        "model",
        SimpleNamespace(
            embed_tokens=lambda ids: ids.float().reshape(-1, 1).expand(-1, 2) + 10
        ),
    )
    inputs = {
        "input_embs": torch.tensor(
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [9.0, 8.0]]
        ),
        TALKER_THINKER_TOKEN_IDS_KEY: torch.tensor([1, 0, 2, 0]),
        TALKER_THINKER_HIDDEN_KEY: torch.tensor(
            [[0.0, 0.0], [3.0, 4.0], [0.0, 0.0], [0.0, 0.0]]
        ),
        TALKER_CODEC_TOKEN_IDS_KEY: torch.tensor([0, 0, 1, 0]),
        TALKER_INPUT_MODE_KEY: torch.tensor(
            [
                TALKER_INPUT_TEXT,
                TALKER_INPUT_HIDDEN,
                TALKER_INPUT_TEXT_CODEC,
                TALKER_INPUT_FEEDBACK,
            ]
        ),
    }
    forward_batch = SimpleNamespace(
        request_cache_input=inputs,
        forward_mode=SimpleNamespace(is_decode=lambda: False),
    )

    projected = model._history_input_embeddings(
        torch.zeros(4, dtype=torch.long), forward_batch, None
    )

    torch.testing.assert_close(
        projected,
        torch.tensor(
            [[101.0, 101.0], [203.0, 204.0], [113.0, 113.0], [9.0, 8.0]]
        ),
    )


def test_text_feedback_requires_explicit_graph_inputs():
    model = object.__new__(OmniQwen3OmniTalkerForCausalLM)
    request = SimpleNamespace(input_extra_infos={
        "trailing_text_ids": [1], "incremental_text_final": True})
    with pytest.raises(ValueError, match="explicit graph text"):
        model._live_text_feedback_state(request)
