from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from omni_flow.examples.minicpmo_4_5.role_impl.modeling.talker import (
    MiniCPMO45SglangTalker,
)
from omni_flow.examples.minicpmo_4_5.role_impl.sampling import (
    apply_repetition_penalty,
    apply_top_k_top_p,
    max_audio_tokens,
)
from omni_flow.data_flow.client.sequence.identity import (
    SEQUENCE_INPUT_HASH_IDS_KEY,
)


def test_audio_budget_uses_remaining_talker_context():
    assert max_audio_tokens(2, max_position_embeddings=4096) == 4093
    assert max_audio_tokens(514, max_position_embeddings=4096) == 3581
    assert (
        max_audio_tokens(
            514,
            max_position_embeddings=4096,
            history_tokens=1000,
        )
        == 2581
    )


def test_audio_budget_keeps_sglang_request_strictly_inside_context():
    condition_tokens = 39
    maximum = max_audio_tokens(condition_tokens, max_position_embeddings=4096)
    assert condition_tokens + maximum == 4095


def test_audio_budget_rejects_exhausted_talker_context():
    with pytest.raises(ValueError, match="context is exhausted"):
        max_audio_tokens(
            512,
            max_position_embeddings=4096,
            history_tokens=3584,
        )


def test_repetition_penalty_changes_only_recent_tokens():
    logits = torch.tensor([[1.0, -2.0, 3.0, 4.0]])
    changed = apply_repetition_penalty(
        logits, torch.tensor([0, 2]), penalty=2.0, window_size=2
    )
    torch.testing.assert_close(changed[0, 0], torch.tensor(0.5))
    torch.testing.assert_close(changed[0, 1], logits[0, 1])
    torch.testing.assert_close(changed[0, 2], torch.tensor(1.5))


def test_top_k_keeps_requested_candidate_floor():
    logits = torch.arange(10, dtype=torch.float32).reshape(1, -1)
    filtered = apply_top_k_top_p(logits, top_k=2, top_p=1.0)
    assert torch.isfinite(filtered).sum().item() == 3


def _forward_batch(*, input_id: int, is_decode: bool = True):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode=lambda: is_decode),
        input_ids=torch.tensor([input_id]),
        reqs=[object()],
    )


def test_overlap_sampling_history_appends_resolved_current_token():
    model = object.__new__(MiniCPMO45SglangTalker)
    req = SimpleNamespace(output_ids=[11, 12])
    batch = _forward_batch(input_id=13)
    batch.reqs = [req]
    model.fill_input_buffer_decode(
        buffers={},
        req=req,
        decode_offset=2,
        generation_step=3,
        history_offset=9,
        buffer_offset=0,
        length=1,
    )

    history = model._sampling_history(batch, 0, req, device=torch.device("cpu"))

    assert history.tolist() == [11, 12, 13]


def test_non_overlap_sampling_history_does_not_duplicate_current_token():
    model = object.__new__(MiniCPMO45SglangTalker)
    req = SimpleNamespace(output_ids=[11, 12, 13])
    batch = _forward_batch(input_id=13)
    batch.reqs = [req]
    model.fill_input_buffer_decode(
        buffers={},
        req=req,
        decode_offset=2,
        generation_step=3,
        history_offset=9,
        buffer_offset=0,
        length=1,
    )

    history = model._sampling_history(batch, 0, req, device=torch.device("cpu"))

    assert history.tolist() == [11, 12, 13]


def test_sampling_history_rejects_more_than_one_scheduler_turn_of_lag():
    model = object.__new__(MiniCPMO45SglangTalker)
    req = SimpleNamespace(output_ids=[11])
    batch = _forward_batch(input_id=13)
    batch.reqs = [req]
    model.fill_input_buffer_decode(
        buffers={},
        req=req,
        decode_offset=2,
        generation_step=3,
        history_offset=9,
        buffer_offset=0,
        length=1,
    )

    with pytest.raises(RuntimeError, match="inconsistent"):
        model._sampling_history(batch, 0, req, device=torch.device("cpu"))


def test_sample_keeps_next_token_owned_and_publishes_token_hash():
    model = object.__new__(MiniCPMO45SglangTalker)
    model.codec_eos_id = 3
    model.emb_code = lambda ids: torch.nn.functional.one_hot(
        ids, num_classes=4
    ).to(torch.float32)
    sampled = torch.tensor([1, model.codec_eos_id], dtype=torch.int64)
    batch = _forward_batch(input_id=0, is_decode=False)
    batch.reqs = [SimpleNamespace(), SimpleNamespace()]
    logits_output = SimpleNamespace(next_token_logits=torch.zeros(2, 4))

    next_token_ids, outputs = model.sample(
        batch,
        lambda _logits, _batch: sampled,
        logits_output,
    )

    assert next_token_ids is sampled
    assert next_token_ids.tolist() == [1, model.codec_eos_id]
    assert outputs["audio_codes"].tolist() == [[1], [-1]]
    assert (
        outputs["audio_codes"].untyped_storage().data_ptr()
        != sampled.untyped_storage().data_ptr()
    )
    feedback_hash = outputs[SEQUENCE_INPUT_HASH_IDS_KEY]
    assert feedback_hash.dtype == torch.int32
    assert feedback_hash.shape == (2, 1)
    assert feedback_hash.tolist() == [[1], [model.codec_eos_id]]
