from types import SimpleNamespace
from pathlib import Path
import json

import pytest
import torch
import yaml

from omni_flow.compute_flow.llm.modeling_base import MULTIMODAL_FILL_MASK_KEY
from omni_flow.compute_flow.llm.tts.test_support import (
    complete_tts_request_cache_config,
)
from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_EMBS_KEY
from omni_flow.examples.qwen3_tts.role_impl.modeling import Qwen3TTSTalker


def _request(rid="speech", *, session="session", penalty=2.0, limit=384):
    return SimpleNamespace(
        rid=rid,
        input_extra_infos={
            "omni_flow": {"session_id": session},
            "tts_request": {"repetition_penalty": penalty},
        },
        sampling_params=SimpleNamespace(max_new_tokens=limit),
    )


def test_repetition_history_survives_recreated_requests_and_batch_reordering():
    model = object.__new__(Qwen3TTSTalker)
    first, other = _request(), _request(session="other")
    model._record_sampled_codec_tokens(torch.tensor([1, 2]), [first, other], vocab_size=4)
    recreated = _request()
    recreated.input_extra_infos = json.dumps(recreated.input_extra_infos)
    logits = torch.full((2, 4), 8.0)
    model._apply_codec_repetition_penalty(logits, [other, recreated])
    torch.testing.assert_close(logits, torch.tensor([[8., 8., 4., 8.], [8., 4., 8., 8.]]))


def test_repetition_cleanup_blocks_late_writes_and_prefill_resets_same_key():
    model = object.__new__(Qwen3TTSTalker)
    req = _request()
    model._record_sampled_codec_tokens(torch.tensor([1]), [req], vocab_size=4)
    key = model._codec_repetition_request_key(req)
    model._finalize_codec_repetition_state(req)
    model._record_sampled_codec_tokens(torch.tensor([2]), [_request()], vocab_size=4)
    assert key not in model._codec_repetition_states
    assert not model._codec_seen_tokens(req, vocab_size=4, device=torch.device("cpu")).any()
    model._start_codec_repetition_state(_request())
    model._record_sampled_codec_tokens(torch.tensor([2]), [_request()], vocab_size=4)
    assert model._codec_repetition_states[key].tolist() == [False, False, True, False]


def test_repetition_terminal_guards_are_bounded():
    model = object.__new__(Qwen3TTSTalker)
    for index in range(4100):
        model._finalize_codec_repetition_state(_request(str(index)))
    assert len(model._codec_repetition_finalized_keys) == 4096


def _sample_once(monkeypatch, model, req, *, decode, step, token):
    from omni_flow.examples.qwen3_tts.role_impl import modeling

    model.config = SimpleNamespace(vocab_size=2048, codec_eos_token_id=1050)
    model._semantic_sampling_seed_tensor = torch.tensor([1])
    model.prepare_decode_buffers = lambda rows: None
    model._request_sampling_seeds = lambda req: (1, 2)
    model._request_text_feedback = lambda req, step: (None, None, step)
    model.code_predictor_forward = lambda *args, **kwargs: (
        torch.full((1, 16), token), torch.zeros((1, 2))
    )
    monkeypatch.setattr(modeling, "combine_decode_feedback_embeddings", lambda value, *args: value)
    if decode:
        model._request_cache_generation_steps = {id(req): step}
    batch = SimpleNamespace(
        reqs=[req], sampling_info=SimpleNamespace(),
        forward_mode=SimpleNamespace(is_decode=lambda: decode),
        positions=torch.tensor([step]), seq_lens=torch.tensor([1]),
    )
    output = SimpleNamespace(next_token_logits=torch.full((1, 2048), 8.0), hidden_states=torch.zeros((1, 2)))
    model.sample(
        forward_batch=batch,
        sample_func=lambda *args: torch.tensor([token]),
        logits_output=output,
    )
    return output.next_token_logits


@pytest.mark.parametrize("decode,step,token,limit", [
    (False, 0, 1050, 384), (False, 0, 2, 1),
    (True, 2, 1050, 384), (True, 2, 2, 3),
])
def test_sample_cleans_history_at_eos_or_token_limit(monkeypatch, decode, step, token, limit):
    model = object.__new__(Qwen3TTSTalker)
    req = _request(limit=limit)
    _sample_once(monkeypatch, model, req, decode=decode, step=step, token=token)
    key = model._codec_repetition_request_key(req)
    assert key not in model._codec_repetition_states
    assert key in model._codec_repetition_finalized_keys


def test_sample_keeps_single_pass_penalty_and_prefill_resets_history(monkeypatch):
    model = object.__new__(Qwen3TTSTalker)
    model._record_sampled_codec_tokens(torch.tensor([1]), [_request()], vocab_size=2048)
    logits = _sample_once(monkeypatch, model, _request(), decode=True, step=1, token=2)
    assert logits[0, 1].item() == 4.0  # Not 2.0: no two-pass behavior.
    assert logits[0, 2].item() == 8.0
    logits = _sample_once(monkeypatch, model, _request(), decode=False, step=0, token=3)
    assert logits[0, 1].item() == 8.0
    assert logits[0, 2].item() == 8.0


def test_tts_offload_timeout_does_not_change_tiering_defaults():
    resource = yaml.safe_load(Path(__file__).with_name("resource.yaml").read_text())
    def configs(value):
        if isinstance(value, dict):
            if "memory_manager" in value:
                yield value["memory_manager"]
            for child in value.values():
                yield from configs(child)
        elif isinstance(value, list):
            for child in value:
                yield from configs(child)
    managers = list(configs(resource))
    assert managers
    for manager in managers:
        assert "offload_timeout_s" not in manager
        assert manager["global_params_cpu_radio"] == 0
        assert manager["global_params_ssd_radio"] == 0.0


def test_installer_includes_mooncake_runtime_dependency():
    script = Path(__file__).with_name("install.sh").read_text()
    setup = Path(__file__).resolve().parents[3].joinpath("setup.py").read_text()
    assert "docker/pip_install.sh" in script
    assert "mooncake-transfer-engine==" in setup


def test_qwen_tts_request_cache_yaml_is_self_contained():
    config = yaml.safe_load(
        Path(__file__).with_name("config.yaml").read_text(encoding="utf-8")
    )
    assert config["talker"]["backend_params"]["request_cache_config"] == (
        complete_tts_request_cache_config(
            hidden_size=2048, audio_code_width=16, prefill_cuda_graph=True
        )
    )


def test_qwen_tts_decode_preserves_feedback_and_leaves_mask_to_request_cache():
    model = object.__new__(Qwen3TTSTalker)
    feedback = torch.full((4, 3), 9.0)
    mask = torch.ones((4, 1), dtype=torch.bool)
    buffers = {
        SEQUENCE_INPUT_EMBS_KEY: feedback,
        MULTIMODAL_FILL_MASK_KEY: mask,
    }
    req = SimpleNamespace()
    model.fill_input_buffer_decode(
        buffers=buffers,
        req=req,
        decode_offset=0,
        generation_step=1,
        history_offset=4,
        buffer_offset=1,
        length=2,
    )
    assert torch.all(feedback == 9)
    assert mask.all()
    assert model._request_cache_generation_steps[id(req)] == 1
