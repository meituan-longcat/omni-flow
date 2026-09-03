import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import yaml

from omni_flow.compute_flow.decoder.audio_decoder import CodecChunk, StreamKey
from omni_flow.control_flow.graph.graph_parser import GraphParser
from omni_flow.control_flow.graph import compile_graph
from omni_flow.examples.qwen3_tts.role_impl.decoder_hook import Qwen3TTSAudioDecoderHook
from omni_flow.examples.qwen3_tts.role_impl.modeling import (
    Qwen3TTSTalker as Qwen3TTSModelHook,
)
from omni_flow.examples.qwen3_tts.role_impl.sglang_model import Qwen3TTSTalker
from omni_flow.examples.qwen3_tts.role_impl.talker import Qwen3TTSTalkerRole


class _Tokenizer:
    def __init__(self):
        self.shapes = None

    def decode(self, items):
        self.shapes = [tuple(item["audio_codes"].shape) for item in items]
        return [torch.zeros(shape[0] * 2) for shape in self.shapes], 24000


def test_qwen_decoder_batches_variable_lengths():
    tokenizer = _Tokenizer()
    hook = Qwen3TTSAudioDecoderHook(
        "/unused",
        device=torch.device("cpu"),
        dtype=torch.float32,
        config={"num_codebooks": 3},
        tokenizer=tokenizer,
    )
    chunks = [
        CodecChunk(
            StreamKey("s", "r1", "g", "q", "e"), 0, torch.ones(4, 3), is_final=True
        ),
        CodecChunk(
            StreamKey("s", "r2", "g", "q", "e"), 0, torch.ones(3, 6), is_final=True
        ),
    ]
    states = [hook.create_state({}), hook.create_state({})]
    batch = hook.collate(chunks, states)
    results = hook.split(hook.decode_batch(batch), batch)
    assert tokenizer.shapes == [(4, 3), (6, 3)]
    assert [result.pcm.numel() for result in results] == [8, 12]


def test_qwen_decoder_streams_with_bounded_left_context():
    tokenizer = _Tokenizer()
    hook = Qwen3TTSAudioDecoderHook(
        "/unused",
        device=torch.device("cpu"),
        dtype=torch.float32,
        config={"num_codebooks": 3, "codec_left_context_frames": 2},
        tokenizer=tokenizer,
    )
    key = StreamKey("s", "r", "g", "q", "e")
    state = hook.create_state({})
    first = CodecChunk(key, 0, torch.ones(3, 3), is_final=False)
    batch = hook.collate([first], [state])
    result = hook.split(hook.decode_batch(batch), batch)[0]
    hook.apply_result(state, first, result)

    second = CodecChunk(key, 1, torch.ones(2, 3), is_final=True)
    batch = hook.collate([second], [state])
    result = hook.split(hook.decode_batch(batch), batch)[0]

    assert tokenizer.shapes == [(4, 3)]
    assert result.metadata == {"codec_frames": 2, "context_frames": 2}
    assert result.pcm.numel() == 4


def test_qwen_graph_builds():
    graph = Path(__file__).with_name("graph.py")
    with contextlib.redirect_stdout(io.StringIO()):
        plan = compile_graph(
            GraphParser(str(graph), cur_role=None).structured_graph
        )
    assert len(plan.nodes) == 6
    assert "talker.interface.parse_request" in plan.nodes
    assert "talker.interface.prepare_conditioning" in plan.nodes
    assert "talker.interface.embedding_lookup" not in plan.nodes
    assert "talker.interface.join_input" in plan.nodes
    assert "talker.interface.generate" in plan.nodes


def test_qwen_uses_seeded_sampling_backend():
    config_path = Path(__file__).with_name("config.yaml")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    params = config["talker"]["backend_params"]

    assert params["sampling_backend"] == "pytorch"
    assert "cuda_graph_max_bs" in params
    assert params["default_max_new_tokens"] == 512
    assert params["kv_allocation_timeout"] == 60


def test_predictor_cuda_graph_is_disabled_under_overlap_schedule():
    model = object.__new__(Qwen3TTSTalker)
    server_args = SimpleNamespace(
        disable_cuda_graph=False,
        disable_overlap_schedule=False,
        tp_size=1,
    )

    with mock.patch(
        "omni_flow.examples.qwen3_tts.role_impl.sglang_model.get_global_server_args",
        return_value=server_args,
    ):
        assert model._resolve_predictor_graph_enabled() is False


def test_predictor_cuda_graph_remains_available_without_overlap_schedule():
    model = object.__new__(Qwen3TTSTalker)
    server_args = SimpleNamespace(
        disable_cuda_graph=False,
        disable_overlap_schedule=True,
        tp_size=1,
    )

    with mock.patch(
        "omni_flow.examples.qwen3_tts.role_impl.sglang_model.get_global_server_args",
        return_value=server_args,
    ):
        assert model._resolve_predictor_graph_enabled() is True


def test_qwen_sampling_uses_checkpoint_defaults_only_when_unspecified():
    role = object.__new__(Qwen3TTSTalkerRole)
    role._sglang_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            talker_config=SimpleNamespace(codec_eos_token_id=2150)
        )
    )
    request = SimpleNamespace(
        sampling=SimpleNamespace(
            temperature=None,
            top_p=0.7,
            top_k=None,
            repetition_penalty=None,
            seed=None,
        )
    )

    result = role.sampling_overrides(request, {})

    assert result == {
        "stop_token_ids": [2150],
        "temperature": 0.9,
        "top_k": 50,
        "repetition_penalty": 1.0,
    }


def _model_hook_request(repetition_penalty=None):
    raw = {}
    if repetition_penalty is not None:
        raw["repetition_penalty"] = repetition_penalty
    return SimpleNamespace(input_extra_infos={"tts_request": raw})


def test_qwen_model_penalty_uses_codec_defaults_and_ignores_prompt():
    model = object.__new__(Qwen3TTSModelHook)
    req = _model_hook_request()
    null_req = SimpleNamespace(
        input_extra_infos={"tts_request": {"repetition_penalty": None}}
    )
    logits = torch.tensor([[2.0, -4.0, 6.0]])

    assert model._codec_repetition_penalties([req, null_req]) == [1.05, 1.05]
    model._apply_codec_repetition_penalty(logits, [req])

    # No generated codec token has been committed yet; packed prompt IDs are
    # deliberately absent from this request-local state.
    torch.testing.assert_close(logits, torch.tensor([[2.0, -4.0, 6.0]]))


def test_qwen_model_penalty_commits_codec_token_before_next_step():
    model = object.__new__(Qwen3TTSModelHook)
    req = _model_hook_request(2.0)
    model._record_sampled_codec_tokens(
        torch.tensor([1]), [req], vocab_size=3
    )
    logits = torch.tensor([[2.0, -4.0, 6.0]])

    model._apply_codec_repetition_penalty(logits, [req])

    torch.testing.assert_close(logits, torch.tensor([[2.0, -8.0, 6.0]]))


def test_qwen_model_penalty_is_isolated_per_batched_request():
    model = object.__new__(Qwen3TTSModelHook)
    req_a = _model_hook_request(2.0)
    req_b = _model_hook_request(1.25)
    model._record_sampled_codec_tokens(
        torch.tensor([0, 2]), [req_a, req_b], vocab_size=3
    )
    logits = torch.tensor([[8.0, -2.0, 4.0], [8.0, -2.0, 4.0]])

    model._apply_codec_repetition_penalty(logits, [req_a, req_b])

    torch.testing.assert_close(
        logits, torch.tensor([[4.0, -2.0, 4.0], [8.0, -2.0, 3.2]])
    )


def test_qwen_model_suppresses_reserved_semantic_tokens_except_eos():
    model = object.__new__(Qwen3TTSModelHook)
    model.config = SimpleNamespace(vocab_size=3072, codec_eos_token_id=2150)
    logits = torch.arange(3072, dtype=torch.float32).repeat(2, 1)

    model._suppress_reserved_codec_tokens(logits)

    torch.testing.assert_close(
        logits[:, :2048], torch.arange(2048, dtype=torch.float32).repeat(2, 1)
    )
    assert torch.isneginf(logits[:, 2048:2150]).all()
    torch.testing.assert_close(logits[:, 2150], torch.full((2,), 2150.0))
    assert torch.isneginf(logits[:, 2151:]).all()
