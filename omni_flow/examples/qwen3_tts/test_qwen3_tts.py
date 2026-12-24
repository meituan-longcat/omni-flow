import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import pytest
import yaml

from omni_flow.ci.manifest import load_manifest
from omni_flow.ci.workload_profile import apply_workload_profile
from omni_flow.compute_flow.decoder.audio_decoder import CodecChunk, StreamKey
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.graph import compile_graph
from omni_flow.examples.qwen3_tts.role_impl.decoder_hook import Qwen3TTSAudioDecoderHook
from omni_flow.examples.qwen3_tts.role_impl.modeling import (
    Qwen3TTSTalker as Qwen3TTSModelHook,
)
from omni_flow.examples.qwen3_tts.role_impl.sglang_model import Qwen3TTSTalker
from omni_flow.examples.qwen3_tts.role_impl.talker import Qwen3TTSTalkerRole


def test_formal_tts_quick_profile_preserves_fixed128_selection():
    manifest = load_manifest("omni_flow/examples/qwen3_tts/ci/ci.yaml")
    profiled = apply_workload_profile(manifest, "quick", suite_ids=["tts_accuracy"])
    suite = next(item for item in profiled.suites if item.id == "tts_accuracy")
    assert len(suite.runs) == 4
    for run in suite.runs:
        assert "--requests 128" in run.command
        assert "--concurrency 4" in run.command
        assert "--warmup 8" in run.command


def test_tts_latency_quick_profile_preserves_declared_n16_c4_selection():
    manifest = load_manifest("omni_flow/examples/qwen3_tts/ci/ci.yaml")
    profiled = apply_workload_profile(manifest, "quick", suite_ids=["tts_perf"])
    run = next(item for item in profiled.suites if item.id == "tts_perf").runs[0]
    assert '--requests "16"' in run.command
    assert "--concurrency 4" in run.command
    assert '--warmup "2"' in run.command


class _Tokenizer:
    def __init__(self):
        self.shapes = None
        self.codes = None

    def decode(self, items):
        self.shapes = [tuple(item["audio_codes"].shape) for item in items]
        self.codes = [item["audio_codes"].clone() for item in items]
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
            StreamKey("s", "r2", "g", "q", "e"), 0, torch.ones(6, 3), is_final=True
        ),
    ]
    states = [hook.create_state({}), hook.create_state({})]
    batch = hook.collate(chunks, states)
    results = hook.split(hook.decode_batch(batch), batch)
    assert tokenizer.shapes == [(4, 3), (6, 3)]
    assert [result.pcm.numel() for result in results] == [8, 12]


def test_qwen_decoder_preserves_square_layout_and_retained_context():
    tokenizer = _Tokenizer()
    hook = Qwen3TTSAudioDecoderHook(
        "/unused", device=torch.device("cpu"), dtype=torch.float32,
        config={"num_codebooks": 16, "codec_left_context_frames": 2},
        tokenizer=tokenizer,
    )
    codes = torch.arange(256).reshape(16, 16)
    key = StreamKey("s", "r", "g", "q", "e")
    first = CodecChunk(key, 0, codes, is_final=False)
    state = hook.create_state({})
    batch = hook.collate([first], [state])
    result = hook.split(hook.decode_batch(batch), batch)[0]
    assert torch.equal(tokenizer.codes[0], codes)
    hook.apply_result(state, first, result)
    assert torch.equal(state.retained_codes[0], codes[-2:].transpose(0, 1))
    following = torch.arange(32).reshape(2, 16)
    second = CodecChunk(key, 1, following, is_final=True)
    hook.decode_batch(hook.collate([second], [state]))
    assert torch.equal(tokenizer.codes[0], torch.cat((codes[-2:], following)))


@pytest.mark.parametrize("shape", [(16,), (16, 3), (2, 3, 16)])
def test_qwen_decoder_rejects_invalid_layout(shape):
    hook = Qwen3TTSAudioDecoderHook(
        "/unused", device=torch.device("cpu"), dtype=torch.float32,
        config={"num_codebooks": 16}, tokenizer=_Tokenizer(),
    )
    with pytest.raises(ValueError, match="rank 2|time-first"):
        hook._chunk_codes_codebook_first(torch.ones(shape))


def test_qwen_decoder_accepts_singleton_batch_layout():
    hook = Qwen3TTSAudioDecoderHook(
        "/unused", device=torch.device("cpu"), dtype=torch.float32,
        config={"num_codebooks": 16}, tokenizer=_Tokenizer(),
    )
    codes = torch.arange(48).reshape(1, 3, 16)
    assert torch.equal(
        hook._chunk_codes_codebook_first(codes), codes[0].transpose(0, 1)
    )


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
    assert plan.nodes == {
        "entry.graph_call.speech",
        "entry.interface.parse_request",
        "talker.interface.generate",
        "audio_decoder.interface.decode",
    }


def test_qwen_uses_seeded_sampling_backend():
    config_path = Path(__file__).with_name("config.yaml")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    params = config["talker"]["backend_params"]

    assert params["sampling_backend"] == "pytorch"
    assert "cuda_graph_max_bs" in params
    assert params["default_max_new_tokens"] == 512
    assert "kv_allocation_timeout" not in params
    resource = yaml.safe_load(
        Path(__file__).with_name("resource.yaml").read_text(encoding="utf-8")
    )
    memory_manager = resource["resources"]["resource_groups"][0]["memory_manager"]
    assert "offload_timeout_s" not in memory_manager


def test_predictor_cuda_graph_is_disabled_under_overlap_schedule():
    model = object.__new__(Qwen3TTSTalker)
    server_args = SimpleNamespace(
        disable_cuda_graph=False,
        disable_overlap_schedule=False,
        tp_size=1,
    )

    with mock.patch(
        "omni_flow.examples.qwen3_tts.role_impl.sglang_model.get_schedule",
        return_value=server_args,
    ), mock.patch("omni_flow.examples.qwen3_tts.role_impl.sglang_model.get_parallel", return_value=server_args), mock.patch("omni_flow.examples.qwen3_tts.role_impl.sglang_model.check_cuda_graph_backend", return_value=False):
        assert model._resolve_predictor_graph_enabled() is False


def test_predictor_cuda_graph_remains_available_without_overlap_schedule():
    model = object.__new__(Qwen3TTSTalker)
    server_args = SimpleNamespace(
        disable_cuda_graph=False,
        disable_overlap_schedule=True,
        tp_size=1,
    )

    with mock.patch(
        "omni_flow.examples.qwen3_tts.role_impl.sglang_model.get_schedule",
        return_value=server_args,
    ), mock.patch("omni_flow.examples.qwen3_tts.role_impl.sglang_model.get_parallel", return_value=server_args), mock.patch("omni_flow.examples.qwen3_tts.role_impl.sglang_model.check_cuda_graph_backend", return_value=False):
        assert model._resolve_predictor_graph_enabled() is True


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


def test_ci_ignores_only_upstream_cache_position_doc_warning(tmp_path):
    from omni_flow.ci.log_analysis import LogAnalysisConfig, analyze_logs

    manifest = yaml.safe_load((Path(__file__).parent / "ci/ci.yaml").read_text())
    config = LogAnalysisConfig(ignore_patterns=tuple(manifest["runtime"]["log_analysis"]["ignore_patterns"]))
    warning = (
        "[ERROR] `cache_position` is part of "
        "Qwen3TTSTokenizerV2DecoderTransformerModel.forward's signature, but not "
        "documented. Make sure to add it to the docstring of the function in "
        "/site-packages/qwen_tts/core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py.\n"
    )
    log = tmp_path / "service.log"
    log.write_text(warning)
    assert analyze_logs(tmp_path, files=[log], config=config)["passed"]
    log.write_text(warning + "[ERROR] audio decoder execution failed\n")
    result = analyze_logs(tmp_path, files=[log], config=config)
    assert not result["passed"]
    assert result["summary"]["match_count"] == 1
