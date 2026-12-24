"""CPU contract tests for decode buffer reuse and predictor graph policy."""

from types import SimpleNamespace
from unittest import mock
from pathlib import Path

import pytest
import torch
import yaml

from omni_flow.examples.qwen3_tts.role_impl.sglang_model import Qwen3TTSTalker


def _buffer_model(capacity=4):
    model = object.__new__(Qwen3TTSTalker)
    model.config = SimpleNamespace(
        code_predictor_config=SimpleNamespace(vocab_size=1024)
    )
    model._sampling_float_tensor = torch.zeros(2, capacity)
    model._sampling_int_tensor = torch.zeros(4, capacity, dtype=torch.long)
    model._sub_temperature_tensor = model._sampling_float_tensor[0]
    model._sub_top_p_tensor = model._sampling_float_tensor[1]
    model._semantic_sampling_seed_tensor = model._sampling_int_tensor[0]
    model._sub_top_k_tensor = model._sampling_int_tensor[1]
    model._sub_sampling_seed_tensor = model._sampling_int_tensor[2]
    model._sub_sample_row_indices_tensor = model._sampling_int_tensor[3]
    return model


def _decode_request(row):
    seed, sample, temperature, top_p, top_k, sub_seed = row
    return SimpleNamespace(data=SimpleNamespace(
        semantic_sampling_seed=seed,
        subtalker_dosample=sample,
        subtalker_temperature=temperature,
        subtalker_top_p=top_p,
        subtalker_top_k=top_k,
        subtalker_sampling_seed=sub_seed,
    ))


def test_sampling_buffers_follow_request_order():
    model = _buffer_model()
    sampled = (17, True, 0.7, 0.9, 17, 101)
    greedy = (19, False, 1.0, 1.0, 50, 103)
    model.prepare_decode_buffers([_decode_request(sampled), _decode_request(greedy)])
    assert model._semantic_sampling_seed_tensor[:2].tolist() == [17, 19]
    assert model._sub_sample_rows == [0]
    assert model._sub_sampled_max_top_k == 32
    assert model._sub_sampled_has_top_p
    model.prepare_decode_buffers([_decode_request(greedy), _decode_request(sampled)])
    assert model._sub_sample_rows == [1]
    assert model._sub_sample_row_indices_tensor[0].item() == 1
    assert model._sub_sampling_seed_tensor[:2].tolist() == [103, 101]
    torch.testing.assert_close(
        model._sampling_float_tensor[:, :2],
        torch.tensor([[1.0, 0.7], [1.0, 0.9]]),
    )


def test_sampling_empty_and_oversize_batches_do_not_copy():
    model = _buffer_model(capacity=1)
    model.prepare_decode_buffers([])
    assert model._sub_batch_size == 0
    with pytest.raises(RuntimeError, match="too small"):
        model.prepare_decode_buffers([_decode_request((1, False, 1, 1, 0, 2))] * 2)
    model.prepare_decode_buffers([_decode_request((1, False, 1, 1, 0, 2))])
    assert not model._sub_has_sampled_rows


def _graph_model():
    model = _buffer_model()
    model._predictor_graph_enabled = True
    model._predictor_graph_batch_sizes = (1, 2, 4)
    model._predictor_graphs = {}
    model._predictor_graph_disabled = set()
    model._predictor_graph_failure_count = 0
    model._output_embeds = torch.zeros(4, 2)
    model._sub_top_k_tensor.fill_(50)
    model._sub_top_p_tensor.fill_(1.0)
    return model


def test_predictor_prewarm_is_complete_and_idempotent():
    from omni_flow.examples.qwen3_tts.role_impl import sglang_model

    model = _graph_model()
    with mock.patch.object(sglang_model, "_PredictorDecodeGraph") as graph:
        expected = model.warmup_predictor_cuda_graphs()
        assert expected == tuple(
            (size, "sampled", 50, False, False) for size in (1, 2, 4)
        )
        assert graph.call_count == 3
        assert set(model._predictor_graphs) == set(expected)
        assert model.warmup_predictor_cuda_graphs() == expected
        assert graph.call_count == 3
    assert model._predictor_graph_bucket_size(3) == 4
    assert model._predictor_graph_bucket_size(5) is None


def test_predictor_prewarm_fails_explicitly_and_respects_disable():
    from omni_flow.examples.qwen3_tts.role_impl import sglang_model

    model = _graph_model()
    with mock.patch.object(
        sglang_model, "_PredictorDecodeGraph", side_effect=RuntimeError("capture")
    ) as graph:
        with pytest.raises(RuntimeError, match="prewarm failed"):
            model.warmup_predictor_cuda_graphs()
        assert model._predictor_graph_failure_count == 1
        assert (1, "sampled", 50, False, False) in model._predictor_graph_disabled
        model._predictor_graph_enabled = False
        assert model.warmup_predictor_cuda_graphs() == ()
        assert graph.call_count == 1


def test_graph_fallback_for_mixed_sampling_and_tensor_parallel():
    from omni_flow.examples.qwen3_tts.role_impl import sglang_model

    model = _graph_model()
    model._sub_has_sampled_rows = True
    model._sub_sample_count = 1
    positions = SimpleNamespace(is_cuda=True, device=torch.device("cuda:0"), ndim=1, shape=(2,))
    assert model._predictor_graph_signature(2, positions) is None
    with mock.patch.object(
        sglang_model,
        "get_schedule",
        return_value=SimpleNamespace(
            disable_cuda_graph=False, disable_overlap_schedule=True, tp_size=2
        ),
    ), mock.patch.object(sglang_model, "get_parallel", return_value=SimpleNamespace(tp_size=2)), mock.patch.object(sglang_model, "check_cuda_graph_backend", return_value=False):
        assert model._resolve_predictor_graph_enabled() is False


def test_lazy_graph_uses_bucket_reuses_capture_and_quarantines_failures(monkeypatch):
    from omni_flow.examples.qwen3_tts.role_impl import sglang_model
    from omni_flow.compute_flow.utils import device as device_utils

    model = _graph_model()
    model._sub_batch_size = 3
    model._predictor_graph_signature = lambda *args: ("argmax", 0, False, False)
    codes = SimpleNamespace(shape=(3, 1), dtype=torch.long, is_cuda=True, device=torch.device("cuda:0"))
    hidden = SimpleNamespace(shape=(3, 1, 2), dtype=torch.float32, is_cuda=True, device=torch.device("cuda:0"))
    monkeypatch.setattr(device_utils, "is_current_stream_capturing", lambda _dev=None: False)
    monkeypatch.setattr(device_utils, "get_device_backend",
                        lambda _dev=None: SimpleNamespace(supports_graph_capture=lambda: True))
    with mock.patch.object(sglang_model, "_PredictorDecodeGraph") as graph:
        graph.return_value.replay.return_value = "replayed"
        assert model._predictor_forward_graphed(codes, hidden, None) == "replayed"
        assert graph.call_args.args[1] == 4
        assert model._predictor_forward_graphed(codes, hidden, None) == "replayed"
        assert graph.call_count == 1
    model._predictor_graphs.clear()
    with mock.patch.object(
        sglang_model, "_PredictorDecodeGraph", side_effect=RuntimeError("capture")
    ) as graph:
        assert model._predictor_forward_graphed(codes, hidden, None) is None
        assert model._predictor_forward_graphed(codes, hidden, None) is None
        assert graph.call_count == 1


def test_decoder_capture_contract_padding_and_output_slicing():
    from omni_flow.compute_flow.decoder.audio_decoder import CodecChunk, StreamKey
    from omni_flow.examples.qwen3_tts.role_impl.decoder_hook import (
        Qwen3TTSAudioDecoderHook,
    )

    tokenizer = SimpleNamespace(
        model=SimpleNamespace(get_decode_upsample_rate=lambda: 2)
    )
    hook = Qwen3TTSAudioDecoderHook(
        "/unused",
        device=torch.device("cpu"),
        dtype=torch.float32,
        config={"num_codebooks": 3, "cuda_graph_batch_sizes": [1, 2, 4]},
        tokenizer=tokenizer,
    )
    chunks = [
        CodecChunk(
            StreamKey("s", str(i), "g", "q", "e"), 0, torch.ones(25, 3), is_final=True
        )
        for i in range(3)
    ]
    batch = hook.collate(chunks, [hook.create_state({}) for _ in chunks])
    assert batch.size == 3
    assert batch.tensors["codes"].shape == (4, 3, 25)
    assert batch.tensors["codes"][-1].count_nonzero() == 0
    assert hook.graph_capture_specs(max_batch_size=4) == ()  # CPU stays eager.
    assert hook.graph_key(batch) == hook._graph_key(4, 25, torch.long)
    assert set(batch.tensors) == {"codes"}
    results = hook.split(torch.ones(4, 50), batch)
    assert len(results) == 3
    assert all(result.pcm.numel() == 50 for result in results)
    # Eager facade output can include a trailing sample; trim using the same
    # integer codec hop length as graph output, not a proportional estimate.
    eager_results = hook.split(([torch.ones(51) for _ in chunks], 24000), batch)
    assert all(result.pcm.numel() == 50 for result in eager_results)
    tail = CodecChunk(chunks[0].stream_key, 1, torch.ones(7, 3), is_final=True)
    tail_batch = hook.collate([tail], [hook.create_state({})])
    assert tail_batch.tensors["codes"].shape == (1, 3, 7)
    assert 7 not in hook.graph_window_frames


def test_throughput_defaults_are_explicit():
    config = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text())
    talker = config["talker"]["backend_params"]
    decoder = config["audio_decoder"]["backend_params"]
    assert talker["cuda_graph_bs"] == list(range(1, 17))
    assert talker["stream_interval"] == 24
    assert "max_total_tokens" not in talker
    assert talker["mem_fraction_static"] == 0.6
    assert "prepare_conditioning" not in config["talker"].get("dynamic_batching", {})
    assert decoder["max_batch_size"] == 16
    assert decoder["hook_config"]["codec_left_context_frames"] == 16
    assert decoder["hook_config"]["cuda_graph_batch_sizes"] == [1, 2, 4, 8, 16]
    assert decoder["hook_config"]["cuda_graph_window_frames"] == [25, 41]


def _cuda_buffer_model():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for real staging/replay test")
    model = _graph_model()
    model._sampling_float_tensor = torch.zeros(2, 4, device="cuda")
    model._sampling_int_tensor = torch.zeros(4, 4, device="cuda", dtype=torch.long)
    model._sub_temperature_tensor = model._sampling_float_tensor[0]
    model._sub_top_p_tensor = model._sampling_float_tensor[1]
    model._semantic_sampling_seed_tensor = model._sampling_int_tensor[0]
    model._sub_top_k_tensor = model._sampling_int_tensor[1]
    model._sub_sampling_seed_tensor = model._sampling_int_tensor[2]
    model._sub_sample_row_indices_tensor = model._sampling_int_tensor[3]
    model._sampling_cpu_buffers = tuple(
        (
            torch.zeros(2, 4, pin_memory=True),
            torch.zeros(4, 4, dtype=torch.long, pin_memory=True),
            torch.cuda.Event(),
        )
        for _ in range(2)
    )
    return model


def test_cuda_sampling_staging_follows_request_order():
    model = _cuda_buffer_model()
    for step in range(12):
        live = step % 4 + 1
        rows = [(step * 10 + row, True, 0.9, 1.0, 50, row + 100) for row in range(live)]
        model.prepare_decode_buffers([_decode_request(row) for row in rows])
        assert model._semantic_sampling_seed_tensor[:live].cpu().tolist() == [row[0] for row in rows]


def test_cuda_decoder_specs_match_padded_runtime_batch():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for decoder input contract test")
    from omni_flow.compute_flow.decoder.audio_decoder import CodecChunk, StreamKey
    from omni_flow.examples.qwen3_tts.role_impl.decoder_hook import (
        Qwen3TTSAudioDecoderHook,
    )

    tokenizer = SimpleNamespace(
        model=SimpleNamespace(get_decode_upsample_rate=lambda: 2)
    )
    hook = Qwen3TTSAudioDecoderHook(
        "/unused",
        device=torch.device("cuda:0"),
        dtype=torch.float32,
        config={"num_codebooks": 3, "cuda_graph_batch_sizes": [1, 2, 4]},
        tokenizer=tokenizer,
    )
    chunks = [
        CodecChunk(
            StreamKey("s", str(i), "g", "q", "e"), 0, torch.ones(25, 3), is_final=True
        )
        for i in range(3)
    ]
    batch = hook.collate(chunks, [hook.create_state({}) for _ in chunks])
    specs = {spec.key: spec for spec in hook.graph_capture_specs(max_batch_size=4)}
    captured = specs[hook.graph_key(batch)]
    assert set(batch.tensors) == set(captured.tensors) == {"codes"}
    assert batch.tensors["codes"].shape == captured.tensors["codes"].shape == (4, 3, 25)
    assert batch.tensors["codes"].dtype == captured.tensors["codes"].dtype
    assert batch.tensors["codes"].device == captured.tensors["codes"].device


def test_cuda_predictor_replay_pads_and_refreshes_dynamic_inputs():
    # Small tensor-only predictor: validates the actual CUDA Graph transport,
    # not checkpoint quality or the full neural predictor's numerical parity.
    model = _cuda_buffer_model()
    model._output_embeds = torch.zeros(4, 2, device="cuda")
    model._predictor_input_buffer = torch.zeros(4, 1, 2, device="cuda")
    model._predictor_graph_pool = None
    model.prepare_decode_buffers([_decode_request((1, True, 0.9, 1.0, 50, 2))] * 4)

    def predictor(codes, hidden, *, semantic_positions):
        live = codes.shape[0]
        result = (
            codes
            + semantic_positions.reshape(-1, 1)
            + model._semantic_sampling_seed_tensor[:live, None]
        )
        return (
            result,
            hidden.reshape(live, 2) + model._sub_temperature_tensor[:live, None],
        )

    model._code_predictor_forward_incremental = predictor
    keys = model.warmup_predictor_cuda_graphs()
    assert len(keys) == 3
    for live in (3, 1, 4, 2, 3):
        rows = [(17 + row, True, 0.7, 1.0, 50, 2) for row in range(live)]
        model.prepare_decode_buffers([_decode_request(row) for row in rows])
        codes = torch.arange(live, device="cuda").reshape(live, 1)
        hidden = torch.ones(live, 1, 2, device="cuda")
        positions = torch.arange(live, device="cuda") + 5
        expected = predictor(codes, hidden, semantic_positions=positions)
        result = model._predictor_forward_graphed(codes, hidden, positions)
        assert result is not None
        torch.testing.assert_close(result[0], expected[0])
        torch.testing.assert_close(result[1], expected[1])
    assert len(model._predictor_graphs) == 3
