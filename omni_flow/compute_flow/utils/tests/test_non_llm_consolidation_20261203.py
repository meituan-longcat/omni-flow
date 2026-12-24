"""Targeted regression tests for non-LLM compute_flow fixes, optimizations, and consolidation."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
import pytest
import torch

from omni_flow.compute_flow.utils.attention_masks import (
    CompactAttentionMask,
    compact_segments_are_full_attention,
)
from omni_flow.compute_flow.utils.compile import CUDAGraphBucketRunner
from omni_flow.compute_flow.utils.compile_config import CompileConfig, CompileMode, FallbackPolicy
from omni_flow.compute_flow.utils.cuda_graph import CapturedGraph
from omni_flow.compute_flow.utils.graph_io import parse_optional_json_mapping, unwrap_singleton
from omni_flow.compute_flow.utils.modeling.mot import MoTTimestepEmbedder
from omni_flow.compute_flow.encoder.cache import EncodeCacheMixin
from omni_flow.compute_flow.encoder.cuda_graph import EncoderCUDAGraphRunner
from omni_flow.compute_flow.decoder.graph import DeviceDecoderGraphRunner
from omni_flow.compute_flow.decoder.audio_decoder.tensor_utils import (
    SlidingCodeWindow,
    codec_graph_key,
)
from omni_flow.compute_flow.decoder.streaming_video.decoder_sessions import DecoderSessionMixin
from omni_flow.compute_flow.diffusion.backends.torch.cache_dit_state import (
    TorchCacheDitRegistry,
)
from omni_flow.compute_flow.diffusion.runtime.offload import (
    ModuleOffloadController,
    OffloadRuntimeError,
)
from omni_flow.compute_flow.diffusion.config import OffloadConfig
from omni_flow.compute_flow.diffusion.runtime.tensor_outputs import summarize_graph_tensor
from omni_flow.compute_flow.entry.realtime.playback import coerce_int_list


def test_compact_segments_full_attention_multi_segment_parity() -> None:
    qo_indptr = torch.tensor([0, 3, 6], dtype=torch.int32)
    meta_ok = CompactAttentionMask(
        block_ids=torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64),
        noise_block_ids=torch.tensor([-1, -1, -1, 2, 2, 2], dtype=torch.int64),
        pad_mask=torch.ones(6, dtype=torch.bool),
    )
    assert compact_segments_are_full_attention(meta_ok, qo_indptr) is True

    meta_mixed_block = CompactAttentionMask(
        block_ids=torch.tensor([0, 0, 1, 1, 1, 1], dtype=torch.int64),
    )
    assert compact_segments_are_full_attention(meta_mixed_block, qo_indptr) is False

    meta_pad_masked = CompactAttentionMask(
        block_ids=torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64),
        pad_mask=torch.tensor([True, True, False, True, True, True]),
    )
    assert compact_segments_are_full_attention(meta_pad_masked, qo_indptr) is False

    meta_route_fallback = CompactAttentionMask(
        block_ids=torch.tensor([-1, -1, -1, 1, 1, 1], dtype=torch.int64),
        route_mask=torch.tensor([True, True, True, False, False, False]),
    )
    assert compact_segments_are_full_attention(meta_route_fallback, qo_indptr) is True


def test_graph_runners_evict_and_account_on_input_mismatch(monkeypatch) -> None:
    fake_backend = SimpleNamespace(
        supports_graph_capture=lambda: True,
        is_current_stream_capturing=lambda _device: False,
    )
    import omni_flow.compute_flow.utils.device as dev_mod

    monkeypatch.setattr(dev_mod, "get_device_backend", lambda _dev: fake_backend)
    monkeypatch.setattr(
        "omni_flow.compute_flow.decoder.graph.get_device_backend",
        lambda _dev: fake_backend,
    )
    monkeypatch.setattr(
        "omni_flow.compute_flow.encoder.cuda_graph.get_device_backend",
        lambda _dev: fake_backend,
    )

    saved_tensor = SimpleNamespace(
        shape=(2, 4),
        stride=lambda: (4, 1),
        dtype=torch.float32,
        device=torch.device("cuda:0"),
    )
    new_tensor = SimpleNamespace(
        shape=(3, 4),
        stride=lambda: (4, 1),
        dtype=torch.float32,
        device=torch.device("cuda:0"),
    )

    # 1. CUDAGraphBucketRunner
    bucket_runner = CUDAGraphBucketRunner(
        CompileConfig(
            mode=CompileMode.CUDA_GRAPH,
            fallback_policy=FallbackPolicy.EAGER,
            max_capture_buckets=2,
        )
    )
    bucket_runner._graphs["k"] = CapturedGraph(
        graph=object(), inputs={"x": saved_tensor}, output=None, resident_bytes=128
    )
    bucket_runner.resident_bytes = 128
    assert bucket_runner.run("k", {"x": new_tensor}, lambda v: "eager") == "eager"
    assert "k" not in bucket_runner._graphs
    assert bucket_runner.resident_bytes == 0

    # 2. EncoderCUDAGraphRunner
    enc_runner = EncoderCUDAGraphRunner(enabled=True, max_entries=2)
    enc_runner._graphs["k"] = CapturedGraph(
        graph=object(), inputs={"x": saved_tensor}, output=None
    )
    assert enc_runner.run("k", {"x": new_tensor}, lambda v: "eager") == "eager"
    assert "k" not in enc_runner._graphs
    assert "k" in enc_runner._disabled_keys

    # 3. DeviceDecoderGraphRunner
    dec_runner = DeviceDecoderGraphRunner(enabled=True, device_type="cuda")
    dec_runner._graphs["k"] = CapturedGraph(
        graph=object(), inputs={"x": saved_tensor}, output=None
    )
    assert dec_runner.run("k", {"x": new_tensor}, lambda v: "eager") == "eager"
    assert "k" not in dec_runner._graphs
    assert dec_runner.is_captured("k") is False


def test_resident_tensor_bundle_mixed_host_and_direct_cache_hits() -> None:
    class _Pools:
        def __init__(self):
            self.store = {}

        def has_local_tmp_pool(self, device):
            return device in {"cpu", "cuda:0"}

    class _Host(EncodeCacheMixin):
        def __init__(self):
            self.device = torch.device("cuda:0")
            self.memory_manager = _Pools()
            self.bundles = {}

        def _query_cached_tensor_bundle(self, meta, *, storage_name, cache_key, device="cpu"):
            return self.bundles.get((device, cache_key))

        def _publish_cached_tensor_bundle(
            self, meta, *, storage_name, cache_key, tensors, manifest_fields=None, device="cpu"
        ):
            manifest = dict(manifest_fields or {})
            self.bundles[(device, cache_key)] = (dict(tensors), manifest)
            return dict(tensors), True

    host = _Host()
    meta = SimpleNamespace(gc_id="g1", session_id="s1")
    # First publish a CPU-containing bundle -> flips _resident_cache_uses_host_index = True
    host._publish_resident_tensor_bundle(
        meta, storage_name="s", cache_key="cpu_item", tensors={"a": torch.ones(2)}
    )
    assert host._resident_cache_uses_host_index is True
    # Next publish a direct preferred-device bundle (simulate publication_device -> cuda:0)
    from omni_flow.compute_flow.encoder import output as enc_output

    orig_pub = enc_output.publication_device
    enc_output.publication_device = lambda _mm, _t: "cuda:0"
    try:
        host._publish_resident_tensor_bundle(
            meta, storage_name="s", cache_key="gpu_item", tensors={"a": torch.ones(2)}
        )
    finally:
        enc_output.publication_device = orig_pub
    assert host._resident_cache_has_direct is True
    hit = host._query_resident_tensor_bundle(meta, storage_name="s", cache_key="gpu_item")
    assert hit is not None
    assert "a" in hit[0]


def test_mot_timestep_embedder_precomputed_frequencies() -> None:
    embedder = MoTTimestepEmbedder(hidden_size=16, frequency_embedding_size=32)
    assert "frequencies" in dict(embedder.named_buffers())
    assert "frequencies" not in embedder.state_dict()
    out = embedder(torch.tensor([0.25, 0.75]))
    assert out.shape == (2, 16)
    assert torch.isfinite(out).all()


def test_batched_cache_dit_single_gpu_fused_observation() -> None:
    registry = TorchCacheDitRegistry()
    batch_meta = {
        "omni_flow_cache_dit": {
            "front_block_count": 1,
            "warmup_steps": 0,
            "threshold": 0.2,
            "max_continuous_skips": 2,
            "force_refresh_steps": (),
            "max_bytes": 1_000_000,
            "max_cached_states": 8,
            "requests": [
                {"state_key": "r0", "step_index": 0, "token_count": 2},
                {"state_key": "r1", "step_index": 0, "token_count": 2},
            ],
        }
    }
    inv0 = registry.begin(SimpleNamespace(extra=batch_meta), layer_count=4)
    probe0 = torch.ones(4, 4)
    assert inv0.state.observe(probe0, None) is False
    inv0.state.publish(probe0, probe0 + 2.0)

    batch_meta["omni_flow_cache_dit"]["requests"] = [
        {"state_key": "r0", "step_index": 1, "token_count": 2},
        {"state_key": "r1", "step_index": 1, "token_count": 2},
    ]
    inv1 = registry.begin(SimpleNamespace(extra=batch_meta), layer_count=4)
    assert inv1.state.observe(probe0 + 0.01, None) is True
    reused = inv1.state.reuse(probe0 + 0.01)
    torch.testing.assert_close(reused, probe0 + 2.01)


def test_module_offload_unbalanced_end_request_raises_clean_error() -> None:
    model = torch.nn.Linear(4, 4).eval()
    ctrl = ModuleOffloadController(model, "cpu", OffloadConfig(mode="module", pinned_cpu_bytes=1024 * 1024))
    with pytest.raises(OffloadRuntimeError, match="unbalanced"):
        ctrl.end_request()


def test_shared_helpers_graph_io_audio_codec_playback_and_summary() -> None:
    assert unwrap_singleton([[42]]) == 42
    assert parse_optional_json_mapping(['{"a": 1}']) == {"a": 1}
    assert parse_optional_json_mapping(None) == {}
    assert parse_optional_json_mapping(123, strict=False) == {}
    with pytest.raises(TypeError):
        parse_optional_json_mapping(123, name="ctx", strict=True)

    window = SlidingCodeWindow(left_context_frames=4)
    assert window.retained_codes == []
    window.commit(torch.zeros((2, 3), dtype=torch.long))
    assert len(window.retained_codes) == 1
    key = codec_graph_key("demo", num_codebooks=8, batch_size=2, frames=16, dtype=torch.long)
    assert key.family == "demo" and key.task == "audio_codec" and key.batch_size == 2

    assert coerce_int_list(None) == []
    assert coerce_int_list(torch.tensor([1, 2, 3])) == [1, 2, 3]
    assert coerce_int_list(7) == [7]

    summary = summarize_graph_tensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16))
    assert summary["shape"] == [2, 2]
    assert len(summary["sha256_16"]) == 16


def test_decoder_session_mixin_closes_outside_lock() -> None:
    class _Owner(DecoderSessionMixin):
        pass

    owner = _Owner()
    owner._configure_decoder_sessions({"session_ttl_seconds": 60, "max_sessions": 4}, thread_name="test-sweep")
    closed = []

    class _Session:
        def close(self):
            # Re-acquiring session_lock from another thread would deadlock if held;
            # verifying lock is not owned via a worker thread proves it is released.
            acquired = []
            import threading

            def probe():
                got = owner.session_lock.acquire(blocking=False)
                acquired.append(got)
                if got:
                    owner.session_lock.release()

            t = threading.Thread(target=probe)
            t.start()
            t.join()
            closed.append(acquired[0])

    try:
        owner.sessions["k"] = _Session()
        owner._discard(lambda _k, _s: True)
        assert closed == [True]
        assert not owner.sessions
    finally:
        owner._stop_decoder_sweeper()
