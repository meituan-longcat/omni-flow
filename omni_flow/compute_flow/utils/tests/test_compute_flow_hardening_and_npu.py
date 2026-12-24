"""Regression tests for Compute Flow hardening, refactoring, and NPU compute abstractions."""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from contextlib import nullcontext
import importlib
import importlib.util
import os
import sys
import threading
import types

import pytest
import torch

_HAS_TOKENSPEED = importlib.util.find_spec("omni_flow.compute_flow.llm.backends.tokenspeed") is not None
_SKIP_NO_TOKENSPEED = pytest.mark.skipif(not _HAS_TOKENSPEED, reason="optional tokenspeed backend not installed")


def test_npu_device_backend_and_stream_abstractions(monkeypatch):
    from omni_flow.compute_flow.utils.device import (
        NpuDeviceBackend,
        resolve_stream_ptr,
    )

    events = []

    class _FakeStream:
        def __init__(self, device=None, priority=0):
            self.device = device
            self.priority = priority
            self.npu_stream = 0xCAFE1234

        def synchronize(self):
            events.append("stream_sync")

    class _FakeGraph:
        def replay(self):
            events.append("graph_replay")

    fake_npu = types.SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        device_count=lambda: 8,
        current_device=lambda: 3,
        set_device=lambda dev: events.append(("set_device", str(dev))),
        device=lambda dev: nullcontext(),
        synchronize=lambda dev=None: events.append(("sync", str(dev))),
        current_stream=lambda dev=None: _FakeStream(device=dev),
        set_stream=lambda st: events.append(("set_stream", st.npu_stream)),
        Stream=lambda device=None, priority=None: _FakeStream(device=device, priority=priority or 0),
        Event=lambda enable_timing=False: types.SimpleNamespace(enable_timing=enable_timing),
        is_current_stream_capturing=lambda: False,
        NPUGraph=_FakeGraph,
        graph_pool_handle=lambda: ("npu_pool", 7),
        graph=lambda graph, **kwargs: (events.append(("graph_ctx", kwargs)), nullcontext())[1],
        empty_cache=lambda: events.append("empty_cache"),
    )
    monkeypatch.setitem(sys.modules, "torch_npu", types.SimpleNamespace(npu=fake_npu))

    backend = NpuDeviceBackend()
    assert backend.visible_devices_env_var() == "ASCEND_RT_VISIBLE_DEVICES"
    assert backend.distributed_backend() == "hccl"
    assert backend.supports_streams() is True
    assert backend.supports_graph_capture() is True
    assert backend.is_current_stream_capturing(torch.device("cpu")) is False
    assert backend.graph_pool_handle() == ("npu_pool", 7)

    st = backend.create_stream(torch.device("cpu"), priority=-1)
    assert resolve_stream_ptr(st) == 0xCAFE1234
    backend.set_stream(st)
    assert ("set_stream", 0xCAFE1234) in events

    pool = backend.graph_pool_handle()
    with backend.graph_capture_context(backend.create_graph(), stream=st, pool=pool):
        pass
    ctx_calls = [item[1] for item in events if isinstance(item, tuple) and item[0] == "graph_ctx"]
    assert ctx_calls and ctx_calls[-1]["pool"] == ("npu_pool", 7)
    assert ctx_calls[-1]["stream"] is st

    backend.empty_cache_on(torch.device("cpu"))
    assert "empty_cache" in events


def test_forward_physical_fence_supports_npu_stream_and_propagates_close_errors():
    from omni_flow.compute_flow.llm.backends.external_lifecycle import (
        ForwardPhysicalFence,
        resolve_stream_ptr,
    )

    fake_npu_stream = types.SimpleNamespace(npu_stream=0xBEEF0001)
    assert resolve_stream_ptr(fake_npu_stream) == 0xBEEF0001

    recorded = []

    class _FailingCloseGuard:
        def bind_stream(self, ptr):
            recorded.append(("bind", ptr))

        def record_completion(self, ptr):
            recorded.append(("complete", ptr))

        def submit_wait_completion(self):
            return types.SimpleNamespace(result=lambda: recorded.append(("wait", None)))

        def submit_close(self):
            def _boom():
                raise RuntimeError("close_failed")
            return types.SimpleNamespace(result=_boom)

    fence = ForwardPhysicalFence(guard=_FailingCloseGuard())
    fence.observe_forward_step(stream=fake_npu_stream, is_terminal_step=False, rid="r1")
    with pytest.raises(RuntimeError, match="close_failed"):
        fence.close(rid="r1")
    assert ("bind", 0xBEEF0001) in recorded
    assert ("complete", 0xBEEF0001) in recorded
    assert ("wait", None) in recorded


def test_llm_backend_native_generate_device_supports_npu():
    from omni_flow.compute_flow.llm.llm_backend import LlmBackend

    backend = object.__new__(LlmBackend)
    backend._engine_adapter = types.SimpleNamespace(request_parallel_size=1)
    backend.server_args = types.SimpleNamespace(pp_size=1, base_gpu_id=2)
    backend.config = {"forward_input_device": "npu"}
    assert backend._native_generate_device() == "npu:2"
    backend.config = {"forward_input_device": "npu:5"}
    assert backend._native_generate_device() == "npu:5"
    backend._engine_adapter = types.SimpleNamespace(request_parallel_size=2)
    backend.config = {"forward_input_device": "npu"}
    with pytest.raises(ValueError, match="tp_size == 1"):
        backend._native_generate_device()


def test_cache_route_python_spans_fail_closed_and_primary_fallback():
    from omni_flow.compute_flow.entry.cache_route import (
        CacheRoutePolicy,
        build_sequence_hash_ids,
        decide_prefill_branch,
        route_cache_aware_async,
    )

    with pytest.raises(ValueError, match="invalid modality span"):
        build_sequence_hash_ids(
            [1, 99, 2],
            pad_token_id=99,
            modality_hash_ids=[123],
            modality_token_lens=[2],
            modality_offsets=[2],
            modality_source_lengths=[5],
        )

    policy = CacheRoutePolicy(short_prefill_role="llm_prefill", long_prefill_role="llm_prefill_long")
    branch, hints = decide_prefill_branch(
        128,
        {"llm_prefill": [], "llm_prefill_long": [], "llm": []},
        policy,
        primary_available=False,
        long_prefill_available=True,
    )
    assert branch == "long"
    assert hints["reason"] == "primary_role_unavailable"
    assert hints["selected_producer_role"] == "llm_prefill_long"
    assert "kv_cache" in hints["active_parameter_roles"]
    assert "kv_cache" in hints["parameter_subscriptions"]

    routed = asyncio.run(
        route_cache_aware_async(
            registry=None,
            namespace="ns",
            full_text_ids=[1, 99, 99, 2],
            policy=policy,
            modality_hash_ids=[777],
            modality_token_lens=[3],
            modality_offsets=[1],
            modality_source_lengths=[2],
            primary_available=False,
            long_prefill_available=True,
        )
    )
    assert len(routed["joined_hash_ids"]) == 5
    assert routed["route_branch"] == "long"

    # Both primary and secondary unavailable must fail fast immediately.
    with pytest.raises(RuntimeError, match="no routable replica available"):
        decide_prefill_branch(
            128,
            {"llm_prefill": [], "llm_prefill_long": [], "llm": []},
            policy,
            primary_available=False,
            long_prefill_available=False,
        )

    # Registry routing without a separate liveness check interface:
    # get_route_candidates(..., save_decision=False) returning empty for long falls back to short;
    # returning empty for both raises RuntimeError immediately.
    class _FakeRouteRegistry:
        def __init__(self, alive_roles):
            self.alive_roles = set(alive_roles)
            self.calls = []

        def get_route_candidates(self, sid, spec_map, level=True, meta=None, *, fresh=True, save_decision=True):
            self.calls.append((list(spec_map.keys()), save_decision))
            out = {}
            for role, ifaces in spec_map.items():
                if role in self.alive_roles:
                    out[role] = {iface: [types.SimpleNamespace(ip="10.0.0.1", port=1000)] for iface in ifaces}
            return types.SimpleNamespace(routes=out, commit=lambda: None)

    short_only_policy = CacheRoutePolicy(
        short_prefill_role="llm_prefill",
        long_prefill_role="llm_prefill_long",
        short_max_uncached_tokens=4,
    )
    reg_short_only = _FakeRouteRegistry({"llm_prefill", "llm"})
    fallback = asyncio.run(
        route_cache_aware_async(
            registry=reg_short_only,
            namespace="ns",
            full_text_ids=[1, 2, 3, 4, 5, 6, 7, 8],
            policy=short_only_policy,
        )
    )
    assert fallback["route_branch"] == "short"
    assert all(save is False for _, save in reg_short_only.calls)

    reg_none = _FakeRouteRegistry({"llm"})
    with pytest.raises(RuntimeError, match="no routable replica available"):
        asyncio.run(
            route_cache_aware_async(
                registry=reg_none,
                namespace="ns",
                full_text_ids=[1, 2, 3, 4, 5, 6, 7, 8],
                policy=short_only_policy,
            )
        )


def test_vision_encoder_l1_key_isolates_preprocessing_options_and_clears_on_close():
    from omni_flow.compute_flow.encoder.vision_encoder.role import BatchedVisionEncoderRole

    k_default = BatchedVisionEncoderRole._resolve_l1_key(
        None, {"image_url": "https://img/x.png"}, None
    )
    k_res_a = BatchedVisionEncoderRole._resolve_l1_key(
        None, {"image_url": "https://img/x.png", "max_pixels": 1000}, None
    )
    k_res_b = BatchedVisionEncoderRole._resolve_l1_key(
        None, {"image_url": "https://img/x.png", "max_pixels": 2000}, None
    )
    assert k_default == "url:https://img/x.png"
    assert k_res_a != k_default
    assert k_res_a != k_res_b

    role = object.__new__(BatchedVisionEncoderRole)
    role._l1_cache_lock = threading.Lock()
    role._l1_prepared_cache = OrderedDict([("k", (1e12, "tensor", 1, 10, None))])
    closed = []
    role.hook = types.SimpleNamespace(close=lambda: closed.append("hook"))
    role.cuda_graph = types.SimpleNamespace(clear=lambda: closed.append("graph"))
    role._close_encoder_hook()
    assert len(role._l1_prepared_cache) == 0
    assert closed == ["graph", "hook"]


def test_text_and_vae_encoder_decode_params_fixes():
    from omni_flow.compute_flow.encoder.text_encoder.role import BatchedTextEncoderRole
    from omni_flow.compute_flow.encoder.vae_encoder.role import BatchedVaeEncoderRole

    prompt, opts = BatchedTextEncoderRole._decode_params(
        {"prompt": ["hello"], "negative_prompt": "blur", "sampling_params": {"temp": 0.1}}
    )
    assert prompt == "hello"
    assert opts == {"negative_prompt": "blur"}

    video_payload, _ = BatchedVaeEncoderRole._decode_params({"video": ["clip.mp4"]})
    assert video_payload == "clip.mp4"


def test_decoder_safe_output_path_blocks_traversal_and_shutdown_order(tmp_path):
    from omni_flow.compute_flow.decoder.action_decoder.role import ActionDecoderRole
    from omni_flow.compute_flow.decoder.audio_decoder.offline_role import (
        OfflineAudioDecoderOutput,
        OfflineAudioDecoderRole,
    )
    from omni_flow.compute_flow.decoder.vae_decoder.base import (
        ImageDecoderOutput,
        ImageDecoderRole,
    )

    img_role = object.__new__(ImageDecoderRole)
    img_role.output_dir = str(tmp_path)
    evil_meta = types.SimpleNamespace(session_id="../../etc/evil", gc_id="../../req12345678")
    safe_path = img_role._resolve_output_path(evil_meta, ImageDecoderOutput())
    assert os.path.commonpath([str(tmp_path), safe_path]) == str(tmp_path)

    with pytest.raises(ValueError, match="escapes output_dir"):
        img_role._resolve_output_path(evil_meta, ImageDecoderOutput(filename="../../escape.png"))

    audio_role = object.__new__(OfflineAudioDecoderRole)
    audio_role.output_dir = str(tmp_path)
    with pytest.raises(ValueError, match="escapes output_dir"):
        audio_role._resolve_output_path(evil_meta, OfflineAudioDecoderOutput(filename="../escape.wav"))

    # Verify shutdown seals executor strictly before clearing device graphs.
    order = []
    action_role = object.__new__(ActionDecoderRole)
    action_role._forward_executor = types.SimpleNamespace(seal=lambda: order.append("seal"))
    action_role.graph_runner = types.SimpleNamespace(clear=lambda: order.append("clear_graph"))
    action_role._cleanup_action_decoder()
    assert order == ["seal", "clear_graph"]


def test_tts_audio_decoder_role_has_async_shutdown_and_sweep_throttle():
    from omni_flow.compute_flow.decoder.audio_decoder.omni_role import TtsAudioDecoderRole

    assert hasattr(TtsAudioDecoderRole, "_stop_backend_before_infrastructure")
    assert hasattr(TtsAudioDecoderRole, "stop_async")
    assert hasattr(TtsAudioDecoderRole, "stop")


def test_diffusion_role_removed_dead_admit_and_workspace_bounds_helper():
    from omni_flow.compute_flow.diffusion.runtime.migration_adapter import (
        PagedSglangModelNumericsBase,
    )
    from omni_flow.compute_flow.diffusion.runtime.role import DiffusionV2RoleBase

    assert not hasattr(DiffusionV2RoleBase, "_admit_diffusion_resources")
    bounds = PagedSglangModelNumericsBase.build_workspace_bounds(
        branch_lengths={"cond": (128, 64), "uncond": (32, 64)},
        hidden_size=4096,
    )
    assert bounds == {
        "batch_rows": 2,
        "total_query_tokens": 128,
        "max_sequence_len": 192,
        "hidden_size": 4096,
    }


def test_deepseek_v41_flash_entry_vision_and_llm_contracts():
    from omni_flow.compute_flow.entry.output_codec import graph_chat_options
    from omni_flow.compute_flow.encoder.vision_encoder.base import VisionEncoderHook
    from omni_flow.examples.deepseek_v41_flash.entry import Entry
    from omni_flow.examples.deepseek_v41_flash.role_impl.llm_backend import (
        DeepseekV41LlmBackend,
    )
    from omni_flow.examples.deepseek_v41_flash.role_impl.vision_encoder import (
        DeepseekV41VisionEncoderHook,
    )

    # Entry must NOT override removed chat_output_options and must declare dynamic reasoning.
    assert "chat_output_options" not in Entry.__dict__
    fake_entry = object.__new__(Entry)
    fake_entry.config = {}
    opts = graph_chat_options(fake_entry)
    assert opts["send_request"]["dynamic_initial_in_reasoning"] is True

    # Vision hook must implement the real VisionEncoderHook abstract contract.
    assert issubclass(DeepseekV41VisionEncoderHook, VisionEncoderHook)
    assert not getattr(DeepseekV41VisionEncoderHook, "__abstractmethods__", frozenset())
    for method in ("prepare", "collate", "forward", "split", "prepared_token_count"):
        assert callable(getattr(DeepseekV41VisionEncoderHook, method))

    # LLM backend imports cleanly and registers input_embs via shared helper.
    assert DeepseekV41LlmBackend.selected_engine({"OMNI_FLOW_LLM_ENGINE": "sglang"}) == "sglang"
    if _HAS_TOKENSPEED:
        assert DeepseekV41LlmBackend.selected_engine({"OMNI_FLOW_LLM_ENGINE": "tokenspeed"}) == "tokenspeed"
    llm = object.__new__(DeepseekV41LlmBackend)
    rc = {}
    llm._configure_request_cache_config(rc, model_hidden_size=4096, model_dtype="bfloat16")
    assert "input_embs" in rc["request_cache_input_names"]
    assert "input_embs" in rc["request_cache_sparse_input_names"]


def test_multimodal_mrope_llm_backend_dedup_and_no_dead_register_hook():
    from omni_flow.compute_flow.llm.llm_backend import LlmBackend
    from omni_flow.compute_flow.llm.multimodal_schema import MultimodalMropeLlmBackend
    from omni_flow.examples.qwen3_vl.role_impl.sglang_backend import Qwen3VLSglangBackend
    from omni_flow.examples.qwen4.role_impl.sglang_backend import Qwen4SglangBackend

    assert not hasattr(LlmBackend, "_register_extra_request_cache_params")
    assert issubclass(Qwen4SglangBackend, MultimodalMropeLlmBackend)
    assert issubclass(Qwen3VLSglangBackend, MultimodalMropeLlmBackend)
    assert "_register_extra_request_cache_params" not in Qwen4SglangBackend.__dict__
    assert "_register_extra_request_cache_params" not in Qwen3VLSglangBackend.__dict__

    qwen4 = object.__new__(Qwen4SglangBackend)
    qwen4.model_config = {"vision_config": {"deepstack_visual_indexes": [1, 2, 3]}}
    rc = {}
    qwen4._configure_request_cache_config(rc, model_hidden_size=1024, model_dtype="bfloat16")
    assert "qwen3_vl_mrope_positions,int64,3" in rc["request_cache_name_dtype_dim"]
    assert "input_deepstack_embeds" in rc["request_cache_input_names"]


def test_tokenspeed_adapter_generate_cancel_signature_hash_ids_and_async_publish(monkeypatch):
    from omni_flow.compute_flow.llm.llm_backend import LlmBackend

    captured = {
        "hash_ids": None,
        "aborted": [],
        "timeline": [],
        "budget_released": False,
    }

    class _FakeTokenizer:
        def decode(self, tokens, skip_special_tokens=True):
            return "tok" * len(tokens)

    import transformers
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *a, **kw: _FakeTokenizer()),
    )

    class _FakeAdapter:
        name = "tokenspeed"
        supports_custom_attention_mask = True

        async def generate_stream(self, **kwargs):
            yield [101], "length"

        async def abort_request(self, rid):
            captured["aborted"].append(rid)

    class _FakeBudgetLease:
        def grow(self, n):
            pass

        def release(self):
            captured["budget_released"] = True

    class _FakeBudget:
        def reserve(self, dp, tokens):
            return _FakeBudgetLease()

    class _FakeReceipt:
        def result_async(self, *args, **kwargs):
            captured["timeline"].append("receipt_verified")
            return "ok"

    class _FakeGuard:
        producer = "prod-0"
        ticket_json = "{}"
        capabilities_json = "{}"

        def prepare_async(self, *args, **kwargs):
            return None

        def close_async(self, *args, **kwargs):
            captured["timeline"].append("guard_closed")
            return None

    class _FakeLease:
        def local_binding_json(self, pool):
            return '{"slots": [10, 11]}'

        def export_forward(self):
            return "{}"

        def publish_complete_queued(self, producers, slots, pages):
            captured["timeline"].append(("publish_submitted", list(producers), list(slots), list(pages)))
            return _FakeReceipt()

        def close_async(self, *args, **kwargs):
            captured["timeline"].append("lease_closed")
            return None

    class _FakeNativeClient:
        owner = ("node0", 1)

        def begin_request_async(self, *args, **kwargs):
            return 77

        def kv_prepare_lease_async(self, *args, **kwargs):
            captured["hash_ids"] = kwargs.get("hash_ids")
            return _FakeLease(), {"kv_hit_len": 0, "content_page_ids": (500, 501)}

        def forward_producer_guard(self, lease, slots, pool):
            return _FakeGuard()

        def end_request_named_async(self, *args, **kwargs):
            captured["timeline"].append("request_ended")
            return None

    import omni_flow.utils.native_runtime.asyncio as bridge_asyncio

    async def _fake_call_native(fn, port_factory, **kwargs):
        return fn(**kwargs)

    monkeypatch.setattr(bridge_asyncio, "call_native", _fake_call_native)

    class _FakeMM:
        _native_client = _FakeNativeClient()

        async def get_real_tensor_async(self, raw, flatten=True):
            return dict(raw)

    backend = object.__new__(LlmBackend)
    backend.server_args = types.SimpleNamespace(model_path="/tmp/fake", trust_remote_code=False)
    backend._engine_adapter = _FakeAdapter()
    backend._dp_token_budget = _FakeBudget()
    backend._local_dp_routes = (0,)
    backend.memory_manager = _FakeMM()
    backend._has_kv_cache = True
    backend._prepare_forward_fns = lambda: None
    backend._install_adapter_async_generate(
        kv_bindings={
            0: {
                "page_size": 4,
                "config": {
                    "resource": "kv_cache",
                    "components": [{"pool": "pool0", "rank": {"rank": 0}}],
                },
            }
        }
    )

    async def _run():
        meta = types.SimpleNamespace(
            gc_id="gc-1",
            session_id="sess-1",
            dp_room=0,
            config_from_graph={"as_llm_prefill": True},
        )
        gen = backend.generate(
            meta,
            {
                "input_ids": [1, 2, 3, 4],
                "joined_hash_ids": [1, 9001, 9002, 4],
                "max_new_tokens": 8,
            },
        )
        first_frame = await gen.__anext__()
        captured["timeline"].append("first_output_received")
        assert first_frame["prefill_len"] == 4
        assert "kv_prefix_len" not in first_frame
        # Publication must be submitted asynchronously BEFORE first output,
        # and verified AFTER first output is yielded.
        submit_idx = next(
            i for i, item in enumerate(captured["timeline"])
            if isinstance(item, tuple) and item[0] == "publish_submitted"
        )
        yield_idx = captured["timeline"].index("first_output_received")
        assert submit_idx < yield_idx
        assert "receipt_verified" not in captured["timeline"]
        boundary_frame = await gen.__anext__()
        assert boundary_frame == {"kv_prefix_len": 4}
        assert "receipt_verified" in captured["timeline"]
        with pytest.raises(StopAsyncIteration):
            await gen.__anext__()
        assert "receipt_verified" in captured["timeline"]
        assert captured["hash_ids"] == (1, 9001, 9002, 4)
        assert captured["budget_released"] is True

        # Framework 2-arg cancel signature `(session_id, gc_id)` must work without TypeError.
        await backend.cancel_generate("sess-1", "gc-99")
        assert captured["aborted"] == ["gc-99"]

    asyncio.run(_run())


def test_npu_shared_weight_pinned_ring_and_vision_helpers(monkeypatch):
    from omni_flow.compute_flow.encoder.vision_encoder.base import (
        IMAGE_GRID_THW_KEY,
        VIDEO_GRID_THW_KEY,
        merged_token_lengths,
        split_main_and_deepstack,
    )
    from omni_flow.compute_flow.ops.transfer.pinned_ring import PinnedTransferRing
    from omni_flow.compute_flow.utils.shared_weight import normalize_device

    fake_npu = types.SimpleNamespace(
        is_available=lambda: True,
        current_device=lambda: 4,
        device_count=lambda: 8,
    )
    monkeypatch.setitem(sys.modules, "torch_npu", types.SimpleNamespace(npu=fake_npu))
    assert normalize_device("npu") == "npu:4"
    assert normalize_device("npu:2") == "npu:2"
    assert normalize_device("cpu") == "cpu"

    ring = PinnedTransferRing(dtype=torch.int64, slots=2, initial_capacity=16, pinned=False)
    out = ring.stage_h2d(torch.tensor([1, 2, 3], dtype=torch.int64), "cpu")
    assert out.tolist() == [1, 2, 3]

    assert IMAGE_GRID_THW_KEY == "image_grid_thw"
    assert VIDEO_GRID_THW_KEY == "video_grid_thw"
    lengths = merged_token_lengths(torch.tensor([[1, 4, 4], [2, 2, 4]]), spatial_merge_size=2)
    assert lengths.tolist() == [4, 4]
    main, ds = split_main_and_deepstack(torch.zeros((3, 12)), hidden_size=4, deepstack_count=2)
    assert tuple(main.shape) == (3, 4)
    assert tuple(ds.shape) == (3, 8)


def test_round2_npu_compile_backend_attention_and_ops_registry(monkeypatch):
    from omni_flow.compute_flow.ops import (
        register_op_backend,
        resolve_op_backend,
        unregister_op_backend,
    )
    from omni_flow.compute_flow.ops.audio.snake_beta import run_fused_snake_beta
    from omni_flow.compute_flow.utils.device import NpuDeviceBackend
    from omni_flow.compute_flow.utils.modeling.attention import (
        NpuFusedPackedAttentionBackend,
        _BACKENDS,
    )

    backend = NpuDeviceBackend()
    monkeypatch.setitem(sys.modules, "torchair", None)
    assert backend.default_compile_backend() == "eager"
    monkeypatch.setitem(
        sys.modules,
        "torchair",
        types.SimpleNamespace(get_npu_backend=lambda: "npugraph_ex"),
    )
    assert backend.default_compile_backend() == "npugraph_ex"

    assert "npu_fused" in _BACKENDS
    npu_attn = NpuFusedPackedAttentionBackend()
    q = torch.randn(4, 2, 8)
    k = torch.randn(4, 2, 8)
    v = torch.randn(4, 2, 8)
    # Non-NPU tensors fall back cleanly to SDPA without raising.
    out = npu_attn.forward(q, k, v, (2, 2), causal=False, scale=8 ** -0.5)
    assert out.shape == q.shape

    called = []
    try:
        register_op_backend(
            "snake_beta",
            "cpu",
            lambda x, a, b: (called.append("custom_cpu_snake"), x + 1.0)[1],
        )
        assert resolve_op_backend("snake_beta", torch.device("cpu")) is not None
        res = run_fused_snake_beta(torch.zeros(1, 2, 3), torch.ones(2), torch.ones(2))
        assert called == ["custom_cpu_snake"]
        assert torch.equal(res, torch.ones(1, 2, 3))
    finally:
        unregister_op_backend("snake_beta", "cpu")


def test_round2_vision_l1_byte_budget_singleflight_and_l2_epoch_skip():
    from omni_flow.compute_flow.encoder.vision_encoder.role import BatchedVisionEncoderRole

    role = object.__new__(BatchedVisionEncoderRole)
    role._l1_cache_lock = threading.Lock()
    role._l1_cache_capacity = 16
    role._l1_cache_ttl_s = 300.0
    role._l1_cache_max_bytes = 64  # Fits only 1 tensor of 16 float32s (64 bytes)
    role._l1_cache_bytes = 0
    role._l1_prepared_cache = OrderedDict()
    role._l1_inflight_inspect = {}

    t1 = torch.zeros(16, dtype=torch.float32)  # 64 bytes
    t2 = torch.ones(16, dtype=torch.float32)   # 64 bytes -> must evict t1
    t_huge = torch.zeros(64, dtype=torch.float32)  # 256 bytes > max_bytes -> metadata only

    role._l1_put("url:a", t1, 1, 4, "l2:a", l2_missed_epoch=3)
    assert role._l1_get("url:a")[0] is t1
    role._l1_put("url:b", t2, 2, 4, "l2:b", l2_missed_epoch=3)
    assert role._l1_get("url:a") is None
    assert role._l1_get("url:b")[0] is t2
    role._l1_put("url:huge", t_huge, 3, 8, "l2:huge")
    huge_entry = role._l1_get("url:huge")
    assert huge_entry is not None and huge_entry[0] is None and huge_entry[2] == 8

    # Verify singleflight coalesces concurrent inspect_meta misses for same l1_key.
    prepare_calls = 0

    async def _run_singleflight():
        nonlocal prepare_calls

        async def _fake_resource_hook(name, *args, **kwargs):
            if name == "_prepare_member":
                return types.SimpleNamespace(
                    payload="https://img/sf.png",
                    options={"image_url": "https://img/sf.png"},
                    cache_key="l2:sf",
                )
            if name == "_query_cached_result":
                return None
            raise AssertionError(name)

        class _FakePipeline:
            stopping = threading.Event()
            device_adapter = None

            async def prepare(self, member, fn, meta):
                nonlocal prepare_calls
                prepare_calls += 1
                await asyncio.sleep(0.02)
                return types.SimpleNamespace(
                    prepared=types.SimpleNamespace(
                        value=torch.zeros(4, dtype=torch.float32),
                        ready_event="evt-1",
                        permit=types.SimpleNamespace(release=lambda: None),
                    )
                )

        role._resource_hook = _fake_resource_hook
        role._pipeline = _FakePipeline()
        role._batch_executor = types.SimpleNamespace(cache_publish_epoch=7)
        role.hook = types.SimpleNamespace(prepare=lambda p, o: p, prepared_token_count=lambda v: 12)
        r1, r2 = await asyncio.gather(
            role.inspect_meta(None, {"image_url": "https://img/sf.png"}),
            role.inspect_meta(None, {"image_url": "https://img/sf.png"}),
        )
        assert r1 == r2 and r1["modality_token_len"] == 12
        assert prepare_calls == 1
        entry = role._l1_get_entry("url:https://img/sf.png")
        assert entry is not None and entry[4] == "evt-1" and entry[5] == 7

    asyncio.run(_run_singleflight())


def test_round2_tokenspeed_multipool_publish_alignment_and_skip_prefill_decode(monkeypatch):
    from omni_flow.compute_flow.llm.llm_backend import LlmBackend

    decode_calls = []
    published = []
    kv_meta_seen = {}

    class _CountingTokenizer:
        def decode(self, tokens, skip_special_tokens=True):
            decode_calls.append(list(tokens))
            return "ok"

    import transformers
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *a, **kw: _CountingTokenizer()),
    )

    class _Adapter:
        name = "tokenspeed"
        supports_custom_attention_mask = True

        async def generate_stream(self, **kwargs):
            kv_meta_seen.update(kwargs["sampling_params"]["custom_params"]["omni_external_kv"])
            yield [101], "length"

    class _Receipt:
        def result_async(self, *args, **kwargs):
            return "ok"

    class _Guard:
        def __init__(self, pool_name):
            self.producer = f"prod-{pool_name}"
            self.ticket_json = f'{{"pool":"{pool_name}"}}'
            self.capabilities_json = f'{{"cap":"{pool_name}"}}'

        def prepare_async(self, *a, **kw):
            return None

        def close_async(self, *a, **kw):
            return None

    class _Lease:
        def local_binding_json(self, pool):
            return '{"slots": [10, 11]}' if pool == "pool_full" else '{"slots": [20, 21]}'

        def export_forward(self):
            return "{}"

        def publish_complete_queued(self, producers, slots, pages):
            published.append((list(producers), list(slots), list(pages)))
            return _Receipt()

        def close_async(self, *a, **kw):
            return None

    class _NativeClient:
        owner = ("node0", 1)

        def begin_request_async(self, *a, **kw):
            return 88

        def kv_prepare_lease_async(self, *a, **kw):
            return _Lease(), {"kv_hit_len": 0, "content_page_ids": (500,)}

        def forward_producer_guard(self, lease, slots, pool):
            return _Guard(pool)

        def end_request_named_async(self, *a, **kw):
            return None

    import omni_flow.utils.native_runtime.asyncio as bridge_asyncio
    async def _fake_call_native(fn, port_factory, **kwargs):
        return fn(**kwargs)
    monkeypatch.setattr(bridge_asyncio, "call_native", _fake_call_native)

    class _MM:
        _native_client = _NativeClient()
        async def get_real_tensor_async(self, raw, flatten=True):
            return dict(raw)

    backend = object.__new__(LlmBackend)
    backend.server_args = types.SimpleNamespace(model_path="/tmp/fake", trust_remote_code=False)
    backend._engine_adapter = _Adapter()
    backend._dp_token_budget = None
    backend._local_dp_routes = (0,)
    backend.memory_manager = _MM()
    backend._has_kv_cache = True
    backend._prepare_forward_fns = lambda: None
    backend._install_adapter_async_generate(
        kv_bindings={
            0: {
                "page_size": 4,
                "config": {
                    "resource": "kv_cache",
                    "independent_groups": True,
                    "components": [
                        {"pool": "pool_full", "rank": {"rank": 0}},
                        {"pool": "pool_swa", "rank": {"rank": 0}},
                    ],
                },
            }
        }
    )

    async def _run():
        meta = types.SimpleNamespace(
            gc_id="gc-mp",
            session_id="sess-mp",
            dp_room=0,
            config_from_graph={"as_llm_prefill": True},
        )
        frames = [f async for f in backend.generate(meta, {"input_ids": [1, 2, 3, 4], "max_new_tokens": 4})]
        assert len(frames) == 2
        assert frames[0]["prefill_len"] == 4 and "kv_prefix_len" not in frames[0]
        assert frames[1] == {"kv_prefix_len": 4}

    asyncio.run(_run())
    # Each pool must publish with its own aligned slots and producer, not pool 0's slots!
    assert published == [
        (["prod-pool_full"], [10], [500]),
        (["prod-pool_swa"], [20], [500]),
    ]
    assert kv_meta_seen["page_slots_by_pool"] == {"pool_full": [10, 11], "pool_swa": [20, 21]}
    assert set(kv_meta_seen["tickets_by_pool"]) == {"pool_full", "pool_swa"}
    # as_prefill must decode only ONCE (at handoff frame), not redundantly inside generate_stream.
    assert decode_calls == [[101]]


def test_round2_shared_asr_video_entries_and_cosmos3_decoupling():
    from omni_flow.compute_flow.entry import AsrEntry, StreamingVideoEntry, VideoEntry
    from omni_flow.compute_flow.llm.multimodal_schema import MultimodalMropeLlmBackend
    from omni_flow.examples.cosmos3.role_impl.reasoner_llm import Cosmos3ReasonerBackend
    from omni_flow.examples.lingbot_world_v2_pipeline.entry import Entry as LingbotEntry
    from omni_flow.examples.minimax_h3_pipeline.entry import Entry as MinimaxEntry
    from omni_flow.examples.qwen3_asr.entry import Entry as Qwen3AsrEntry
    from omni_flow.examples.solar_h3_pipeline.entry import Entry as SolarEntry
    from omni_flow.examples.whisper_asr.entry import Entry as WhisperAsrEntry

    asr_entries = [Qwen3AsrEntry, WhisperAsrEntry]
    llama_entries = []
    for pkg_name in ("omni_flow.examples.llama_asr", "omni_flow.examples.llama_moe_asr"):
        if importlib.util.find_spec(pkg_name) is not None:
            entry_cls = importlib.import_module(f"{pkg_name}.entry").Entry
            asr_entries.append(entry_cls)
            llama_entries.append(entry_cls)
    for cls in asr_entries:
        assert issubclass(cls, AsrEntry)
        assert cls.WEBUI_API == "openai_audio_transcriptions"
    if len(llama_entries) == 2:
        assert not issubclass(llama_entries[0], llama_entries[1])

    assert issubclass(MinimaxEntry, VideoEntry)
    assert issubclass(SolarEntry, StreamingVideoEntry)
    assert issubclass(LingbotEntry, StreamingVideoEntry)
    assert not issubclass(SolarEntry, MinimaxEntry)

    assert issubclass(Cosmos3ReasonerBackend, MultimodalMropeLlmBackend)
    assert Cosmos3ReasonerBackend.MROPE_POSITIONS_KEY == "qwen3_vl_mrope_positions"


def test_tokenspeed_tp_forward_groups_single_guard_and_kv_end_len_clamp(monkeypatch):
    import asyncio
    import json
    import types
    from omni_flow.compute_flow.llm.llm_backend import LlmBackend

    guards_created = []
    published = []
    kv_prepare_kwargs = []
    kv_meta_seen = {}

    class _Tokenizer:
        def decode(self, tokens, skip_special_tokens=True):
            return "ok"

    import transformers
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *a, **kw: _Tokenizer()),
    )

    class _Adapter:
        name = "tokenspeed"
        supports_custom_attention_mask = True

        async def generate_stream(self, **kwargs):
            kv_meta_seen.clear()
            kv_meta_seen.update(kwargs["sampling_params"]["custom_params"]["omni_external_kv"])
            yield [101], "stop"

    class _Receipt:
        def result_async(self, *args, **kwargs):
            return "ok"

    class _Guard:
        def __init__(self, pool_name, slots):
            self.producer = f"prod-{pool_name}"
            self.ticket_json = json.dumps({"pool": pool_name, "slots": list(slots)})
            self.capabilities_json = json.dumps({"cap": pool_name})

        def prepare_async(self, *a, **kw):
            return None

        def close_async(self, *a, **kw):
            return None

    class _Lease:
        forward_groups_json = json.dumps(
            [
                {
                    "components": [
                        {"pool": f"pool_tp{r}", "rank": {"rank": r}} for r in range(4)
                    ],
                    "slots": [7],
                    "resource_group": {"group_id": "flatkv", "kind": "token_pages"},
                }
            ]
        )

        def local_binding_json(self, pool):
            return '{"slots": [7]}'

        def export_forward(self):
            return '{"authority": 1}'

        def publish_complete_queued(self, producers, slots, pages):
            published.append((list(producers), list(slots), list(pages)))
            return _Receipt()

        def close_async(self, *a, **kw):
            return None

    class _NativeClient:
        owner = ("node0", 1)

        def begin_request_async(self, *a, **kw):
            return 99

        def kv_prepare_lease_async(self, *a, **kw):
            kv_prepare_kwargs.append(dict(kw))
            hit_len = kw.get("kv_end_len") if kw.get("require_complete") else 0
            return _Lease(), {"kv_hit_len": hit_len, "content_page_ids": [900]}

        def forward_producer_guard(self, lease, slots, pool):
            guards_created.append((pool, list(slots)))
            return _Guard(pool, slots)

        def end_request_named_async(self, *a, **kw):
            return None

    import omni_flow.utils.native_runtime.asyncio as bridge_asyncio

    async def _fake_call_native(fn, port_factory, **kwargs):
        return fn(**kwargs)

    monkeypatch.setattr(bridge_asyncio, "call_native", _fake_call_native)

    class _MM:
        _native_client = _NativeClient()

        async def get_real_tensor_async(self, raw, flatten=True):
            return dict(raw)

    backend = object.__new__(LlmBackend)
    backend.server_args = types.SimpleNamespace(model_path="/tmp/fake", trust_remote_code=False)
    backend._engine_adapter = _Adapter()
    backend._dp_token_budget = None
    backend._local_dp_routes = (0,)
    backend.memory_manager = _MM()
    backend._has_kv_cache = True
    backend._prepare_forward_fns = lambda: None
    backend._install_adapter_async_generate(
        kv_bindings={
            0: {
                "page_size": 16,
                "config": {
                    "resource": "kv_cache",
                    "components": [
                        {"pool": f"pool_tp{r}", "rank": {"rank": r}} for r in range(4)
                    ],
                },
            }
        }
    )

    async def _run():
        meta_prefill = types.SimpleNamespace(
            gc_id="gc-tp-prefill",
            session_id="sess-tp",
            dp_room=0,
            config_from_graph={"as_llm_prefill": True},
        )
        frames_p = [
            f async for f in backend.generate(meta_prefill, {"input_ids": [1, 2, 3, 4], "max_new_tokens": 4})
        ]
        assert len(frames_p) >= 1 and frames_p[-1].get("kv_prefix_len") == 4
        assert guards_created == [("pool_tp0", [7])]
        assert len(published) == 1
        assert set(kv_meta_seen["tickets_by_pool"]) == {f"pool_tp{r}" for r in range(4)}
        assert kv_prepare_kwargs[-1]["kv_end_len"] == 3
        assert kv_prepare_kwargs[-1]["require_complete"] is False

        meta_decode = types.SimpleNamespace(
            gc_id="gc-tp-decode",
            session_id="sess-tp",
            dp_room=0,
            config_from_graph={"as_llm_prefill": False},
        )
        frames_d = [
            f
            async for f in backend.generate(
                meta_decode,
                {
                    "input_ids": [1, 2, 3, 4],
                    "append_input_ids": [101],
                    "prefill_output_text": "ok",
                    "kv_prefix_len": 4,
                    "max_new_tokens": 3,
                },
            )
        ]
        assert len(frames_d) >= 1
        assert kv_prepare_kwargs[-1]["kv_end_len"] == 4
        assert kv_prepare_kwargs[-1]["require_complete"] is True

    asyncio.run(_run())


@_SKIP_NO_TOKENSPEED
def test_tokenspeed_aliased_group_lanes_opaque_layout_and_block_table_projection():
    import types
    import torch
    from omni_flow.compute_flow.llm.backends.tokenspeed.mm_pool_lifecycle import (
        _compute_aliased_group_lanes,
    )
    from omni_flow.compute_flow.llm.backends.tokenspeed.request_cache import (
        TokenSpeedExternalRequestContext,
        TokenSpeedRequestCache,
    )

    aliased_plan = types.SimpleNamespace(
        groups=[types.SimpleNamespace(group_id=gid) for gid in ("full", "gdn", "ple", "qsa", "qsa_recent")],
        fields=[
            types.SimpleNamespace(group_id=gid, plane_id="flatkv_atoms")
            for gid in ("full", "gdn", "ple", "qsa", "qsa_recent")
        ],
    )
    lanes, num_lanes = _compute_aliased_group_lanes(aliased_plan)
    assert num_lanes == 5
    assert set(lanes.values()) == {0, 1, 2, 3, 4}

    disjoint_plan = types.SimpleNamespace(
        groups=[types.SimpleNamespace(group_id="g0"), types.SimpleNamespace(group_id="g1")],
        fields=[
            types.SimpleNamespace(group_id="g0", plane_id="p0"),
            types.SimpleNamespace(group_id="g1", plane_id="p1"),
        ],
    )
    disjoint_lanes, disjoint_num_lanes = _compute_aliased_group_lanes(disjoint_plan)
    assert disjoint_num_lanes == 1
    assert disjoint_lanes == {"g0": 0, "g1": 0}

    cache = TokenSpeedRequestCache(config={})
    cache._has_aliased_state_groups = True
    cache._aliased_num_lanes = 5
    cache._aliased_group_lanes = {"full": 0, "gdn": 1}
    cache._group_attn_kinds = {"full": "full", "gdn": "state"}
    cache._group_packing = {"full": 28, "gdn": 1}
    cache._group_block_granularity = {"full": 64, "gdn": 0}
    cache._mm_base_blocks_per_page = 1
    cache._mm_block_offset = 0
    cache._mm_tokens_per_parent = 1792
    cache._contexts["req-1"] = TokenSpeedExternalRequestContext(
        rid="req-1",
        page_slots=(2,),
        prefix_len=38,
        state_page_index=0,
    )

    bt_gpu = {
        "full": torch.zeros((1, 32), dtype=torch.int32),
        "gdn": torch.zeros((1, 4), dtype=torch.int32),
    }
    bt_cpu = {k: v.clone() for k, v in bt_gpu.items()}
    res = cache.override_batch_block_tables(
        rids=("req-1",),
        block_tables=bt_gpu,
        block_tables_cpu=bt_cpu,
        device=torch.device("cpu"),
    )
    assert res is not None
    out_gpu, out_cpu = res
    # Slot 2 -> parent_id = 1 + (2 - 1) * 5 + lane: full lane 0 -> parent 6 -> blocks 141..168
    assert out_cpu["full"][0, 0].item() == 1 + (6 - 1) * 28
    assert out_cpu["full"][0, 27].item() == 1 + (6 - 1) * 28 + 27
    # gdn lane 1 -> parent 7 -> state_block = 7, encoded as [0, 7, -1, -1]
    assert out_cpu["gdn"][0].tolist() == [0, 7, -1, -1]


def test_compute_flow_device_backend_llm_capabilities_and_shielding():
    from omni_flow.compute_flow.utils.device import (
        CpuDeviceBackend,
        CudaDeviceBackend,
        NpuDeviceBackend,
    )

    cuda_be = CudaDeviceBackend()
    npu_be = NpuDeviceBackend()
    cpu_be = CpuDeviceBackend()

    assert cuda_be.supports_inductor_options() is True
    assert cuda_be.supports_llm_prefill_graph("sglang") is True
    assert cuda_be.supports_llm_decode_graph("sglang") is True
    assert cuda_be.supports_host_sync_in_graph() is True
    assert cuda_be.supports_llm_sampling_backend("flashinfer") is True

    assert npu_be.default_llm_attention_backend("sglang") == "ascend"
    assert "fa3" in npu_be.unsupported_llm_attention_backends("sglang")
    assert npu_be.supports_inductor_options() is False
    assert npu_be.supports_llm_prefill_graph("sglang") is False
    assert npu_be.supports_llm_decode_graph("sglang") is True
    assert npu_be.supports_host_sync_in_graph() is False
    assert npu_be.supports_llm_decode_graph("other") is False
    assert npu_be.supports_llm_sampling_backend("flashinfer") is False
    assert npu_be.supports_llm_sampling_backend("pytorch") is True
    assert cpu_be.supports_llm_sampling_backend("pytorch") is True
    assert cpu_be.supports_llm_sampling_backend("flashinfer") is False


def test_transfer_staging_vision_patchify_varlen_and_mel_frontend():
    from omni_flow.compute_flow.ops.attention import varlen_attention_fwd
    from omni_flow.compute_flow.ops.audio import DeviceAudioMelFrontend
    from omni_flow.compute_flow.ops.registry import (
        register_op_backend,
        unregister_op_backend,
    )
    from omni_flow.compute_flow.ops.transfer import (
        AsyncD2HSlot,
        DeviceIndexStager,
        PinnedTransferRing,
        SyncD2HStaging,
    )
    from omni_flow.compute_flow.ops.vision import patchify_spatial_temporal_images

    # 1. Transfer staging abstractions on CPU
    assert PinnedTransferRing.for_device(torch.device("cpu")) is None
    slot = AsyncD2HSlot(4, torch.device("cpu"), dtype=torch.int64)
    slot.copy_from(torch.tensor([3, 1, 4, 1], dtype=torch.int64))
    slot.synchronize()
    assert slot.buffer[:4].tolist() == [3, 1, 4, 1]
    sync_d2h = SyncD2HStaging(torch.device("cpu"))
    assert sync_d2h.copy(torch.tensor([7, 8], dtype=torch.int32)).tolist() == [7, 8]
    idx_stager = DeviceIndexStager(torch.device("cpu"))
    assert idx_stager.stage([0, 2, 5]).tolist() == [0, 2, 5]

    # 2. Rank-bounded vision patchify bit-exact with 9D reference
    pixels = torch.randn(2, 3, 64, 96, dtype=torch.float32)
    bs, ch, rh, rw = pixels.shape
    patch, merge, tp = 16, 2, 2
    gh, gw = rh // patch, rw // patch
    ref = (
        pixels.unsqueeze(1)
        .expand(bs, tp, ch, rh, rw)
        .reshape(bs, tp, ch, gh // merge, merge, patch, gw // merge, merge, patch)
        .permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        .reshape(bs, -1, ch * tp * patch * patch)
    )
    got = patchify_spatial_temporal_images(
        pixels, patch_size=patch, merge_size=merge, temporal_patch_size=tp
    )
    assert torch.equal(ref, got)

    # 3. Hardware-agnostic varlen attention + op registry override
    q = torch.randn(5, 2, 8)
    k = torch.randn(5, 2, 8)
    v = torch.randn(5, 2, 8)
    cu = torch.tensor([0, 2, 5], dtype=torch.int32)
    out = varlen_attention_fwd(q, k, v, cu, cu, 3, 3, causal=False)
    assert out.shape == q.shape
    seen = []
    try:
        register_op_backend(
            "varlen_attention",
            "cpu",
            lambda q_, *args, **kwargs: (seen.append("custom"), torch.zeros_like(q_))[1],
        )
        out_override = varlen_attention_fwd(q, k, v, cu, cu, 3, 3, causal=False)
        assert seen == ["custom"]
        assert torch.all(out_override == 0)
    finally:
        unregister_op_backend("varlen_attention", "cpu")

    # 4. DeviceAudioMelFrontend CPU execution
    mel = DeviceAudioMelFrontend(
        device=torch.device("cpu"),
        dtype=torch.float32,
        sample_rate=16000,
        n_fft=400,
        hop_length=160,
        mel_filters=torch.ones((80, 201), dtype=torch.float32),
    )
    assert mel.enabled is False


def test_shared_llm_npu_ops_registry_and_gdn_schur_inversion():
    from omni_flow.compute_flow.ops.llm_npu import register_llm_npu_ops
    from omni_flow.compute_flow.ops.llm_npu.gdn import _invert_unit_lower_tri
    from omni_flow.compute_flow.ops.registry import resolve_op_backend
    from omni_flow.data_flow.client.forward._accelerator import (
        accelerator_kind_wire,
        is_accelerator_device,
    )

    register_llm_npu_ops()
    for key in (
        "llm.activation.sigmoid_mul",
        "llm.attention.gdn_gating",
        "llm.layernorm.grouped_gemma_rmsnorm",
        "llm.residual.hyperconnection_mix",
        "llm.conv.causal_conv1d_update",
        "llm.attention.gdn_chunk_prefill",
        "llm.attention.gdn_decode_step",
        "llm.attention.qsa_sparse_attention",
        "llm.attention.qsa_prepare_metadata",
    ):
        assert resolve_op_backend(key, "npu") is not None, f"missing shared NPU op {key}"

    # Recursive Schur complement inversion stays accurate at n=64 even for large lower entries.
    torch.manual_seed(0)
    strict_lower = torch.tril(torch.randn(2, 64, 64, dtype=torch.float32) * 0.4, diagonal=-1)
    eye = torch.eye(64, dtype=torch.float32).unsqueeze(0)
    mat = eye + strict_lower
    inv = _invert_unit_lower_tri(strict_lower)
    err = (torch.matmul(mat, inv) - eye).abs().max().item()
    assert err < 1e-4, f"unexpected triangular inversion error: {err}"

    assert is_accelerator_device("cuda:0") is True
    assert is_accelerator_device("npu:2") is True
    assert is_accelerator_device("cpu") is False
    assert accelerator_kind_wire("npu:1") == "npu"
    assert accelerator_kind_wire("cuda:0") == "cuda"
    assert accelerator_kind_wire("cpu") == "cuda"


def test_review_fixes_device_index_stager_bagel_ring_and_vectorized_npu_ops(monkeypatch):
    import sys
    import torch
    from omni_flow.compute_flow.ops.transfer import DeviceIndexStager, PinnedTransferRing
    from omni_flow.compute_flow.ops.llm_npu.conv import _ascend_causal_conv1d_update
    from omni_flow.compute_flow.ops.llm_npu.gdn import _ascend_gdn_decode_step
    from omni_flow.compute_flow.ops.llm_npu.layernorm import _nextn_input_rmsnorm
    from omni_flow.compute_flow.ops.llm_npu.qsa_indexer import (
        _ascend_qsa_compress_and_store,
        _ascend_qsa_prepare_metadata,
        _ascend_qsa_recent_write,
    )
    from omni_flow.compute_flow.ops.attention.compact_triton import _compact_extend_attention_sdpa

    # 1. DeviceIndexStager uses multi-slot ring and handles empty indices cleanly.
    stager_cpu = DeviceIndexStager("cpu", initial_capacity=8, slots=4)
    assert stager_cpu.stage([]).numel() == 0
    assert stager_cpu.stage([3, 1, 4]).tolist() == [3, 1, 4]
    if torch.cuda.is_available():
        stager_gpu = DeviceIndexStager("cuda:0", initial_capacity=8, slots=4)
        assert stager_gpu.slots == 4
        t1 = stager_gpu.stage([5, 6, 7])
        t2 = stager_gpu.stage([1, 2])
        assert t1.cpu().tolist() == [5, 6, 7]
        assert t2.cpu().tolist() == [1, 2]
        stager_gpu.wait_all()

    # 2. BagelVisionEncoderHook._stage_pinned_u8_to_device passes valid `initial_capacity` kwarg.
    from omni_flow.examples.bagel_pipeline.role_impl.vision_hook import BagelVisionEncoderHook
    hook = object.__new__(BagelVisionEncoderHook)
    hook.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rgb = torch.randint(0, 255, (8, 8, 3), dtype=torch.uint8)
    staged = hook._stage_pinned_u8_to_device(rgb)
    assert staged.shape == rgb.shape
    assert torch.equal(staged.cpu(), rgb)

    # 3. _nextn_input_rmsnorm is completely independent of tokenspeed_kernel.
    monkeypatch.setitem(sys.modules, "tokenspeed_kernel", None)
    monkeypatch.setitem(sys.modules, "tokenspeed_kernel.ops", None)
    monkeypatch.setitem(sys.modules, "tokenspeed_kernel.ops.layernorm", None)
    emb_w = torch.randn(10, 4)
    h_in = torch.randn(2, 4)
    out_nextn = _nextn_input_rmsnorm(
        emb_w,
        torch.tensor([1, 2]),
        torch.tensor([0, 3]),
        h_in,
        torch.ones(4),
        torch.ones(4),
        1e-6,
        column_start=0,
        width=8,
    )
    assert out_nextn.shape == (2, 8)
    assert torch.allclose(out_nextn[0, :4], torch.zeros(4))

    # 4. Vectorized _ascend_causal_conv1d_update matches padding, accepted_tokens, and 2D out slots.
    torch.manual_seed(7)
    conv_state = torch.randn(6, 4, 3)
    weight = torch.randn(4, 4)
    bias = torch.randn(4)
    x = torch.randn(3, 4, 2)
    in_slots = torch.tensor([1, -1, 3], dtype=torch.int32)
    inter = torch.zeros(3, 2, 4, 3)
    out_2d = torch.tensor([[4, 5], [-1, -1], [0, 2]], dtype=torch.int32)
    y = _ascend_causal_conv1d_update(
        x,
        conv_state,
        weight,
        bias,
        activation="silu",
        conv_state_indices=in_slots,
        intermediate_conv_window=inter,
        output_state_indices=out_2d,
    )
    assert y.shape == (3, 4, 2)
    assert torch.allclose(y[1], torch.zeros(4, 2))
    assert torch.allclose(conv_state[5], inter[0, 1])
    assert torch.allclose(conv_state[2], inter[2, 1])

    # 5. Vectorized _ascend_gdn_decode_step handles mixed valid and -1 pad slots.
    gdn_state = torch.randn(4, 2, 4, 4)
    orig_slot3 = gdn_state[3].clone()
    q = torch.randn(2, 2, 2, 4)
    k = torch.randn(2, 2, 2, 4)
    v = torch.randn(2, 2, 2, 4)
    gdn_out = _ascend_gdn_decode_step(
        q,
        k,
        v,
        A_log=torch.zeros(2),
        a=torch.zeros(2, 2, 2),
        dt_bias=torch.zeros(2),
        b=torch.zeros(2, 2, 2),
        initial_state=gdn_state,
        initial_state_indices=torch.tensor([1, -1], dtype=torch.int32),
        output_state_indices=torch.tensor([2, 3], dtype=torch.int32),
    )
    assert gdn_out.shape == (2, 2, 2, 4)
    assert torch.allclose(gdn_out[1], torch.zeros(2, 2, 4))
    assert torch.equal(gdn_state[3], orig_slot3)

    # 6. Vectorized QSA indexer helpers produce exact metadata and cache writes.
    pt = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    pos, reqs, qsa_locs, rec_locs, comp = _ascend_qsa_prepare_metadata(
        torch.tensor([5, 3], dtype=torch.int32),
        torch.tensor([2, 1], dtype=torch.int32),
        3,
        pt,
        4,
        pt,
        4,
        2,
        enable_pdl=False,
    )
    assert pos.tolist() == [3, 4, 2]
    assert reqs.tolist() == [0, 0, 1]
    assert comp.tolist() == [2, 2, 1]
    raw_cache = torch.zeros(8, 2, 1, 4)
    pos_cache = torch.zeros(8, 3, dtype=torch.int64)
    _ascend_qsa_recent_write(
        torch.ones(3, 1, 4),
        pos,
        reqs,
        rec_locs,
        torch.tensor([[10, 11, 12], [20, 21, 22], [30, 31, 32]], dtype=torch.int64),
        raw_cache,
        pos_cache,
        recent_page_size=4,
        compress_ratio=2,
    )
    assert pos_cache[int(rec_locs[1]) // 4].tolist() == [20, 21, 22]
    assert pos_cache[int(rec_locs[2]) // 4].tolist() == [30, 31, 32]

    # 7. _compact_extend_attention_sdpa handles all-masked pad rows without NaN.
    q_e = torch.randn(3, 2, 4)
    k_e = torch.randn(3, 2, 4)
    v_e = torch.randn(3, 2, 4)
    o_e = torch.empty_like(q_e)
    k_buf = torch.zeros(4, 2, 4)
    v_buf = torch.zeros(4, 2, 4)
    mask = types.SimpleNamespace(
        full_attention=False,
        block_ids=None,
        route_mask=None,
        noise_block_ids=None,
        pad_mask=torch.tensor([1, 0, 1], dtype=torch.int32),
    )
    out_sdpa = _compact_extend_attention_sdpa(
        q_e,
        k_e,
        v_e,
        o_e,
        k_buf,
        v_buf,
        torch.tensor([0, 3], dtype=torch.int32),
        torch.tensor([0, 0], dtype=torch.int32),
        torch.empty(0, dtype=torch.int32),
        mask,
        sm_scale=0.5,
    )
    assert torch.isfinite(out_sdpa).all()
    assert torch.allclose(out_sdpa[1], torch.zeros(2, 4))


def test_capture_device_graph_backend_neutral_cleanup_and_media_file_uri(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from omni_flow.compute_flow.encoder.media_io import load_media_bytes
    from omni_flow.compute_flow.utils.cuda_graph import capture_device_graph
    from omni_flow.compute_flow.utils import device as device_mod

    events = []

    class _FakeStream:
        def __init__(self, name):
            self.name = name
        def wait_stream(self, other):
            events.append(("wait_stream", self.name, other.name))
        def synchronize(self):
            events.append(("sync", self.name))

    class _FakeGraph:
        def __init__(self):
            self.reset_called = False
        def reset(self):
            self.reset_called = True
            events.append(("graph_reset",))

    created_graphs = []
    caller_stream = _FakeStream("caller")

    class _FakeBackend(device_mod.CpuDeviceBackend):
        def supports_graph_capture(self): return True
        def supports_streams(self): return True
        def current_stream(self, _dev): return caller_stream
        def set_stream(self, s): events.append(("set_stream", s.name))
        def create_stream(self, _dev, *, priority=None): return _FakeStream("cap")
        def stream_context(self, _s): return nullcontext()
        def create_graph(self):
            g = _FakeGraph()
            created_graphs.append(g)
            return g
        def graph_capture_context(self, _g, **kwargs):
            events.append(("capture_ctx", kwargs.get("pool")))
            return nullcontext()

    monkeypatch.setattr(device_mod, "get_device_backend", lambda _dev: _FakeBackend())
    calls = []
    g, out = capture_device_graph(
        "cpu",
        lambda: (calls.append(1), "ok")[1],
        warmup_steps=2,
        pool="pool-1",
    )
    assert g is created_graphs[0]
    assert out == "ok"
    assert len(calls) == 3
    assert ("capture_ctx", "pool-1") in events
    assert ("set_stream", "caller") in events

    # Capture error must eagerly reset the graph and restore caller stream.
    def _boom():
        if len(calls) >= 5:
            raise RuntimeError("capture failed")
        calls.append(1)
    with pytest.raises(RuntimeError, match="capture failed"):
        capture_device_graph("cpu", _boom, warmup_steps=2)
    assert created_graphs[1].reset_called is True

    # file://localhost and percent-encoded paths work; remote hosts fail closed.
    sample = tmp_path / "hello world.bin"
    sample.write_bytes(b"omni-media")
    uri = "file://localhost" + str(sample).replace(" ", "%20")
    assert load_media_bytes(uri, kind="image") == b"omni-media"
    with pytest.raises(ValueError, match="unsupported remote file URI host"):
        load_media_bytes("file://evil.example/etc/passwd", kind="image")


@_SKIP_NO_TOKENSPEED
def test_tokenspeed_plugin_override_re_registers_existing_model(monkeypatch):
    import importlib.util
    import sys
    import types

    registered = {"DeepseekV2ForCausalLM": ("old",)}
    register_calls = []

    fake_ts = types.ModuleType("tokenspeed")
    fake_ts_rt = types.ModuleType("tokenspeed.runtime")
    fake_ts_cfg = types.ModuleType("tokenspeed.runtime.configs")
    fake_mc = types.ModuleType("tokenspeed.runtime.configs.model_config")
    fake_mc.configure_mha_attention = lambda *a, **k: None
    fake_mc.configure_mla_attention = lambda *a, **k: None
    fake_mp = types.ModuleType("tokenspeed.runtime.configs.model_profile")
    fake_mp.ModelProfile = lambda **kw: kw
    fake_pl = types.ModuleType("tokenspeed.runtime.plugins")
    fake_reg = types.ModuleType("tokenspeed.runtime.plugins.registry")
    fake_reg.registered_model = lambda arch: registered.get(arch)
    def _register_model(ref, **kwargs):
        register_calls.append((ref, kwargs))
        for arch in kwargs["architectures"]:
            registered[arch] = (ref, kwargs)
    fake_reg.register_model = _register_model
    fake_tk = types.ModuleType("tokenspeed_kernel")
    fake_ir = types.ModuleType("tokenspeed_kernel.import_ref")
    fake_ir.ImportRef = lambda mod, cls: (mod, cls)
    fake_npu = types.ModuleType("omni_flow.compute_flow.llm.backends.tokenspeed.npu_kernels")
    fake_npu.register_npu_kernels = lambda: None

    for name, mod in {
        "tokenspeed": fake_ts,
        "tokenspeed.runtime": fake_ts_rt,
        "tokenspeed.runtime.configs": fake_ts_cfg,
        "tokenspeed.runtime.configs.model_config": fake_mc,
        "tokenspeed.runtime.configs.model_profile": fake_mp,
        "tokenspeed.runtime.plugins": fake_pl,
        "tokenspeed.runtime.plugins.registry": fake_reg,
        "tokenspeed_kernel": fake_tk,
        "tokenspeed_kernel.import_ref": fake_ir,
        "omni_flow.compute_flow.llm.backends.tokenspeed.npu_kernels": fake_npu,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "omni_flow.compute_flow.llm.backends.tokenspeed.plugin", raising=False)

    from omni_flow.compute_flow.llm.backends.tokenspeed import plugin
    plugin.register_tokenspeed_model_spec(
        plugin.TokenSpeedModelSpec(
            architecture="DeepseekV2ForCausalLM",
            module_path="custom.mod",
            class_name="CustomModel",
            profile_factory=lambda cfg: {},
            override=True,
        )
    )
    plugin.register()
    assert any(
        ref == ("custom.mod", "CustomModel") and kw.get("override") is True
        for ref, kw in register_calls
    )


@_SKIP_NO_TOKENSPEED
def test_tokenspeed_server_args_forwards_device_and_backend_capabilities(
    monkeypatch, tmp_path
):
    model_dir = tmp_path / "dense_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"architectures": ["Qwen3ForCausalLM"]}', encoding="utf-8")

    class _FakeServerArgs:
        @classmethod
        def add_cli_args(cls, parser):
            parser.add_argument("--model-path", type=str, default=None)
            parser.add_argument("--device", type=str, default="cuda")
            parser.add_argument("--disable-prefill-graph", action="store_true")
            parser.add_argument("--disable-pdl", action="store_true")
            parser.add_argument("--sampling-backend", type=str, default="flashinfer")

        @classmethod
        def from_cli_args(cls, args):
            return types.SimpleNamespace(**vars(args))

    fake_ts = types.ModuleType("tokenspeed")
    fake_rt = types.ModuleType("tokenspeed.runtime")
    fake_utils = types.ModuleType("tokenspeed.runtime.utils")
    fake_sa = types.ModuleType("tokenspeed.runtime.utils.server_args")
    fake_sa.ServerArgs = _FakeServerArgs
    for name, mod in {
        "tokenspeed": fake_ts,
        "tokenspeed.runtime": fake_rt,
        "tokenspeed.runtime.utils": fake_utils,
        "tokenspeed.runtime.utils.server_args": fake_sa,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    from omni_flow.compute_flow.llm.backends.tokenspeed import initialization as ts_init

    monkeypatch.setattr(ts_init, "default_accelerator_type", lambda: "npu")
    npu_args, _ = ts_init.build_tokenspeed_server_args({"model_path": str(model_dir)})
    assert npu_args.device == "npu"
    assert npu_args.disable_prefill_graph is True
    assert npu_args.disable_pdl is True
    assert "--device" in npu_args._tokenspeed_cli_args
    assert "--disable-prefill-graph" in npu_args._tokenspeed_cli_args
    assert "--disable-pdl" in npu_args._tokenspeed_cli_args

    monkeypatch.setattr(ts_init, "default_accelerator_type", lambda: "cuda")
    cuda_args, _ = ts_init.build_tokenspeed_server_args(
        {"model_path": str(model_dir), "sampling_backend": "pytorch"}
    )
    assert cuda_args.device == "cuda"
    assert cuda_args.disable_prefill_graph is False
    assert cuda_args.disable_pdl is False
    assert "--disable-prefill-graph" not in cuda_args._tokenspeed_cli_args
    assert "--disable-pdl" not in cuda_args._tokenspeed_cli_args
