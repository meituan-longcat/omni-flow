from omni_flow.compute_flow.utils.compute_executor import ComputeExecutor, ComputeCapacity
# SPDX-License-Identifier: Apache-2.0
"""Framework-level cache tests for the dynamically batched vision role."""

import asyncio
import concurrent.futures
import threading
from functools import partial
from contextvars import ContextVar
from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.encoder.output import declare_output
from omni_flow.compute_flow.encoder.vision_encoder.base import VisionEncoderResult
from omni_flow.compute_flow.encoder.vision_encoder.batching import VisionBatchExecutor
from omni_flow.compute_flow.encoder.vision_encoder.pipeline import (
    PreparedVisionMember,
    VisionPipeline,
)
from omni_flow.compute_flow.encoder.vision_encoder.role import BatchedVisionEncoderRole
from omni_flow.control_flow.sdk.protocol import RequestKey


class _AllocInfo:
    def __init__(self, aux):
        self.cache_hit = True
        self.aux = aux


class _MemoryManager:
    def __init__(self, available_devices=None):
        self.cache = {}
        self.emitted = {}
        self.allocations = []
        self.available_devices = available_devices

    def has_local_tmp_pool(self, device):
        return self.available_devices is None or str(device) in self.available_devices

    @staticmethod
    def get_real_tensor(value):
        return value

    def create_output(
        self,
        name,
        *,
        req_id,
        session_id,
        shape,
        dtype,
        device,
        cache_key=None,
        query_only=False,
    ):
        device = str(device)
        if query_only:
            entry = self.cache.get(cache_key)
            if entry is None:
                return None, None
            storage, aux = entry
            return storage, _AllocInfo(aux)
        tensor = torch.empty(shape, dtype=dtype, device=device)
        self.emitted[(req_id, session_id, name)] = tensor
        self.allocations.append((req_id, session_id, name, tensor))
        return tensor

    def create_outputs(self, outputs):
        return [
            self.create_output(
                spec["param_name"],
                req_id=spec["req_id"],
                session_id=spec["session_id"],
                shape=spec["shape"],
                dtype=spec["dtype"],
                device=spec["device"],
            )
            for spec in outputs
        ]

    def publish_output(
        self, name, req_id, device, cache_key, session_id=None, aux=None
    ):
        tensor = self.emitted.get((req_id, session_id, name))
        if tensor is None:
            return False
        self.cache[cache_key] = (tensor, aux)
        return True

    @staticmethod
    def wrap_output_for_return(value):
        return value

    async def get_real_tensor_async(self, *args, **kwargs):
        return self.get_real_tensor(*args, **kwargs)

    async def create_output_async(self, *args, **kwargs):
        return self.create_output(*args, **kwargs)

    async def create_outputs_async(self, *args, **kwargs):
        return self.create_outputs(*args, **kwargs)

    async def publish_output_async(self, *args, **kwargs):
        return self.publish_output(*args, **kwargs)

    async def wrap_output_for_return_async(self, *args, **kwargs):
        return self.wrap_output_for_return(*args, **kwargs)


class _Timeline:
    @staticmethod
    def mark(_name):
        return None


class _Hook:
    model_family = "test_family"
    model_path = "/models/test"
    processor_device = torch.device("cpu")

    def close(self):
        pass

    @staticmethod
    def prepare(payload, _options):
        return payload


def _meta(gc_id):
    return SimpleNamespace(
        gc_id=gc_id,
        session_id="session",
        request_key=RequestKey("session", gc_id),
    )


def _make_role(*, prepare_capacity=8):
    role = object.__new__(BatchedVisionEncoderRole)
    from omni_flow.control_flow import native
    role._shutdown = native().RoleShutdown()
    role.output_name = "image_emb"
    role.memory_manager = _MemoryManager()
    role.hook = _Hook()
    role.cuda_graph = SimpleNamespace(captured_keys=())
    role._pipeline = VisionPipeline(
        "test", prepare_workers=4, prepare_capacity=prepare_capacity
    )
    from omni_flow.compute_flow.utils.device import create_device_adapter
    from omni_flow_data_flow_v2_native import NativeComputeClose
    role._compute_close = NativeComputeClose(
        (role._pipeline.prepare_executor.native, role._pipeline.forward_executor.native),
        role.hook.close, create_device_adapter('cpu'), role._pipeline)
    role._compute_close_registration = role._shutdown.register_close_participant(
        role._compute_close.native_participant())
    role._batch_executor = VisionBatchExecutor(
        role._pipeline,
        prepare=lambda payload, options: role.hook.prepare(payload, options),
        forward=lambda items: role._run_prepared_batch(items),
        query_cache=partial(role._resource_hook, "_query_cached_result"),
        publish=partial(role._resource_hook, "_publish_batch"),
    )
    role._batching_managers = {}
    role._media_store = None
    role._active_lock = threading.RLock()
    role._request_resource_holds = {}
    role._physical_resource_release_flights = {}
    role._quarantined_resources = {}
    role._held_resource_releases = {}
    from omni_flow.control_flow import native
    role._resources = native().RequestResourceCoordinator()
    role._timeline = _Timeline()
    calls = []

    def run_hook_batch(items):
        payloads = [item.value for item in items]
        calls.append(payloads)
        results = []
        for payload in payloads:
            value = float(sum(payload.encode("utf-8")))
            results.append(
                VisionEncoderResult(
                    embedding=torch.full((2, 4), value, dtype=torch.bfloat16),
                    token_count=2,
                    auxiliary={
                        "input_deepstack_embeds": torch.full(
                            (2, 12), value + 1, dtype=torch.bfloat16
                        ),
                        "image_grid_thw": torch.tensor([[1, 2, 4]], dtype=torch.int32),
                    },
                    metadata={"source": payload},
                )
            )
        return results

    role._run_prepared_batch = run_hook_batch
    return role, calls


def _batch(*items):
    return {
        dispatch_id: (
            _meta(rid),
            {
                "image": [payload],
                "video": [None],
                "resized_width": [width],
            },
        )
        for dispatch_id, rid, payload, width in items
    }


@pytest.mark.parametrize(
    ("configured", "role_device", "expected"),
    [
        ("cpu", "cuda:0", "cpu"),
        ("accelerator", "cuda:1", "cuda:1"),
    ],
)
def test_processor_device_configuration(configured, role_device, expected):
    role = object.__new__(BatchedVisionEncoderRole)
    role.device = torch.device(role_device)

    role._initialize_process_runtime({"processor_device": configured})

    assert str(role._processor_device) == expected


def test_processor_device_configuration_rejects_ambiguous_names():
    role = object.__new__(BatchedVisionEncoderRole)
    role.device = torch.device("cuda:0")

    with pytest.raises(ValueError, match="must be 'cpu' or 'accelerator'"):
        role._initialize_process_runtime({"processor_device": "gpu"})


def test_hook_must_support_selected_processor_device(monkeypatch):
    role = object.__new__(BatchedVisionEncoderRole)
    role.device = torch.device("cuda:0")
    role.dtype = torch.bfloat16
    role.memory_manager = None
    role._processor_device = torch.device("cuda:0")
    hook = SimpleNamespace(supported_processor_accelerators=())
    monkeypatch.setattr(
        "omni_flow.compute_flow.encoder.vision_encoder.role."
        "create_vision_encoder_hook",
        lambda *_args, **_kwargs: hook,
    )

    with pytest.raises(ValueError, match="supported processor accelerators"):
        role._create_hook(
            family="test",
            hook_class=None,
            model_path="/models/test",
            params={},
        )


def test_accelerator_processor_can_budget_cpu_video_preprocessing(monkeypatch):
    role = object.__new__(BatchedVisionEncoderRole)
    role.device = torch.device("cuda:0")
    calls = []
    monkeypatch.setattr(torch, "set_num_threads", calls.append)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 8)

    role._initialize_process_runtime(
        {"processor_device": "accelerator", "prepare_intraop_threads": 8}
    )
    assert calls == [8]
    assert role._prepare_intraop_threads == 8
    assert role._processor_device == torch.device("cuda:0")


def test_accelerator_processor_preserves_default_host_thread_budget(monkeypatch):
    role = object.__new__(BatchedVisionEncoderRole)
    role.device = torch.device("cuda:0")
    calls = []
    monkeypatch.setattr(torch, "set_num_threads", calls.append)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    role._initialize_process_runtime({"processor_device": "accelerator"})
    assert calls == []
    assert role._prepare_intraop_threads == 1


def test_prepare_intraop_threads_configure_cpu_processor(monkeypatch):
    role = object.__new__(BatchedVisionEncoderRole)
    role.device = torch.device("cuda:0")
    calls = []
    monkeypatch.setattr(torch, "set_num_threads", calls.append)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 8)

    role._initialize_process_runtime(
        {"processor_device": "cpu", "prepare_intraop_threads": 8}
    )

    assert calls == [8]
    assert role._prepare_intraop_threads == 8


def test_cpu_processor_defaults_to_eight_intraop_threads(monkeypatch):
    role = object.__new__(BatchedVisionEncoderRole)
    role.device = torch.device("cuda:0")
    calls = []
    monkeypatch.setattr(torch, "set_num_threads", calls.append)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 8)

    role._initialize_process_runtime({"processor_device": "cpu"})

    assert calls == [8]


def test_prepare_intraop_threads_must_be_positive(monkeypatch):
    role = object.__new__(BatchedVisionEncoderRole)
    calls = []
    monkeypatch.setattr(torch, "set_num_threads", calls.append)

    with pytest.raises(ValueError, match="must be >= 1"):
        role._initialize_process_runtime({"prepare_intraop_threads": 0})

    assert calls == []


def test_repeated_payload_hits_and_skips_hook(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "1")
    role, calls = _make_role()

    first = asyncio.run(role.encode(_batch(("a", "r1", "same.png", 224))))
    second = asyncio.run(role.encode(_batch(("b", "r2", "same.png", 224))))

    assert calls == [["same.png"]]
    assert torch.equal(first["a"]["image_emb"], second["b"]["image_emb"])
    assert torch.equal(
        first["a"]["input_deepstack_embeds"],
        second["b"]["input_deepstack_embeds"],
    )
    # CPU outputs and the device index share one physical allocation.
    assert len(role.memory_manager.cache) == 1
    storage = max(
        (entry[0] for entry in role.memory_manager.cache.values()),
        key=lambda value: value.nbytes,
    )
    for tensor in second["b"].values():
        assert storage.data_ptr() <= tensor.data_ptr()
        assert tensor.data_ptr() + tensor.nbytes <= storage.data_ptr() + storage.nbytes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_mixed_device_outputs_cache_on_their_declared_devices(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "1")
    role, calls = _make_role()

    def run_prepared_batch(items):
        calls.append([item.value for item in items])
        return [
            VisionEncoderResult(
                embedding=declare_output(
                    torch.ones(2, 4, device="cuda"), device="cuda"
                ),
                token_count=2,
                auxiliary={
                    "input_deepstack_embeds": declare_output(
                        torch.ones(2, 12, device="cuda"), device="cuda"
                    ),
                    "image_grid_thw": torch.tensor([[1, 2, 4]], device="cpu"),
                },
            )
            for _item in items
        ]

    role._run_prepared_batch = run_prepared_batch
    first = asyncio.run(role.encode(_batch(("a", "r1", "same.png", 224))))
    second = asyncio.run(role.encode(_batch(("b", "r2", "same.png", 224))))

    assert calls == [["same.png"]]
    for output in (first["a"], second["b"]):
        assert output["image_emb"].device.type == "cuda"
        assert output["input_deepstack_embeds"].device.type == "cuda"
        assert output["image_grid_thw"].device.type == "cpu"
    # CUDA bundle + CPU outputs/index bundle.
    assert len(role.memory_manager.cache) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_undeclared_cuda_outputs_default_to_cpu(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "0")
    role, _calls = _make_role()
    role.memory_manager = _MemoryManager(available_devices={"cpu", "cuda"})
    result = VisionEncoderResult(
        embedding=torch.ones(2, 4, device="cuda"),
        token_count=2,
        auxiliary={"image_grid_thw": torch.tensor([[1, 2, 4]])},
    )

    output = role._wrap_result(_meta("r1"), result)

    assert output["image_emb"].device.type == "cpu"
    assert output["image_grid_thw"].device.type == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_declared_cuda_output_requires_hbm_pool(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "0")
    role, _calls = _make_role()
    role.memory_manager = _MemoryManager(available_devices={"cpu"})
    result = VisionEncoderResult(
        embedding=declare_output(
            torch.ones(2, 4, device="cuda"), device="cuda"
        ),
        token_count=2,
    )

    with pytest.raises(RuntimeError, match="declares unavailable device"):
        role._wrap_result(_meta("r1"), result)


def test_partial_batch_only_computes_misses(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "1")
    role, calls = _make_role()
    asyncio.run(role.encode(_batch(("prime", "r1", "cached.png", 224))))

    output = asyncio.run(
        role.encode(
            _batch(
                ("hit", "r2", "cached.png", 224),
                ("miss", "r3", "new.png", 224),
            )
        )
    )

    assert calls == [["cached.png"], ["new.png"]]
    assert set(output) == {"hit", "miss"}


def test_cold_batch_computes_each_identical_cache_miss(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "1")
    role, calls = _make_role()

    output = asyncio.run(
        role.encode(
            _batch(
                ("first", "r1", "same.png", 224),
                ("second", "r2", "same.png", 224),
            )
        )
    )

    assert calls == [["same.png", "same.png"]]
    assert set(output) == {"first", "second"}
    assert len(role.memory_manager.cache) == 1


def test_processor_option_is_part_of_cache_key(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "1")
    role, calls = _make_role()

    asyncio.run(role.encode(_batch(("a", "r1", "same.png", 224))))
    asyncio.run(role.encode(_batch(("b", "r2", "same.png", 448))))

    assert calls == [["same.png"], ["same.png"]]
    assert len(role.memory_manager.cache) == 2


def test_structured_video_payload_and_preprocess_options_are_in_cache_key():
    role, _calls = _make_role()
    payload = {"url": "video.mp4", "fps": 2.0, "num_frames": 8}

    key = role._cache_key(
        payload,
        "video",
        {"modality": "video", "resized_width": 448},
    )

    assert key is not None
    assert key == role._cache_key(
        {"num_frames": 8, "fps": 2.0, "url": "video.mp4"},
        "video",
        {"resized_width": 448, "modality": "video"},
    )
    assert key != role._cache_key(
        payload,
        "video",
        {"modality": "video", "resized_width": 896},
    )
    assert key != role._cache_key(
        {"url": "video.mp4", "fps": 4.0, "num_frames": 8},
        "video",
        {"modality": "video", "resized_width": 448},
    )


def test_cache_kill_switch_preserves_uncached_path(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "0")
    role, calls = _make_role()

    asyncio.run(role.encode(_batch(("a", "r1", "same.png", 224))))
    asyncio.run(role.encode(_batch(("b", "r2", "same.png", 224))))

    assert calls == [["same.png"], ["same.png"]]
    assert role.memory_manager.cache == {}


def test_auxiliary_output_cannot_overwrite_primary():
    role, _calls = _make_role()
    result = VisionEncoderResult(
        embedding=torch.ones(2, 4),
        token_count=2,
        auxiliary={"image_emb": torch.zeros(2, 4)},
    )

    with pytest.raises(ValueError, match="collides with primary"):
        role._result_tensors(result)


def test_cache_hit_bypasses_pending_miss_batch(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "1")
    role, calls = _make_role()
    asyncio.run(role.encode(_batch(("prime", "r1", "cached.png", 224))))

    class PendingBatchManager:
        def __init__(self):
            self.entries = []
            self.future = None

        def enqueue_request(
            self, request_key, meta, input_params, caller_loop, *, input_lease
        ):
            self.entries.append((request_key, meta, input_params))
            self.input_lease = input_lease
            self.future = caller_loop.create_future()
            return self.future

        @staticmethod
        def cancel_request(_request_key):
            return None

    manager = PendingBatchManager()
    active_meta = ContextVar("active_vision_meta")
    role._request_meta_from_invocation = active_meta.get
    role._wrap_legacy_inputs = lambda payload: payload
    role._get_batching_manager = lambda _name, _method: manager
    batched = role._make_batched_forward("encode", role.encode)

    async def invoke(meta, payload):
        token = active_meta.set(meta)
        try:
            return await batched(payload)
        finally:
            active_meta.reset(token)

    async def scenario():
        miss = asyncio.create_task(
            invoke(
                _meta("r2"),
                {"image": ["new.png"], "resized_width": [224]},
            )
        )
        for _ in range(20):
            if manager.entries:
                break
            await asyncio.sleep(0.01)
        assert len(manager.entries) == 1
        assert not miss.done()

        hit = asyncio.create_task(
            invoke(
                _meta("r3"),
                {"image": ["cached.png"], "resized_width": [224]},
            )
        )
        hit_result = await asyncio.wait_for(hit, 0.2)

        assert "image_emb" in hit_result
        assert not miss.done()
        assert len(manager.entries) == 1

        from omni_flow.control_flow import native
        from omni_flow.utils.native_runtime.asyncio import call_native
        await call_native(manager.input_lease.release_async, native().NativeCompletionPort)
        manager.future.set_result({"miss": True})
        assert await asyncio.wait_for(miss, 0.2) == {"miss": True}
        assert role._request_resource_holds == {}

    asyncio.run(scenario())
    assert calls == [["cached.png"]]


def test_admitted_miss_is_rechecked_before_forward(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "1")
    role, calls = _make_role()
    params = {"image": ["same.png"], "resized_width": [224]}

    async def scenario():
        admission = await role._prepare_dynamic_batch(
            "encode", _meta("waiting"), params
        )
        assert admission is not None and not admission.completed

        await role.encode({"prime": (_meta("prime"), params)})
        return await role.encode({
            "waiting": (_meta("waiting"), admission.input_params)
        })

    output = asyncio.run(scenario())

    assert calls == [["same.png"]]
    assert "image_emb" in output["waiting"]


def test_raw_batch_members_prepare_concurrently_after_admission(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "0")
    role, _calls = _make_role()
    rendezvous = threading.Barrier(2)
    prepared_on = []

    def prepare(payload, _options):
        prepared_on.append(threading.current_thread().name)
        rendezvous.wait(timeout=1.0)
        return f"prepared:{payload}"

    role.hook.prepare = prepare

    async def scenario():
        output = await asyncio.wait_for(
            role.encode(_batch(
                ("first", "r1", "one.png", 224),
                ("second", "r2", "two.png", 224),
            )),
            timeout=2.0,
        )
        assert set(output) == {"first", "second"}

    try:
        asyncio.run(scenario())
        assert len(prepared_on) == 2
        assert all(name.startswith("Dummy-") for name in prepared_on)
    finally:
        asyncio.run(role._pipeline.prepare_executor.close())
        asyncio.run(role._pipeline.forward_executor.close())


def test_prepare_capacity_bounds_ready_ahead_values(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "0")
    role, _calls = _make_role(prepare_capacity=1)

    async def scenario():
        first = await role._pipeline.prepare(
            role._prepare_member({"image": ["one.png"]}), role.hook.prepare
        )
        second = asyncio.create_task(role._pipeline.prepare(
            role._prepare_member({"image": ["two.png"]}), role.hook.prepare
        ))
        await asyncio.sleep(0.02)
        assert not second.done()
        first.prepared.permit.release()
        second_result = await asyncio.wait_for(second, 1.0)
        second_result.prepared.permit.release()

    try:
        asyncio.run(scenario())
    finally:
        asyncio.run(role._pipeline.prepare_executor.close())
        asyncio.run(role._pipeline.forward_executor.close())


def test_dynamic_batch_enqueues_members_in_prepare_ready_order(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "0")
    role, _calls = _make_role()
    slow_entered = threading.Event()
    release_slow = threading.Event()

    def prepare(payload, _options):
        if payload == "slow.png":
            slow_entered.set()
            assert release_slow.wait(timeout=2.0)
        return f"prepared:{payload}"

    role.hook.prepare = prepare

    class RecordingManager:
        def __init__(self):
            self.entries = []

        def enqueue_request(
            self, request_key, meta, input_params, caller_loop, *, input_lease
        ):
            self.entries.append((request_key, input_params))
            future = caller_loop.create_future()
            async def complete():
                from omni_flow.control_flow import native
                from omni_flow.utils.native_runtime.asyncio import call_native
                await call_native(input_lease.release_async, native().NativeCompletionPort)
                future.set_result({"gc_id": meta.gc_id})
            caller_loop.create_task(complete())
            return future

        @staticmethod
        def cancel_request(_request_key):
            return None

    manager = RecordingManager()
    active_meta = ContextVar("active_vision_meta")
    role._request_meta_from_invocation = active_meta.get
    role._wrap_legacy_inputs = lambda payload: payload
    role._get_batching_manager = lambda _name, _method: manager
    batched = role._make_batched_forward("encode", role.encode)

    async def invoke(meta, payload):
        token = active_meta.set(meta)
        try:
            return await batched(payload)
        finally:
            active_meta.reset(token)

    async def scenario():
        slow = asyncio.create_task(
            invoke(_meta("slow"), {"image": ["slow.png"]})
        )
        assert await asyncio.to_thread(slow_entered.wait, 1.0)
        fast = asyncio.create_task(
            invoke(_meta("fast"), {"image": ["fast.png"]})
        )
        assert await asyncio.wait_for(fast, 1.0) == {"gc_id": "fast"}
        assert [entry[0].gc_id for entry in manager.entries] == ["fast"]
        assert isinstance(manager.entries[0][1], PreparedVisionMember)
        assert manager.entries[0][1].prepared.value == "prepared:fast.png"
        release_slow.set()
        assert await asyncio.wait_for(slow, 1.0) == {"gc_id": "slow"}
        assert [entry[0].gc_id for entry in manager.entries] == ["fast", "slow"]
        assert role._request_resource_holds == {}

    try:
        asyncio.run(scenario())
    finally:
        release_slow.set()
        asyncio.run(role._pipeline.prepare_executor.close())
        asyncio.run(role._pipeline.forward_executor.close())


def test_generic_prepare_preserves_image_video_modality_and_order(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "0")
    role, _calls = _make_role()
    seen = []

    def prepare(payload, options):
        seen.append((payload, options["modality"]))
        return (payload, options["modality"])

    role.hook.prepare = prepare
    prepared_values = []

    def run_prepared(items):
        prepared_values.extend(item.value for item in items)
        return [
            VisionEncoderResult(embedding=torch.ones(1, 2), token_count=1)
            for _item in items
        ]

    role._run_prepared_batch = run_prepared

    async def scenario():
        output = await role.encode({
            "image": (_meta("image"), {"image": ["image.png"]}),
            "video": (_meta("video"), {"video": [["f0", "f1"]]}),
        })
        assert set(output) == {"image", "video"}

    try:
        asyncio.run(scenario())
        assert sorted(seen, key=lambda item: item[1]) == [
            ("image.png", "image"),
            (["f0", "f1"], "video"),
        ]
        assert prepared_values == [
            ("image.png", "image"),
            (["f0", "f1"], "video"),
        ]
    finally:
        asyncio.run(role._pipeline.prepare_executor.close())
        asyncio.run(role._pipeline.forward_executor.close())


def test_uncached_prepare_values_remain_request_local(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "0")
    role, _calls = _make_role()
    entered = threading.Event()
    release = threading.Event()
    prepare_calls = 0

    def prepare(payload, _options):
        nonlocal prepare_calls
        prepare_calls += 1
        entered.set()
        assert release.wait(timeout=2.0)
        return f"prepared:{payload}"

    role.hook.prepare = prepare

    async def scenario():
        task = asyncio.create_task(role.encode(_batch(
            ("first", "r1", "same.png", 224),
            ("second", "r2", "same.png", 224),
        )))
        assert await asyncio.to_thread(entered.wait, 1.0)
        release.set()
        output = await task
        assert set(output) == {"first", "second"}

    try:
        asyncio.run(scenario())
        assert prepare_calls == 2
    finally:
        release.set()
        asyncio.run(role._pipeline.prepare_executor.close())
        asyncio.run(role._pipeline.forward_executor.close())


def test_cancelled_prepare_does_not_cancel_peer(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "0")
    role, _calls = _make_role()
    entered = threading.Event()
    release = threading.Event()

    def prepare(payload, _options):
        entered.set()
        assert release.wait(timeout=2.0)
        return f"prepared:{payload}"

    role.hook.prepare = prepare

    async def scenario():
        first = asyncio.create_task(role._pipeline.prepare(
            role._prepare_member({"image": ["same.png"]}), role.hook.prepare
        ))
        assert await asyncio.to_thread(entered.wait, 1.0)
        second = asyncio.create_task(role._pipeline.prepare(
            role._prepare_member({"image": ["same.png"]}), role.hook.prepare
        ))
        await asyncio.sleep(0)
        first.cancel()
        await asyncio.sleep(0)
        assert not first.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await first
        result = await asyncio.wait_for(second, 1.0)
        assert result.prepared.value == "prepared:same.png"
        result.prepared.permit.release()

    try:
        asyncio.run(scenario())
    finally:
        release.set()
        asyncio.run(role._pipeline.prepare_executor.close())
        asyncio.run(role._pipeline.forward_executor.close())


def test_prepared_miss_rechecks_cache_before_device_batch(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "1")
    role, calls = _make_role()

    async def scenario():
        waiting = await role._prepare_dynamic_batch(
            "encode", _meta("waiting"),
            {"image": ["same.png"], "resized_width": [224]},
        )
        assert waiting is not None and not waiting.completed

        # Simulate an earlier batch publishing while this prepared request is
        # waiting for the one-owner device stage.
        await role.encode(_batch(("leader", "leader", "same.png", 224)))
        result = await role.encode({
            "waiting": (_meta("waiting"), waiting.input_params)
        })
        assert "image_emb" in result["waiting"]

    try:
        asyncio.run(scenario())
        assert calls == [["same.png"]]
    finally:
        asyncio.run(role._pipeline.prepare_executor.close())
        asyncio.run(role._pipeline.forward_executor.close())


def test_prepare_failure_releases_capacity_and_can_retry(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "1")
    role, _calls = _make_role()
    attempts = 0

    def prepare(payload, _options):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ValueError("bad image")
        return payload

    role.hook.prepare = prepare

    async def scenario():
        with pytest.raises(ValueError, match="bad image"):
            await role.encode(_batch(("first", "r1", "retry.png", 224)))
        output = await role.encode(_batch(("second", "r2", "retry.png", 224)))
        assert "image_emb" in output["second"]

    try:
        asyncio.run(scenario())
        assert attempts == 2
    finally:
        asyncio.run(role._pipeline.prepare_executor.close())
        asyncio.run(role._pipeline.forward_executor.close())


def test_prepare_failure_isolated_between_same_key_requests(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "1")
    role, _calls = _make_role()
    entered = threading.Event()
    release = threading.Event()

    def prepare(_payload, _options):
        entered.set()
        assert release.wait(timeout=2.0)
        raise ValueError("request-local failure")

    role.hook.prepare = prepare

    async def scenario():
        cohort = asyncio.create_task(role.encode(_batch(
            ("first", "r1", "same.png", 224),
            ("second", "r2", "same.png", 224),
        )))
        assert await asyncio.to_thread(entered.wait, 1.0)
        release.set()
        with pytest.raises(ValueError, match="request-local failure"):
            await cohort

    try:
        asyncio.run(scenario())
    finally:
        release.set()
        asyncio.run(role._pipeline.prepare_executor.close())
        asyncio.run(role._pipeline.forward_executor.close())


def test_partial_prepare_failure_releases_successful_peer_capacity(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "0")
    role, _calls = _make_role(prepare_capacity=2)

    def prepare(payload, _options):
        if payload == "bad.png":
            raise ValueError("bad image")
        return payload

    role.hook.prepare = prepare

    async def scenario():
        with pytest.raises(ValueError, match="bad image"):
            await role.encode(_batch(
                ("good", "r1", "good.png", 224),
                ("bad", "r2", "bad.png", 224),
            ))

    try:
        asyncio.run(scenario())
        async def verify_permits():
            first = await asyncio.wait_for(role._pipeline.capacity.acquire(), 1)
            second = await asyncio.wait_for(role._pipeline.capacity.acquire(), 1)
            first.release()
            second.release()
        asyncio.run(verify_permits())
    finally:
        asyncio.run(role._pipeline.prepare_executor.close())
        asyncio.run(role._pipeline.forward_executor.close())


def test_stopping_fence_prevents_prepared_request_from_admission(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "0")
    role, _calls = _make_role()
    entered = threading.Event()
    release = threading.Event()

    def prepare(payload, _options):
        entered.set()
        assert release.wait(timeout=2.0)
        return payload

    role.hook.prepare = prepare

    async def scenario():
        pending = asyncio.create_task(
            role.encode(_batch(("pending", "r1", "stopping.png", 224)))
        )
        assert await asyncio.to_thread(entered.wait, 1.0)
        role._pipeline.stopping.set()
        release.set()
        with pytest.raises(asyncio.CancelledError, match="stopped"):
            await pending
        with pytest.raises(asyncio.CancelledError, match="stopping"):
            await role._prepare_dynamic_batch(
                "encode", _meta("r2"), {"image": ["late.png"]}
            )

    try:
        asyncio.run(scenario())
    finally:
        release.set()
        asyncio.run(role._pipeline.prepare_executor.close())
        asyncio.run(role._pipeline.forward_executor.close())


def test_cpu_prepare_overlaps_an_active_device_batch(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "0")
    role, _calls = _make_role()
    forward_entered = threading.Event()
    release_forward = threading.Event()
    second_prepared = threading.Event()

    def prepare(payload, _options):
        if payload == "two.png":
            second_prepared.set()
        return payload

    role.hook.prepare = prepare

    def run_prepared(items):
        forward_entered.set()
        assert release_forward.wait(timeout=2.0)
        return [
            VisionEncoderResult(
                embedding=torch.ones(1, 2),
                token_count=1,
            )
            for _item in items
        ]

    role._run_prepared_batch = run_prepared

    async def scenario():
        active = asyncio.create_task(
            role.encode(_batch(("active", "r1", "one.png", 224)))
        )
        assert await asyncio.to_thread(forward_entered.wait, 1.0)

        # The next cohort prepares while the one-owner device executor is
        # still occupied by the preceding batch.
        waiting = asyncio.create_task(
            role.encode(_batch(("waiting", "r2", "two.png", 224)))
        )
        assert await asyncio.to_thread(second_prepared.wait, 1.0)
        assert not active.done()
        assert not waiting.done()

        release_forward.set()
        await asyncio.wait_for(asyncio.gather(active, waiting), timeout=2.0)

    try:
        asyncio.run(scenario())
    finally:
        release_forward.set()
        asyncio.run(role._pipeline.prepare_executor.close())
        asyncio.run(role._pipeline.forward_executor.close())


def test_device_batches_keep_a_single_forward_owner(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "0")
    role, _calls = _make_role()
    state_lock = threading.Lock()
    active = 0
    max_active = 0

    def run_prepared(items):
        nonlocal active, max_active
        with state_lock:
            active += 1
            max_active = max(max_active, active)
        try:
            threading.Event().wait(0.03)
            return [
                VisionEncoderResult(
                    embedding=torch.ones(1, 2),
                    token_count=1,
                )
                for _item in items
            ]
        finally:
            with state_lock:
                active -= 1

    role._run_prepared_batch = run_prepared

    async def scenario():
        await asyncio.gather(
            role.encode(_batch(("first", "r1", "one.png", 224))),
            role.encode(_batch(("second", "r2", "two.png", 224))),
        )

    try:
        asyncio.run(scenario())
        assert max_active == 1
    finally:
        asyncio.run(role._pipeline.prepare_executor.close())
        asyncio.run(role._pipeline.forward_executor.close())


def test_output_publish_overlaps_next_single_owner_device_batch(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "0")
    role, _calls = _make_role()
    publish_entered = threading.Event()
    release_publish = threading.Event()
    second_forward_entered = threading.Event()
    forward_calls = 0
    original_publish = role._publish_batch_async

    def run_prepared(items):
        nonlocal forward_calls
        forward_calls += 1
        if forward_calls == 2:
            second_forward_entered.set()
        return [
            VisionEncoderResult(embedding=torch.ones(1, 2), token_count=1)
            for _item in items
        ]

    async def publish(*args):
        if not publish_entered.is_set():
            publish_entered.set()

            while not release_publish.is_set():
                await asyncio.sleep(.001)
        return await original_publish(*args)

    role._run_prepared_batch = run_prepared
    role._publish_batch_async = publish

    async def scenario():
        first = asyncio.create_task(
            role.encode(_batch(("first", "r1", "one.png", 224)))
        )
        assert await asyncio.to_thread(publish_entered.wait, 1.0)
        second = asyncio.create_task(
            role.encode(_batch(("second", "r2", "two.png", 224)))
        )
        assert await asyncio.to_thread(second_forward_entered.wait, 1.0)
        assert not first.done()
        release_publish.set()
        await asyncio.wait_for(asyncio.gather(first, second), 2.0)

    try:
        asyncio.run(scenario())
    finally:
        release_publish.set()
        asyncio.run(role._pipeline.prepare_executor.close())
        asyncio.run(role._pipeline.forward_executor.close())



def test_same_key_in_concurrent_batches_is_computed_independently(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "1")
    role, calls = _make_role()
    publish_entered = threading.Event()
    release_publish = threading.Event()
    original_publish = role._publish_batch_async

    async def publish(*args):
        publish_entered.set()
        while not release_publish.is_set():
            await asyncio.sleep(.001)
        return await original_publish(*args)

    role._publish_batch_async = publish

    async def scenario():
        first_admission = await role._prepare_dynamic_batch(
            "encode", _meta("r1"), {"image": ["same.png"]}
        )
        first = asyncio.create_task(role.encode({
            "first": (_meta("r1"), first_admission.input_params)
        }))
        assert await asyncio.to_thread(publish_entered.wait, 1.0)

        second_admission = await role._prepare_dynamic_batch(
            "encode", _meta("r2"), {"image": ["same.png"]}
        )
        second = asyncio.create_task(role.encode({
            "second": (_meta("r2"), second_admission.input_params)
        }))
        await asyncio.sleep(0.02)
        assert not second.done()
        release_publish.set()
        await asyncio.wait_for(asyncio.gather(first, second), 2.0)

    try:
        asyncio.run(scenario())
        assert calls == [["same.png"], ["same.png"]]
    finally:
        release_publish.set()
        asyncio.run(role._pipeline.prepare_executor.close())
        asyncio.run(role._pipeline.forward_executor.close())



def test_publish_failure_allows_same_key_to_retry(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "1")
    role, calls = _make_role()
    original_publish = role._publish_cached_result
    attempts = 0

    def publish(meta, cache_key, result):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("publish failed")
        return original_publish(meta, cache_key, result)

    role._publish_cached_result = publish
    try:
        with pytest.raises(RuntimeError, match="publish failed"):
            asyncio.run(role.encode(_batch(("first", "r1", "same.png", 224))))
        result = asyncio.run(
            role.encode(_batch(("retry", "r2", "same.png", 224)))
        )
        assert "image_emb" in result["retry"]
        assert calls == [["same.png"], ["same.png"]]
    finally:
        asyncio.run(role._pipeline.prepare_executor.close())
        asyncio.run(role._pipeline.forward_executor.close())



def test_cancelled_device_waiter_holds_prepare_capacity_until_forward_stops(
    monkeypatch,
):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "0")
    role, _calls = _make_role(prepare_capacity=1)
    forward_entered = threading.Event()
    release_forward = threading.Event()

    def run_prepared(items):
        forward_entered.set()
        assert release_forward.wait(timeout=2.0)
        return [
            VisionEncoderResult(embedding=torch.ones(1, 2), token_count=1)
            for _item in items
        ]

    role._run_prepared_batch = run_prepared

    async def scenario():
        active = asyncio.create_task(
            role.encode(_batch(("active", "r1", "one.png", 224)))
        )
        assert await asyncio.to_thread(forward_entered.wait, 1.0)
        active.cancel()
        await asyncio.sleep(0)
        assert not active.done()
        # The owned waiter cannot acknowledge cancellation or release capacity
        # while the physical forward still borrows its prepared tensors.
        waiter = asyncio.create_task(role._pipeline.capacity.acquire())
        await asyncio.sleep(0)
        assert not waiter.done()
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        release_forward.set()
        with pytest.raises(asyncio.CancelledError):
            await active
        permit = await asyncio.wait_for(role._pipeline.capacity.acquire(), 1)
        permit.release()

    try:
        asyncio.run(scenario())
    finally:
        release_forward.set()
        asyncio.run(role._pipeline.prepare_executor.close())
        asyncio.run(role._pipeline.forward_executor.close())


def test_vision_shutdown_waits_for_active_executor_work():
    # Shutdown must exercise the actual RoleShutdown owner, rather than the
    # object.__new__ cache-only fixture which has no lifecycle ownership.
    from omni_flow.compute_flow.encoder.tests.test_native_shutdown import (
        construct, cleanup, executors, until,
    )
    role=construct('vision');entered=threading.Event();release=threading.Event()
    def active_work():
        entered.set();assert release.wait(3)
    async def scenario():
        work=asyncio.create_task(role._pipeline.forward_executor.call(active_work))
        await until(entered.is_set)
        closing=asyncio.create_task(role.stop_async())
        try:
            await until(lambda:all(executor.native.is_sealed() for executor in executors(role)))
            assert not closing.done() and role.hook.close_calls==0
            release.set();await asyncio.wait_for(closing,3)
            assert role.hook.close_calls==1
            with pytest.raises(RuntimeError,match="closed"):
                await role._pipeline.forward_executor.call(lambda:None)
        finally:
            release.set();await asyncio.gather(closing,work,return_exceptions=True)
    try:asyncio.run(scenario())
    finally:release.set();cleanup(role)


def test_vision_shutdown_drains_forward_through_publish_before_teardown():
    # Close now seals new publication after admission. The actual encoder
    # regression verifies its accepted forward still reaches the original
    # async finally/native MM receipt before model/MM teardown may finish.
    from omni_flow.compute_flow.encoder.tests.test_native_shutdown import (
        test_stopping_real_pipeline_cancels_late_publish_and_joins_original_mm_finally,
    )
    test_stopping_real_pipeline_cancels_late_publish_and_joins_original_mm_finally()


def test_cache_hit_skips_async_payload_materialization(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VISION_ENCODE_CACHE", "1")
    role, calls = _make_role()
    async def unexpected_read(payload):
        raise AssertionError("cached result must not read media")
    async def scenario():
        await role.encode(_batch(("prime", "r1", "cached.png", 224)))
        role._pipeline.payload_adapter = unexpected_read
        output = await role.encode(_batch(("hit", "r2", "cached.png", 224)))
        assert set(output) == {"hit"}
        meta, wrapped = _batch(("hit", "r3", "cached.png", 224))["hit"]
        admission = await role._prepare_dynamic_batch("encode", meta, wrapped)
        assert admission is not None
        assert calls == [["cached.png"]]
    try:
        asyncio.run(scenario())
    finally:
        asyncio.run(role._pipeline.prepare_executor.close())
        asyncio.run(role._pipeline.forward_executor.close())
