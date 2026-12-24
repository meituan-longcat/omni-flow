"""Regression tests for encoder/decoder consolidation, permit safety, and device abstraction."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.decoder.audio_decoder.tensor_utils import (
    SlidingCodeWindow,
)
from omni_flow.compute_flow.decoder.vae_decoder.base import (
    ImageDecoderOutput,
    ImageDecoderRole,
)
from omni_flow.compute_flow.encoder.packed_output import pack_output_frames_async
from omni_flow.compute_flow.encoder.vision_encoder.base import VisionEncoderResult
from omni_flow.compute_flow.encoder.vision_encoder.batching import (
    VisionBatchExecutor,
    VisionPipelineBatchingManager,
)
from omni_flow.compute_flow.encoder.vision_encoder.pipeline import (
    PreparedVisionMember,
    PreparedVisionPayload,
    VisionBatchMember,
    VisionPipeline,
)
from omni_flow.compute_flow.encoder.vision_encoder.role import (
    BatchedVisionEncoderRole,
)
from omni_flow.compute_flow.utils.device import (
    DeviceAdapter,
    DeviceBackend,
    register_device_backend,
    _DEVICE_BACKENDS,
)
from omni_flow.compute_flow.utils.hook_registry import HookRegistry


class _RecordingPermit:
    def __init__(self) -> None:
        self.releases = 0

    def release(self) -> None:
        self.releases += 1


def test_vision_batch_executor_releases_permits_on_cache_query_error():
    permit0 = _RecordingPermit()
    permit1 = _RecordingPermit()
    members = [
        PreparedVisionMember("k0", PreparedVisionPayload("p0", 0.0, permit0)),
        PreparedVisionMember("k1", PreparedVisionPayload("p1", 0.0, permit1)),
    ]
    metas = [SimpleNamespace(gc_id="r0", session_id="s"), SimpleNamespace(gc_id="r1", session_id="s")]

    async def failing_query(_meta, key):
        if key == "k1":
            raise RuntimeError("cache failure")
        return None

    executor = VisionBatchExecutor(
        pipeline=SimpleNamespace(),
        prepare=lambda payload, _opts: payload,
        forward=lambda items: items,
        query_cache=failing_query,
        publish=lambda *args: None,
    )

    with pytest.raises(RuntimeError, match="cache failure"):
        asyncio.run(executor.execute(["d0", "d1"], metas, members))

    assert permit0.releases == 1
    assert permit1.releases == 1


def test_vision_batch_executor_releases_prepared_permit_on_raw_prepare_error():
    existing_permit = _RecordingPermit()
    pipeline = VisionPipeline("permit-test", prepare_workers=1, prepare_capacity=2)

    def prepare_fn(payload, _options):
        if payload == "bad":
            raise ValueError("bad image")
        return payload

    async def no_cache(_meta, _key):
        return None

    executor = VisionBatchExecutor(
        pipeline=pipeline,
        prepare=prepare_fn,
        forward=lambda items: items,
        query_cache=no_cache,
        publish=lambda *args: None,
    )
    members = [
        PreparedVisionMember(None, PreparedVisionPayload("ok", 0.0, existing_permit)),
        VisionBatchMember("bad", {}, None),
    ]
    metas = [SimpleNamespace(gc_id="r0", session_id="s"), SimpleNamespace(gc_id="r1", session_id="s")]

    async def run():
        try:
            with pytest.raises(ValueError, match="bad image"):
                await executor.execute(["d0", "d1"], metas, members)
            # Both the pre-existing prepared permit and the raw prepare capacity must be free.
            assert existing_permit.releases == 1
            p1 = await pipeline.capacity.acquire()
            p2 = await pipeline.capacity.acquire()
            p1.release()
            p2.release()
        finally:
            await pipeline.prepare_executor.close()
            await pipeline.forward_executor.close()

    asyncio.run(run())


def test_vision_batching_manager_releases_permit_if_super_enqueue_fails(monkeypatch):
    permit = _RecordingPermit()
    member = PreparedVisionMember(None, PreparedVisionPayload("v", 0.0, permit))
    manager = object.__new__(VisionPipelineBatchingManager)
    import threading

    manager._vision_lifecycle_lock = threading.Lock()
    manager._vision_closed = False
    monkeypatch.setattr(
        "omni_flow.control_flow.sdk.batching.DynamicBatchingManager.enqueue_request",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("queue rejected")),
    )
    with pytest.raises(RuntimeError, match="queue rejected"):
        manager.enqueue_request("k", SimpleNamespace(), member, None)
    assert permit.releases == 1


def test_vision_role_run_prepared_batch_respects_hook_batch_key():
    seen_groups = []

    class _GroupedHook:
        def batch_key(self, prepared):
            return prepared["group"]

        def collate(self, items):
            seen_groups.append([item["val"] for item in items])
            return SimpleNamespace(items=items, tensors={})

        def graph_key(self, _batch):
            return None

        def forward(self, batch):
            return [item["val"] * 10 for item in batch.items]

        def split(self, output, _batch):
            return [
                VisionEncoderResult(
                    embedding=torch.tensor([[float(v)]]),
                    token_count=1,
                )
                for v in output
            ]

    role = object.__new__(BatchedVisionEncoderRole)
    role.device_adapter = DeviceAdapter("cpu")
    role.device = torch.device("cpu")
    role.cuda_graph = SimpleNamespace(supports_device=lambda _d: False)
    role.hook = _GroupedHook()

    items = [
        PreparedVisionPayload({"group": "a", "val": 1}, 0.0, _RecordingPermit()),
        PreparedVisionPayload({"group": "b", "val": 2}, 0.0, _RecordingPermit()),
        PreparedVisionPayload({"group": "a", "val": 3}, 0.0, _RecordingPermit()),
    ]
    results = role._run_prepared_batch(items)
    assert seen_groups == [[1, 3], [2]]
    assert [int(r.embedding.item()) for r in results] == [10, 20, 30]


def test_sliding_code_window_preserves_causal_left_context():
    state = SlidingCodeWindow(left_context_frames=3)
    c0 = torch.arange(8, dtype=torch.long).reshape(2, 4)
    w0, ctx0 = state.build_window(c0)
    assert ctx0 == 0
    assert torch.equal(w0, c0)
    state.commit(c0)
    assert state.total_frames == 4
    assert state.context_frames == 3

    c1 = torch.arange(10, 14, dtype=torch.long).reshape(2, 2)
    w1, ctx1 = state.build_window(c1)
    assert ctx1 == 3
    assert torch.equal(w1, torch.cat((c0[:, -3:], c1), dim=1))
    state.commit(c1)
    assert state.total_frames == 6
    assert torch.equal(state.retained, w1[:, -3:])
    state.clear()
    assert state.context_frames == 0


def test_image_decoder_role_persists_video_output(tmp_path):
    role = object.__new__(ImageDecoderRole)
    role.output_dir = str(tmp_path)
    role.output_name = "video_url"
    meta = SimpleNamespace(session_id="sess", gc_id="req12345678")
    video = torch.zeros(3, 4, 16, 16, dtype=torch.float32)
    published = role._persist_result(
        meta, ImageDecoderOutput(video=video, fps=12.0, output_name="video_url")
    )
    out_path = published["video_url"]
    assert out_path.endswith(".mp4")
    assert (tmp_path / "sess_12345678.mp4").is_file()


def test_custom_device_backend_extension_hooks():
    calls = []

    class _FakeAcceleratorBackend(DeviceBackend):
        device_type = "xpu_fake"

        def is_available(self) -> bool:
            return True

        def current_device(self) -> torch.device:
            return torch.device("cpu")

        def activate(self, device: torch.device) -> None:
            calls.append(("activate", str(device)))

        def configure_conv_benchmark(self, device: torch.device, enabled: bool) -> None:
            calls.append(("conv_benchmark", enabled))

        def create_timing_events(self, device: torch.device):
            return ("start", "end")

        def elapsed_time_ms(self, start_event, end_event) -> float:
            calls.append(("elapsed", start_event, end_event))
            return 1.25

    register_device_backend("xpu_fake")(_FakeAcceleratorBackend)
    try:
        backend = _DEVICE_BACKENDS["xpu_fake"]
        backend.configure_conv_benchmark(torch.device("cpu"), True)
        start, end = backend.create_timing_events(torch.device("cpu"))
        assert backend.elapsed_time_ms(start, end) == 1.25
        assert ("conv_benchmark", True) in calls
        assert ("elapsed", "start", "end") in calls
    finally:
        _DEVICE_BACKENDS.pop("xpu_fake", None)


def test_hook_registry_supports_names_and_class_loading():
    class _Base:
        pass

    class _Sub(_Base):
        def __init__(self, x):
            self.x = x

    reg = HookRegistry(_Base, "sample")
    reg.register("my-hook")(_Sub)
    assert reg.registered() == ("my_hook",)
    inst = reg.create("MY_HOOK", 7)
    assert isinstance(inst, _Sub) and inst.x == 7
    inst2 = reg.create(None, 9, hook_class=_Sub)
    assert isinstance(inst2, _Sub) and inst2.x == 9


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_pack_output_frames_coalesced_gpu_to_cpu_preserves_values():
    class _FakeMM:
        def has_local_tmp_pool(self, _device):
            return False

        async def create_outputs_async(self, specs):
            outputs = []
            for spec in specs:
                buf = torch.empty(spec["shape"], dtype=spec["dtype"], device=spec["device"])
                buf.__data_flow_v2_output_binding__ = (spec["req_id"], spec["param_name"], 1, 0)
                outputs.append(buf)
            return outputs

    frames = [
        {
            "emb": torch.arange(12, device="cuda", dtype=torch.float16).reshape(3, 4) + i,
            "aux": torch.full((2, 2), float(i), device="cuda", dtype=torch.float16),
        }
        for i in range(4)
    ]
    packed = asyncio.run(pack_output_frames_async(_FakeMM(), "batch-1", frames))
    assert len(packed) == 4
    for i, frame in enumerate(packed):
        assert frame["emb"].device.type == "cpu"
        assert torch.equal(frame["emb"], frames[i]["emb"].cpu())
        assert torch.equal(frame["aux"], frames[i]["aux"].cpu())


def test_device_backend_graph_capture_supports_encoder_and_decoder_extensions():
    from omni_flow.compute_flow.decoder.graph import (
        DeviceDecoderGraphRunner,
        create_decoder_graph_runner,
    )
    from omni_flow.compute_flow.encoder.cuda_graph import EncoderCUDAGraphRunner

    class _GraphCapableBackend(DeviceBackend):
        device_type = "custom_accel"

        def is_available(self) -> bool:
            return True

        def current_device(self) -> torch.device:
            return torch.device("cpu")

        def activate(self, device: torch.device) -> None:
            del device

        def supports_graph_capture(self) -> bool:
            return True

    register_device_backend("custom_accel")(_GraphCapableBackend)
    try:
        fake_device = SimpleNamespace(type="custom_accel")
        assert EncoderCUDAGraphRunner.supports_device(fake_device) is True
        runner = create_decoder_graph_runner(fake_device, enabled=True)
        assert isinstance(runner, DeviceDecoderGraphRunner)
        assert runner.device_type == "custom_accel"
    finally:
        _DEVICE_BACKENDS.pop("custom_accel", None)
