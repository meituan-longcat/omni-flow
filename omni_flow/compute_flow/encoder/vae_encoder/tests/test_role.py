"""Cache and request-order tests for the common VAE encoder role."""

import asyncio
from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.encoder.output import declare_output
from omni_flow.compute_flow.encoder.vae_encoder.base import VaeEncoderResult
from omni_flow.compute_flow.encoder.vae_encoder.role import BatchedVaeEncoderRole


class _AllocInfo:
    def __init__(self, aux):
        self.cache_hit = True
        self.aux = aux


class _MemoryManager:
    def __init__(self, available_devices=None):
        self.cache = {}
        self.emitted = {}
        self.available_devices = available_devices

    @staticmethod
    def get_real_tensor(value):
        return value

    def has_local_tmp_pool(self, device):
        return self.available_devices is None or str(device) in self.available_devices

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
        if query_only:
            entry = self.cache.get(cache_key)
            if entry is None:
                return None, None
            storage, aux = entry
            return storage, _AllocInfo(aux)
        tensor = torch.empty(shape, dtype=dtype, device=device)
        self.emitted[(req_id, session_id, name)] = tensor
        return tensor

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

    def create_outputs(self, specs):
        return [
            self.create_output(
                spec["param_name"],
                req_id=spec["req_id"],
                session_id=spec["session_id"],
                shape=spec["shape"],
                dtype=spec["dtype"],
                device=spec["device"],
            )
            for spec in specs
        ]

    async def create_outputs_async(self, specs):
        return self.create_outputs(specs)

    async def publish_output_async(self, *args, **kwargs):
        return self.publish_output(*args, **kwargs)

    async def wrap_output_for_return_async(self, *args, **kwargs):
        return self.wrap_output_for_return(*args, **kwargs)


class _Hook:
    model_family = "test_vae"
    model_path = "/models/test-vae"
    config = {"latent_sample_mode": "sample"}


def _meta(rid):
    return SimpleNamespace(gc_id=rid, session_id="session")


def _make_role():
    from omni_flow.compute_flow.utils.compute_executor import ComputeExecutor

    role = object.__new__(BatchedVaeEncoderRole)
    role.output_name = "vae_latents"
    role.spatial_output_name = "vae_spatial_shapes"
    role.memory_manager = _MemoryManager()
    role.hook = _Hook()
    role.dtype = torch.bfloat16
    role.cuda_graph = SimpleNamespace(captured_keys=())
    role._forward_executor = ComputeExecutor(1)
    calls = []

    def run_hook_batch(items):
        items = [(item.payload, item.options) for item in items]
        calls.append([payload for payload, _options in items])
        return [
            VaeEncoderResult(
                embeddings=torch.full((2, 4), float(len(str(payload)))),
                spatial_shapes=torch.tensor([[1, 2]], dtype=torch.int32),
                token_count=2,
                metadata={"source": str(payload)},
            )
            for payload, _options in items
        ]

    role._run_hook_batch = run_hook_batch
    return role, calls


def _batch(*items):
    return {
        dispatch_id: (
            _meta(rid),
            {
                "image": [payload],
                "target_size": target_size,
                "input_extra_infos": '{"seed": 7}',
            },
        )
        for dispatch_id, rid, payload, target_size in items
    }


def test_vae_cache_deduplicates_cold_batch(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VAE_ENCODE_CACHE", "1")
    role, calls = _make_role()

    output = asyncio.run(
        role.encode(
            _batch(
                ("first", "r1", "same.png", "1024x1024"),
                ("second", "r2", "same.png", "1024x1024"),
            )
        )
    )

    assert calls == [["same.png"]]
    assert set(output["first"]) == {"vae_latents", "vae_spatial_shapes"}
    assert output["first"]["vae_latents"].data_ptr() == output["second"][
        "vae_latents"
    ].data_ptr()
    assert len(role.memory_manager.cache) == 1


def test_vae_cache_key_covers_resize_and_seed():
    role, _calls = _make_role()
    base = {"target_size": "1024x1024", "input_extra_infos": '{"seed": 7}'}

    key = role._build_cache_key("same.png", base)

    assert key != role._build_cache_key(
        "same.png",
        {"target_size": "768x1024", "input_extra_infos": '{"seed": 7}'},
    )
    assert key != role._build_cache_key(
        "same.png",
        {"target_size": "1024x1024", "input_extra_infos": '{"seed": 8}'},
    )


def test_vae_cache_preserves_embeddings(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VAE_ENCODE_CACHE", "1")
    role, _calls = _make_role()
    member = role._prepare_member(
        {"image": ["same.png"], "input_extra_infos": '{"seed": 7}'}
    )
    result = VaeEncoderResult(
        embeddings=torch.zeros(2, 4),
        spatial_shapes=torch.tensor([[1, 2]], dtype=torch.int32),
        token_count=2,
    )
    role._publish_cached_result(_meta("r1"), member.cache_key, result)
    restored = role._query_cached_result(_meta("r2"), member.cache_key)
    assert restored is not None
    assert restored.embeddings.shape == (2, 4)


def test_uncached_accelerator_output_is_synchronized_before_publish(monkeypatch):
    role, _calls = _make_role()
    synchronized = []

    monkeypatch.setattr(
        "omni_flow.compute_flow.encoder.role.synchronize_output_tensors_for_publication",
        lambda outputs: synchronized.extend(outputs),
    )
    if torch.cuda.is_available():
        target_device = "cuda"
    else:
        target_device = "cpu"
    result = VaeEncoderResult(
        embeddings=declare_output(torch.zeros(2, 4), device=target_device),
        spatial_shapes=torch.tensor([[1, 2]], dtype=torch.int32),
        token_count=2,
    )

    role._wrap_result(_meta("r1"), result, pool_backed=False)

    assert len(synchronized) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_vae_cache_preserves_explicit_output_devices(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_VAE_ENCODE_CACHE", "1")
    role, _calls = _make_role()
    result = VaeEncoderResult(
        embeddings=declare_output(
            torch.zeros(2, 4, device="cuda"), device="cuda"
        ),
        spatial_shapes=torch.tensor([[1, 2]], dtype=torch.int32),
        token_count=2,
    )

    stored = role._publish_cached_result(_meta("r1"), "cache-key", result)
    restored = role._query_cached_result(_meta("r2"), "cache-key")

    assert stored.embeddings.device.type == "cuda"
    assert stored.spatial_shapes.device.type == "cpu"
    assert restored is not None
    assert restored.embeddings.device.type == "cuda"
    assert restored.spatial_shapes.device.type == "cpu"
    assert len(role.memory_manager.cache) == 2


def test_release_cuda_cache_after_encode_flushes_device_allocator():
    events = []

    class _Adapter:
        def supports_graph_capture(self):
            return False

        def synchronize(self):
            events.append("synchronize")

        def empty_cache(self):
            events.append("empty_cache")

    class _EncodeHook:
        @staticmethod
        def batch_key(_value):
            return None

        @staticmethod
        def collate(items):
            return SimpleNamespace(tensors={"items": items})

        @staticmethod
        def graph_key(_batch):
            return None

        @staticmethod
        def forward(batch):
            return batch.tensors["items"]

        @staticmethod
        def split(output, _batch):
            return [
                VaeEncoderResult(
                    embeddings=torch.zeros(2, 4),
                    spatial_shapes=torch.tensor([[1, 2]], dtype=torch.int32),
                    token_count=2,
                )
                for _ in output
            ]

    role = object.__new__(BatchedVaeEncoderRole)
    role.device = torch.device("cuda", 0)
    role.device_adapter = _Adapter()
    role.hook = _EncodeHook()
    role.cuda_graph = SimpleNamespace(supports_device=lambda _device: False)
    role._release_cuda_cache_after_encode = True

    results = role._run_prepared_hook_items(["img-0"])

    assert len(results) == 1
    assert events == ["synchronize", "empty_cache"]
