# SPDX-License-Identifier: Apache-2.0
"""Framework-level cache tests for the dynamically batched audio role."""

import asyncio
from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.encoder.audio_encoder.base import (
    AudioEncoderResult,
    AudioReferenceArtifact,
)
from omni_flow.compute_flow.encoder.audio_encoder.role import BatchedAudioEncoderRole
from omni_flow.compute_flow.encoder.output import declare_output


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
        tensor = torch.empty(shape, dtype=dtype)
        self.emitted[(req_id, session_id, name)] = tensor
        self.allocations.append((req_id, session_id, name, device, tensor))
        return tensor

    def publish_output(
        self, name, req_id, device, cache_key, session_id=None, aux=None
    ):
        tensor = self.emitted.get((req_id, session_id, name))
        if tensor is None:
            return False
        self.cache[cache_key] = (tensor, aux)
        return True

    def create_outputs(self, outputs):
        return [self.create_output(item["param_name"], **{key: value for key, value in item.items() if key != "param_name"}) for item in outputs]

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


class _Hook:
    model_family = "test_audio"
    model_path = "/models/test-audio"
    config = {"sample_rate": 16000}

    def prepare(self, payload, options):
        return payload


def _meta(rid):
    return SimpleNamespace(gc_id=rid, session_id="session")


def _make_role():
    from omni_flow.compute_flow.utils.compute_executor import ComputeExecutor

    role = object.__new__(BatchedAudioEncoderRole)
    role.output_name = "audio_emb"
    role.memory_manager = _MemoryManager()
    role.hook = _Hook()
    role.dtype = torch.float16
    role.cuda_graph = SimpleNamespace(captured_keys=())
    role._forward_executor = ComputeExecutor(1)
    role._prepare_executor = ComputeExecutor(1)
    calls = []

    def run_hook_batch(items):
        calls.append([item.payload for item in items])
        results = []
        for item in items:
            payload = item.payload
            value = float(sum(payload.encode("utf-8")))
            results.append(
                AudioEncoderResult(
                    embedding=torch.full((2, 4), value, dtype=torch.float16),
                    token_count=2,
                    reference_artifact=AudioReferenceArtifact(
                        tensors={
                            "speaker_embedding": torch.full(
                                (4,), value + 1, dtype=torch.float16
                            )
                        },
                        kind="speaker_prompt",
                    ),
                )
            )
        return results

    role._run_hook_batch = run_hook_batch
    return role, calls


def _batch(*items):
    return {
        dispatch_id: (
            _meta(rid),
            {"audio": [payload], "sample_rate": [sample_rate]},
        )
        for dispatch_id, rid, payload, sample_rate in items
    }


def test_repeated_payload_hits_and_caches_all_tensor_outputs(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_AUDIO_ENCODE_CACHE", "1")
    role, calls = _make_role()

    first = asyncio.run(role.encode(_batch(("a", "r1", "same.wav", 16000)), "b1"))
    second = asyncio.run(role.encode(_batch(("b", "r2", "same.wav", 16000)), "b2"))

    assert calls == [["same.wav"]]
    assert set(second["b"]) == {"audio_emb", "speaker_embedding"}
    assert torch.equal(first["a"]["audio_emb"], second["b"]["audio_emb"])
    assert torch.equal(
        first["a"]["speaker_embedding"], second["b"]["speaker_embedding"]
    )
    assert len(role.memory_manager.cache) == 1
    storage, _manifest = next(iter(role.memory_manager.cache.values()))
    for tensor in second["b"].values():
        assert storage.data_ptr() <= tensor.data_ptr()
        assert tensor.data_ptr() + tensor.nbytes <= storage.data_ptr() + storage.nbytes


def test_cold_batch_deduplicates_identical_cache_keys(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_AUDIO_ENCODE_CACHE", "1")
    role, calls = _make_role()

    output = asyncio.run(
        role.encode(
            _batch(
                ("first", "r1", "same.wav", 16000),
                ("second", "r2", "same.wav", 16000),
            ),
            "batch",
        )
    )

    assert calls == [["same.wav"]]
    assert (
        output["first"]["audio_emb"].data_ptr()
        == output["second"]["audio_emb"].data_ptr()
    )
    assert len(role.memory_manager.cache) == 1


def test_preprocess_options_are_part_of_cache_key(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_AUDIO_ENCODE_CACHE", "1")
    role, calls = _make_role()

    asyncio.run(role.encode(_batch(("a", "r1", "same.wav", 16000)), "b1"))
    asyncio.run(role.encode(_batch(("b", "r2", "same.wav", 24000)), "b2"))

    assert calls == [["same.wav"], ["same.wav"]]
    assert len(role.memory_manager.cache) == 2


def test_cache_kill_switch_preserves_uncached_path(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_AUDIO_ENCODE_CACHE", "0")
    role, calls = _make_role()

    asyncio.run(role.encode(_batch(("a", "r1", "same.wav", 16000)), "b1"))
    asyncio.run(role.encode(_batch(("b", "r2", "same.wav", 16000)), "b2"))

    assert calls == [["same.wav"], ["same.wav"]]
    assert role.memory_manager.cache == {}


def test_declared_output_routes_to_declared_pool():
    role, _calls = _make_role()
    role.memory_manager = _MemoryManager(available_devices={"cpu", "cuda:0"})
    result = AudioEncoderResult(
        embedding=declare_output(torch.ones(2, 4), device="cuda:0"),
        token_count=2,
    )

    normalized = role._normalize_result(result)
    output = role._wrap_result(_meta("r1"), normalized)

    assert torch.equal(output["audio_emb"], torch.ones(2, 4))
    assert role.memory_manager.allocations[-1][3] == "cuda:0"


def test_declared_output_requires_matching_tmp_pool():
    role, _calls = _make_role()
    role.memory_manager = _MemoryManager(available_devices={"cpu"})
    result = AudioEncoderResult(
        embedding=declare_output(torch.ones(2, 4), device="cuda:0"),
        token_count=2,
    )

    with pytest.raises(RuntimeError, match="declares unavailable device"):
        role._wrap_result(_meta("r1"), role._normalize_result(result))


def test_reference_only_artifact_is_cached(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_AUDIO_ENCODE_CACHE", "1")
    role, calls = _make_role()

    def run_reference_batch(items):
        calls.append([item.payload for item in items])
        return [
            AudioReferenceArtifact(
                tensors={"audio_codes": torch.tensor([[1, 2]], dtype=torch.int32)},
                kind="codec_prompt",
            )
            for _item in items
        ]

    role._run_hook_batch = run_reference_batch
    first = asyncio.run(role.encode(_batch(("a", "r1", "same.wav", 16000)), "b1"))
    second = asyncio.run(role.encode(_batch(("b", "r2", "same.wav", 16000)), "b2"))

    assert calls == [["same.wav"]]
    assert set(first["a"]) == {"audio_codes"}
    assert torch.equal(first["a"]["audio_codes"], second["b"]["audio_codes"])


def test_admitted_miss_is_rechecked_before_forward(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_AUDIO_ENCODE_CACHE", "1")
    role, calls = _make_role()
    params = {"audio": ["same.wav"], "sample_rate": [16000]}

    admission = asyncio.run(role._prepare_dynamic_batch("encode", _meta("waiting"), params))
    assert admission is not None and not admission.completed

    asyncio.run(role.encode({"prime": (_meta("prime"), params)}, "prime-batch"))
    output = asyncio.run(
        role.encode(
            {"waiting": (_meta("waiting"), admission.input_params)},
            "waiting-batch",
        )
    )

    assert calls == [["same.wav"]]
    assert "audio_emb" in output["waiting"]


@pytest.mark.parametrize("descriptor", [False, True])
def test_admission_reads_native_media_before_compute_worker(monkeypatch, descriptor):
    import threading
    from omni_flow.data_flow.client import media
    monkeypatch.setenv("OMNI_FLOW_AUDIO_ENCODE_CACHE", "0")
    role, _ = _make_role()
    role.hook.media_payload_type = "bytes"
    uri = media.LocalizedMediaUri("omniflow-media://v2/test-owned-reference", object())
    payload = {"url": uri, "id": "content"} if descriptor else uri
    events = []

    async def read(source, *, request, session_id):
        if isinstance(source, bytes):
            return source
        if descriptor:
            assert source == payload
        else:
            assert source is uri
        events.append(("read", threading.get_ident()))
        await asyncio.sleep(0)
        return b"decoded-input-bytes"

    def prepare(value, options):
        assert value == b"decoded-input-bytes"
        assert events[0][0] == "read"
        events.append(("prepare", threading.get_ident()))
        return "prepared"

    role._media_store = SimpleNamespace(materialize_encoder_payload_async=read)
    role.hook.prepare = prepare

    async def scenario():
        loop_thread = threading.get_ident()
        admission = await role._prepare_dynamic_batch(
            "encode", _meta("native-input"), {"audio": [payload]})
        assert admission.input_params.payload == b"decoded-input-bytes"
        assert admission.input_params.prepared == "prepared"
        assert events[0][1] == loop_thread
        assert events[1][1] != loop_thread
        # The retained member must not issue the MM read again in forward.
        assert await role._materialize_encoder_payload(admission.input_params.payload, _meta("native-input")) == b"decoded-input-bytes"
        assert len(events) == 2

    asyncio.run(scenario())


@pytest.mark.parametrize("device_index", [0, 1])
@pytest.mark.parametrize("has_tmp", [False, True])
def test_implicit_cuda_outputs_preserve_source_and_cache_residency(device_index, has_tmp):
    if torch.cuda.device_count() <= device_index:
        pytest.skip("requires the requested CUDA device")
    device = f"cuda:{device_index}"

    class DeviceMemoryManager(_MemoryManager):
        # Real CUDA storage for the framework cache/normalization regression;
        # this fixture does not claim to exercise MM IPC or physical fences.
        def create_output(self, name, **kwargs):
            result = super().create_output(name, **kwargs)
            if kwargs.get("query_only"):
                return result
            result = result.to(kwargs["device"])
            self.emitted[(kwargs["req_id"], kwargs["session_id"], name)] = result
            return result

    role, _ = _make_role()
    role.memory_manager = DeviceMemoryManager({"cpu", device} if has_tmp else {"cpu"})
    source = torch.arange(8, device=device).reshape(2, 4).float()
    result = role._normalize_result(AudioEncoderResult(embedding=source, token_count=2))
    assert result.embedding.device == source.device
    assert result.embedding.data_ptr() == source.data_ptr()
    expected_device = device if has_tmp else "cpu"
    cold = role._publish_cached_result(_meta("cold"), "residency", result)
    warm = role._query_cached_result(_meta("warm"), "residency")
    assert warm is not None
    assert str(cold["audio_emb"].device) == str(warm["audio_emb"].device) == expected_device
    torch.testing.assert_close(warm["audio_emb"].cpu(), source.cpu())


def test_single_device_resident_bundle_skips_host_index_rpc():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    device = "cuda:0"

    class CountingMemoryManager(_MemoryManager):
        def __init__(self):
            super().__init__({"cpu", device})
            self.queries = []

        def create_output(self, name, **kwargs):
            if kwargs.get("query_only"):
                self.queries.append((name, str(kwargs["device"]), kwargs.get("cache_key")))
                return super().create_output(name, **kwargs)
            tensor = super().create_output(name, **kwargs).to(kwargs["device"])
            self.emitted[(kwargs["req_id"], kwargs["session_id"], name)] = tensor
            return tensor

    role, _ = _make_role()
    role.device = torch.device(device)
    mm = CountingMemoryManager()
    role.memory_manager = mm
    source = torch.arange(8, device=device).reshape(2, 4).float()
    result = role._normalize_result(AudioEncoderResult(embedding=source, token_count=2))
    cold = role._publish_cached_result(_meta("cold"), "direct-cuda-key", result)
    assert str(cold["audio_emb"].device) == device
    assert [alloc[3] for alloc in mm.allocations] == [device]

    mm.queries.clear()
    warm = role._query_cached_result(_meta("warm"), "direct-cuda-key")
    assert warm is not None
    assert str(warm["audio_emb"].device) == device
    assert len(mm.queries) == 1
    assert mm.queries[0][1] == device
    torch.testing.assert_close(warm["audio_emb"].cpu(), source.cpu())
