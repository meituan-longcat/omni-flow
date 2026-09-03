# SPDX-License-Identifier: Apache-2.0
"""Framework-level cache tests for the dynamically batched audio role."""

import asyncio
from types import SimpleNamespace

import torch

from omni_flow.compute_flow.encoder.audio_encoder.base import (
    AudioEncoderResult,
    AudioReferenceArtifact,
)
from omni_flow.compute_flow.encoder.audio_encoder.role import BatchedAudioEncoderRole


class _AllocInfo:
    def __init__(self, aux):
        self.cache_hit = True
        self.aux = aux


class _MemoryManager:
    def __init__(self):
        self.cache = {}
        self.emitted = {}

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
        assert device == "cpu"
        if query_only:
            entry = self.cache.get(cache_key)
            if entry is None:
                return None, None
            storage, aux = entry
            return storage, _AllocInfo(aux)
        tensor = torch.empty(shape, dtype=dtype)
        self.emitted[(req_id, session_id, name)] = tensor
        return tensor

    def publish_output(
        self, name, req_id, device, cache_key, session_id=None, aux=None
    ):
        assert device == "cpu"
        tensor = self.emitted.get((req_id, session_id, name))
        if tensor is None:
            return False
        self.cache[cache_key] = (tensor, aux)
        return True

    @staticmethod
    def wrap_output_for_return(value):
        return value


class _Hook:
    model_family = "test_audio"
    model_path = "/models/test-audio"
    config = {"sample_rate": 16000}


def _meta(rid):
    return SimpleNamespace(gc_id=rid, session_id="session")


def _make_role():
    role = object.__new__(BatchedAudioEncoderRole)
    role.output_name = "audio_emb"
    role.memory_manager = _MemoryManager()
    role.hook = _Hook()
    role.dtype = torch.float16
    role.cuda_graph = SimpleNamespace(captured_keys=())
    role._forward_executor = None
    calls = []

    def run_hook_batch(items):
        calls.append([payload for payload, _options in items])
        results = []
        for payload, _options in items:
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


def test_reference_only_artifact_is_cached(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_AUDIO_ENCODE_CACHE", "1")
    role, calls = _make_role()

    def run_reference_batch(items):
        calls.append([payload for payload, _options in items])
        return [
            AudioReferenceArtifact(
                tensors={"audio_codes": torch.tensor([[1, 2]], dtype=torch.int32)},
                kind="codec_prompt",
            )
            for _payload, _options in items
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

    admission = role._prepare_dynamic_batch("encode", _meta("waiting"), params)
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
