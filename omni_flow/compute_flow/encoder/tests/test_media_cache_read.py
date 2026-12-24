"""Media bytes are read only after cache admission and before CPU preparation."""

import asyncio
from types import SimpleNamespace

import pytest

from omni_flow.compute_flow.encoder.vae_encoder.tests.test_role import _make_role, _batch
from omni_flow.compute_flow.encoder.vision_encoder.pipeline import VisionBatchMember, VisionPipeline
from omni_flow.data_flow.client import media


def test_cold_duplicates_read_once_and_warm_hits_never_read(monkeypatch):
    role, compute_calls = _make_role()
    role.hook.media_payload_type = "bytes"
    role._member_cache_key = lambda payload, options: "media-content-key"
    monkeypatch.setenv(role.cache_env, "1")
    reads = []

    async def read(source, *, request, session_id):
        reads.append(source)
        return b"decoded-source-bytes"

    role._media_store = SimpleNamespace(materialize_encoder_payload_async=read)
    uri = "omniflow-media://v2/test-admitted-reference"

    async def run():
        first = await role.encode(_batch(
            ("a", "r1", uri, "1024x1024"),
            ("b", "r2", uri, "1024x1024"),
        ))
        second = await role.encode(_batch(("c", "r3", uri, "1024x1024")))
        assert first["a"]["vae_latents"].data_ptr() == second["c"]["vae_latents"].data_ptr()

    asyncio.run(run())
    assert reads == [uri]
    assert compute_calls == [[b"decoded-source-bytes"]]


def test_vision_warm_cache_bypasses_media_adapter(monkeypatch):
    from omni_flow.compute_flow.encoder.vision_encoder.tests.test_role_cache import (
        _make_role as make_vision, _batch as vision_batch,
    )
    role, compute_calls = make_vision()
    role.hook.media_payload_type = "bytes"
    role.hook.prepare = lambda payload, options: payload.decode()
    role._member_cache_key = lambda payload, options: "media-content-key"
    role._pipeline.payload_adapter = role._materialize_encoder_payload
    monkeypatch.setenv(role.cache_env, "1")
    reads = []

    async def read(source, *, request, session_id):
        reads.append(source)
        return b"image-bytes"

    role._media_store = SimpleNamespace(materialize_encoder_payload_async=read)
    uri = "omniflow-media://v2/test-admitted-reference"

    async def run():
        await role.encode(vision_batch(("a", "r1", uri, 224)))
        await role.encode(vision_batch(("b", "r2", uri, 224)))

    try:
        asyncio.run(run())
        assert reads == [uri]
        assert compute_calls == [["image-bytes"]]
    finally:
        asyncio.run(role._pipeline.prepare_executor.close())
        asyncio.run(role._pipeline.forward_executor.close())


@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
def test_vision_media_read_failure_releases_prepare_capacity(failure):
    reads = []

    async def adapt(payload, request_context=None):
        reads.append(payload)
        if len(reads) == 1:
            raise failure("media read failed")
        return b"decoded-source-bytes"

    pipeline = VisionPipeline("media-read-test", prepare_workers=1, prepare_capacity=1,
                              payload_adapter=adapt)

    async def run():
        member = VisionBatchMember("uri", {}, None)
        with pytest.raises(failure):
            await pipeline.prepare(member, lambda payload, _: payload)
        prepared = await asyncio.wait_for(pipeline.prepare(member, lambda payload, _: payload), 2)
        assert prepared.prepared.value == b"decoded-source-bytes"
        prepared.prepared.permit.release()

    try:
        asyncio.run(run())
    finally:
        asyncio.run(pipeline.prepare_executor.close())
        asyncio.run(pipeline.forward_executor.close())


def test_nested_media_materialization_preserves_codec_options(monkeypatch):
    role, _ = _make_role()
    role.hook.media_payload_type = "bytes"
    uri = "omniflow-media://v2/test-admitted-reference"
    payload = {"video": {"url": uri, "fps": 2}, "min_pixels": 784,
               "metadata": {"url": uri}}
    reads = []

    async def read(source, *, request, session_id):
        reads.append(source)
        assert source is payload
        return {"video": {"url": b"video-content", "fps": 2}, "min_pixels": 784,
                "metadata": {"url": uri}}

    role._media_store = SimpleNamespace(materialize_encoder_payload_async=read)
    result = asyncio.run(role._materialize_encoder_payload(payload, SimpleNamespace(gc_id="r", session_id="s")))
    assert result == {"video": {"url": b"video-content", "fps": 2},
                      "min_pixels": 784, "metadata": {"url": uri}}
    assert payload["video"]["url"] == uri
    assert reads == [payload]


def test_encoder_default_is_independent_of_llm_engine(monkeypatch):
    import torch
    from omni_flow.compute_flow.encoder.hook import EncoderHookBase

    monkeypatch.setenv("OMNI_FLOW_LLM_ENGINE", "tokenspeed")
    hook = EncoderHookBase("unused", device=torch.device("cpu"), dtype=torch.float32)
    assert hook._model_backend.name == "sglang"
    monkeypatch.setenv("OMNI_FLOW_LLM_ENGINE", "sglang")
    assert hook._model_backend.name == "sglang"
    explicit = EncoderHookBase("unused", device=torch.device("cpu"),
                               dtype=torch.float32)
    assert explicit._model_backend is hook._model_backend
