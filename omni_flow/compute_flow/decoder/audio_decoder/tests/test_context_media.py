import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from omni_flow.compute_flow.decoder.audio_decoder.omni_role import TtsAudioDecoderRole
from omni_flow.data_flow.client import media


@pytest.mark.parametrize("outcome", ["success", "failure", "cancel", "unconsumed"])
def test_context_media_lease_spans_async_materialization(monkeypatch, outcome):
    async def scenario():
        role = object.__new__(TtsAudioDecoderRole)
        uri = media.LocalizedMediaUri("omniflow-media://v2/test", object())
        lease = object()
        localized = {"reference_audio": uri}
        events = []
        monkeypatch.setattr(media, "contains_media_uri", lambda value: any(
            media.is_media_uri(v) for v in value.values()))
        role._localize_media_inputs = AsyncMock(return_value=(localized, lease))

        async def prepare(context):
            assert context is localized
            events.append("read")
            await asyncio.sleep(0)
            try:
                if outcome == "failure":
                    raise RuntimeError("native read failed")
                if outcome == "cancel":
                    raise asyncio.CancelledError()
                return context if outcome == "unconsumed" else {"reference_audio": b"wav"}
            finally:
                events.append("read drained")

        async def release(value):
            assert value is lease
            assert events[-1] == "read drained"
            events.append("released")

        role.engine = SimpleNamespace(hook=SimpleNamespace(materialize_context_media=prepare))
        role._release_media_lease_async = release
        context = {"reference_audio": str(uri)}
        if outcome == "success":
            assert await role._materialize_context_media(context) == {"reference_audio": b"wav"}
        else:
            expected = {"failure": RuntimeError, "cancel": asyncio.CancelledError,
                        "unconsumed": ValueError}[outcome]
            with pytest.raises(expected):
                await role._materialize_context_media(context)
        assert events == ["read", "read drained", "released"]
        assert context == {"reference_audio": str(uri)}

    asyncio.run(scenario())


def test_context_without_media_needs_no_request_or_hook():
    async def scenario():
        role = object.__new__(TtsAudioDecoderRole)
        context = {"sample_rate": 24000, "reset_stream": False}
        assert await role._materialize_context_media(context) is context
    asyncio.run(scenario())


@pytest.mark.parametrize("descriptor", [False, True])
def test_reference_audio_hook_reads_localized_media_asynchronously(monkeypatch, descriptor):
    from omni_flow.examples.minicpmo_4_5.role_impl.decoder import MiniCPMO45AudioDecoderHook

    async def scenario():
        hook = object.__new__(MiniCPMO45AudioDecoderHook)
        uri = media.LocalizedMediaUri("omniflow-media://v2/test", object())
        read = AsyncMock(return_value=b"wav")
        monkeypatch.setattr(media, "read_media_bytes_async", read)
        reference = {"url": uri, "id": "content"} if descriptor else uri
        context = {"reference_audio": reference, "other": 7}
        assert await hook.materialize_context_media(context) == {
            "reference_audio": b"wav", "other": 7,
        }
        read.assert_awaited_once_with(uri)
        assert context["reference_audio"] is reference
    asyncio.run(scenario())
