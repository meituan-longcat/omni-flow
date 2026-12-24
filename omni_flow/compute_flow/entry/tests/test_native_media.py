import asyncio
import base64
import os
from pathlib import Path

import pytest
from omni_flow.compute_flow.entry.media import load_media


def test_native_media_batch_order_fallback_and_omission(tmp_path, monkeypatch):
    image=tmp_path/'image.PNG'; image.write_bytes(b'png-bytes')
    audio=tmp_path/'audio.wav'; audio.write_bytes(b'wave-bytes')
    unknown=tmp_path/'generated'; unknown.write_bytes(b'fallback')
    # No Python read_bytes/base64 implementation is allowed in the request path.
    monkeypatch.setattr(Path, 'read_bytes', lambda *_: pytest.fail('Python file IO'))
    monkeypatch.setattr(base64, 'b64encode', lambda *_: pytest.fail('Python base64'))
    async def run():
        candidates=[f'file://{image}', str(tmp_path/'missing.png'), str(audio), str(unknown), str(tmp_path)]
        types={'png':'image/png','wav':'audio/wav'}
        parts=await load_media(candidates, types)
        assert [p['type'] for p in parts]==['image_url','audio_url']
        assert parts[0]['image_url']['url']=='data:image/png;base64,cG5nLWJ5dGVz'
        assert parts[1]['audio_url']['url']=='data:audio/wav;base64,d2F2ZS1ieXRlcw=='
        parts=await load_media(candidates,types,default_mime='image/png')
        assert len(parts)==3 and parts[-1]['image_url']['url'].endswith('ZmFsbGJhY2s=')
        assert await load_media([], types)==[]
    asyncio.run(run())


@pytest.mark.parametrize('types,fallback', [({'.png':'image/png'},None),({'png':'text/plain'},None),({},'text/plain')])
def test_invalid_media_contract(types,fallback):
    with pytest.raises(RuntimeError):
        asyncio.run(load_media([],types,default_mime=fallback))


def test_read_error_is_not_silent_success(tmp_path):
    if os.geteuid()==0:
        pytest.skip('requires permission-enforcing non-root reader')
    path=tmp_path/'image.png'; path.write_bytes(b'private'); path.chmod(0)
    try:
        with pytest.raises(RuntimeError,match='Permission denied'):
            asyncio.run(load_media([str(path)],{'png':'image/png'}))
    finally:
        path.chmod(0o600)


@pytest.mark.parametrize('stream',[False,True])
def test_native_media_and_openai_policy_compose_without_python_response_owner(stream, tmp_path):
    import json
    from omni_flow.control_flow import native
    path = tmp_path / 'out.png'; path.write_bytes(b'image')
    async def run():
        state = native().OpenAIChatState(dict(request_id='test',model='fixture',stream=stream,created=0,
            output_text_keys=[], text_frame_kinds=[], action_fields=[], extension_fields=[],
            reasoning_tags=False, emit_ack=False,
            media_fields=['image_path'], media_frame_kinds=['finish']))
        payload = {'image_path': str(path)}
        parts = await load_media(state.media_candidates('finish', payload), {'png': 'image/png'})
        body = state.frame('finish', payload, parts) + (state.finish() or b'')
        assert b'data:image/png;base64,aW1hZ2U=' in body
        assert body.count(b'data:image/png;base64,aW1hZ2U=') == 1
        assert (b'[DONE]' in body) == stream
        if not stream:
            assert json.loads(body)['choices']
    asyncio.run(run())


def test_removed_python_media_callback_owner_cannot_be_reenabled():
    from omni_flow.compute_flow.entry import openai_shim
    assert not hasattr(openai_shim, 'OpenAIStreamResponse')


def test_hunyuan_history_media_uses_native_io(tmp_path,monkeypatch):
    from omni_flow.examples.hunyuan_image3_pipeline.e2e.entry import _IMAGE_TYPES
    path=tmp_path/'generated'; path.write_bytes(b'image')
    monkeypatch.setattr(Path,'read_bytes',lambda *_: pytest.fail('Python file IO'))
    result=asyncio.run(load_media([str(path)],_IMAGE_TYPES,default_mime="image/png"))[0]
    assert result=={'type':'image_url','image_url':{'url':'data:image/png;base64,aW1hZ2U='}}


# History read failures run against the native HTTP route in test_hunyuan_native_http.py.


def test_default_media_policy_matches_prior_loader_without_python_io(tmp_path, monkeypatch):
    """Offline oracle uses the old documented policy; runtime test invokes Rust IO."""
    import json
    import mimetypes
    from omni_flow.compute_flow.entry.media import default_media_policy
    from omni_flow.control_flow import native
    from omni_flow.utils.native_runtime.asyncio import call_native_owned

    image = tmp_path / "A.PNG"
    image.write_bytes(b"png-bytes")
    video = tmp_path / "clip.MP4"
    video.write_bytes(b"video-bytes")
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"ignored-audio")
    encoded = tmp_path / "picture.svg.gz"
    encoded.write_bytes(b"encoded-image")
    hidden = tmp_path / ".png"
    hidden.write_bytes(b"no-extension")
    data_name = tmp_path / "data:unexpected.png"
    data_name.write_bytes(b"not-a-data-url")
    candidates = [
        json.dumps({"first": [str(tmp_path / "missing.png"), str(image), str(video)]}),
        json.dumps([str(audio), {"video": "file://" + str(video)}]),
        "data:image/png;base64,already-encoded",
        json.dumps(["data:video/mp4;base64,video", str(image)]),
        "file://" + str(encoded),
        str(hidden), str(data_name), str(tmp_path), str(audio), "true", "null", "17",
        str(image), "~/A.PNG", "~//A.PNG",
    ]
    monkeypatch.setenv("HOME", str(tmp_path))
    default_media_policy.cache_clear()
    policy = default_media_policy()

    def oracle(raw):
        try:
            value = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            value = raw

        def strings(value):
            if isinstance(value, str):
                yield value
            elif isinstance(value, dict):
                for child in value.values():
                    yield from strings(child)
            elif isinstance(value, list):
                for child in value:
                    yield from strings(child)

        for value in strings(value):
            if value.startswith(("data:image/", "data:video/")):
                kind = "video_url" if value.startswith("data:video/") else "image_url"
                return {"type": kind, kind: {"url": value}}
            path = Path(value.removeprefix("file://")).expanduser()
            if not path.is_file():
                continue
            mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if not mime.startswith(("image/", "video/")):
                continue
            kind = "video_url" if mime.startswith("video/") else "image_url"
            return {"type": kind, kind: {"url": "data:" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode()}}
        return None

    expected = [value for raw in candidates if (value := oracle(raw)) is not None]
    # The oracle is complete before these prohibitions; actual operation must
    # decode nested inputs, read files and encode bytes entirely in native code.
    monkeypatch.setattr(Path, "read_bytes", lambda *_: pytest.fail("request Python file IO"))
    monkeypatch.setattr(base64, "b64encode", lambda *_: pytest.fail("request Python base64"))

    async def run():
        module = native()
        actual = await call_native_owned(module.load_entry_media_async, module.NativeCompletionPort,
                                        candidates=candidates, default_policy=policy)
        assert actual == expected
        assert await call_native_owned(module.load_entry_media_async, module.NativeCompletionPort,
                                       candidates=[], default_policy=policy) == []
    try:
        asyncio.run(run())
    finally:
        default_media_policy.cache_clear()
