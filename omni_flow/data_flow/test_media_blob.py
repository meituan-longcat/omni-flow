from __future__ import annotations

import base64
import io
import os
import threading
import wave
from pathlib import Path

import pytest
from PIL import Image

from omni_flow.compute_flow.encoder.audio_encoder.audio_io import load_audio
from omni_flow.compute_flow.encoder.cache import normalize_cache_json_value
from omni_flow.compute_flow.encoder.vision_encoder.image_io import (
    image_size,
    load_image,
)
from omni_flow.data_flow.media_blob import (
    LocalShmReader,
    MediaBlobRef,
    MediaBlobResolver,
    MediaBlobStore,
    LocalizedMediaUri,
    materialize_media_file,
    media_metadata,
    read_media_bytes,
)


def _data_uri(mime: str, data: bytes) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def _png() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (7, 5), (10, 20, 30)).save(output, format="PNG")
    return output.getvalue()


def _wav() -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b"\x00\x00" * 16)
    return output.getvalue()


def _store(tmp_path, *, capacity=1024 * 1024, server=False):
    return MediaBlobStore(
        owner_boot_id="boot1",
        owner_host="127.0.0.1",
        root=tmp_path,
        capacity_bytes=capacity,
        fetch_port=0 if server else 1,
        start_server=server,
    )


def test_stage_tree_externalizes_media_data_uris_and_preserves_request_fields(tmp_path):
    store = _store(tmp_path)
    scope = store.new_scope_id()
    request = {
        "messages": [
            {
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": _data_uri("image/png", _png()),
                            "detail": "high",
                        },
                    },
                    {
                        "type": "video_url",
                        "video_url": {"url": _data_uri("video/mp4", b"video")},
                        "fps": 2,
                    },
                    {
                        "type": "audio_url",
                        "audio_url": {"url": _data_uri("audio/wav", _wav())},
                    },
                    {"type": "text", "text": "unchanged"},
                ]
            }
        ]
    }
    staged = store.stage_tree(scope, request)
    content = staged["messages"][0]["content"]
    refs = [
        MediaBlobRef.from_uri(item[f"{item['type']}"]["url"]) for item in content[:3]
    ]
    assert [ref.kind for ref in refs] == ["image", "video", "audio"]
    assert content[0]["image_url"]["detail"] == "high"
    assert content[1]["fps"] == 2
    assert content[3]["text"] == "unchanged"
    store.release_scope(scope)
    assert store.used_bytes == 0
    assert not (tmp_path / "boot1" / scope).exists()
    store.close()


def test_stage_tree_preserves_all_non_data_uri_media_sources(tmp_path):
    store = _store(tmp_path)
    scope = store.new_scope_id()
    local_image = tmp_path / "local.png"
    local_image.write_bytes(_png())
    bare_base64 = base64.b64encode(_png()).decode("ascii")
    sources = [
        str(local_image),
        local_image.as_uri(),
        "https://example.test/image.png",
        "http://example.test/image.png",
        bare_base64,
        "data:text/plain;base64,aGVsbG8=",
        "data:image/png,not-base64",
    ]

    assert store.stage_tree(scope, sources) == sources
    assert load_image(sources[0]).size == (7, 5)
    assert load_image(sources[1]).size == (7, 5)
    assert load_image(bare_base64).size == (7, 5)
    assert store.used_bytes == 0
    store.release_scope(scope)
    store.close()


def test_framework_image_audio_and_file_consumers_resolve_shared_blob(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("OMNI_FLOW_MEDIA_ROOT", str(tmp_path))
    store = _store(tmp_path)
    scope = store.new_scope_id()
    image_uri = store.put_data_uri(scope, _data_uri("image/png", _png()))
    audio_uri = store.put_data_uri(scope, _data_uri("audio/wav", _wav()))
    video_uri = store.put_data_uri(scope, _data_uri("video/mp4", b"video"))

    assert load_image(image_uri).size == (7, 5)
    assert image_size(image_uri) == (7, 5)
    assert load_audio(audio_uri).shape == (16,)
    with materialize_media_file(video_uri) as filename:
        assert filename.endswith(".mp4")
        with open(filename, "rb") as stream:
            assert stream.read() == b"video"
    store.release_scope(scope)
    store.close()


def test_content_cache_identity_ignores_request_scoped_blob_ids(tmp_path):
    store = _store(tmp_path)
    first = store.put_data_uri(store.new_scope_id(), _data_uri("image/png", _png()))
    second = store.put_data_uri(store.new_scope_id(), _data_uri("image/png", _png()))
    assert first != second
    assert normalize_cache_json_value(first) == normalize_cache_json_value(second)
    store.close()


def test_capacity_failure_and_scope_release_are_transactional(tmp_path):
    store = _store(tmp_path, capacity=4)
    scope = store.new_scope_id()
    with pytest.raises(MemoryError):
        store.put_data_uri(scope, _data_uri("video/mp4", b"12345"))
    assert store.used_bytes == 0
    store.release_scope(scope)
    store.close()


def test_cross_host_fallback_fetches_from_owner_endpoint(tmp_path):
    owner_root = tmp_path / "owner"
    reader_root = tmp_path / "reader"
    store = _store(owner_root, server=True)
    scope = store.new_scope_id()
    uri = store.put_data_uri(scope, _data_uri("audio/wav", _wav()))
    assert read_media_bytes(uri, root=reader_root) == _wav()
    store.release_scope(scope)
    store.close()


def test_resolver_uses_pluggable_remote_transport_only_after_local_miss(tmp_path):
    store = _store(tmp_path / "owner")
    scope = store.new_scope_id()
    uri = store.put_data_uri(scope, _data_uri("video/mp4", b"video"))
    ref = MediaBlobRef.from_uri(uri)

    class Remote:
        def __init__(self):
            self.calls = 0

        def fetch(self, requested, *, timeout):
            self.calls += 1
            assert requested == ref
            assert timeout == 7
            return b"video"

    remote = Remote()
    local_resolver = MediaBlobResolver(LocalShmReader(tmp_path / "owner"), remote)
    assert local_resolver.read(ref, timeout=7) == b"video"
    assert remote.calls == 0

    remote_resolver = MediaBlobResolver(LocalShmReader(tmp_path / "other"), remote)
    assert remote_resolver.read(ref, timeout=7) == b"video"
    assert remote.calls == 1
    store.close()


def test_localize_media_tree_hardlinks_and_survives_source_scope_release(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("OMNI_FLOW_MEDIA_ROOT", str(tmp_path))
    source = MediaBlobStore(
        owner_boot_id="source",
        owner_host="127.0.0.1",
        root=tmp_path,
        fetch_port=1,
        start_server=False,
    )
    consumer = MediaBlobStore(
        owner_boot_id="consumer",
        owner_host="127.0.0.1",
        root=tmp_path,
        fetch_port=1,
        start_server=False,
    )
    source_scope = source.new_scope_id()
    uri = source.put_data_uri(source_scope, _data_uri("audio/wav", _wav()))
    source_path = LocalShmReader(tmp_path).path(MediaBlobRef.from_uri(uri))

    tree, lease = consumer.localize_media_tree({"audio": uri, "again": [uri]})
    localized = tree["audio"]
    assert isinstance(localized, LocalizedMediaUri)
    assert tree["again"][0] is localized
    assert MediaBlobRef.from_uri(localized).owner_boot_id == "consumer"
    assert os.stat(source_path).st_ino == os.stat(localized.local_path).st_ino

    source.release_scope(source_scope)
    assert read_media_bytes(localized) == _wav()
    assert media_metadata(localized)["mime_type"] == "audio/wav"
    assert normalize_cache_json_value(localized) == normalize_cache_json_value(uri)
    assert load_audio(localized).shape == (16,)
    with materialize_media_file(localized) as filename:
        assert Path(filename).suffix == ".wav"

    lease.release()
    assert not os.path.exists(localized.local_path)
    assert consumer.used_bytes == 0
    source.close()
    consumer.close()


def test_remote_localization_is_local_after_owner_is_released(tmp_path):
    source = MediaBlobStore(
        owner_boot_id="source",
        owner_host="127.0.0.1",
        root=tmp_path / "source-root",
        fetch_port=0,
        start_server=True,
    )
    consumer = MediaBlobStore(
        owner_boot_id="consumer",
        owner_host="127.0.0.1",
        root=tmp_path / "consumer-root",
        fetch_port=1,
        start_server=False,
    )
    source_scope = source.new_scope_id()
    uri = source.put_data_uri(source_scope, _data_uri("video/mp4", b"video"))

    localized, lease = consumer.localize_media_tree(uri)
    source.release_scope(source_scope)
    source.close()

    assert read_media_bytes(localized) == b"video"
    with materialize_media_file(localized) as filename:
        assert Path(filename).read_bytes() == b"video"
    lease.release()
    assert not Path(localized.local_path).exists()
    consumer.close()


def test_hardlink_localization_linearizes_before_concurrent_source_release(
    tmp_path, monkeypatch
):
    source = MediaBlobStore(
        owner_boot_id="source",
        owner_host="127.0.0.1",
        root=tmp_path,
        fetch_port=1,
        start_server=False,
    )
    consumer = MediaBlobStore(
        owner_boot_id="consumer",
        owner_host="127.0.0.1",
        root=tmp_path,
        fetch_port=1,
        start_server=False,
    )
    source_scope = source.new_scope_id()
    uri = source.put_data_uri(source_scope, _data_uri("video/mp4", b"video"))
    linked = threading.Event()
    proceed = threading.Event()
    real_link = os.link

    def controlled_link(source_path, destination_path):
        real_link(source_path, destination_path)
        linked.set()
        assert proceed.wait(2)

    monkeypatch.setattr(os, "link", controlled_link)
    outcome = []

    def localize():
        outcome.append(consumer.localize_media_tree(uri))

    worker = threading.Thread(target=localize)
    worker.start()
    assert linked.wait(2)
    source.release_scope(source_scope)
    proceed.set()
    worker.join(2)
    assert not worker.is_alive()

    localized, lease = outcome[0]
    assert read_media_bytes(localized) == b"video"
    lease.release()
    assert not Path(localized.local_path).exists()
    source.close()
    consumer.close()


def test_localization_failure_rolls_back_partial_scope(tmp_path):
    source = _store(tmp_path / "source")
    scope = source.new_scope_id()
    first = source.put_data_uri(scope, _data_uri("video/mp4", b"first"))
    bad = source.put_data_uri(scope, _data_uri("video/mp4", b"second"))
    bad_ref = MediaBlobRef.from_uri(bad)
    consumer = MediaBlobStore(
        owner_boot_id="consumer",
        owner_host="127.0.0.1",
        root=tmp_path / "consumer",
        fetch_port=1,
        start_server=False,
    )

    class Remote:
        def fetch(self, ref, *, timeout):
            return b"corrupt" if ref == bad_ref else b"first"

    with pytest.raises(IOError, match="length mismatch"):
        consumer.localize_media_tree([first, bad], remote=Remote())
    assert consumer.used_bytes == 0
    assert not any(consumer._owner_root.iterdir())
    source.close()
    consumer.close()


def test_media_lease_release_is_thread_safe_and_exactly_once(tmp_path):
    store = _store(tmp_path)
    source_scope = store.new_scope_id()
    uri = store.put_data_uri(source_scope, _data_uri("audio/wav", _wav()))
    localized, lease = store.localize_media_tree(uri)

    threads = [threading.Thread(target=lease.release) for _ in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not Path(localized.local_path).exists()
    # The independently owned source scope is unaffected by consumer release.
    assert read_media_bytes(uri, root=tmp_path) == _wav()
    assert store.used_bytes == len(_wav())
    store.release_scope(source_scope)
    assert store.used_bytes == 0
    store.close()
