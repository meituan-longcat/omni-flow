"""Request-scoped encoded media shared by graph roles.

Large data-URI payloads do not belong in control-flow envelopes. The graph
attachment layer stores their encoded bytes and replaces each payload with a
small reference. Consumers remain responsible for media-specific parsing.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import shutil
import tempfile
import threading
import urllib.request
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Protocol

from aiohttp import web

from omni_flow.utils.http_server import HttpServer


MEDIA_URI_PREFIX = "omniflow-media://v1/"
DEFAULT_MEDIA_ROOT = "/dev/shm/omni_flow_media"
_MEDIA_KINDS = frozenset(("image", "video", "audio"))


def _urlsafe_encode(value: Mapping[str, Any]) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _urlsafe_decode(value: str) -> dict[str, Any]:
    padding = "=" * (-len(value) % 4)
    decoded = base64.urlsafe_b64decode((value + padding).encode("ascii"))
    result = json.loads(decoded.decode("utf-8"))
    if not isinstance(result, dict):
        raise ValueError("media reference payload must be an object")
    return result


@dataclass(frozen=True, slots=True)
class MediaBlobRef:
    """Portable identity for one encoded image, video, or audio object."""

    owner_boot_id: str
    scope_id: str
    blob_id: str
    owner_host: str
    owner_port: int
    kind: str
    mime_type: str
    byte_length: int
    sha256: str

    def to_uri(self) -> str:
        return MEDIA_URI_PREFIX + _urlsafe_encode(
            {
                "owner_boot_id": self.owner_boot_id,
                "scope_id": self.scope_id,
                "blob_id": self.blob_id,
                "owner_host": self.owner_host,
                "owner_port": self.owner_port,
                "kind": self.kind,
                "mime_type": self.mime_type,
                "byte_length": self.byte_length,
                "sha256": self.sha256,
            }
        )

    @classmethod
    def from_uri(cls, value: str) -> "MediaBlobRef":
        if not isinstance(value, str) or not value.startswith(MEDIA_URI_PREFIX):
            raise ValueError("value is not an OmniFlow media URI")
        payload = _urlsafe_decode(value[len(MEDIA_URI_PREFIX) :])
        expected = {
            "owner_boot_id",
            "scope_id",
            "blob_id",
            "owner_host",
            "owner_port",
            "kind",
            "mime_type",
            "byte_length",
            "sha256",
        }
        if set(payload) != expected:
            raise ValueError("media reference has invalid fields")
        for name in ("owner_boot_id", "scope_id", "blob_id"):
            item = payload[name]
            if not isinstance(item, str) or not item or not item.isalnum():
                raise ValueError(f"invalid media reference {name}")
        if not isinstance(payload["owner_host"], str) or not payload["owner_host"]:
            raise ValueError("invalid media reference owner_host")
        owner_port = int(payload["owner_port"])
        if not 0 < owner_port < 65536:
            raise ValueError("invalid media reference owner_port")
        byte_length = int(payload["byte_length"])
        if byte_length < 0:
            raise ValueError("invalid media reference byte_length")
        sha256 = str(payload["sha256"])
        if len(sha256) != 64 or any(ch not in "0123456789abcdef" for ch in sha256):
            raise ValueError("invalid media reference sha256")
        kind = str(payload["kind"])
        if kind not in _MEDIA_KINDS:
            raise ValueError(f"unsupported media kind {kind!r}")
        return cls(
            owner_boot_id=payload["owner_boot_id"],
            scope_id=payload["scope_id"],
            blob_id=payload["blob_id"],
            owner_host=str(payload["owner_host"]),
            owner_port=owner_port,
            kind=kind,
            mime_type=str(payload["mime_type"]),
            byte_length=byte_length,
            sha256=sha256,
        )

    @property
    def content_identity(self) -> dict[str, str]:
        return {
            "kind": self.kind,
            "mime_type": self.mime_type,
            "sha256": self.sha256,
        }


class LocalizedMediaUri(str):
    """A media URI backed by a consumer-owned local file."""

    local_path: str

    def __new__(cls, uri: str, local_path: str | os.PathLike[str]):
        value = super().__new__(cls, uri)
        value.local_path = str(local_path)
        return value

    def __getnewargs__(self) -> tuple[str, str]:
        return str(self), self.local_path


def is_media_uri(value: Any) -> bool:
    return isinstance(value, str) and value.startswith(MEDIA_URI_PREFIX)


def contains_media_uri(value: Any) -> bool:
    if isinstance(value, str):
        return is_media_uri(value)
    if isinstance(value, Mapping):
        return any(contains_media_uri(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(contains_media_uri(item) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        return any(
            contains_media_uri(getattr(value, field.name))
            for field in fields(value)
            if field.init
        )
    return False


def _blob_path(ref: MediaBlobRef, root: str | os.PathLike[str]) -> Path:
    return Path(root) / ref.owner_boot_id / ref.scope_id / f"{ref.blob_id}.blob"


class RemoteBlobTransport(Protocol):
    """Fetch one encoded blob from its owner host."""

    def fetch(self, ref: MediaBlobRef, *, timeout: float) -> bytes: ...


class HttpRemoteBlobTransport:
    """Portable cross-host fallback; replaceable by an RDMA implementation."""

    def fetch(self, ref: MediaBlobRef, *, timeout: float) -> bytes:
        url = (
            f"http://{ref.owner_host}:{ref.owner_port}/_omni/media/v1/"
            f"{ref.owner_boot_id}/{ref.scope_id}/{ref.blob_id}"
        )
        # This endpoint is an internal capability. Never route loopback or
        # cluster-private blob traffic through an environment HTTP proxy.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=timeout) as response:
            return response.read()


class LocalShmReader:
    """Resolve blobs that belong to the current host's shared-memory mount."""

    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        self.root = Path(
            root or os.environ.get("OMNI_FLOW_MEDIA_ROOT", DEFAULT_MEDIA_ROOT)
        )

    def path(self, ref: MediaBlobRef) -> Path | None:
        path = _blob_path(ref, self.root)
        return path if path.is_file() else None

    def read(self, ref: MediaBlobRef) -> bytes | None:
        path = self.path(ref)
        return path.read_bytes() if path is not None else None


class MediaBlobResolver:
    """Choose local shared memory first and remote transport only on a miss."""

    def __init__(
        self,
        local: LocalShmReader | None = None,
        remote: RemoteBlobTransport | None = None,
    ) -> None:
        self.local = local or LocalShmReader()
        self.remote = remote or HttpRemoteBlobTransport()

    @staticmethod
    def _validate(ref: MediaBlobRef, data: bytes) -> bytes:
        if len(data) != ref.byte_length:
            raise IOError(
                "media blob length mismatch: "
                f"expected={ref.byte_length}, actual={len(data)}"
            )
        if hashlib.sha256(data).hexdigest() != ref.sha256:
            raise IOError("media blob checksum mismatch")
        return data

    def read(self, ref: MediaBlobRef, *, timeout: float = 30.0) -> bytes:
        local = self.local.read(ref)
        data = local if local is not None else self.remote.fetch(ref, timeout=timeout)
        return self._validate(ref, data)


class MediaLease:
    """Ownership of one consumer-local media scope."""

    def __init__(self, store: "MediaBlobStore", scope_id: str) -> None:
        self._store = store
        self._scope_id = scope_id
        self._lock = threading.Lock()
        self._released = False

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._store.release_scope(self._scope_id)
            self._released = True

    def __enter__(self) -> "MediaLease":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


def read_media_bytes(
    source: str | bytes | bytearray | memoryview,
    *,
    root: str | os.PathLike[str] | None = None,
    timeout: float = 30.0,
) -> bytes:
    """Resolve bytes locally through shared memory, or remotely via owner HTTP."""

    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source)
    if not is_media_uri(source):
        raise ValueError("source is not an OmniFlow media URI")
    ref = MediaBlobRef.from_uri(source)
    if isinstance(source, LocalizedMediaUri):
        data = Path(source.local_path).read_bytes()
        return MediaBlobResolver._validate(ref, data)
    return MediaBlobResolver(LocalShmReader(root)).read(ref, timeout=timeout)


def media_metadata(source: Any) -> dict[str, Any]:
    if not is_media_uri(source):
        return {}
    ref = MediaBlobRef.from_uri(source)
    return {
        "kind": ref.kind,
        "mime_type": ref.mime_type,
        "byte_length": ref.byte_length,
        "sha256": ref.sha256,
    }


def _mime_suffix(mime_type: str) -> str:
    if "/" not in mime_type:
        return ""
    subtype = mime_type.split("/", 1)[1].split("+", 1)[0]
    return "." + subtype if subtype.isalnum() else ""


@contextmanager
def materialize_media_file(source: Any):
    """Yield a local filename for libraries that cannot consume bytes.

    Same-host blobs use their shared-memory filename directly. Cross-host
    blobs are downloaded to a short-lived file and removed after the decoder
    returns. Non-OmniFlow sources pass through unchanged.
    """

    if not is_media_uri(source):
        yield source
        return
    ref = MediaBlobRef.from_uri(source)
    path = (
        Path(source.local_path)
        if isinstance(source, LocalizedMediaUri)
        else LocalShmReader().path(ref)
    )
    if path is not None and not path.is_file():
        path = None
    if path is not None:
        suffix = _mime_suffix(ref.mime_type)
        if ref.kind == "image" or not suffix:
            yield str(path)
            return
        # Some audio/video backends select a demuxer from the filename. A
        # symlink preserves zero-copy access to /dev/shm while presenting the
        # encoded format's usual suffix.
        handle = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        alias = handle.name
        handle.close()
        os.unlink(alias)
        os.symlink(path, alias)
        try:
            yield alias
        finally:
            try:
                os.unlink(alias)
            except FileNotFoundError:
                pass
        return
    suffix = _mime_suffix(ref.mime_type)
    temporary = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    try:
        temporary.write(read_media_bytes(source))
        temporary.close()
        yield temporary.name
    finally:
        temporary.close()
        try:
            os.unlink(temporary.name)
        except FileNotFoundError:
            pass


class MediaBlobStore:
    """Own request-scoped encoded media and serve cross-host readers."""

    def __init__(
        self,
        *,
        owner_boot_id: str,
        owner_host: str,
        root: str | os.PathLike[str] | None = None,
        capacity_bytes: int = 2 * 1024**3,
        fetch_host: str = "0.0.0.0",
        fetch_port: int = 0,
        start_server: bool = True,
    ) -> None:
        self.owner_boot_id = owner_boot_id
        self.owner_host = owner_host
        self.root = Path(
            root or os.environ.get("OMNI_FLOW_MEDIA_ROOT", DEFAULT_MEDIA_ROOT)
        )
        self.capacity_bytes = int(capacity_bytes)
        if self.capacity_bytes <= 0:
            raise ValueError("media blob capacity_bytes must be positive")
        self._owner_root = self.root / owner_boot_id
        self._owner_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._used_bytes = 0
        self._scope_bytes: dict[str, int] = {}
        self._closed = False
        self._server: HttpServer | None = None
        self.owner_port = int(fetch_port)
        if start_server:
            server = HttpServer(fetch_host, fetch_port, role_name="graph-attachments")
            server.register_route(
                "GET",
                "/_omni/media/v1/{owner_boot_id}/{scope_id}/{blob_id}",
                self._handle_get,
            )
            server.start()
            self._server = server
            self.owner_port = server.get_actual_port()

    @staticmethod
    def new_scope_id() -> str:
        return uuid.uuid4().hex

    async def _handle_get(self, request: web.Request) -> web.StreamResponse:
        stream = None
        try:
            owner_boot_id = request.match_info["owner_boot_id"]
            scope_id = request.match_info["scope_id"]
            blob_id = request.match_info["blob_id"]
            for value in (owner_boot_id, scope_id, blob_id):
                if not value or not value.isalnum():
                    raise FileNotFoundError
            if owner_boot_id != self.owner_boot_id:
                raise FileNotFoundError
            path = self._owner_root / scope_id / f"{blob_id}.blob"
            with self._lock:
                stream = path.open("rb")
        except (KeyError, ValueError, FileNotFoundError):
            raise web.HTTPNotFound()
        try:
            response = web.StreamResponse(
                headers={"Content-Length": str(os.fstat(stream.fileno()).st_size)}
            )
            await response.prepare(request)
            while chunk := await asyncio.to_thread(stream.read, 1024 * 1024):
                await response.write(chunk)
            await response.write_eof()
            return response
        finally:
            stream.close()

    def put_data_uri(self, scope_id: str, source: str) -> str:
        if not isinstance(source, str) or not source.startswith("data:"):
            return source
        header, separator, encoded = source.partition(",")
        if not separator or ";base64" not in header.lower():
            return source
        mime_type = header[5:].split(";", 1)[0].lower()
        kind = mime_type.split("/", 1)[0]
        if kind not in _MEDIA_KINDS:
            return source
        data = base64.b64decode(encoded, validate=True)
        blob_id = uuid.uuid4().hex
        with self._lock:
            if self._closed:
                raise RuntimeError("media blob store is closed")
            if self._used_bytes + len(data) > self.capacity_bytes:
                raise MemoryError(
                    "media blob capacity exhausted: "
                    f"used={self._used_bytes}, requested={len(data)}, "
                    f"capacity={self.capacity_bytes}"
                )
            self._used_bytes += len(data)
            self._scope_bytes[scope_id] = self._scope_bytes.get(scope_id, 0) + len(data)
        scope_path = self._owner_root / scope_id
        path = scope_path / f"{blob_id}.blob"
        try:
            scope_path.mkdir(parents=True, exist_ok=True)
            temporary = scope_path / f".{blob_id}.tmp"
            temporary.write_bytes(data)
            os.replace(temporary, path)
        except BaseException:
            with self._lock:
                self._used_bytes -= len(data)
                remaining = self._scope_bytes.get(scope_id, 0) - len(data)
                if remaining > 0:
                    self._scope_bytes[scope_id] = remaining
                else:
                    self._scope_bytes.pop(scope_id, None)
            raise
        digest = hashlib.sha256(data).hexdigest()
        return MediaBlobRef(
            owner_boot_id=self.owner_boot_id,
            scope_id=scope_id,
            blob_id=blob_id,
            owner_host=self.owner_host,
            owner_port=self.owner_port,
            kind=kind,
            mime_type=mime_type,
            byte_length=len(data),
            sha256=digest,
        ).to_uri()

    def stage_tree(self, scope_id: str, value: Any) -> Any:
        """Copy a JSON-like request while replacing encoded media data URIs."""

        if isinstance(value, str):
            if is_media_uri(value):
                # References are owner-issued capabilities. Restaging a
                # caller-provided one could redirect a consumer to an
                # arbitrary fetch host and bypass this request's lifetime.
                raise ValueError(
                    "graph inputs must not contain prebuilt OmniFlow media URIs"
                )
            return self.put_data_uri(scope_id, value)
        if isinstance(value, list):
            return [self.stage_tree(scope_id, item) for item in value]
        if isinstance(value, tuple):
            return [self.stage_tree(scope_id, item) for item in value]
        if isinstance(value, Mapping):
            return {key: self.stage_tree(scope_id, item) for key, item in value.items()}
        return value

    def _install_local_blob(
        self,
        scope_id: str,
        ref: MediaBlobRef,
        *,
        source_path: Path | None,
        data: bytes | None,
    ) -> LocalizedMediaUri:
        blob_id = uuid.uuid4().hex
        scope_path = self._owner_root / scope_id
        path = scope_path / f"{blob_id}.blob"
        temporary = scope_path / f".{blob_id}.tmp"
        with self._lock:
            if self._closed:
                raise RuntimeError("media blob store is closed")
            if self._used_bytes + ref.byte_length > self.capacity_bytes:
                raise MemoryError(
                    "media blob capacity exhausted: "
                    f"used={self._used_bytes}, requested={ref.byte_length}, "
                    f"capacity={self.capacity_bytes}"
                )
            self._used_bytes += ref.byte_length
            self._scope_bytes[scope_id] = (
                self._scope_bytes.get(scope_id, 0) + ref.byte_length
            )
            try:
                scope_path.mkdir(parents=True, exist_ok=True)
                if source_path is not None:
                    try:
                        os.link(source_path, temporary)
                    except OSError:
                        # A different mount cannot be hard-linked. Copying is
                        # still local and preserves consumer-side ownership.
                        local = source_path.read_bytes()
                        MediaBlobResolver._validate(ref, local)
                        temporary.write_bytes(local)
                else:
                    assert data is not None
                    temporary.write_bytes(data)
                os.replace(temporary, path)
            except BaseException:
                try:
                    temporary.unlink()
                except FileNotFoundError:
                    pass
                self._used_bytes -= ref.byte_length
                remaining = self._scope_bytes.get(scope_id, 0) - ref.byte_length
                if remaining > 0:
                    self._scope_bytes[scope_id] = remaining
                else:
                    self._scope_bytes.pop(scope_id, None)
                raise

        local_ref = MediaBlobRef(
            owner_boot_id=self.owner_boot_id,
            scope_id=scope_id,
            blob_id=blob_id,
            owner_host=self.owner_host,
            owner_port=self.owner_port,
            kind=ref.kind,
            mime_type=ref.mime_type,
            byte_length=ref.byte_length,
            sha256=ref.sha256,
        )
        return LocalizedMediaUri(local_ref.to_uri(), path)

    def localize_media_tree(
        self,
        value: Any,
        *,
        timeout: float = 30.0,
        remote: RemoteBlobTransport | None = None,
    ) -> tuple[Any, MediaLease]:
        """Import every media reference into one consumer-owned scope.

        Same-root references are hard-linked. References not visible in the
        local shared-memory root are fetched through the owner transport,
        validated, and atomically installed before this method returns.
        Repeated references in one tree share one imported file.
        """

        scope_id = self.new_scope_id()
        lease = MediaLease(self, scope_id)
        localized: dict[str, LocalizedMediaUri] = {}
        remote_transport = remote or HttpRemoteBlobTransport()

        def localize(item: Any) -> Any:
            if isinstance(item, str) and is_media_uri(item):
                cached = localized.get(str(item))
                if cached is not None:
                    return cached
                ref = MediaBlobRef.from_uri(item)
                source_path = LocalShmReader(self.root).path(ref)
                data = None
                if source_path is None:
                    data = remote_transport.fetch(ref, timeout=timeout)
                    MediaBlobResolver._validate(ref, data)
                result = self._install_local_blob(
                    scope_id, ref, source_path=source_path, data=data
                )
                localized[str(item)] = result
                return result
            if isinstance(item, list):
                return [localize(child) for child in item]
            if isinstance(item, tuple):
                return tuple(localize(child) for child in item)
            if isinstance(item, Mapping):
                return {key: localize(child) for key, child in item.items()}
            if is_dataclass(item) and not isinstance(item, type):
                updates = {
                    field.name: localize(getattr(item, field.name))
                    for field in fields(item)
                    if field.init
                }
                return replace(item, **updates)
            return item

        try:
            return localize(value), lease
        except BaseException:
            lease.release()
            raise

    def release_scope(self, scope_id: str) -> None:
        with self._lock:
            released = self._scope_bytes.pop(scope_id, 0)
            self._used_bytes = max(0, self._used_bytes - released)
        shutil.rmtree(self._owner_root / scope_id, ignore_errors=True)

    @property
    def used_bytes(self) -> int:
        with self._lock:
            return self._used_bytes

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._scope_bytes.clear()
            self._used_bytes = 0
        if self._server is not None:
            self._server.stop()
        shutil.rmtree(self._owner_root, ignore_errors=True)


__all__ = [
    "MEDIA_URI_PREFIX",
    "HttpRemoteBlobTransport",
    "LocalShmReader",
    "MediaBlobRef",
    "MediaBlobResolver",
    "MediaBlobStore",
    "MediaLease",
    "LocalizedMediaUri",
    "RemoteBlobTransport",
    "contains_media_uri",
    "is_media_uri",
    "materialize_media_file",
    "media_metadata",
    "read_media_bytes",
]
