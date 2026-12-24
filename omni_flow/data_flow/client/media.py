"""Media tree and decoder adaptation; native Tmp owns all bytes and lifetimes.

A URI is metadata, not a Python file/address capability. Business consumers read
only a reference localized into their explicitly admitted original request.
"""
from __future__ import annotations

from omni_flow.utils.native_runtime.hook_adapters import async_implementation
from omni_flow.utils.native_runtime.calls import run_owned
from omni_flow.utils.native_runtime.asyncio import call_native, call_native_owned, adaptation_scope

from contextlib import contextmanager
from dataclasses import dataclass, fields
import json
import importlib
from pathlib import Path
import tempfile

MEDIA_URI_PREFIX = "omniflow-media://v2/"


def _native_module():
    # Runtime tree operations, URI validation and storage use the native SDK.
    return importlib.import_module("omni_flow_data_flow_v2_native")


@dataclass(frozen=True, slots=True)
class MediaBlobRef:
    source: dict
    kind: str
    mime_type: str
    byte_length: int
    media_id: str

    def to_uri(self):
        return _native_module().encode_media_reference(json.dumps({field.name: getattr(self, field.name)
                                                        for field in fields(self)}))

    @classmethod
    def from_uri(cls, value):
        return cls(**json.loads(_native_module().parse_media_reference(value)))

    @property
    def content_identity(self):
        return {"kind": self.kind, "mime_type": self.mime_type, "media_id": self.media_id}


class LocalizedMediaUri(str):
    def __new__(cls, uri, scope):
        value = super().__new__(cls, uri)
        value._scope = scope
        return value

    def __reduce__(self):
        # IPC transports only the canonical descriptor. Another process must
        # acquire its own original-request binding before reading the bytes.
        return str, (str(self),)


def is_media_uri(value):
    return isinstance(value, str) and value.startswith(MEDIA_URI_PREFIX)


def contains_media_uri(value):
    return _native_module().contains_media_uri(value)


def media_metadata(source):
    if not is_media_uri(source):
        return {}
    reference = MediaBlobRef.from_uri(source)
    return dict(reference.content_identity, byte_length=reference.byte_length)


def read_media_bytes(source, *, timeout=30.0):
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source)
    if not isinstance(source, LocalizedMediaUri):
        raise ValueError("media must be localized into the consumer's native request before reading")
    return source._scope.read(str(source))


@async_implementation(read_media_bytes)
async def read_media_bytes_async(source, *, timeout=30.0):
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source)
    if not isinstance(source, LocalizedMediaUri):
        raise ValueError("media must be localized into the consumer's native request before reading")
    return await call_native_owned(
        source._scope.read_async, _native_module().NativeCompletionPort, uri=str(source))


@contextmanager
def materialize_media_file(source):
    """Only decoder-required scratch is a file; it never owns the media blob."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        # Async callers can prepare bytes before entering a synchronous codec.
        # This branch performs local scratch IO only; it never accesses MM.
        data, suffix = source, ""
    elif is_media_uri(source):
        reference = MediaBlobRef.from_uri(source)
        subtype = reference.mime_type.partition("/")[2].partition("+")[0]
        suffix = f".{subtype}" if subtype.isalnum() else ""
        data = read_media_bytes(source)
    else:
        yield source
        return
    with tempfile.NamedTemporaryFile(suffix=suffix) as temporary:
        temporary.write(data)
        temporary.flush()
        yield temporary.name


class MediaLease:
    def __init__(self, store, scope):
        self._store, self._scopes = store, list(scope)

    def release(self):
        return self._store._native.release_scopes(self._scopes)

    @async_implementation(release)
    async def release_async(self):
        return await call_native_owned(self._store._native.release_scopes_async,
                                       _native_module().NativeCompletionPort, scopes=self._scopes)

    def native_release_service(self):
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        if not (is_default_hook(self.release, MediaLease.release) and
                is_default_hook(self.release_async, MediaLease.release_async)):
            return None
        return self._store._native.release_service(self._scopes)

    def __enter__(self):
        return self

    def __exit__(self, *_exception):
        self.release()


class MediaBlobStore:
    def __init__(self, *, memory_manager, capacity_bytes=2 * 1024**3):
        self._manager = memory_manager
        pool = memory_manager._resource_pools.get("cpu")
        if pool is None:
            raise ValueError("media requires a registered Host Tmp pool")
        self._native = memory_manager._resource_client.blob_store(pool["tmp"], int(capacity_bytes))

    async def materialize_encoder_payload_async(self, value, *, request, session_id):
        """One native traversal/import/read/drain; codecs receive owned bytes."""
        return await call_native(self._native.materialize_encoder_payload_async,
                                 _native_module().NativeCompletionPort,
                                 value=value, request=str(request), session=str(session_id))

    def native_scope_service(self):
        """Startup-only proof of the actual default scope implementation.

        A custom store may explicitly override this capability factory. The
        Rust importer independently validates its versioned service/effects.
        Never silently bypass a Python resource hook or request resolver.
        """
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        from .resources import DataFlowV2Resources
        from .manager import NativeDataFlowManager
        for name in ("new_scope_id", "new_scope_id_async", "stage_tree",
                     "stage_tree_async", "release_scope", "release_scope_async"):
            if not is_default_hook(getattr(self, name), getattr(MediaBlobStore, name)):
                raise TypeError(f"media scope hook {name} requires an explicit native_scope_service implementation")
        manager = self._manager
        resolver = getattr(manager, "_resource_request_resolver", None)
        if (not is_default_hook(manager._resource_request, DataFlowV2Resources._resource_request)
                or getattr(resolver, "__self__", None) is not manager
                or not is_default_hook(resolver, NativeDataFlowManager.resolve_request)
                or manager._resource_client is not manager._native_client):
            raise TypeError("native media scope requires the original native named-request registry")
        return self._native.scope_service()

    def native_read_service(self):
        return self._native.read_service()

    def native_inbound_service(self):
        """Startup binding of native URI import and local object projection.

        Custom localization must export its own native capability explicitly;
        the default must never silently bypass a Python business override.
        """
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        for name in ("localize_media_tree", "localize_media_tree_async"):
            if not is_default_hook(getattr(self, name), getattr(MediaBlobStore, name)):
                raise TypeError(f"media hook {name} requires an explicit native_inbound_service implementation")
        return self.native_scope_service(), self._native.project_localized_uri

    def new_scope_id(self, request, session_id=None):
        numeric = self._manager._resource_request(request, session_id)
        return self._native.scope(numeric)

    @async_implementation(new_scope_id)
    async def new_scope_id_async(self, request, session_id=None):
        numeric = self._manager._resource_request(request, session_id)
        return await call_native(self._native.scope_async, _native_module().NativeCompletionPort,
                                 request=numeric)

    def put_data_uri(self, scope, source, *, media_id):
        if not isinstance(source, str) or not source.startswith("data:"):
            return source
        try:
            uri = scope.put_data_uri(source, media_id)
        except _native_module().NativeCapacity as error:
            raise MemoryError(str(error)) from error
        return source if uri is None else LocalizedMediaUri(uri, scope)

    @async_implementation(put_data_uri)
    async def put_data_uri_async(self, scope, source, *, media_id):
        if not isinstance(source, str) or not source.startswith("data:"):
            return source
        async def operation():
            try:
                uri = await call_native(scope.put_data_uri_async,
                                        _native_module().NativeCompletionPort, source=source, media_id=media_id)
            except _native_module().NativeCapacity as error:
                raise MemoryError(str(error)) from error
            return source if uri is None else LocalizedMediaUri(uri, scope)
        return await run_owned(operation)

    def stage_tree(self, scope, value):
        return scope.stage_tree(value)

    @async_implementation(stage_tree)
    async def stage_tree_async(self, scope, value):
        return await call_native_owned(scope.stage_tree_async, _native_module().NativeCompletionPort,
                                       value=value)

    def localize_media_tree(self, value, *, request, session_id=None, timeout=30.0):
        numeric = self._manager._resource_request(request, session_id)
        return self._native.localize_tree(value, numeric, self)

    @async_implementation(localize_media_tree)
    async def localize_media_tree_async(self, value, *, request, session_id=None, timeout=30.0):
        numeric = self._manager._resource_request(request, session_id)
        result = None
        async def operation():
            nonlocal result
            native = _native_module()
            with adaptation_scope(native.NativeDispatchPort) as dispatch:
                result = await call_native(self._native.localize_tree_async,
                                           native.NativeCompletionPort, dispatch=dispatch,
                                           value=value, request=numeric, store=self)
                return result
        try:
            return await run_owned(operation)
        except BaseException:
            # Observer cancellation can arrive after native acquisition. The
            # shared owner has joined; reclaim an undelivered result explicitly.
            if result is not None:
                await result[1].release_async()
            raise

    def release_scope(self, scope):
        scope.release()

    @async_implementation(release_scope)
    async def release_scope_async(self, scope):
        await call_native(scope.release_async, _native_module().NativeCompletionPort)

    @property
    def used_bytes(self):
        return self._native.used_bytes

    def native_shutdown_service(self):
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        if not is_default_hook(self.close, _NATIVE_STORE_CLOSE) or not is_default_hook(self.close_async, _NATIVE_STORE_CLOSE_ASYNC):
            raise TypeError('media close override requires a native shutdown service')
        return self._native.close_service()

    def close(self):
        self._native.close()

    @async_implementation(close)
    async def close_async(self):
        await call_native(self._native.close_async, _native_module().NativeCompletionPort)

_NATIVE_STORE_CLOSE = MediaBlobStore.close
_NATIVE_STORE_CLOSE_ASYNC = MediaBlobStore.close_async
