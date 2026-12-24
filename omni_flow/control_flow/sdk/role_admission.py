"""Request-scoped resource handle and process-local scope registry for RoleImpl."""
from __future__ import annotations

import threading


class AdmittedResourceHandle:
    """Opaque, cross-layer request resource handle returned at admission and
    consumed/retired at request completion, failure, or graph cancellation.

    Never exposes raw pointers across cdylibs or Python/Rust boundaries; wraps
    only owned permits and versioned MM resource references (``owner``,
    ``request_id``, ``tmp_handles``, ``global_handles``).
    """

    __slots__ = (
        "batch_permit",
        "request_id",
        "tmp_handles",
        "global_handles",
        "runtime_resources",
        "cancelled",
        "quarantined",
        "_released",
        "_closed",
    )

    def __init__(self, batch_permit=None, *, request_id=None, tmp_handles=(), global_handles=()):
        self.batch_permit = batch_permit
        self.request_id = request_id
        self.tmp_handles = list(tmp_handles)
        self.global_handles = list(global_handles)
        self.runtime_resources = []
        self.cancelled = False
        self.quarantined = False
        self._released = False
        self._closed = False

    def attach_runtime(self, resource):
        """Attach a dynamically allocated runtime resource (e.g. held KV growth
        span or diffusion step workspace) so terminal/cancel teardown drains it."""
        if self._closed:
            raise RuntimeError("cannot attach runtime resource to a closed request scope")
        self.runtime_resources.append(resource)

    def take_tmp_handles(self):
        taken = tuple(self.tmp_handles)
        self.tmp_handles.clear()
        return taken

    def take_global_handles(self):
        taken = tuple(self.global_handles)
        self.global_handles.clear()
        return taken

    def mark_cancelled(self):
        self.cancelled = True

    def mark_quarantined(self):
        self.quarantined = True

    def release_batch_permit(self):
        if self._released or self.quarantined:
            return
        self._released = True
        self._closed = True
        release = getattr(self.batch_permit, "release", None)
        if callable(release):
            release()


from omni_flow.control_flow.sdk.protocol import MAX_QUARANTINED_RESOURCE_SCOPES


class RequestResourceScopeRegistry:
    """Process-local registry binding ``(session_id, gc_id)`` to its active
    ``AdmittedResourceHandle`` across admission, execution, cancel and teardown."""

    _MAX_QUARANTINED = MAX_QUARANTINED_RESOURCE_SCOPES

    def __init__(self):
        self._lock = threading.Lock()
        self._scopes = {}
        self._quarantined_order = []

    @staticmethod
    def _key(request):
        return (getattr(request, "session_id", None), getattr(request, "gc_id", request))

    def bind(self, request, handle: AdmittedResourceHandle) -> AdmittedResourceHandle:
        key = self._key(request)
        with self._lock:
            self._scopes[key] = handle
        return handle

    def get(self, request) -> AdmittedResourceHandle | None:
        key = self._key(request)
        with self._lock:
            return self._scopes.get(key)

    def attach(self, request, resource) -> bool:
        key = self._key(request)
        with self._lock:
            handle = self._scopes.get(key)
            if handle is None:
                return False
            handle.attach_runtime(resource)
            return True

    def mark_cancelled(self, request) -> None:
        key = self._key(request)
        with self._lock:
            handle = self._scopes.get(key)
            if handle is not None:
                handle.mark_cancelled()

    def pop(self, request) -> AdmittedResourceHandle | None:
        key = self._key(request)
        with self._lock:
            handle = self._scopes.get(key)
            if handle is not None and handle.quarantined:
                if key not in self._quarantined_order:
                    self._quarantined_order.append(key)
                while len(self._quarantined_order) > self._MAX_QUARANTINED:
                    evict = self._quarantined_order.pop(0)
                    existing = self._scopes.get(evict)
                    if existing is not None and existing.quarantined:
                        self._scopes.pop(evict, None)
                return handle
            return self._scopes.pop(key, None)


__all__ = ["AdmittedResourceHandle", "RequestResourceScopeRegistry"]
