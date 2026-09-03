"""Per-GC canonical route snapshots with cross-loop single-flight install."""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from typing import Dict, Protocol, Tuple

from omni_flow.control_flow.protocol.ids import RequestKey

from .models import Endpoint, RouteKey, RouteResolutionError


class RouteCandidateResolver(Protocol):
    async def resolve_candidate(
        self, request: RequestKey, node_key: str, ordinal: int
    ) -> Endpoint: ...


class RouteInstaller(Protocol):
    async def install_route(
        self, request: RequestKey, route: RouteKey, candidate: Endpoint
    ) -> object: ...


class CanonicalRouteCache:
    """Resolve and retain each ``(request,node,ordinal)`` once per process.

    The single-flight keeps concurrent first frames on one resolved endpoint;
    the injected installer can accept or normalize the selected candidate.
    """

    def __init__(
        self,
        resolver: RouteCandidateResolver,
        installer: RouteInstaller,
    ) -> None:
        self._resolver = resolver
        self._installer = installer
        self._lock = threading.Lock()
        self._routes: Dict[Tuple[RequestKey, str, int], Endpoint] = {}
        self._pending: Dict[
            Tuple[RequestKey, str, int], concurrent.futures.Future[Endpoint]
        ] = {}

    async def resolve(
        self, request: RequestKey, node_key: str, ordinal: int = 0
    ) -> Endpoint:
        if not node_key:
            raise ValueError("node_key must not be empty")
        if ordinal < 0:
            raise ValueError("ordinal must be non-negative")
        key = (request, node_key, ordinal)
        owner = False
        with self._lock:
            cached = self._routes.get(key)
            if cached is not None:
                return cached
            pending = self._pending.get(key)
            if pending is None:
                pending = concurrent.futures.Future()
                self._pending[key] = pending
                owner = True
        if not owner:
            # Cancelling one caller must not cancel the shared concurrent
            # future and poison the owner/all other waiters.
            return await asyncio.shield(asyncio.wrap_future(pending))

        try:
            candidate = await self._resolver.resolve_candidate(request, node_key, ordinal)
            result = await self._installer.install_route(
                request, RouteKey(node_key=node_key, ordinal=ordinal), candidate
            )
            if bool(getattr(result, "cancelled", False)):
                raise RouteResolutionError(f"request {request!r} is already cancelled")
            endpoint = getattr(result, "endpoint", None)
            if endpoint is None:
                raise RouteResolutionError(
                    f"route installer returned no endpoint for {node_key}#{ordinal}"
                )
            if not isinstance(endpoint, Endpoint):
                raise RouteResolutionError("route installer returned an invalid endpoint")
            with self._lock:
                self._routes[key] = endpoint
                self._pending.pop(key, None)
            if not pending.done():
                pending.set_result(endpoint)
            return endpoint
        except BaseException as exc:
            with self._lock:
                self._pending.pop(key, None)
            if not pending.done():
                pending.set_exception(exc)
            # Marking the shared concurrent future as observed avoids a noisy
            # warning when the owner was the only caller.
            try:
                pending.exception()
            except BaseException:
                pass
            raise

    def peek(
        self, request: RequestKey, node_key: str, ordinal: int = 0
    ) -> Endpoint | None:
        with self._lock:
            return self._routes.get((request, node_key, ordinal))

    def cleanup_request(self, request: RequestKey) -> int:
        with self._lock:
            keys = [key for key in self._routes if key[0] == request]
            for key in keys:
                self._routes.pop(key, None)
            return len(keys)


__all__ = [
    "CanonicalRouteCache",
    "RouteCandidateResolver",
    "RouteInstaller",
]
