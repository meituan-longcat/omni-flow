"""Request-count admission with explicit ``RequestKey`` ownership.

The legacy role counted active *sessions*.  This implementation preserves that admission rule,
while tracking every GC lease separately so completion/cancellation of one GC
cannot accidentally release another GC in the same session.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Dict, Optional, Set

from omni_flow.control_flow.protocol.ids import RequestKey


@dataclass
class RequestCountLease:
    """Idempotent context-manager lease returned by ``try_acquire``."""

    _limiter: "RequestCountLimiter"
    request_key: RequestKey
    _released: bool = False

    def __enter__(self) -> "RequestCountLease":
        return self

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._limiter.release(self.request_key)

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.release()
        return False


class RequestCountLimiter:
    """Limit the number of distinct sessions while owning per-GC leases.

    ``limit <= 0`` disables admission limiting, matching the old ``-1``
    default.  Re-acquiring the same RequestKey is idempotent and returns a new
    handle for the same logical lease; callers should acquire once per GC.
    """

    def __init__(self, limit: int = -1) -> None:
        self.limit = int(limit)
        self._lock = threading.RLock()
        self._by_session: Dict[str, Set[RequestKey]] = {}

    def try_acquire(self, request_key: RequestKey) -> Optional[RequestCountLease]:
        if not isinstance(request_key, RequestKey):
            raise TypeError("request_key must be RequestKey")
        with self._lock:
            members = self._by_session.get(request_key.session_id)
            if members is None:
                if self.limit > 0 and len(self._by_session) >= self.limit:
                    return None
                members = set()
                self._by_session[request_key.session_id] = members
            members.add(request_key)
        return RequestCountLease(self, request_key)

    def release(self, request_key: RequestKey) -> bool:
        with self._lock:
            members = self._by_session.get(request_key.session_id)
            if members is None or request_key not in members:
                return False
            members.remove(request_key)
            if not members:
                del self._by_session[request_key.session_id]
            return True

    def contains(self, request_key: RequestKey) -> bool:
        with self._lock:
            return request_key in self._by_session.get(request_key.session_id, ())

    @property
    def active_session_count(self) -> int:
        with self._lock:
            return len(self._by_session)

    @property
    def active_request_count(self) -> int:
        with self._lock:
            return sum(len(items) for items in self._by_session.values())
