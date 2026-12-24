"""Request-keyed cancellation for Graph Roles, without model collective state."""

import asyncio
from dataclasses import dataclass
from enum import Enum

from omni_flow.compute_flow.defaults import DEFAULT_CLEANUP_TIMEOUT_S
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow_data_flow_v2_native import NativeAbortState, NativeAbortRegistry, NativeAbortError


async def await_uninterruptible(
    awaitable,
    *,
    timeout_s: float | None = DEFAULT_CLEANUP_TIMEOUT_S,
):
    """Shield a cleanup awaitable from outer cancellation without spinning if cancelled."""
    coro = awaitable if timeout_s is None else asyncio.wait_for(awaitable, timeout=timeout_s)
    task = asyncio.ensure_future(coro)
    while not task.done():
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.cancelled():
                raise
    return task.result()


class AbortContractError(ValueError):
    """Raised when abort ownership or state is advanced unsafely."""


class AbortReason(str, Enum):
    CLIENT = "client"
    ITERATOR_CLOSED = "iterator_closed"
    DISCONNECTED = "disconnected"
    DEADLINE = "deadline"
    SHUTDOWN = "shutdown"
    INTERNAL = "internal"


@dataclass(frozen=True, slots=True)
class AbortRequest:
    reason: AbortReason
    requested_ns: int
    detail: str = ""

    def __post_init__(self):
        if not isinstance(self.reason, AbortReason):
            object.__setattr__(self, "reason", AbortReason(self.reason))
        if (isinstance(self.requested_ns, bool) or not isinstance(self.requested_ns, int)
                or self.requested_ns < 0):
            raise AbortContractError("abort requested_ns must be non-negative")
        if not isinstance(self.detail, str):
            raise AbortContractError("abort detail must be a string")


class ComponentAbortToken:
    """Thread-safe request abort signal for non-collective component Roles."""

    def __init__(self, request_key: RequestKey):
        if not isinstance(request_key, RequestKey):
            raise AbortContractError("abort token requires RequestKey")
        self.request_key = request_key
        self._native = NativeAbortState()

    @property
    def request(self) -> AbortRequest | None:
        request = self._native.request
        return None if request is None else AbortRequest(*request)

    @property
    def requested(self) -> bool:
        return self._native.requested

    def request_abort(self, reason: AbortReason, *, observed_ns: int, detail: str = "") -> bool:
        candidate = AbortRequest(reason, observed_ns, detail)
        return self._native.request_abort(candidate.reason.value, candidate.requested_ns, candidate.detail)


_NATIVE_REQUEST_ABORT = ComponentAbortToken.request_abort


class ComponentAbortRegistry:
    """Prevent duplicate request keys from replacing active cancellation tokens.

    A model runtime may supply a richer token factory/type, while retaining
    identical begin/cancel/finish/abort-all ownership semantics.
    """

    def __init__(self, *, token_factory=None, token_type=ComponentAbortToken):
        self._token_factory = token_factory or (lambda key, generation: ComponentAbortToken(key))
        self._token_type = token_type
        self._native = NativeAbortRegistry()

    def begin(self, request_key: RequestKey, *, generation: int = 0):
        if not isinstance(request_key, RequestKey):
            raise AbortContractError("abort registry requires RequestKey")
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
            raise AbortContractError("request generation must be non-negative")
        token = self._token_factory(request_key, generation)
        if not isinstance(token, self._token_type):
            raise AbortContractError("abort token factory returned an invalid token")
        callback = token.request_abort
        if getattr(callback, "__func__", None) is _NATIVE_REQUEST_ABORT:
            callback = None
        try:
            self._native.begin(self._key(request_key), token, getattr(token, "_native", None), callback)
        except NativeAbortError as error:
            raise AbortContractError(str(error)) from error
        return token

    @staticmethod
    def _key(request_key: RequestKey) -> tuple[str, str]:
        return request_key.session_id, request_key.gc_id

    def token(self, request_key: RequestKey):
        return self._native.token(self._key(request_key))

    def cancel(self, request_key: RequestKey, *, reason: AbortReason = AbortReason.CLIENT,
               observed_ns: int, detail: str = "") -> bool:
        candidate = AbortRequest(reason, observed_ns, detail)
        return self._native.cancel(self._key(request_key), candidate.reason, candidate.requested_ns, candidate.detail)

    def finish(self, request_key: RequestKey, token) -> bool:
        if not isinstance(token, self._token_type):
            raise AbortContractError(f"finish requires {self._token_type.__name__}")
        return self._native.finish(self._key(request_key), token)

    def abort_all(self, *, reason: AbortReason = AbortReason.SHUTDOWN,
                  observed_ns: int, detail: str = "") -> int:
        candidate = AbortRequest(reason, observed_ns, detail)
        return self._native.abort_all(candidate.reason, candidate.requested_ns, candidate.detail)

    @property
    def active_count(self) -> int:
        return self._native.active_count
