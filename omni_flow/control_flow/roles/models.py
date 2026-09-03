"""Public role-facing request, result and graph-call values."""

from __future__ import annotations

import asyncio
import inspect
import threading
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Iterable, Mapping, Optional, Protocol

from ..protocol import RequestKey, ResultEnvelope, ResultKind, SYSTEM_FINISH


ResourceFreeFn = Callable[["GraphCallResult"], Any]


@dataclass
class RequestMeta:
    session_id: str = ""
    dp_room: int = 0
    meta: Dict[str, Any] = field(default_factory=dict)
    user_meta: Dict[str, Any] = field(default_factory=dict)
    gc_id: Optional[str] = None
    config_from_graph: Dict[str, Any] = field(default_factory=dict)

    @property
    def request_key(self) -> Optional[RequestKey]:
        if not self.session_id or not self.gc_id:
            return None
        return RequestKey(self.session_id, self.gc_id)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "dp_room": self.dp_room,
            "meta": self.meta,
            "user_meta": self.user_meta,
            "gc_id": self.gc_id,
            "config_from_graph": self.config_from_graph,
        }


@dataclass
class GraphCallResult:
    success: bool
    session_id: str
    gc_id: str
    wait_outputs_or: Dict[str, Any] = field(default_factory=dict)
    finish_flags_or: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    resource_free_fn: Optional[ResourceFreeFn] = field(default=None, repr=False)
    _released: bool = field(default=False, init=False, repr=False)
    _release_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )

    @property
    def is_system_finish(self) -> bool:
        return self.finish_flags_or == {SYSTEM_FINISH: []}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "session_id": self.session_id,
            "gc_id": self.gc_id,
            "wait_outputs_or": self.wait_outputs_or,
            "finish_flags_or": self.finish_flags_or,
            "error": self.error,
        }

    def release(self) -> None:
        """Release frame-owned resources exactly once.

        Applications may call this explicitly.  ``__del__`` remains a safety
        net for compatibility with code that relied on the old result object.
        """

        callback: Optional[ResourceFreeFn]
        with self._release_lock:
            if self._released:
                return
            self._released = True
            callback, self.resource_free_fn = self.resource_free_fn, None
        if callback is not None:
            callback(self)

    def __del__(self) -> None:  # pragma: no cover - interpreter shutdown is nondeterministic
        try:
            self.release()
        except Exception:
            pass


def result_from_envelope(
    envelope: ResultEnvelope,
    *,
    resource_free_fn: Optional[ResourceFreeFn] = None,
) -> GraphCallResult:
    """Convert the sealed token-path result protocol to the legacy public shape."""

    common = {
        "session_id": envelope.request.session_id,
        "gc_id": envelope.request.gc_id,
        "resource_free_fn": resource_free_fn,
    }
    if envelope.kind is ResultKind.WAIT:
        return GraphCallResult(
            success=True,
            wait_outputs_or=dict(envelope.data),
            finish_flags_or={},
            **common,
        )
    if envelope.kind is ResultKind.BUSINESS_FINISH:
        return GraphCallResult(
            success=True,
            wait_outputs_or={},
            finish_flags_or=dict(envelope.data),
            **common,
        )
    if envelope.kind is ResultKind.ERROR:
        return GraphCallResult(
            success=False,
            wait_outputs_or={},
            finish_flags_or={},
            error=envelope.error or str(envelope.data.get("error_msg", "unknown")),
            **common,
        )
    return GraphCallResult(
        success=bool(envelope.success),
        wait_outputs_or={},
        finish_flags_or={SYSTEM_FINISH: []},
        error=envelope.error,
        **common,
    )


class EngineGraphCall(Protocol):
    request: RequestKey

    def __aiter__(self) -> AsyncIterator[ResultEnvelope]: ...

    async def wait(self) -> tuple[ResultEnvelope, ...]: ...

    async def cancel(self, reason: str = "user_cancel") -> object: ...

    async def request_cancel(self, reason: str = "user_cancel") -> object: ...

    def register_pre_finish_finalizer(
        self, finalizer: Callable[[], object]
    ) -> None: ...


class EngineProtocol(Protocol):
    async def start_graph_call(
        self,
        request: RequestKey,
        graph_call: str,
        inputs: Mapping[str, Any],
        *,
        user_meta: Optional[Mapping[str, Any]] = None,
        cancel_pre_call: bool = True,
        idle_resource_releaser: Optional[Callable[[], object]] = None,
        pre_finish_finalizers: Iterable[Callable[[], object]] = (),
    ) -> EngineGraphCall: ...

    async def cancel_gc(
        self, request: RequestKey, reason: str = "user_cancel", *,
        cancel_id: Optional[str] = None,
    ) -> object: ...

    async def cancel_gc_threadsafe(
        self, request: RequestKey, reason: str = "user_cancel", *,
        cancel_id: Optional[str] = None,
    ) -> object: ...

    async def cancel_session(
        self, session_id: str, reason: str = "user_cancel", *,
        cancel_id: Optional[str] = None,
    ) -> object: ...

    async def bootstrap_remote_handler(
        self,
        request: RequestKey,
        node_key: str,
        graph_id: str,
        origin: object | None,
        *,
        idle_resource_releaser: Optional[Callable[[], object]] = None,
        pre_finish_finalizers: Iterable[Callable[[], object]] = (),
    ) -> None: ...

    async def close(self) -> None: ...


class GraphCallHandle:
    """Role facade over an execution-layer handle.

    Result conversion happens lazily and each protocol envelope is yielded at
    most once.  The execution layer is the sole owner of admission, FIFO and
    cancellation state.
    """

    def __init__(
        self,
        engine_handle: EngineGraphCall,
        *,
        on_terminal: Optional[Callable[[RequestKey], Any]] = None,
    ) -> None:
        self._handle = engine_handle
        self.request = engine_handle.request
        self._on_terminal = on_terminal
        self._terminal_called = False

    @property
    def session_id(self) -> str:
        return self.request.session_id

    @property
    def gc_id(self) -> str:
        return self.request.gc_id

    async def _terminal(self) -> None:
        if self._terminal_called:
            return
        self._terminal_called = True
        if self._on_terminal is not None:
            result = self._on_terminal(self.request)
            if inspect.isawaitable(result):
                await result

    async def results(self) -> AsyncIterator[GraphCallResult]:
        saw_terminal = False
        try:
            async for envelope in self._handle:
                if saw_terminal:
                    raise RuntimeError("result received after terminal result")
                terminal = envelope.kind in {
                    ResultKind.ERROR,
                    ResultKind.SYSTEM_FINISH,
                }
                if terminal:
                    saw_terminal = True
                result = result_from_envelope(envelope)
                yield result
            if not saw_terminal:
                raise RuntimeError("graph call ended without a terminal result")
        finally:
            if not saw_terminal:
                # Breaking an async result stream is a caller disconnect.  A
                # request must not retain MM/global-param resources merely
                # because the consumer stopped reading.
                await self._handle.cancel("result consumer disconnected")
                envelopes = await self._handle.wait()
                if not envelopes or envelopes[-1].kind not in {
                    ResultKind.ERROR,
                    ResultKind.SYSTEM_FINISH,
                }:
                    raise RuntimeError("cancelled graph call ended without terminal result")
            await self._terminal()

    def __aiter__(self) -> AsyncIterator[GraphCallResult]:
        return self.results()

    async def wait(self) -> tuple[GraphCallResult, ...]:
        envelopes = await self._handle.wait()
        converted = tuple(result_from_envelope(item) for item in envelopes)
        terminals = [
            index for index, item in enumerate(envelopes)
            if item.kind in {ResultKind.ERROR, ResultKind.SYSTEM_FINISH}
        ]
        if terminals != [len(envelopes) - 1]:
            raise RuntimeError("result stream must end with exactly one terminal result")
        await self._terminal()
        return converted

    async def cancel(self, reason: str = "user_cancel") -> object:
        return await self._handle.cancel(reason)

    async def request_cancel(self, reason: str = "user_cancel") -> object:
        request_cancel = getattr(self._handle, "request_cancel", None)
        if callable(request_cancel):
            return await request_cancel(reason)
        return await self._handle.cancel(reason)


__all__ = [
    "EngineGraphCall",
    "EngineProtocol",
    "GraphCallHandle",
    "GraphCallResult",
    "RequestMeta",
    "result_from_envelope",
]
