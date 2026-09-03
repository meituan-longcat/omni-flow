"""Role-facing cancellation receipts, contexts, and hook adapters."""

from __future__ import annotations

import asyncio
import inspect
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from ..protocol import RequestKey


class CancelReceiptState(str, Enum):
    DRAINED = "drained"
    PARTIAL = "partial"
    NOT_FOUND = "not_found"


@dataclass(frozen=True)
class CancelReceipt:
    cancel_id: str
    state: CancelReceiptState
    target_gc_ids: Tuple[str, ...] = ()
    expected_instances: Tuple[str, ...] = ()
    acked_instances: Tuple[str, ...] = ()
    failures: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class InterfaceCancelContext:
    request: RequestKey
    cancel_id: str
    reason: str
    role: str
    interface_name: str
    node_keys: Tuple[str, ...] = ()
    activation_ids: Tuple[str, ...] = ()
    dp_indices: Tuple[int, ...] = ()


class HookStyle(str, Enum):
    TYPED = "typed"
    LEGACY = "legacy"


class HookOutcome(str, Enum):
    NOT_CONFIGURED = "not_configured"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMED_OUT = "timed_out"


class HookSignatureError(TypeError):
    pass


@dataclass(frozen=True)
class HookResult:
    outcome: HookOutcome
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.outcome in {HookOutcome.NOT_CONFIGURED, HookOutcome.SUCCEEDED}


@dataclass(frozen=True)
class CancelHook:
    interface_name: str
    function: Callable[..., Any]
    style: HookStyle


def bind_cancel_hook(target: object, interface_name: str) -> Optional[CancelHook]:
    """Resolve and validate an optional ``cancel_<interface_name>`` hook."""

    if not interface_name:
        raise ValueError("interface_name must not be empty")
    function = getattr(target, f"cancel_{interface_name}", None)
    if function is None:
        return None
    if not callable(function):
        raise HookSignatureError(f"cancel_{interface_name} is not callable")
    signature = inspect.signature(function)
    positional = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    unsupported = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.kind
        in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    required_kw_only = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY
        and parameter.default is inspect.Parameter.empty
    ]
    if unsupported or required_kw_only or len(positional) not in (1, 2):
        raise HookSignatureError(
            f"cancel_{interface_name} must accept InterfaceCancelContext or "
            "legacy (session_id, gc_id)"
        )
    style = HookStyle.TYPED if len(positional) == 1 else HookStyle.LEGACY
    return CancelHook(interface_name, function, style)


class CancelHookInvoker:
    """Invoke each canonical cancel/request/interface hook at most once."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._completed: OrderedDict[
            Tuple[str, RequestKey, str], tuple[float, HookResult]
        ] = OrderedDict()
        self._completed_ttl_s = 300.0
        self._completed_limit = 4096
        self._running: Dict[
            Tuple[str, RequestKey, str],
            tuple[asyncio.AbstractEventLoop, asyncio.Future],
        ] = {}

    async def invoke(
        self,
        hook: Optional[CancelHook],
        context: InterfaceCancelContext,
        *,
        timeout_s: float = 5.0,
    ) -> HookResult:
        if hook is None:
            return HookResult(HookOutcome.NOT_CONFIGURED)
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        key = (context.cancel_id, context.request, context.interface_name)
        owner = False
        with self._lock:
            now = time.monotonic()
            while self._completed:
                _, (created_at, _) = next(iter(self._completed.items()))
                if now - created_at < self._completed_ttl_s:
                    break
                self._completed.popitem(last=False)
            completed_entry = self._completed.get(key)
            completed = completed_entry[1] if completed_entry is not None else None
            if completed is not None:
                self._completed.move_to_end(key)
                return completed
            running = self._running.get(key)
            if running is None:
                loop = asyncio.get_running_loop()
                future = loop.create_future()
                self._running[key] = (loop, future)
                owner = True
            else:
                owner_loop, owner_future = running
                current_loop = asyncio.get_running_loop()
                if owner_loop is current_loop:
                    future = owner_future
                else:
                    future = current_loop.create_future()

                    def copy_result(done: asyncio.Future) -> None:
                        def set_result() -> None:
                            if future.done():
                                return
                            try:
                                future.set_result(done.result())
                            except BaseException as exc:  # pragma: no cover
                                future.set_exception(exc)

                        current_loop.call_soon_threadsafe(set_result)

                    owner_loop.call_soon_threadsafe(
                        owner_future.add_done_callback, copy_result
                    )

        if not owner:
            return await asyncio.shield(future)

        try:
            try:
                await asyncio.wait_for(self._call(hook, context), timeout=timeout_s)
                result = HookResult(HookOutcome.SUCCEEDED)
            except asyncio.TimeoutError:
                result = HookResult(
                    HookOutcome.TIMED_OUT,
                    f"cancel hook timed out after {timeout_s:g}s",
                )
            except asyncio.CancelledError:
                result = HookResult(
                    HookOutcome.FAILED, "cancel hook invocation cancelled"
                )
                with self._lock:
                    running = self._running.pop(key, None)
                    if running is not None:
                        owner_loop, owner_future = running
                        owner_loop.call_soon_threadsafe(
                            lambda: None
                            if owner_future.done()
                            else owner_future.set_result(result)
                        )
                raise
            except BaseException as exc:
                result = HookResult(
                    HookOutcome.FAILED, f"{type(exc).__name__}: {exc}"
                )
            with self._lock:
                self._completed[key] = (time.monotonic(), result)
                self._completed.move_to_end(key)
                while len(self._completed) > self._completed_limit:
                    self._completed.popitem(last=False)
                owner_loop, owner_future = self._running.pop(key)
                owner_loop.call_soon_threadsafe(
                    lambda: None
                    if owner_future.done()
                    else owner_future.set_result(result)
                )
            return result
        finally:
            with self._lock:
                running = self._running.get(key)
                if running is not None and running[1].done():
                    self._running.pop(key, None)

    async def _call(self, hook: CancelHook, context: InterfaceCancelContext) -> None:
        args = (
            (context,)
            if hook.style is HookStyle.TYPED
            else (context.request.session_id, context.request.gc_id)
        )
        if inspect.iscoroutinefunction(hook.function):
            await hook.function(*args)
            return
        # Preserve the legacy control-flow calling convention: synchronous
        # business cancellation hooks run inline on the role handler's event
        # loop thread.  Some backends (notably SGLang's ``abort_request``)
        # synchronously look up the current event loop, so moving the hook to
        # asyncio's worker pool makes cancellation fail before the backend has
        # actually stopped.
        result = hook.function(*args)
        if inspect.isawaitable(result):
            await result


class ActivationCancelProbe:
    """Bound Redis tombstone probes without caching an active GC for long."""

    def __init__(
        self,
        checker: Callable[[RequestKey], bool],
        *,
        active_cache_ms: float = 20.0,
        cancelled_ttl_s: float = 300.0,
        limit: int = 4096,
    ) -> None:
        self._checker = checker
        self._active_cache_s = max(0.0, float(active_cache_ms)) / 1000.0
        self._cancelled_ttl_s = max(1.0, float(cancelled_ttl_s))
        self._limit = max(1, int(limit))
        self._lock = threading.RLock()
        self._cache: OrderedDict[RequestKey, tuple[bool, float]] = OrderedDict()

    def __call__(self, request: RequestKey) -> bool:
        now = time.monotonic()
        with self._lock:
            cached = self._cache.get(request)
            if cached is not None and cached[1] > now:
                self._cache.move_to_end(request)
                return cached[0]
            if cached is not None:
                self._cache.pop(request, None)

        # Deliberately let control-plane failures propagate.  Treating a
        # failed lookup as "active" can execute a node after cancellation.
        cancelled = bool(self._checker(request))
        ttl = self._cancelled_ttl_s if cancelled else self._active_cache_s
        if ttl > 0:
            with self._lock:
                self._cache[request] = (cancelled, now + ttl)
                self._cache.move_to_end(request)
                while len(self._cache) > self._limit:
                    self._cache.popitem(last=False)
        return cancelled

    def mark_cancelled(self, request: RequestKey) -> None:
        with self._lock:
            self._cache[request] = (
                True, time.monotonic() + self._cancelled_ttl_s,
            )
            self._cache.move_to_end(request)
            while len(self._cache) > self._limit:
                self._cache.popitem(last=False)


__all__ = [
    "CancelHook",
    "CancelHookInvoker",
    "CancelReceipt",
    "CancelReceiptState",
    "HookOutcome",
    "HookResult",
    "HookSignatureError",
    "HookStyle",
    "InterfaceCancelContext",
    "bind_cancel_hook",
    "ActivationCancelProbe",
]
