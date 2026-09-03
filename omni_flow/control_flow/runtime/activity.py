"""Event-driven activity and result lifecycle; no polling timers."""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

from ..protocol import (
    ProtocolInvariantError,
    RequestKey,
    ResultEnvelope,
    ResultKind,
    TerminalStatus,
    make_result,
    make_system_finish,
)
from .errors import GraphAlreadySettledError, RuntimeInvariantError


class ActivityLedger:
    _TERMINAL_PRIORITY = {
        TerminalStatus.SUCCEEDED: 0,
        TerminalStatus.FAILED: 1,
        TerminalStatus.CANCELLED: 2,
    }

    def __init__(self) -> None:
        self._counts: Counter[str] = Counter()
        self._source_closed = False
        self._terminal: TerminalStatus | None = None
        self._changed = asyncio.Condition()

    def acquire(self, kind: str, count: int = 1) -> None:
        if count <= 0:
            raise ValueError("activity count must be positive")
        self._counts[kind] += count
        self._notify()

    def release(self, kind: str, count: int = 1) -> None:
        if count <= 0 or self._counts[kind] < count:
            raise RuntimeInvariantError(f"invalid release for activity {kind!r}")
        self._counts[kind] -= count
        if self._counts[kind] == 0:
            del self._counts[kind]
        self._notify()

    def close_source(self) -> None:
        self._source_closed = True
        self._notify()

    def fix_terminal(self, status: TerminalStatus) -> TerminalStatus:
        if (
            self._terminal is None
            or self._TERMINAL_PRIORITY[status]
            > self._TERMINAL_PRIORITY[self._terminal]
        ):
            self._terminal = status
        return self._terminal

    @property
    def terminal(self) -> TerminalStatus | None:
        return self._terminal

    @property
    def counts(self) -> Dict[str, int]:
        return dict(self._counts)

    @property
    def idle(self) -> bool:
        return self._source_closed and not self._counts

    async def wait_idle(self) -> None:
        async with self._changed:
            await self._changed.wait_for(lambda: self.idle)

    def _notify(self) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        loop.call_soon(self._wake)

    def _wake(self) -> None:
        async def notify() -> None:
            async with self._changed:
                self._changed.notify_all()
        asyncio.create_task(notify())


class ResultStream:
    """Ordered graph results with exactly one final SYSTEM_FINISH."""

    def __init__(self, request: RequestKey) -> None:
        self.request = request
        self._results: list[ResultEnvelope] = []
        self._sequence = 0
        self._finished = False
        self._state = "OPEN"
        self._accepted_events: dict[str, tuple[ResultEnvelope, ResultEnvelope]] = {}
        self._reserved_finish: ResultEnvelope | None = None
        self._changed = asyncio.Condition()

    def emit(
        self,
        kind: ResultKind,
        data: dict,
        *,
        error: str | None = None,
    ) -> ResultEnvelope:
        if self._state != "OPEN":
            raise GraphAlreadySettledError("result emitted after SYSTEM_FINISH")
        return self._append(kind, data, error=error)

    def _append(
        self,
        kind: ResultKind,
        data: dict,
        *,
        error: str | None = None,
    ) -> ResultEnvelope:
        result = make_result(
            request=self.request,
            sequence=self._sequence,
            kind=kind,
            data=data,
            error=error,
        )
        self._sequence += 1
        self._results.append(result)
        self._notify()
        return result

    def accept(
        self,
        event: ResultEnvelope,
        *,
        internal: bool = False,
    ) -> ResultEnvelope:
        """Append one canonical business result at the owner's sequence.

        ``event.result_id`` identifies the producer event.  Its wire sequence
        is identity material only; the immutable result owner assigns the
        sole public, contiguous sequence when accepting it here.
        """

        if event.request != self.request:
            raise ProtocolInvariantError("result request does not match owner")
        if event.kind is ResultKind.SYSTEM_FINISH:
            raise ProtocolInvariantError("remote SYSTEM_FINISH is forbidden")
        existing = self._accepted_events.get(event.result_id)
        if existing is not None:
            accepted, public = existing
            if accepted != event:
                raise ProtocolInvariantError(
                    "result id conflicts with accepted canonical event"
                )
            return public
        if self._state != "OPEN" and not (
            internal and self._state == "CLOSING"
        ):
            raise GraphAlreadySettledError("unique result emitted while owner is closing")
        public = self._append(event.kind, dict(event.data), error=event.error)
        self._accepted_events[event.result_id] = (event, public)
        return public

    def begin_closing(self) -> bool:
        if self._state == "FINISHED":
            return False
        if self._state == "CLOSING":
            return False
        self._state = "CLOSING"
        return True

    def finish(
        self,
        status: TerminalStatus,
        *,
        error: str | None = None,
    ) -> ResultEnvelope:
        self.begin_closing()
        result = self.reserve_finish(status, error=error)
        return self.commit_finish(result)

    def reserve_finish(
        self,
        status: TerminalStatus,
        *,
        error: str | None = None,
    ) -> ResultEnvelope:
        """Freeze the final owner envelope without making it observable."""

        if self._state == "FINISHED":
            return self._results[-1]
        if self._state != "CLOSING":
            raise RuntimeInvariantError("SYSTEM_FINISH may only freeze while CLOSING")
        if self._reserved_finish is not None:
            return self._reserved_finish
        self._reserved_finish = make_system_finish(
            request=self.request,
            sequence=self._sequence,
            terminal_status=status,
            error=error,
        )
        return self._reserved_finish

    def commit_finish(self, result: ResultEnvelope) -> ResultEnvelope:
        """Atomically publish the exact final envelope frozen by the owner."""

        if result.request != self.request or result.kind is not ResultKind.SYSTEM_FINISH:
            raise ProtocolInvariantError("invalid SYSTEM_FINISH for result owner")
        if self._state == "FINISHED":
            if self._results[-1] != result:
                raise ProtocolInvariantError("conflicting SYSTEM_FINISH")
            return self._results[-1]
        if self._state != "CLOSING" or self._reserved_finish is None:
            raise ProtocolInvariantError("SYSTEM_FINISH was not reserved by owner")
        if self._reserved_finish != result:
            raise ProtocolInvariantError("SYSTEM_FINISH conflicts with owner reservation")
        if result.sequence != self._sequence:
            raise ProtocolInvariantError("SYSTEM_FINISH sequence is not owner-contiguous")
        self._sequence += 1
        self._results.append(result)
        self._finished = True
        self._state = "FINISHED"
        self._notify()
        return result

    def commit_terminal_error(self, event: ResultEnvelope) -> ResultEnvelope:
        """Publish one final ERROR in place of SYSTEM_FINISH.

        Failure and cancellation follow the baseline result contract: their
        ERROR is the terminal envelope.  The owner assigns the public
        contiguous sequence after causal/runtime drain; Role/MM resource-tail
        cleanup runs after this terminal commit.
        """

        if event.request != self.request or event.kind is not ResultKind.ERROR:
            raise ProtocolInvariantError("invalid terminal ERROR for result owner")
        if self._state == "FINISHED":
            result = self._results[-1]
            if result.kind is not ResultKind.ERROR:
                raise ProtocolInvariantError("terminal ERROR conflicts with SYSTEM_FINISH")
            return result
        if self._state != "CLOSING":
            raise ProtocolInvariantError("terminal ERROR may only publish while CLOSING")
        result = self.accept(event, internal=True)
        self._finished = True
        self._state = "FINISHED"
        self._notify()
        return result

    @property
    def next_sequence(self) -> int:
        return self._sequence

    @property
    def results(self) -> tuple[ResultEnvelope, ...]:
        return tuple(self._results)

    @property
    def finished(self) -> bool:
        return self._finished

    @property
    def state(self) -> str:
        return self._state

    @property
    def has_error(self) -> bool:
        return any(item.kind is ResultKind.ERROR for item in self._results)

    async def wait_finished(self) -> tuple[ResultEnvelope, ...]:
        async with self._changed:
            await self._changed.wait_for(lambda: self._finished)
        return self.results

    def _notify(self) -> None:
        try:
            asyncio.get_running_loop().call_soon(self._wake)
        except RuntimeError:
            pass

    def _wake(self) -> None:
        async def notify() -> None:
            async with self._changed:
                self._changed.notify_all()
        asyncio.create_task(notify())


@dataclass(frozen=True)
class GraphSettled:
    request: RequestKey
    terminal_status: TerminalStatus
    terminal_result: ResultEnvelope

    @property
    def system_finish(self) -> ResultEnvelope | None:
        if self.terminal_result.kind is ResultKind.SYSTEM_FINISH:
            return self.terminal_result
        return None


class GraphLifecycle:
    """Bind activity quiescence to one immutable graph terminal result."""

    def __init__(self, request: RequestKey) -> None:
        self.request = request
        self.activity = ActivityLedger()
        self.results = ResultStream(request)
        self._terminal_error: str | None = None
        self._terminal_error_payload: dict[str, Any] | None = None
        self._settled: GraphSettled | None = None
        self._lock = asyncio.Lock()

    def fail(
        self,
        error: str,
        *,
        payload: Mapping[str, Any] | None = None,
    ) -> bool:
        """Record the first failure unless a higher-priority cancel won."""

        if self._settled is not None:
            return False
        current = self.activity.terminal
        if current in (TerminalStatus.FAILED, TerminalStatus.CANCELLED):
            return False
        status = self.activity.fix_terminal(TerminalStatus.FAILED)
        if status is not TerminalStatus.FAILED:
            return False
        self._terminal_error = error
        self._terminal_error_payload = dict(payload or {"error_msg": error})
        return True

    def cancel(self, reason: str) -> bool:
        """Promote every unfrozen outcome to cancellation (baseline priority)."""

        if self._settled is not None:
            return False
        if self.activity.terminal is TerminalStatus.CANCELLED:
            return False
        status = self.activity.fix_terminal(TerminalStatus.CANCELLED)
        if status is not TerminalStatus.CANCELLED:
            return False
        self._terminal_error = reason
        self._terminal_error_payload = {
            "error_msg": reason,
            "exception_type": "CancelledError",
            "message": reason,
            "traceback": "",
            "cancelled": True,
        }
        return True

    def close_source(self) -> None:
        self.activity.close_source()

    @property
    def terminal_error(self) -> str | None:
        return self._terminal_error

    @property
    def terminal_error_payload(self) -> Mapping[str, Any] | None:
        if self._terminal_error_payload is None:
            return None
        return dict(self._terminal_error_payload)

    def fix_terminal(self) -> TerminalStatus:
        status = self.activity.terminal or TerminalStatus.SUCCEEDED
        return self.activity.fix_terminal(status)

    async def wait_settled(self) -> GraphSettled:
        await self.wait_ready()
        self.results.begin_closing()
        settled = await self.freeze_settled()
        if settled.terminal_result.kind is ResultKind.SYSTEM_FINISH:
            self.results.commit_finish(settled.terminal_result)
        else:
            self.results.commit_terminal_error(settled.terminal_result)
        return settled

    async def wait_ready(self) -> None:
        """Wait for causal idle without freezing success or final sequence."""
        await self.activity.wait_idle()

    async def freeze_settled(self) -> GraphSettled:
        """Fix terminal and final envelope after pre-finish cleanup."""

        async with self._lock:
            if self._settled is not None:
                return self._settled
            status = self.fix_terminal()
            if status is TerminalStatus.SUCCEEDED:
                final = self.results.reserve_finish(status)
            else:
                final = make_result(
                    request=self.request,
                    sequence=self.results.next_sequence,
                    kind=ResultKind.ERROR,
                    data=dict(self._terminal_error_payload or {}),
                    error=self._terminal_error or status.value.lower(),
                )
            self._settled = GraphSettled(self.request, status, final)
            return self._settled


__all__ = ["ActivityLedger", "GraphLifecycle", "GraphSettled", "ResultStream"]
