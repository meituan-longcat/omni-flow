# SPDX-License-Identifier: Apache-2.0
"""Bounded deterministic rendezvous shared by local and distributed executors."""

from __future__ import annotations

from omni_flow.control_flow.sdk import compute_observability as _compute_obs
from omni_flow.compute_flow.defaults import (
    DIFFUSION_RENDEZVOUS_CANCEL_POLL_INTERVAL_S,
    DIFFUSION_RENDEZVOUS_CLOSE_TIMEOUT_S,
)

from dataclasses import dataclass
from threading import Condition, Event, Thread
from time import monotonic
from typing import Callable, Generic, TypeVar


class RendezvousError(RuntimeError):
    """Raised when a bounded batch rendezvous cannot complete safely."""


InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


@dataclass(slots=True)
class _Call(Generic[InputT, OutputT]):
    row_key: str
    compatibility: str
    current_tokens: int
    value: InputT
    done: Event
    output: OutputT | None = None
    error: BaseException | None = None
    observation_links: tuple = ()


class BoundedBatchRendezvous(Generic[InputT, OutputT]):
    """Fuse compatible calls and invoke one canonical-order batch executor."""

    def __init__(
        self,
        executor: Callable[[tuple[InputT, ...]], tuple[OutputT | BaseException, ...]],
        *,
        max_rows: int,
        max_total_tokens: int,
        wait_ms: float,
        name: str = "diffusion-v2-rendezvous",
    ) -> None:
        if (
            not callable(executor)
            or max_rows <= 0
            or max_total_tokens <= 0
            or wait_ms < 0
        ):
            raise RendezvousError("invalid bounded rendezvous configuration")
        self.executor = executor
        self.max_rows = int(max_rows)
        self.max_total_tokens = int(max_total_tokens)
        self.wait_seconds = float(wait_ms) / 1000.0
        self._condition = Condition()
        self._queue: list[_Call[InputT, OutputT]] = []
        self._closed = False
        self.dispatched_batches = 0
        self.dispatched_rows = 0
        self._worker = Thread(target=self._run, daemon=True, name=name)
        self._worker.start()

    def submit(
        self,
        *,
        row_key: str,
        compatibility: str,
        current_tokens: int,
        value: InputT,
        timeout: float | None = None,
        cancel_event: Event | None = None,
    ) -> OutputT:
        if not row_key or not compatibility or current_tokens <= 0:
            raise RendezvousError("rendezvous submission metadata is invalid")
        if current_tokens > self.max_total_tokens:
            raise RendezvousError("submission exceeds max_total_tokens")
        if timeout is not None and timeout <= 0:
            raise RendezvousError("rendezvous timeout must be positive")
        if cancel_event is not None and cancel_event.is_set():
            raise RendezvousError("rendezvous submission cancelled")
        call = _Call(row_key, compatibility, int(current_tokens), value, Event())
        if _compute_obs.enabled():
            call.observation_links = _compute_obs.capture()
        with self._condition:
            if self._closed:
                raise RendezvousError("batch rendezvous is closed")
            if not self._worker.is_alive():
                raise RendezvousError("batch rendezvous worker is not running")
            if any(item.row_key == row_key for item in self._queue):
                raise RendezvousError("row_key is already waiting")
            self._queue.append(call)
            self._condition.notify()
        if timeout is None and cancel_event is None:
            call.done.wait()
        else:
            deadline = None if timeout is None else monotonic() + float(timeout)
            cancelled = False
            timed_out = False
            while not call.done.is_set():
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                if deadline is not None:
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        timed_out = True
                        break
                    step = (
                        min(remaining, DIFFUSION_RENDEZVOUS_CANCEL_POLL_INTERVAL_S)
                        if cancel_event is not None
                        else remaining
                    )
                else:
                    step = DIFFUSION_RENDEZVOUS_CANCEL_POLL_INTERVAL_S
                call.done.wait(step)
            if (cancelled or timed_out) and not call.done.is_set():
                with self._condition:
                    try:
                        self._queue.remove(call)
                    except ValueError:
                        pass
                if not call.done.is_set():
                    if cancelled:
                        raise RendezvousError("rendezvous submission cancelled")
                    raise TimeoutError(
                        f"rendezvous submission timed out after {timeout}s"
                    )
        if call.error is not None:
            raise call.error
        return call.output  # type: ignore[return-value]

    def _run(self) -> None:
        calls: list[_Call[InputT, OutputT]] = []
        try:
            while True:
                with self._condition:
                    while not self._queue and not self._closed:
                        self._condition.wait()
                    if self._closed and not self._queue:
                        return
                    first = self._queue.pop(0)
                    calls = [first]
                    tokens = first.current_tokens
                    deadline = monotonic() + self.wait_seconds
                    while len(calls) < self.max_rows and not self._closed:
                        selected = next(
                            (
                                (index, item)
                                for index, item in enumerate(self._queue)
                                if item.compatibility == first.compatibility
                                and tokens + item.current_tokens <= self.max_total_tokens
                            ),
                            None,
                        )
                        if selected is not None:
                            index, item = selected
                            del self._queue[index]
                            calls.append(item)
                            tokens += item.current_tokens
                            continue
                        remaining = deadline - monotonic()
                        if remaining <= 0:
                            break
                        self._condition.wait(remaining)
                try:
                    calls.sort(key=lambda item: item.row_key)
                    outputs = tuple(
                        (
                            _compute_obs.bind(
                                self.executor,
                                "diffusion/rendezvous",
                                _compute_obs.merge(
                                    item.observation_links for item in calls
                                ),
                                shared=len(calls) > 1,
                            )
                            if _compute_obs.enabled()
                            else self.executor
                        )(tuple(item.value for item in calls))
                    )
                    if len(outputs) != len(calls):
                        raise RendezvousError("batch executor output count changed")
                    for call, output in zip(calls, outputs):
                        if isinstance(output, BaseException):
                            call.error = output
                        else:
                            call.output = output
                    self.dispatched_batches += 1
                    self.dispatched_rows += len(calls)
                except BaseException as error:
                    for call in calls:
                        call.error = error
                finally:
                    # Only completion events may survive into the idle wait. Calls,
                    # executor results and selection locals can own borrowed input
                    # views; drop this worker's references before waking callers.
                    completed = tuple(row.done for row in calls)
                    calls.clear()
                    first = selected = item = call = output = outputs = None
                    for completion in completed:
                        completion.set()
        except BaseException as fatal:
            stranded: list[_Call[InputT, OutputT]] = list(calls)
            calls.clear()
            with self._condition:
                self._closed = True
                stranded.extend(self._queue)
                self._queue.clear()
                self._condition.notify_all()
            for item in stranded:
                if item.error is None:
                    item.error = fatal
                item.done.set()

    def close(self) -> None:
        queued: list[_Call[InputT, OutputT]]
        with self._condition:
            self._closed = True
            queued = list(self._queue)
            self._queue.clear()
            self._condition.notify_all()
        closed_error = RendezvousError("batch rendezvous is closed")
        for item in queued:
            if item.error is None:
                item.error = closed_error
            item.done.set()
        self._worker.join(timeout=DIFFUSION_RENDEZVOUS_CLOSE_TIMEOUT_S)


__all__ = ("BoundedBatchRendezvous", "RendezvousError")
