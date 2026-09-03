# SPDX-License-Identifier: Apache-2.0
"""Bounded deterministic rendezvous shared by local and distributed executors."""

from __future__ import annotations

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
    ) -> OutputT:
        if not row_key or not compatibility or current_tokens <= 0:
            raise RendezvousError("rendezvous submission metadata is invalid")
        if current_tokens > self.max_total_tokens:
            raise RendezvousError("submission exceeds max_total_tokens")
        call = _Call(row_key, compatibility, int(current_tokens), value, Event())
        with self._condition:
            if self._closed:
                raise RendezvousError("batch rendezvous is closed")
            if any(item.row_key == row_key for item in self._queue):
                raise RendezvousError("row_key is already waiting")
            self._queue.append(call)
            self._condition.notify()
        call.done.wait()
        if call.error is not None:
            raise call.error
        return call.output  # type: ignore[return-value]

    def _run(self) -> None:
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
                while len(calls) < self.max_rows:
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
            calls.sort(key=lambda item: item.row_key)
            try:
                outputs = tuple(self.executor(tuple(item.value for item in calls)))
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
                for call in calls:
                    call.done.set()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        self._worker.join(timeout=10)


__all__ = ("BoundedBatchRendezvous", "RendezvousError")
