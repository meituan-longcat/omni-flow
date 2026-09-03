# SPDX-License-Identifier: Apache-2.0
"""Output handle transfer/cleanup over the bounded stream buffer."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from .artifacts import TensorHandle
from .events import TerminalEvent
from .identity import RequestGeneration
from .runtime.output import OutputFrame, OutputStreamBuffer, PublishResult


class OutputReleaseSink(Protocol):
    def release(self, handle: TensorHandle, *, reason: str) -> None: ...


class OutputTransport:
    """ACK transfers handle release responsibility to the framework caller."""

    def __init__(
        self,
        buffer: OutputStreamBuffer,
        release_sink: OutputReleaseSink,
        abort_request: Callable[[RequestGeneration], None],
    ) -> None:
        if not isinstance(buffer, OutputStreamBuffer):
            raise TypeError("buffer must be OutputStreamBuffer")
        if not callable(getattr(release_sink, "release", None)):
            raise TypeError("release_sink must implement release")
        if not callable(abort_request):
            raise TypeError("abort_request must be callable")
        self.buffer = buffer
        self._release_sink = release_sink
        self._abort_request = abort_request

    def publish(self, frame: OutputFrame) -> PublishResult:
        result = self.buffer.publish(frame)
        self._release_frames(result.displaced, reason=result.status.value)
        return result

    def poll(self) -> OutputFrame | None:
        return self.buffer.pop()

    def acknowledge(self, frame_id: str) -> OutputFrame:
        return self.buffer.acknowledge(frame_id)

    def publish_terminal(self, event: TerminalEvent) -> None:
        self.buffer.publish_terminal(event)

    def expire(self, observed_ns: int) -> tuple[OutputFrame, ...]:
        expired = self.buffer.expire(observed_ns)
        self._release_frames(expired, reason="expired")
        return expired

    def disconnect(self) -> tuple[OutputFrame, ...]:
        try:
            self._abort_request(self.buffer.request_generation)
        finally:
            abandoned = self.buffer.disconnect()
            self._release_frames(abandoned, reason="disconnected")
        return abandoned

    def _release_frames(self, frames: tuple[OutputFrame, ...], *, reason: str) -> None:
        released: set[str] = set()
        for frame in frames:
            handles = list(frame.handles)
            if frame.trajectory is not None:
                handles.extend(
                    handle
                    for record in frame.trajectory.records
                    for handle in record.handles
                )
            for handle in handles:
                if handle.handle_id in released:
                    continue
                self._release_sink.release(handle, reason=reason)
                released.add(handle.handle_id)


__all__ = ("OutputReleaseSink", "OutputTransport")
