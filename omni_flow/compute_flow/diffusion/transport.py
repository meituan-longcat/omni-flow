# SPDX-License-Identifier: Apache-2.0
"""Output handle transfer/cleanup over the bounded stream buffer."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol
from omni_flow_data_flow_v2_native import NativeResourceLedger

from .artifacts import TensorHandle
from .events import TerminalEvent
from .identity import RequestGeneration
from .runtime.output import OutputFrame, OutputStreamBuffer, PublishResult


class OutputReleaseSink(Protocol):
    def release(self, handle: TensorHandle, *, reason: str) -> None: ...


class OutputTransport:
    """Local output ownership handoff; graph delivery ACK belongs to Control Flow."""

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
        self._release_ledger = NativeResourceLedger()

    def publish(self, frame: OutputFrame, *, producer_resources=None) -> PublishResult:
        result = self.buffer.publish(frame, producer_resources=producer_resources)
        self._release_frames(result.displaced, reason=result.status.value)
        return result

    def poll(self) -> OutputFrame | None:
        return self.buffer.pop()

    def take_for_projection(self) -> OutputFrame | None:
        return self.buffer.take_for_projection()

    def flush_batch(self, batch, *, producer_resources) -> bool:
        from omni_flow_data_flow_v2_native import NativeOutputStreamError
        from .runtime.output import OutputStreamError
        try:
            complete, errors = batch.flush(
                self.buffer._native, producer_resources._native,
                self._release_ledger, self._release_sink,
            )
        except NativeOutputStreamError as error:
            raise OutputStreamError(str(error)) from error
        if errors:
            raise BaseExceptionGroup("output release failed", errors)
        return complete

    def acknowledge(self, frame_id: str) -> OutputFrame:
        return self.buffer.acknowledge(frame_id)

    def publish_terminal(self, event: TerminalEvent) -> None:
        self.buffer.publish_terminal(event)

    def expire(self, observed_ns: int) -> tuple[OutputFrame, ...]:
        expired = self.buffer.expire(observed_ns)
        self._release_frames(expired, reason="expired")
        return expired

    def disconnect(self) -> tuple[OutputFrame, ...]:
        # Failed cancellation does not certify physical completion. Retain
        # the original buffer for its owner rather than releasing in finally.
        self._abort_request(self.buffer.request_generation)
        return self.drain_outputs()

    def drain_outputs(self) -> tuple[OutputFrame, ...]:
        """Release local output ownership after the caller's physical fence."""
        disconnect = self.buffer.disconnect
        if getattr(disconnect, "__func__", None) is not OutputStreamBuffer.disconnect:
            abandoned = disconnect()
            self._release_frames(abandoned, reason="disconnected")
            return abandoned
        return tuple(self.buffer._native.disconnect_and_release(
            self._release_ledger, self._release_sink))

    def _release_frames(self, frames: tuple[OutputFrame, ...], *, reason: str) -> None:
        errors = self._release_ledger.release_output_frames(
            frames, self._release_sink, reason
        )
        if errors:
            raise BaseExceptionGroup("output release failed", errors)


__all__ = ("OutputReleaseSink", "OutputTransport")
