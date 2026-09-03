"""Transport-neutral PCM validation and fixed-clock framing."""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass

import numpy as np


_SAMPLE_WIDTHS = {"pcm_s16le": 2, "pcm_f32le": 4}


def decode_base64_pcm(value: object, *, fmt: str) -> bytes:
    """Decode and validate one base64 PCM packet without assuming packet size."""

    if fmt not in _SAMPLE_WIDTHS:
        raise ValueError(f"unsupported PCM format {fmt!r}")
    if not isinstance(value, str):
        raise ValueError("audio must be base64 encoded PCM")
    try:
        raw = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("audio is not valid base64") from exc
    width = _SAMPLE_WIDTHS[fmt]
    if len(raw) % width:
        raise ValueError(f"{fmt} byte length must be divisible by {width}")
    if fmt == "pcm_f32le" and raw:
        samples = np.frombuffer(raw, dtype="<f4")
        if not np.isfinite(samples).all():
            raise ValueError("pcm_f32le samples must be finite")
    return raw


@dataclass(frozen=True, slots=True)
class PcmFrame:
    sequence_no: int
    data: bytes
    valid_samples: int
    padded_samples: int
    format: str
    sample_rate_hz: int

    @property
    def samples(self) -> int:
        return self.valid_samples + self.padded_samples


class PcmFrameBuffer:
    """Aggregate arbitrary PCM packets into exact model-clock frames.

    Network packet duration is deliberately unrelated to ``frame_samples``.
    A browser may currently deliver roughly 128 ms, 200 ms, or another size;
    only complete model frames are emitted.  ``flush(pad=True)`` is the sole
    operation that pads a residual tail.
    """

    def __init__(
        self,
        *,
        format: str,
        sample_rate_hz: int,
        frame_samples: int,
        max_buffered_frames: int = 8,
    ) -> None:
        if format not in _SAMPLE_WIDTHS:
            raise ValueError(f"unsupported PCM format {format!r}")
        if sample_rate_hz <= 0 or frame_samples <= 0 or max_buffered_frames <= 0:
            raise ValueError("PCM rates, frame size and buffer bound must be positive")
        self.format = format
        self.sample_rate_hz = int(sample_rate_hz)
        self.frame_samples = int(frame_samples)
        self.max_buffered_frames = int(max_buffered_frames)
        self.sample_width = _SAMPLE_WIDTHS[format]
        self.frame_bytes = self.frame_samples * self.sample_width
        self._maximum_bytes = self.frame_bytes * self.max_buffered_frames
        self._buffer = bytearray()
        self._next_sequence_no = 0

    @property
    def buffered_samples(self) -> int:
        return len(self._buffer) // self.sample_width

    @property
    def next_sequence_no(self) -> int:
        return self._next_sequence_no

    def _frame(self, data: bytes, *, valid_samples: int) -> PcmFrame:
        frame = PcmFrame(
            sequence_no=self._next_sequence_no,
            data=data,
            valid_samples=int(valid_samples),
            padded_samples=self.frame_samples - int(valid_samples),
            format=self.format,
            sample_rate_hz=self.sample_rate_hz,
        )
        self._next_sequence_no += 1
        return frame

    def append(self, raw: bytes) -> list[PcmFrame]:
        if len(raw) % self.sample_width:
            raise ValueError("PCM packet ends in a partial sample")
        if self.format == "pcm_f32le" and raw:
            samples = np.frombuffer(raw, dtype="<f4")
            if not np.isfinite(samples).all():
                raise ValueError("pcm_f32le samples must be finite")
        if len(self._buffer) + len(raw) > self._maximum_bytes:
            raise BufferError("realtime PCM buffer limit exceeded")
        self._buffer.extend(raw)
        output: list[PcmFrame] = []
        while len(self._buffer) >= self.frame_bytes:
            data = bytes(self._buffer[: self.frame_bytes])
            del self._buffer[: self.frame_bytes]
            output.append(self._frame(data, valid_samples=self.frame_samples))
        return output

    def flush(self, *, pad: bool = True) -> list[PcmFrame]:
        if not self._buffer:
            return []
        if not pad:
            self._buffer.clear()
            return []
        valid_samples = self.buffered_samples
        data = bytes(self._buffer) + bytes(self.frame_bytes - len(self._buffer))
        self._buffer.clear()
        return [self._frame(data, valid_samples=valid_samples)]

    def reset(self, *, reset_sequence: bool = True) -> None:
        self._buffer.clear()
        if reset_sequence:
            self._next_sequence_no = 0


__all__ = ["PcmFrame", "PcmFrameBuffer", "decode_base64_pcm"]
