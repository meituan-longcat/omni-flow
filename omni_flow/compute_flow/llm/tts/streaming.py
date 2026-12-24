"""Model-independent codec chunking for streaming TTS pipelines."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CodecFrameChunk:
    """One new-code interval ready for a downstream audio decoder."""

    codes: torch.Tensor
    is_final: bool


class CodecFrameChunker:
    """Turn arbitrary AR output batches into stable codec frame chunks.

    The first chunk may be smaller to improve time-to-first-audio.  Every
    following chunk uses ``chunk_frames`` by default. Grid alignment splits
    only the original first chunk (e.g. 8 + 17, then 25), preserving all later
    decoder windows.  One complete chunk is held until
    either another codec frame arrives or generation finishes, which lets the
    final decoder call carry ``is_final=True`` without sending an empty tensor.
    """

    def __init__(
        self, chunk_frames: int, initial_chunk_frames: int = 0, *,
        align_initial_chunk_to_grid: bool = False,
    ) -> None:
        if chunk_frames <= 0:
            raise ValueError("chunk_frames must be > 0")
        if initial_chunk_frames < 0:
            raise ValueError("initial_chunk_frames must be >= 0")
        self.chunk_frames = int(chunk_frames)
        self.initial_chunk_frames = min(int(initial_chunk_frames), self.chunk_frames)
        self._next_chunk_frames = (
            self.initial_chunk_frames
            if 0 < self.initial_chunk_frames < self.chunk_frames
            else self.chunk_frames
        )
        # Only the second chunk needs to complete the original first window.
        self._following_chunk_frames = (
            self.chunk_frames - self._next_chunk_frames
            if align_initial_chunk_to_grid and self._next_chunk_frames < self.chunk_frames
            else self.chunk_frames
        )
        self._pending: torch.Tensor | None = None
        self._ready: torch.Tensor | None = None

    @property
    def pending_frames(self) -> int:
        count = 0 if self._pending is None else int(self._pending.shape[0])
        if self._ready is not None:
            count += int(self._ready.shape[0])
        return count

    def push(
        self, codes: torch.Tensor | None = None, *, final: bool = False
    ) -> list[CodecFrameChunk]:
        outputs: list[CodecFrameChunk] = []
        incoming = self._normalize(codes)

        # A held full chunk is known to be non-final as soon as another frame
        # arrives.  This costs only one AR frame of latency, not one full chunk.
        if incoming is not None and self._ready is not None:
            outputs.append(CodecFrameChunk(self._ready, is_final=False))
            self._ready = None

        if incoming is not None:
            self._pending = (
                incoming
                if self._pending is None
                else torch.cat((self._pending, incoming), dim=0)
            )

        while (
            self._pending is not None
            and int(self._pending.shape[0]) >= self._next_chunk_frames
        ):
            size = self._next_chunk_frames
            chunk = self._pending[:size].contiguous()
            remainder = self._pending[size:]
            self._pending = remainder if remainder.numel() else None
            self._next_chunk_frames = self._following_chunk_frames
            self._following_chunk_frames = self.chunk_frames
            if self._pending is not None:
                outputs.append(CodecFrameChunk(chunk, is_final=False))
            else:
                self._ready = chunk

        if not final:
            return outputs

        if self._ready is not None:
            if self._pending is None:
                outputs.append(CodecFrameChunk(self._ready, is_final=True))
                self._ready = None
                return outputs
            outputs.append(CodecFrameChunk(self._ready, is_final=False))
            self._ready = None

        if self._pending is not None:
            outputs.append(CodecFrameChunk(self._pending.contiguous(), is_final=True))
            self._pending = None
        return outputs

    @staticmethod
    def _normalize(codes: torch.Tensor | None) -> torch.Tensor | None:
        if codes is None:
            return None
        value = torch.as_tensor(codes, dtype=torch.long).detach().cpu()
        if value.ndim == 1:
            value = value.unsqueeze(0)
        if value.ndim != 2:
            raise ValueError("codec codes must have shape [frames, codebooks]")
        return value.contiguous() if value.numel() else None


__all__ = ["CodecFrameChunk", "CodecFrameChunker"]
