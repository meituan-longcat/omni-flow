# SPDX-License-Identifier: Apache-2.0
"""Bounded cross-request H3 denoise-step batching."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

import torch

from omni_flow.compute_flow.diffusion.runtime.packing import (
    VariableBatchLayout,
    concatenate_rows,
)

from .native import H3NativeOutput, H3PackedForwardInput


class H3BatchingError(RuntimeError):
    """Raised when bounded H3 step batching cannot preserve model semantics."""


@dataclass(slots=True)
class _PendingCall:
    packed: H3PackedForwardInput
    done: threading.Event
    output: H3NativeOutput | None = None
    error: BaseException | None = None

    @property
    def tokens(self) -> int:
        return int(
            self.packed.batch_token_count
            if self.packed.batch_token_count is not None
            else self.packed.position_ids.shape[0]
        )


class H3StepBatchingDenoiser:
    """Fuse compatible physical rows while preserving request-local loops."""

    def __init__(
        self,
        denoiser: Any,
        *,
        max_batch_rows: int,
        max_batch_total_tokens: int,
        batch_wait_ms: float,
    ) -> None:
        if not callable(denoiser):
            raise H3BatchingError("batched denoiser must be callable")
        if max_batch_rows < 2 or max_batch_total_tokens <= 0 or batch_wait_ms < 0:
            raise H3BatchingError("invalid H3 step batching limits")
        self.denoiser = denoiser
        self.max_batch_rows = int(max_batch_rows)
        self.max_batch_total_tokens = int(max_batch_total_tokens)
        self.batch_wait_seconds = float(batch_wait_ms) / 1_000.0
        self._condition = threading.Condition()
        self._execute_lock = threading.Lock()
        self._queue: list[_PendingCall] = []
        self._closed = False
        self.dispatched_batches = 0
        self.dispatched_rows = 0
        self._worker = threading.Thread(
            target=self._run,
            name="h3-step-batcher",
            daemon=True,
        )
        self._worker.start()

    @property
    def num_layers(self) -> int:
        return int(getattr(self.denoiser, "num_layers", 0))

    def prepare_text(self, value: torch.Tensor) -> torch.Tensor:
        return self._prepare("prepare_text", value)

    def prepare_rotary(self, value: torch.Tensor):
        return self._prepare("prepare_rotary", value)

    def prepare_media_conditions(self, video: torch.Tensor, audio: torch.Tensor):
        return self._prepare("prepare_media_conditions", video, audio)

    def _prepare(self, name: str, *values: torch.Tensor):
        method = getattr(self.denoiser, name, None)
        if not callable(method):
            raise H3BatchingError(f"batched denoiser has no {name}")
        with self._execute_lock:
            return method(*values)

    def __call__(self, packed: H3PackedForwardInput) -> H3NativeOutput:
        tokens = int(
            packed.batch_token_count
            if packed.batch_token_count is not None
            else packed.position_ids.shape[0]
        )
        if tokens > self.max_batch_total_tokens:
            raise H3BatchingError(
                f"H3 step has {tokens} current tokens, exceeding "
                f"max_batch_total_tokens={self.max_batch_total_tokens}"
            )
        if packed.batch_key is None:
            with self._execute_lock:
                return self.denoiser(packed)
        call = _PendingCall(packed, threading.Event())
        with self._condition:
            if self._closed:
                raise H3BatchingError("H3 step batcher is closed")
            self._queue.append(call)
            self._condition.notify()
        call.done.wait()
        if call.error is not None:
            raise call.error
        if call.output is None:
            raise H3BatchingError("H3 step batch completed without output")
        return call.output

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._queue and not self._closed:
                    self._condition.wait()
                if self._closed and not self._queue:
                    return
                first = self._queue.pop(0)
                batch = [first]
                tokens = first.tokens
                deadline = time.monotonic() + self.batch_wait_seconds
                while len(batch) < self.max_batch_rows:
                    selected = next(
                        (
                            (index, item)
                            for index, item in enumerate(self._queue)
                            if item.packed.batch_key == first.packed.batch_key
                            and tokens + item.tokens <= self.max_batch_total_tokens
                        ),
                        None,
                    )
                    if selected is not None:
                        index, item = selected
                        del self._queue[index]
                        batch.append(item)
                        tokens += item.tokens
                        continue
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or tokens >= self.max_batch_total_tokens:
                        break
                    self._condition.wait(remaining)
            self._execute(batch)

    def _execute(self, calls: list[_PendingCall]) -> None:
        try:
            row_keys = tuple(
                item.packed.batch_row_key or f"local:{index:020d}"
                for index, item in enumerate(calls)
            )
            layout = VariableBatchLayout.build(
                tuple(
                    (key, int(item.packed.position_ids.shape[0]))
                    for key, item in zip(row_keys, calls)
                )
            )
            calls = list(layout.reorder(calls, row_keys))
            packed = _merge(tuple(item.packed for item in calls), layout=layout)
            with self._execute_lock:
                output = self.denoiser(packed)
            if output.video.shape[0] != 1 or output.audio.shape[0] != 1:
                raise H3BatchingError("concatenated H3 output batch dimension changed")
            video_offset = audio_offset = 0
            for call in calls:
                video_count = int(call.packed.video.shape[1])
                audio_count = int(call.packed.audio.shape[1])
                call.output = H3NativeOutput(
                    output.video[:, video_offset : video_offset + video_count],
                    output.audio[:, audio_offset : audio_offset + audio_count],
                )
                video_offset += video_count
                audio_offset += audio_count
            if (
                video_offset != output.video.shape[1]
                or audio_offset != output.audio.shape[1]
            ):
                raise H3BatchingError("concatenated H3 output row count changed")
            self.dispatched_batches += 1
            self.dispatched_rows += len(calls)
        except BaseException as exc:
            for call in calls:
                call.error = exc
        finally:
            for call in calls:
                call.done.set()

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._condition.notify_all()
        self._worker.join(timeout=10)


def _merge(
    values: tuple[H3PackedForwardInput, ...],
    *,
    layout: VariableBatchLayout | None = None,
) -> H3PackedForwardInput:
    if not values:
        raise H3BatchingError("cannot merge an empty H3 step batch")
    first = values[0]
    if first.batch_key is None or any(
        item.batch_key != first.batch_key
        or item.cache_state is not None
        or item.metadata_prevalidated != first.metadata_prevalidated
        for item in values
    ):
        raise H3BatchingError("incompatible H3 calls reached one step batch")

    if len(values) > 1 and any(item.attention_mask is not None for item in values):
        raise H3BatchingError("variable H3 batches do not accept external masks")

    if layout is None:
        layout = VariableBatchLayout.build(
            tuple(
                (
                    item.batch_row_key or f"local:{index:020d}",
                    int(item.position_ids.shape[0]),
                )
                for index, item in enumerate(values)
            ),
            sort=False,
        )

    def rows(name: str) -> torch.Tensor:
        return concatenate_rows(tuple(getattr(item, name) for item in values))

    def optional_rows(name: str) -> torch.Tensor | None:
        items = tuple(getattr(item, name) for item in values)
        if all(item is None for item in items):
            return None
        if any(item is None for item in items):
            raise H3BatchingError(f"batched H3 {name} availability differs")
        return concatenate_rows(items)

    def shifted_indices(name: str) -> torch.Tensor:
        return layout.shift_indices(tuple(getattr(item, name) for item in values))

    # Keep each request's conditioning table intact. Value-based compaction
    # changes the time/AdaLN projection GEMM shapes and can amplify rounding
    # across denoise steps. The common layout shifts this independent index
    # domain without a GPU-dependent unique/output-size synchronization.
    timestep_layout = VariableBatchLayout.build(
        tuple((key, int(item.timestep.numel()))
              for key, item in zip(layout.row_keys, values)),
        sort=False,
    )
    timesteps = torch.cat(tuple(item.timestep for item in values))
    timestep_indices = timestep_layout.shift_indices(
        tuple(item.timestep_indices for item in values)
    )
    sequence_lengths = tuple(
        length
        for item in values
        for length in (item.sequence_lengths or (int(item.position_ids.shape[0]),))
    )
    rotary = None
    if all(item.rotary is not None for item in values):
        rotary = (
            torch.cat(tuple(item.rotary[0] for item in values)),
            torch.cat(tuple(item.rotary[1] for item in values)),
        )
    elif any(item.rotary is not None for item in values):
        raise H3BatchingError("batched H3 rotary availability differs")

    return H3PackedForwardInput(
        video=rows("video"),
        audio=rows("audio"),
        text=rows("text"),
        timestep=timesteps,
        timestep_indices=timestep_indices,
        token_tags=torch.cat(tuple(item.token_tags for item in values)),
        position_ids=torch.cat(tuple(item.position_ids for item in values)),
        video_indices=shifted_indices("video_indices"),
        audio_indices=shifted_indices("audio_indices"),
        text_indices=shifted_indices("text_indices"),
        attention_mask=first.attention_mask if len(values) == 1 else None,
        encoded_text=optional_rows("encoded_text"),
        rotary=rotary,
        # Condition projections occupy a per-request prefix within each
        # modality tensor, not one global prefix after concatenation. Recompute
        # them in fused variable-layout calls until the generic sparse-row
        # projection ABI is present.
        encoded_video_condition=(
            optional_rows("encoded_video_condition") if len(values) == 1 else None
        ),
        encoded_audio_condition=(
            optional_rows("encoded_audio_condition") if len(values) == 1 else None
        ),
        step_index=first.step_index,
        force_cache_refresh=first.force_cache_refresh,
        batch_key=None,
        batch_token_count=sum(
            int(
                item.batch_token_count
                if item.batch_token_count is not None
                else item.position_ids.shape[0]
            )
            for item in values
        ),
        metadata_prevalidated=first.metadata_prevalidated,
        sequence_lengths=sequence_lengths,
        batch_row_key="|".join(layout.row_keys),
    )


__all__ = ("H3BatchingError", "H3StepBatchingDenoiser")
