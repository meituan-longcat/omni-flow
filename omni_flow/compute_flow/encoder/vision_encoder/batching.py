"""Vision-specific batching over independently prepared inputs."""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from omni_flow.control_flow.support.batching import DynamicBatchingManager

from .pipeline import (
    PreparedVisionMember,
    PreparedVisionPayload,
    VisionBatchMember,
    VisionPipeline,
)


@dataclass(frozen=True)
class VisionBatchExecution:
    output: Dict[Any, Any]
    compute_size: int
    cache_hits: int
    cache_query_ms: float
    publish_timing: Dict[str, float]


class VisionBatchExecutor:
    """Execute one prepared-ready batch, including cache ownership policy."""

    def __init__(
        self,
        pipeline: VisionPipeline,
        *,
        prepare: Callable,
        forward: Callable,
        query_cache: Callable,
        publish: Callable,
    ) -> None:
        self.pipeline = pipeline
        self.prepare_one = prepare
        self.forward_batch = forward
        self.query_cache = query_cache
        self.publish_batch = publish

    async def execute(self, dispatch_ids, metas, members) -> VisionBatchExecution:
        results = [None] * len(dispatch_ids)
        pool_backed = [False] * len(dispatch_ids)
        misses: List[int] = []
        cache_query_ms = 0.0
        for index, (meta, member) in enumerate(zip(metas, members)):
            if member.cache_key is None:
                misses.append(index)
                continue
            started = time.perf_counter()
            cached = self.query_cache(meta, member.cache_key)
            cache_query_ms += (time.perf_counter() - started) * 1000.0
            if cached is None:
                misses.append(index)
                continue
            results[index] = cached
            pool_backed[index] = True
            if isinstance(member, PreparedVisionMember):
                member.prepared.permit.release()

        if misses:
            await self._compute(members, misses, results)

        output, publish_timing = await self.pipeline.publish(
            self.publish_batch,
            dispatch_ids,
            metas,
            members,
            results,
            pool_backed,
        )
        return VisionBatchExecution(
            output=output,
            compute_size=len(misses),
            cache_hits=len(output) - len(misses),
            cache_query_ms=cache_query_ms,
            publish_timing=publish_timing,
        )

    async def _compute(self, members, compute_indices, results) -> None:
        raw_indices = [
            index
            for index in compute_indices
            if isinstance(members[index], VisionBatchMember)
        ]
        prepared = await asyncio.gather(*(
            self.pipeline.prepare(members[index], self.prepare_one)
            for index in raw_indices
        ), return_exceptions=True)
        error = next(
            (value for value in prepared if isinstance(value, BaseException)), None
        )
        if error is not None:
            for value in prepared:
                if isinstance(value, PreparedVisionMember):
                    value.prepared.permit.release()
            if isinstance(error, asyncio.CancelledError):
                raise asyncio.CancelledError(
                    "vision encoder stopped during preparation"
                )
            raise error
        for index, value in zip(raw_indices, prepared):
            if not isinstance(value, PreparedVisionMember):
                raise RuntimeError("vision prepare returned an invalid result")
            members[index] = value

        payloads: List[PreparedVisionPayload] = []
        for index in compute_indices:
            member = members[index]
            if not isinstance(member, PreparedVisionMember):
                raise RuntimeError("vision batch contains an unprepared member")
            payloads.append(member.prepared)
        computed = await self.pipeline.forward(
            payloads,
            self.forward_batch,
            lambda _error: None,
        )
        for index, result in zip(compute_indices, computed):
            results[index] = result


class VisionPipelineBatchingManager(DynamicBatchingManager):
    """Batch only inputs that have completed per-request CPU preparation.

    The generic manager remains the queueing engine, but this type gives the
    Vision pipeline its own configuration and lifecycle boundary. Raw image
    and video payloads must never enter this queue: each request is prepared
    independently first, on CPU or the configured processor device, and
    batching starts when prepared values become ready. More than one batch may
    be in flight so publishing batch N can overlap the device forward for
    batch N + 1.
    """

    def __init__(
        self,
        interface_name: str,
        forward_fn: Callable,
        *,
        max_batch_size: int,
        max_wait_ms: float,
        max_inflight_batches: int = 2,
        loop: Optional[asyncio.AbstractEventLoop] = None,
    ) -> None:
        self._vision_lifecycle_lock = threading.Lock()
        self._vision_closed = False
        super().__init__(
            interface_name=interface_name,
            forward_fn=forward_fn,
            max_batch_size=max_batch_size,
            max_wait_ms=max_wait_ms,
            max_concurrent_batches=max_inflight_batches,
            loop=loop,
        )

    def enqueue_request(
        self,
        request_key,
        meta,
        input_params,
        caller_loop,
        *,
        input_lease=None,
    ):
        if not isinstance(input_params, PreparedVisionMember):
            raise TypeError(
                "Vision batching accepts only independently prepared members"
            )
        with self._vision_lifecycle_lock:
            if self._vision_closed:
                input_params.prepared.permit.release()
                raise RuntimeError("Vision batching manager is stopped")
            return super().enqueue_request(
                request_key,
                meta,
                input_params,
                caller_loop,
                input_lease=input_lease,
            )

    def stop(self) -> None:
        with self._vision_lifecycle_lock:
            if self._vision_closed:
                return
            self._vision_closed = True
            super().stop()

    async def close(self) -> None:
        self.stop()
        await super().close()


__all__ = [
    "VisionBatchExecution",
    "VisionBatchExecutor",
    "VisionPipelineBatchingManager",
]
