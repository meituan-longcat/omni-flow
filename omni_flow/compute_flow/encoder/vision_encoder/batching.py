"""Vision-specific batching over independently prepared inputs."""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from omni_flow.control_flow.sdk.batching import DynamicBatchingManager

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
        self.cache_publish_epoch = 0

    async def execute(
        self, dispatch_ids, metas, members, *, batch_rid=None
    ) -> VisionBatchExecution:
        results = [None] * len(dispatch_ids)
        pool_backed = [False] * len(dispatch_ids)
        misses: List[int] = []
        cache_query_ms = 0.0
        unconsumed_permits: Dict[int, Any] = {
            index: member.prepared.permit
            for index, member in enumerate(members)
            if isinstance(member, PreparedVisionMember)
        }
        try:
            query_indices = [
                index
                for index, member in enumerate(members)
                if member.cache_key is not None
                and not (
                    isinstance(member, PreparedVisionMember)
                    and member.cache_checked_epoch is not None
                    and member.cache_checked_epoch == self.cache_publish_epoch
                )
            ]
            cached_by_index: Dict[int, Any] = {}
            if len(query_indices) == 1:
                idx = query_indices[0]
                started = time.perf_counter()
                cached_by_index[idx] = await self.query_cache(metas[idx], members[idx].cache_key)
                cache_query_ms += (time.perf_counter() - started) * 1000.0
            elif query_indices:
                started = time.perf_counter()
                queried = await asyncio.gather(
                    *(
                        self.query_cache(metas[idx], members[idx].cache_key)
                        for idx in query_indices
                    ),
                    return_exceptions=True,
                )
                cache_query_ms += (time.perf_counter() - started) * 1000.0
                for item in queried:
                    if isinstance(item, BaseException):
                        raise item
                cached_by_index = dict(zip(query_indices, queried))
            for index in range(len(dispatch_ids)):
                cached = cached_by_index.get(index)
                if cached is None:
                    misses.append(index)
                    continue
                results[index] = cached
                pool_backed[index] = True
                permit = unconsumed_permits.pop(index, None)
                if permit is not None:
                    permit.release()

            if misses:
                await self._compute(
                    metas, members, misses, results, unconsumed_permits
                )
        except BaseException:
            for permit in unconsumed_permits.values():
                permit.release()
            unconsumed_permits.clear()
            raise

        publish_args = (
            dispatch_ids,
            metas,
            members,
            results,
            pool_backed,
        )
        if batch_rid is not None:
            publish_args = (*publish_args, batch_rid)
        output, publish_timing = await self.pipeline.publish(
            self.publish_batch,
            *publish_args,
        )
        return VisionBatchExecution(
            output=output,
            compute_size=len(misses),
            cache_hits=len(output) - len(misses),
            cache_query_ms=cache_query_ms,
            publish_timing=publish_timing,
        )

    async def _compute(
        self, metas, members, compute_indices, results, unconsumed_permits
    ) -> None:
        raw_indices = [
            index
            for index in compute_indices
            if isinstance(members[index], VisionBatchMember)
        ]
        prepared = (
            await asyncio.gather(*(
                self.pipeline.prepare(members[index], self.prepare_one, metas[index])
                for index in raw_indices
            ), return_exceptions=True)
            if raw_indices
            else []
        )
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
            unconsumed_permits[index] = value.prepared.permit

        payloads: List[PreparedVisionPayload] = []
        for index in compute_indices:
            member = members[index]
            if not isinstance(member, PreparedVisionMember):
                raise RuntimeError("vision batch contains an unprepared member")
            payloads.append(member.prepared)
        for index in compute_indices:
            unconsumed_permits.pop(index, None)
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
        dispatch_immediately_when_idle: bool = False,
        loop: Optional[asyncio.AbstractEventLoop] = None,
        native_resources=None,
        batch_request_arg=False,
    ) -> None:
        self._vision_lifecycle_lock = threading.Lock()
        self._vision_closed = False
        super().__init__(
            interface_name=interface_name,
            forward_fn=forward_fn,
            max_batch_size=max_batch_size,
            max_wait_ms=max_wait_ms,
            max_concurrent_batches=max_inflight_batches,
            dispatch_immediately_when_idle=dispatch_immediately_when_idle,
            loop=loop,
            native_resources=native_resources,
            batch_request_arg=batch_request_arg,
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
            try:
                return super().enqueue_request(
                    request_key,
                    meta,
                    input_params,
                    caller_loop,
                    input_lease=input_lease,
                )
            except BaseException:
                input_params.prepared.permit.release()
                raise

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
