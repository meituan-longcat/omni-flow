"""Lifecycle and ownership for the generic Vision execution pipeline."""

from __future__ import annotations

from omni_flow.control_flow.sdk import compute_observability as _compute_obs

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Callable, List, Mapping, Protocol

from omni_flow.compute_flow.utils.device import DeviceAdapter


# Permits and capacity waits are owned by the original Rust semaphore.
from omni_flow.compute_flow.utils.compute_executor import ComputeExecutor, ComputeCapacity
class PreparePermit(Protocol):
    def release(self) -> None: ...


@dataclass(frozen=True)
class PreparedVisionPayload:
    value: Any
    execution_ms: float
    permit: PreparePermit
    ready_event: Any | None = None


@dataclass(frozen=True)
class VisionBatchMember:
    payload: Any
    options: Mapping[str, Any]
    cache_key: str | None
    cache_checked_epoch: int | None = None


@dataclass(frozen=True)
class PreparedVisionMember:
    cache_key: str | None
    prepared: PreparedVisionPayload
    cache_checked_epoch: int | None = None


class VisionPipeline:
    """Own the bounded prepare -> device -> publish execution pipeline."""

    def __init__(
        self,
        name: str,
        *,
        prepare_workers: int,
        prepare_capacity: int,
        device_adapter: DeviceAdapter | None = None,
        payload_adapter: Callable | None = None,
        compute_device_adapter: DeviceAdapter | None = None,
    ) -> None:
        self.capacity = ComputeCapacity(prepare_capacity)
        self.stopping = self.capacity
        self.prepare_executor = ComputeExecutor(prepare_workers, device_adapter=device_adapter)
        self.forward_executor = ComputeExecutor(1, device_adapter=compute_device_adapter or device_adapter)
        self.device_adapter = device_adapter
        self.payload_adapter = payload_adapter

    async def prepare(
        self,
        member: VisionBatchMember,
        prepare_fn: Callable[[Any, Mapping[str, Any]], Any],
        request_context=None,
    ) -> PreparedVisionMember:
        """Prepare one request and retain bounded ownership until device use."""

        permit = await self.capacity.acquire()
        if self.stopping.is_set():
            permit.release()
            raise asyncio.CancelledError("vision encoder is stopping")

        try:
            payload = member.payload
            if self.payload_adapter is not None:
                payload = await self.payload_adapter(payload, request_context)
            if self.stopping.is_set():
                raise asyncio.CancelledError("vision encoder stopped during media read")
        except BaseException:
            permit.release()
            raise

        def run() -> PreparedVisionPayload:
            if self.device_adapter is not None:
                self.device_adapter.activate()
            execution_started = time.perf_counter()
            value = prepare_fn(payload, member.options)
            return PreparedVisionPayload(
                value=value,
                execution_ms=(time.perf_counter() - execution_started) * 1000.0,
                permit=permit,
                ready_event=(
                    self.device_adapter.record_event()
                    if self.device_adapter is not None
                    else None
                ),
            )

        try:
            prepared = await self.prepare_executor.call(
                _compute_obs.bind(run, "vision_encoder/prepare") if _compute_obs.enabled() else run)
        except BaseException:
            permit.release()
            raise
        if self.stopping.is_set():
            permit.release()
            raise asyncio.CancelledError("vision encoder stopped during preparation")
        return PreparedVisionMember(
            cache_key=member.cache_key,
            prepared=prepared,
            cache_checked_epoch=getattr(member, "cache_checked_epoch", None),
        )

    async def wrap_cached_prepared(
        self,
        member: VisionBatchMember,
        value: Any,
        *,
        ready_event: Any | None = None,
    ) -> PreparedVisionMember:
        """Wrap an L1-cached prepared payload with a bounded capacity permit."""

        permit = await self.capacity.acquire()
        if self.stopping.is_set():
            permit.release()
            raise asyncio.CancelledError("vision encoder is stopping")
        return PreparedVisionMember(
            cache_key=member.cache_key,
            prepared=PreparedVisionPayload(
                value=value,
                execution_ms=0.0,
                permit=permit,
                ready_event=ready_event,
            ),
            cache_checked_epoch=getattr(member, "cache_checked_epoch", None),
        )

    async def forward(
        self,
        prepared: List[PreparedVisionPayload],
        forward_fn: Callable[[List[PreparedVisionPayload]], Any],
        fail: Callable[[BaseException], None],
    ) -> Any:
        """Run one single-owner device batch with cancellation-safe permits."""

        def run() -> Any:
            if self.device_adapter is not None:
                self.device_adapter.activate()
                for item in prepared:
                    self.device_adapter.wait_event(item.ready_event)
            return forward_fn(prepared)

        try:
            if self.stopping.is_set():
                raise asyncio.CancelledError("vision encoder is stopping")
            future = self.forward_executor.call(
                _compute_obs.bind(run, "vision_encoder/forward") if _compute_obs.enabled() else run)
        except BaseException as error:
            for item in prepared:
                item.permit.release()
            if self.stopping.is_set() and isinstance(error, RuntimeError):
                raise asyncio.CancelledError("vision encoder is stopping") from None
            raise
        try:
            return await future
        except BaseException as exc:
            fail(exc)
            raise
        finally:
            for item in prepared:
                item.permit.release()

    async def publish(self, publish_fn: Callable, *args) -> Any:
        """Publish one completed batch without occupying the device owner."""

        import inspect
        if self.stopping.is_set():
            raise asyncio.CancelledError("vision encoder is stopping")
        if inspect.iscoroutinefunction(publish_fn):
            return await publish_fn(*args)
        raise TypeError("vision publish must implement the async resource interface")
