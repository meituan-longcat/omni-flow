"""Lifecycle and ownership for the generic Vision execution pipeline."""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, List, Mapping

from omni_flow.compute_flow.utils.device import DeviceAdapter


class PreparePermit:
    """Idempotent bound on prepared values waiting for device execution."""

    def __init__(self, release: Callable[[], None]) -> None:
        self._release = release
        self._lock = threading.Lock()

    def release(self) -> None:
        with self._lock:
            release, self._release = self._release, None
        if release is not None:
            release()

    def __del__(self) -> None:
        self.release()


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


@dataclass(frozen=True)
class PreparedVisionMember:
    cache_key: str | None
    prepared: PreparedVisionPayload


class VisionPipeline:
    """Own the bounded prepare -> device -> publish execution pipeline."""

    def __init__(
        self,
        name: str,
        *,
        prepare_workers: int,
        prepare_capacity: int,
        device_adapter: DeviceAdapter | None = None,
    ) -> None:
        self.prepare_slots = threading.BoundedSemaphore(prepare_capacity)
        self.stopping = threading.Event()
        self.active_tasks: set[asyncio.Task] = set()
        self.prepare_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=prepare_workers,
            thread_name_prefix=f"{name}-vision-prepare",
        )
        self.forward_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f"{name}-vision-forward"
        )
        self.publish_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f"{name}-vision-publish"
        )
        self.device_adapter = device_adapter

    async def prepare(
        self,
        member: VisionBatchMember,
        prepare_fn: Callable[[Any, Mapping[str, Any]], Any],
    ) -> PreparedVisionMember:
        """Prepare one request and retain bounded ownership until device use."""

        while not self.prepare_slots.acquire(blocking=False):
            if self.stopping.is_set():
                raise asyncio.CancelledError("vision encoder is stopping")
            await asyncio.sleep(0.001)
        permit = PreparePermit(self.prepare_slots.release)
        if self.stopping.is_set():
            permit.release()
            raise asyncio.CancelledError("vision encoder is stopping")

        def run() -> PreparedVisionPayload:
            if self.device_adapter is not None:
                self.device_adapter.activate()
            execution_started = time.perf_counter()
            value = prepare_fn(member.payload, member.options)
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
            future = self.prepare_executor.submit(run)
        except BaseException:
            permit.release()
            raise
        try:
            prepared = await asyncio.wrap_future(future)
        except asyncio.CancelledError:
            if future.cancel():
                permit.release()
            else:
                future.add_done_callback(lambda _completed: permit.release())
            raise
        except BaseException:
            permit.release()
            raise
        if self.stopping.is_set():
            permit.release()
            raise asyncio.CancelledError("vision encoder stopped during preparation")
        return PreparedVisionMember(
            cache_key=member.cache_key,
            prepared=prepared,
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

        future = asyncio.get_running_loop().run_in_executor(
            self.forward_executor, run
        )
        release_now = True
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            release_now = False

            def finish_after_cancel(_future) -> None:
                for item in prepared:
                    item.permit.release()
                fail(asyncio.CancelledError("vision device batch was cancelled"))

            future.add_done_callback(finish_after_cancel)
            raise
        except BaseException as exc:
            fail(exc)
            raise
        finally:
            if release_now:
                for item in prepared:
                    item.permit.release()

    async def publish(self, publish_fn: Callable, *args) -> Any:
        """Publish one completed batch without occupying the device owner."""

        future = asyncio.get_running_loop().run_in_executor(
            self.publish_executor, publish_fn, *args
        )
        return await asyncio.shield(future)

    def begin_stop(self) -> None:
        self.stopping.set()
        self.prepare_executor.shutdown(wait=False, cancel_futures=True)

    async def drain(self) -> None:
        current = asyncio.current_task()
        active = [
            task for task in tuple(self.active_tasks)
            if task is not current and not task.done()
        ]
        if active:
            await asyncio.gather(*active, return_exceptions=True)
        await asyncio.gather(*(
            asyncio.to_thread(
                executor.shutdown, wait=True, cancel_futures=True
            )
            for executor in (
                self.prepare_executor,
                self.forward_executor,
                self.publish_executor,
            )
        ))

    def shutdown(self) -> None:
        self.forward_executor.shutdown(wait=False, cancel_futures=True)
        self.publish_executor.shutdown(wait=False, cancel_futures=True)
