"""Bounded CUDA-owning worker handoff with deterministic cleanup."""

import asyncio
from queue import Empty, Full, Queue
from threading import Event, Thread


class StreamCancelled(RuntimeError):
    pass


class WorkerStream:
    """Advance and close the iterator on its owning worker thread."""

    def __init__(self, factory, *, cancelled=lambda: False, capacity=1,
                 name="model-stream", cancel_message="stream cancelled"):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("queue capacity must be positive")
        self.queue = Queue(maxsize=capacity)
        self.stop = Event()
        self.done = Event()
        self.error = None
        self.cancelled = cancelled
        self.cancel_message = cancel_message
        self.thread = Thread(target=self._run, args=(factory,), name=name)
        self.thread.start()

    def check(self):
        if self.stop.is_set() or self.cancelled():
            raise StreamCancelled(self.cancel_message)

    def _run(self, factory):
        iterator = None
        try:
            self.check()
            iterator = iter(factory(self.check))
            for value in iterator:
                while True:
                    self.check()
                    try:
                        self.queue.put(value, timeout=0.05)
                        break
                    except Full:
                        pass
        except BaseException as exc:
            self.error = exc
        finally:
            try:
                if iterator is not None and hasattr(iterator, "close"):
                    iterator.close()
            except BaseException as exc:
                self.error = self.error or exc
            self.done.set()

    def take(self):
        """Return (present, value), never StopIteration across asyncio."""
        while True:
            self.check()
            try:
                return True, self.queue.get(timeout=0.05)
            except Empty:
                if self.done.is_set():
                    if self.error is not None:
                        raise self.error
                    return False, None

    def __iter__(self):
        while True:
            present, value = self.take()
            if not present:
                return
            yield value

    def close(self, *, timeout: float | None = 30.0):
        self.stop.set()
        self.thread.join(timeout=timeout)
        if self.thread.is_alive():
            raise TimeoutError(
                f"WorkerStream thread {self.thread.name!r} did not exit within {timeout}s"
            )
        while True:
            try:
                self.queue.get_nowait()
            except Empty:
                break


async def close_worker(worker, *, timeout: float | None = 30.0):
    """Join despite cancellation before freeing the model admission slot."""
    def _close_sync():
        try:
            return worker.close(timeout=timeout)
        except TypeError:
            return worker.close()

    try:
        import omni_flow_data_flow_v2_native  # noqa: F401
        from omni_flow.compute_flow.utils.resource_program import invoke_compute_async

        coro = invoke_compute_async(_close_sync)
    except Exception:
        coro = asyncio.to_thread(_close_sync)
    task = asyncio.create_task(coro)
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    task.result()
    if cancelled:
        raise asyncio.CancelledError
