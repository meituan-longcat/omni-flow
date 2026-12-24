"""Thin numerical-call adaptation over Rust owned compute tickets."""
from omni_flow.utils.native_runtime.asyncio import call_native_owned


class ComputeExecutor:
    def __init__(self, max_workers, *, device_adapter=None):
        import omni_flow_data_flow_v2_native as native
        self.device_adapter = device_adapter
        self.native = native.NativeComputeExecutor(max_workers)
        self._port_factory = native.NativeCompletionPort

    async def call(self, callback, *args):
        from .resource_program import bind_compute_context
        if self.device_adapter is not None:
            callback, args = _execute_numerical, (self.device_adapter, callback, args)
        callback, args = bind_compute_context(callback, args)
        ticket = self.native.submit(callback, args)
        try:
            await call_native_owned(ticket.wait_async, self._port_factory,
                                    on_cancel=ticket.cancel)
            return ticket.take_result()
        except BaseException:
            if ticket.done():
                ticket.discard_result()
            raise
        finally:
            ticket = callback = args = None

    def seal(self):
        self.native.seal()

    async def close(self):
        await call_native_owned(self.native.close_async, self._port_factory)


class ComputeCapacity:
    def __init__(self, capacity):
        import omni_flow_data_flow_v2_native as native
        self.native = native.NativeComputeCapacity(capacity)
        self._port_factory = native.NativeCompletionPort

    async def acquire(self):
        from omni_flow.utils.native_runtime.asyncio import call_native
        return await call_native(self.native.acquire_async, self._port_factory)

    def is_set(self):
        return self.native.is_closed()

    def set(self):
        self.native.close()


def _execute_numerical(adapter, callback, args):
    from omni_flow.utils.native_runtime.errors import EngineTerminalUnconfirmed
    adapter.activate()
    result = None
    try:
        result = callback(*args)
        return result
    finally:
        try:
            adapter.synchronize_current_stream()
        except BaseException as cause:
            error = EngineTerminalUnconfirmed("numerical stream completion is unconfirmed")
            error.retained_numerical_result = result
            raise error from cause
