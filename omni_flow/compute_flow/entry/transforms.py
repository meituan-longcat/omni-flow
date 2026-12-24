"""Await a typed native transform through the shared owned-Future boundary."""
from omni_flow.control_flow import native
from omni_flow.utils.native_runtime.asyncio import call_native_owned


async def transform(implementation, value):
    return await call_native_owned(
        implementation.transform_async, native().NativeCompletionPort, value=value,
    )
