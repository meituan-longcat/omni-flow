"""Cancellation and single-owner admission for streaming model Roles."""

import asyncio
from time import monotonic_ns

from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.sdk.role import RoleImpl

from .request_cancellation import ComponentAbortRegistry


class StreamingRoleBase(RoleImpl):
    """Own request abort tokens and a single active model admission slot."""

    def _initialize_streaming(self):
        self.aborts = ComponentAbortRegistry()
        self.slots = asyncio.Semaphore(1)

    async def _cancel_stream(self, session_id, gc_id):
        self.aborts.cancel(RequestKey(str(session_id), str(gc_id)),
                           observed_ns=monotonic_ns(), detail="stream graph cancelled")

    async def _stop_backend_before_infrastructure(self):
        self.aborts.abort_all(observed_ns=monotonic_ns(), detail="stream role stopping")
        await super()._stop_backend_before_infrastructure()
