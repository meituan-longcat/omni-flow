"""Scratch leases shared by the selected Data Flow backend.

Prepared references and physical lease cleanup belong to the native provider.
This adapter supplies business callback arguments.
"""
from omni_flow.utils.native_runtime.calls import adapter_call, run_async, paired_business_call

from omni_flow.data_flow.client.protocol.sequence import PrepareRequest, SequenceIO
from omni_flow.utils.native_runtime.asyncio import call_native
from .forward import NativeForwardAccess
from . import forward as forward_access


class NativeDiffusionScratch:
    def __init__(self, manager):
        self.manager = manager
        self.io = SequenceIO(manager.sequence_provider)
        self._parent = None

    def bind_parent(self, request, session):
        self.manager.resolve_request(request, session)
        self._parent = (str(request), session)

    async def allocate_async(self, name, intent, *, req_id, session_id, blocking=True):
        return await run_async(self._allocate_steps(name, intent, req_id=req_id, session_id=session_id, blocking=blocking), self.io._native_bridge)

    def _allocate_steps(self, name, intent, *, req_id, session_id, blocking):
        del blocking  # The selected MM owns capacity waits and cancellation.
        key = (str(req_id), session_id)
        request, parent_session = self._parent or key
        prepared = yield adapter_call(self.io, "prepare", PrepareRequest(session_id=parent_session,
            request_id=request, purpose="diffusion", history=False, kv=True,
            binding=name, allocation_intent=intent,
            metadata={"allocation_label": key[0]}))
        self.io.provider._state.remember_prepared((request, parent_session), key, prepared)
        yield adapter_call(self.io.provider, "wait_ready", prepared)
        return prepared.assignment

    async def release_async(self, req_id, session_id):
        return await call_native(self.io.provider._state.release_prepared_async,
            self.io._native_bridge.NativeCompletionPort, group=(str(req_id), session_id))

    async def forward_async(self, refs, callback, **kwargs):
        return await run_async(self._forward_steps(refs, callback, **kwargs), self.io._native_bridge)

    def _forward_steps(self, refs, callback, **kwargs):
        specs = self.io.provider._state.prepared_forward_specs(
            [(str(request), session) for request, session in refs])
        authorities = yield adapter_call(forward_access, "prepare_forward_accesses", self.manager,
            specs, device="cpu", remote=True)
        NativeForwardAccess._check_errors([value for value in authorities if isinstance(value, BaseException)])
        capabilities = [cap for authority in authorities for cap in authority.capabilities]
        result = yield paired_business_call(callback, native_kv_capabilities=capabilities,
            native_tensor_context=(self.manager, capabilities[0]["request"]), **kwargs)
        for authority in authorities:
            yield adapter_call(authority, "finish_private")
        return result


def scratch(manager):
    # The manager is process-local; this stores leases, not names or a second
    # request authority. Framework construction occurs before concurrent use.
    value = getattr(manager, "_native_diffusion_scratch", None)
    if value is None:
        value = NativeDiffusionScratch(manager)
        manager._native_diffusion_scratch = value
    return value


class NativeScratchBackbone:
    def __init__(self, backbone, resources, refs):
        self._backbone, self._resources, self._refs = backbone, resources, refs

    def __getattr__(self, name):
        return getattr(self._backbone, name)

    async def forward_async(self, **kwargs):
        return await self._resources.forward_async(self._refs(), self._backbone.forward, **kwargs)
