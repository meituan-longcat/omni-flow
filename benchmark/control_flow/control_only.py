"""Benchmark-only scalar boundary; no MM client, allocation or resource RPC.

This is an explicit ablation, not a production MemoryManager replacement.
The Role still runs its normal admission, cancellation and cleanup machinery.
"""

import math
import os
from collections import Counter


class ControlOnlyMemory:
    supports_media = False
    def native_request_service(self):
        from omni_flow.control_flow import native
        factory = getattr(native(), 'benchmark_empty_service', None)
        if factory is None:
            raise RuntimeError('control-only native resource boundary requires a build with --features python,benchmark')
        if not hasattr(self, '_empty_native_service'):
            self._empty_native_service = factory()
        return self._empty_native_service

    native_control_service = native_request_service

    def native_cleanup_service(self):
        return self.native_request_service(), None

    def native_batch_resources(self):
        return None

    def __init__(self):
        self.calls = Counter()

    async def wait_disconnect_async(self):
        # The control-only boundary has no backing service to supervise.
        return False

    def get_real_tensor(self, value):
        self._validate(value)
        self.calls["identity_result"] += 1
        return value

    async def get_real_tensor_async(self, value):
        return self.get_real_tensor(value)

    async def release_tmp_cache_async(self, gc_id, session_id):
        return self.release_tmp_cache(gc_id, session_id)

    async def cancel_resource_waiters_async(self, gc_id, session_id):
        return self.cancel_resource_waiters(gc_id, session_id)

    @classmethod
    def _validate(cls, value):
        if value is None or type(value) in (str, int, bool):
            return
        if type(value) is float and math.isfinite(value):
            return
        if type(value) in (list, tuple):
            for item in value:
                cls._validate(item)
            return
        if type(value) is dict and all(type(key) is str for key in value):
            for item in value.values():
                cls._validate(item)
            return
        raise TypeError("control-only benchmark accepts inline JSON values only")

    def global_params_final_handle(self):
        self.calls["empty_startup_finalize"] += 1

    def release_tmp_cache(self, gc_id, session_id):
        # Keep the caller's control-plane completion/fence and ownership gates.
        # There are no MM resources to release in this benchmark mode.
        self.calls["empty_resource_release"] += 1
        return True

    def cancel_resource_waiters(self, gc_id, session_id):
        self.calls["empty_resource_cancel"] += 1


def configure_control_only(kwargs):
    if os.environ.get("MINIMAL_GRAPH_CONTROL_ONLY") != "1":
        return
    if kwargs.get("memory_manager") is not None:
        raise ValueError("control-only benchmark owns its resource boundary")
    # Fail instead of silently recreating a real client anywhere in this actor.
    from omni_flow.data_flow.client.manager import NativeDataFlowManager

    def forbidden_client(*args, **kwargs):
        raise AssertionError("MemoryManagerClient construction in control-only actor")

    NativeDataFlowManager.__init__ = forbidden_client
    kwargs["memory_manager"] = ControlOnlyMemory()
