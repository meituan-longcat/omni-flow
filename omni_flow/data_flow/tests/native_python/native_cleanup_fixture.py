"""Bind existing native MM services for cross-extension integration tests.

This creates no cleanup callback, request index or synthetic completion proof.
The caller owns the private daemon fixture and every actual named request.
"""
import json


def native_cleanup_manager(client, native):
    from omni_flow.data_flow.client.manager import NativeDataFlowManager
    resources = client.resources(json.dumps(dict(model='cleanup-fixture', revision='v1',
        devices={'cpu': dict(weight='weights', tmp='cpu')})))
    manager = NativeDataFlowManager.__new__(NativeDataFlowManager)
    manager._native_client = client
    manager._resources = resources
    manager._cleanup_stream_binding = None
    manager._sequence_cleanup = native.NativeSequenceCleanup()
    manager._request_cleanup = native.NativeRequestCleanup(resources, manager._sequence_cleanup)
    return manager, resources
