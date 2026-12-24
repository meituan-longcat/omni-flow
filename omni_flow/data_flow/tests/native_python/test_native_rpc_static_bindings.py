"""Callback-free binding metadata gates; no MM/fence completion is simulated.

These use the actual native owner/endpoint/receipt, but deliberately reject
before any shutdown effect. Physical Host/TP/socket gates live separately.
"""
from types import SimpleNamespace
import time

import pytest
import test_native_client as harness
from sglang.srt.integration.rpc import RpcExecutionScope


class Bridge(SimpleNamespace):
    pass


def bound():
    native = harness.native
    assert native is not None
    callbacks = []
    bridge = Bridge()
    endpoint, replacement = native.bind_worker_shutdown(
        bridge, lambda actual: callbacks.append(actual), [], RpcExecutionScope.STAGE_LOCAL)
    queue = native.NativeRpcCompletions([0], 0)
    queue.declare_native_endpoint("endpoint", "worker.prepare_shutdown")
    return native, queue, endpoint, replacement, bridge, callbacks


def call():
    return SimpleNamespace(method="endpoint", parameters={}, rpc_correlation=b"dispatch",
        rpc_stage_local=True, rid="static-binding", http_worker_ipc=None)


def reject_without_effects(native, queue, scheduler, callbacks, hits):
    assert queue.dispatch_native(scheduler, call()) is True
    deadline = time.monotonic() + 10
    while True:
        ready = queue.ready()
        if ready:
            assert len(ready) == 1 and ready[0][2] is False
            queue.delivered(ready[0][0])
            break
        assert time.monotonic() < deadline
        time.sleep(.001)
    assert hits == [] and callbacks == []
    assert queue.retained_admission_counts() == (0, 0)
    queue.close()


@pytest.mark.parametrize("trap", ["property", "getattribute", "getattr"])
def test_startup_static_binding_never_executes_attribute_traps(trap):
    native, queue, endpoint, _, bridge, callbacks = bound()
    hits = []
    class Scheduler:
        pass
    scheduler = Scheduler()
    scheduler.endpoint = endpoint
    if trap == "property":
        def descriptor(actual):
            hits.append("property")
            return endpoint
        Scheduler.endpoint = property(descriptor)
    elif trap == "getattribute":
        def getattribute(actual, name):
            hits.append(name)
            raise AssertionError("custom getattribute executed")
        Scheduler.__getattribute__ = getattribute
    else:
        def getattr_missing(actual, name):
            hits.append(name)
            return endpoint
        Scheduler.__getattr__ = getattr_missing
    with pytest.raises(native.NativeRpcUnconfirmed):
        queue.bind_native_endpoints(scheduler, RpcExecutionScope.STAGE_LOCAL)
    assert hits == [] and callbacks == []
    assert queue.retained_admission_counts() == (0, 0)


@pytest.mark.parametrize("replacement_kind", ["whole_dict", "data_descriptor", "class", "base"])
def test_runtime_binding_replacement_is_detected_without_attribute_callbacks(replacement_kind):
    native, queue, endpoint, replacement, bridge, callbacks = bound()
    hits = []
    class Base:
        pass
    class Scheduler(Base):
        pass
    scheduler = Scheduler()
    if replacement_kind == "base":
        Base.endpoint = endpoint
    else:
        scheduler.endpoint = endpoint
    queue.bind_native_endpoints(scheduler, RpcExecutionScope.STAGE_LOCAL)
    if replacement_kind == "whole_dict":
        scheduler.__dict__ = {"endpoint": replacement}
    elif replacement_kind == "data_descriptor":
        def descriptor(actual):
            hits.append("property")
            return endpoint
        Scheduler.endpoint = property(descriptor)
    elif replacement_kind == "class":
        class Other:
            endpoint = replacement
        scheduler.__dict__ = {}
        scheduler.__class__ = Other
    else:
        class Other:
            endpoint = replacement
        Scheduler.__bases__ = (Other,)
    reject_without_effects(native, queue, scheduler, callbacks, hits)


def test_undeclared_python_function_descriptor_remains_numerical_business_boundary():
    native = harness.native
    assert native is not None
    hits = []
    class Scheduler:
        def numerical(self, **kwargs):
            hits.append("body")
    scheduler = Scheduler()
    queue = native.NativeRpcCompletions([0], 0)
    queue.bind_native_endpoints(scheduler, RpcExecutionScope.STAGE_LOCAL)
    request = call()
    request.method = "numerical"
    assert queue.dispatch_native(scheduler, request) is False
    assert hits == [] and queue.retained_admission_counts() == (0, 0)
    queue.close()


def test_undeclared_dynamic_descriptor_cannot_smuggle_a_typed_endpoint_into_fallback():
    native, _, endpoint, _, bridge, callbacks = bound()
    hits = []
    class Scheduler:
        @property
        def endpoint(self):
            hits.append("property")
            return endpoint
    queue = native.NativeRpcCompletions([0], 0)
    queue.bind_native_endpoints(Scheduler(), RpcExecutionScope.STAGE_LOCAL)
    with pytest.raises(native.NativeRpcUnconfirmed):
        queue.dispatch_native(Scheduler(), call())
    assert hits == [] and callbacks == []
    assert queue.retained_admission_counts() == (0, 0)
