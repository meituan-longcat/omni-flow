import asyncio

import pytest

from omni_flow.control_flow.protocol import RequestKey
from omni_flow.control_flow.support.request_limit import RequestCountLimiter
from omni_flow.control_flow_rust.sdk.backpressure import BackpressureConfig, ResourceBusy
from omni_flow.control_flow_rust import native

resolve_running_limit = native().role_running_limit


def test_request_limit_counts_gcs_and_stale_leases_cannot_release_new_owner():
    limiter = RequestCountLimiter(1, count_sessions=False)
    first = RequestKey("same-session", "first")
    second = RequestKey("same-session", "second")
    lease = limiter.try_acquire(first)
    assert limiter.try_acquire(first) is lease
    assert limiter.try_acquire(second) is None
    limiter.release(first)
    replacement = limiter.try_acquire(first)
    lease.release()
    assert limiter.contains(first)
    replacement.release()
    assert limiter.try_acquire(second) is not None


def test_replica_budget_is_not_multiplied_by_tp_or_dp():
    config = {"llm": {"backend_params": {"max_running_requests": 16,
                                       "tensor_parallel_size": 8, "data_parallel_size": 2}}}
    resources = {"resource_groups": [{"roles": [
        {"name": "llm", "resource": {"replicas": 2}},
        {"name": "encoder", "resource": {"replicas": 4}},
    ]}]}
    assert resolve_running_limit("llm", config["llm"], config, resources) == 16
    assert resolve_running_limit("encoder", {}, config, resources) == 8
    assert resolve_running_limit("entry", {}, config, resources) == 32
    assert resolve_running_limit("encoder", {"max_running_requests": 3}, config, resources) == 3


def test_replica_budget_resolves_inherited_backends_and_deployed_groups():
    config = {
        "template": {"backend_params": {"max_running_requests": 17}},
        "prefill": {"__extends__": "template"},
        "decode": {"__extends__": "prefill"},
    }
    resources = {"resources": {"resource_groups": [
        {"min_group_count": 2, "roles": [
            {"name": "prefill", "resource": {"replicas": 3}},
            {"name": "decode", "resource": {"replicas": 2}},
            {"name": "encoder", "resource": {"replicas": 3}},
        ]},
        {"roles": [{"name": "encoder", "resource": {"replicas": 1}}]},
    ]}}
    # min(17 * 6, 17 * 4) / 7, rounded up. Undeployed template is excluded.
    assert resolve_running_limit("encoder", {}, config, resources) == 10
    assert resolve_running_limit("entry", {}, config, resources) == 68


def test_running_budget_accepts_environment_substituted_decimal_values():
    from omni_flow.utils.config_utils import replace_yaml_with_envs
    config = replace_yaml_with_envs(data={
        "entry": {"max_running_requests": "${ENTRY_LIMIT}"},
        "llm": {"backend_params": {"max_running_requests": "${LLM_LIMIT}"}},
    }, extra_env={"ENTRY_LIMIT": "32", "LLM_LIMIT": "24"})
    resources = {"resource_groups": [{"roles": [
        {"name": "llm", "resource": {"replicas": 2}},
        {"name": "encoder", "resource": {"replicas": 3}},
    ]}]}
    assert resolve_running_limit("entry", config["entry"], config, resources) == 32
    assert resolve_running_limit("llm", config["llm"], config, resources) == 24
    assert resolve_running_limit("encoder", {}, config, resources) == 16


@pytest.mark.parametrize("value", [True, False, 0, -1, 1.5, "0", "-1", "1.5", "${MISSING}"])
def test_running_budget_rejects_invalid_explicit_values(value):
    with pytest.raises(ValueError, match="positive integer"):
        resolve_running_limit("entry", {"max_running_requests": value}, {}, {})


@pytest.mark.parametrize('status', ['CANCELLED', 'FAILED'])
def test_terminal_signal_wakes_long_transport_retry(status):
    from omni_flow.control_flow.transport import InMemoryTransport, HandlerSet
    from omni_flow.control_flow.protocol import TerminalStatus
    from omni_flow.control_flow.tests.test_transport_zmq import data

    async def run():
        transport = InMemoryTransport()
        transport.backpressure = BackpressureConfig(poll_interval_ms=60000)
        event = data()
        transport.bind_graph(event.request, 'graph')
        entered = asyncio.Event()
        calls = []
        def busy(_):
            calls.append(1)
            entered.set()
            raise ResourceBusy('role_busy')
        transport.register_handlers(event.request, 'B', HandlerSet(on_data=busy))
        sending = asyncio.create_task(transport.send_data(event, target_node='B'))
        await entered.wait()
        transport.mark_terminal_status(event.request, getattr(TerminalStatus, status))
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(sending, 0.5)
        assert calls == [1]
        assert not transport.handlers.capacity_waiters._waiters

    asyncio.run(run())


def test_fanout_delivery_error_stops_sibling_retry_before_drain():
    from omni_flow.control_flow.tests.test_delivery_admission_remote import _engines
    from omni_flow.control_flow.tests.test_execution_engine import ROOT, dep, iface, make_plan, n
    from omni_flow.control_flow.protocol import ResultKind

    async def run():
        plan = make_plan(
            iface('source', [dep(ROOT, 'request', 'request')]),
            iface('busy', [dep(n('source'), 'value', 'value')]),
            iface('broken', [dep(n('source'), 'value', 'value')]),
        )
        async def source(_):
            yield {'value': 1}
        origin, remote, network = _engines(plan, {
            n('source'): source, n('busy'): lambda _: None, n('broken'): lambda _: None,
        })
        attempts = []
        def admit(request, node, graph):
            if node == n('busy'):
                attempts.append(node)
                raise ResourceBusy('role_busy')
            if node == n('broken'):
                raise ValueError('injected delivery admission failure')
        remote.transport.handlers.admit_data = admit
        remote.transport.backpressure = BackpressureConfig(poll_interval_ms=60000)
        try:
            handle = await origin.start_graph_call(RequestKey('fanout', 'failed'), ROOT, {'request': 1})
            results = await asyncio.wait_for(handle.wait(), 2)
            assert attempts == [n('busy')]
            assert results[-1].kind is ResultKind.ERROR
            assert 'injected delivery admission failure' in str(results[-1].data)
            assert not remote.transport.handlers.capacity_waiters._waiters
        finally:
            await origin.close()
            await remote.close()
    asyncio.run(asyncio.wait_for(run(), 5))


def test_release_bookkeeping_failure_completes_flight_and_can_retry():
    # A successful MM release must not strand its receipt if local bookkeeping
    # raises: every waiter sees the error, then the canonical path can retry.
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from omni_flow.control_flow.roles.role import RoleImpl, _RequestResourceReleaseGate

    role = object.__new__(RoleImpl)
    role.name = "release-failure-test"
    role._active_lock = threading.RLock()
    role._request_resource_release_flights = {}
    role._request_resource_holds = {}
    role._held_resource_releases = {}
    role._physical_resource_release_flights = {}
    role._request_resource_release_executor = ThreadPoolExecutor(max_workers=1)
    calls = []
    role._perform_request_resource_release = calls.append
    error = RuntimeError("limiter bookkeeping failed")
    def fail(_request):
        raise error
    role.running_limiter = SimpleNamespace(release=fail)
    request = RequestKey("release-failure", "gc")
    gate = _RequestResourceReleaseGate(request)
    try:
        flight, owner = role._claim_request_resource_release(gate, new_idle_epoch=True)
        assert owner
        duplicate, duplicate_owner = role._claim_request_resource_release(gate, new_idle_epoch=False)
        assert duplicate is flight and not duplicate_owner
        role._schedule_request_resource_release(gate, flight)
        with pytest.raises(RuntimeError, match="limiter bookkeeping failed") as caught:
            flight.result(timeout=2)
        assert caught.value is error
        assert duplicate.exception(timeout=0) is error
        assert request not in role._physical_resource_release_flights
        role.running_limiter = RequestCountLimiter(1, count_sessions=False)
        role.running_limiter.try_acquire(request)
        retry, owner = role._claim_request_resource_release(gate, new_idle_epoch=False)
        assert owner and retry is not flight
        role._schedule_request_resource_release(gate, retry)
        assert retry.result(timeout=2) is None
        assert not role.running_limiter.contains(request)
        assert calls == [request, request]
    finally:
        role._request_resource_release_executor.shutdown(wait=True)
