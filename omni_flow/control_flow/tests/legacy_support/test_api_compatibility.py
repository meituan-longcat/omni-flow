"""Executable public API contract for the one-shot control_flow cut-over."""

import inspect

from omni_flow.control_flow import function_tracing
from omni_flow.control_flow.discovery import (
    BroadcastLoadBalanceStrategy,
    KeyedLoadBalanceStrategy,
    RoundRobinLoadBalanceStrategy,
    ServiceRegistry,
)
from omni_flow.control_flow.graph.graph_define import (
    BatchingStrategy,
    BroadcastLoadBalance,
    GlobalParameters,
    GlobalParametersRef,
    Graph,
    KeyedLoadBalance,
    LoadBalance,
    Placeholder,
    Role,
    RoleRef,
    RoundRobinLoadBalance,
    SessionLoadBalance,
)
from omni_flow.control_flow.protocol import RequestKey
from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.control_flow.roles import (
    GraphCallHandle,
    GraphCallResult,
    RequestMeta,
    RoleImpl,
)
from omni_flow.control_flow.support import (
    ContinueBatchingManager,
    DynamicBatchingManager,
    NoBatchingManager,
    RequestCountLimiter,
    SessionLockManager,
)
from omni_flow.control_flow import timeline


def _parameter_names(callable_object):
    return tuple(inspect.signature(callable_object).parameters)


def _assert_legacy_parameters(callable_object, expected):
    actual = _parameter_names(callable_object)
    missing = [name for name in expected if name not in actual]
    assert not missing, f"{callable_object!r} lost parameters {missing}; actual={actual}"
    positions = [actual.index(name) for name in expected]
    assert positions == sorted(positions), (
        f"{callable_object!r} reordered legacy parameters: expected={expected}, actual={actual}"
    )


def test_dsl_and_load_balance_public_symbols_are_behavioral():
    assert isinstance(RoundRobinLoadBalance(), LoadBalance)
    assert isinstance(BroadcastLoadBalance(), LoadBalance)
    keyed = KeyedLoadBalance("req.meta.tenant", keep_sequential_order=True)
    assert keyed.route_key == "req.meta.tenant"
    assert keyed.keep_sequential_order is True
    assert SessionLoadBalance().keep_sequential_order is True
    assert {item.name for item in BatchingStrategy} == {
        "NoBatching", "DynamicBatching", "ContinueBatching"
    }
    for symbol in (
        Graph, Role, RoleRef, GlobalParameters, GlobalParametersRef, Placeholder,
    ):
        assert inspect.isclass(symbol)


def test_discovery_constructor_and_route_contract():
    _assert_legacy_parameters(
        ServiceRegistry,
        ("role_name", "ip", "port", "dp_size", "heartbeat_interval"),
    )
    _assert_legacy_parameters(
        ServiceRegistry.get_route_path,
        ("self", "session_id", "role_interface_strategy_and_count_map"),
    )
    _assert_legacy_parameters(
        ServiceRegistry.batch_get_mm_info, ("self", "ip_port_list")
    )
    for strategy in (
        RoundRobinLoadBalanceStrategy,
        BroadcastLoadBalanceStrategy,
        KeyedLoadBalanceStrategy,
    ):
        assert callable(strategy.balance)
        assert callable(strategy.update_role)


def test_role_entry_and_result_signatures_retain_legacy_callers():
    _assert_legacy_parameters(
        RoleImpl,
        (
            "name", "graph_path", "config", "global_config", "resource_config",
            "redis_host", "redis_port", "redis_db", "redis_password", "dp_size",
            "only_master_serve", "only_master_server", "server_port",
            "server_register_query_interval", "master_addr", "master_port",
            "node_rank", "node_world_size", "node_num_accelerators",
        ),
    )
    _assert_legacy_parameters(
        RoleImpl.graph_call_with_cancel,
        (
            "self", "name", "session_id", "input_params", "on_result", "meta",
            "user_meta", "timeout", "transport", "on_cancel", "cancel_pre_call",
        ),
    )
    _assert_legacy_parameters(
        EntryImpl,
        ("graph_path", "config", "outer_http_host", "outer_http_port"),
    )
    _assert_legacy_parameters(
        EntryImpl.wrap_on_result_split, ("self", "callback")
    )

    meta = RequestMeta(session_id="session", gc_id="gc", meta={"trace": "t"})
    assert meta.request_key == RequestKey("session", "gc")
    assert meta.to_dict()["gc_id"] == "gc"
    released = []
    result = GraphCallResult(True, "session", "gc", resource_free_fn=released.append)
    result.release()
    result.release()
    assert released == [result]
    assert hasattr(GraphCallHandle, "cancel") and hasattr(GraphCallHandle, "wait")


def test_support_and_observability_contracts_are_callable_and_scoped():
    _assert_legacy_parameters(
        DynamicBatchingManager,
        ("interface_name", "forward_fn", "max_batch_size", "max_wait_ms"),
    )
    _assert_legacy_parameters(
        DynamicBatchingManager.enqueue,
        ("self", "gc_id", "session_id", "meta", "input_params", "caller_loop"),
    )
    assert callable(NoBatchingManager.execute)
    assert callable(ContinueBatchingManager.iterate)
    assert callable(SessionLockManager.get_session_lock)
    assert callable(RequestCountLimiter.try_acquire)
    for function in (
        timeline.record,
        timeline.record_value,
        timeline.get_local_report,
        function_tracing.start,
        function_tracing.stop,
        function_tracing.bind_context,
        function_tracing.record_flow,
    ):
        assert callable(function)
