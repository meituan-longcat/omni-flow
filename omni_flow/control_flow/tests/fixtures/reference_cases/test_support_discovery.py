from unittest.mock import MagicMock

import pytest

from omni_flow.control_flow.discovery.load_balance_strategy import (
    BroadcastLoadBalanceStrategy,
    RoundRobinLoadBalanceStrategy,
)
from omni_flow.control_flow.discovery.register import (
    ServiceRegistry,
    _decode_elem,
    _encode_elem,
    _resolve_route_key,
)
from omni_flow.control_flow.discovery.utils import RoleMeta, RoleRouteCandidate
from omni_flow.control_flow.graph.graph_define import RoundRobinLoadBalance
from omni_flow.control_flow.protocol.ids import RequestKey


def _role(
    ip: str, port: int, dp_size: int, ipc: str = "", boot_id: str = ""
) -> RoleMeta:
    return RoleMeta(
        name="worker",
        ip=ip,
        port=port,
        instance_id=f"{ip}:{port}",
        dp_size=dp_size,
        ipc_path=ipc or None,
        heartbeat_ts=10.0,
        boot_id=boot_id,
    )


def test_round_robin_preserves_slot_order_and_topology_cursor():
    redis = MagicMock()
    roles = {
        "b": _role("10.0.0.2", 2, 1),
        "a": _role("10.0.0.1", 1, 2, "/tmp/a.sock"),
    }
    strategy = RoundRobinLoadBalanceStrategy(roles, redis)
    assert strategy.balance("ignored", 4) == [
        ("10.0.0.1", 1, 0, "/tmp/a.sock"),
        ("10.0.0.1", 1, 1, "/tmp/a.sock"),
        ("10.0.0.2", 2, 0, None),
        ("10.0.0.1", 1, 0, "/tmp/a.sock"),
    ]
    strategy.update_role({"b": roles["b"]})
    assert strategy.balance("ignored", 2) == [
        ("10.0.0.2", 2, 0, None),
        ("10.0.0.2", 2, 0, None),
    ]


def test_broadcast_filters_non_serving_replicas():
    strategy = BroadcastLoadBalanceStrategy(
        {"live": _role("a", 1, 2), "compute": _role("b", 2, 0)},
        MagicMock(),
    )
    assert strategy.balance("ignored", 99) == [("a", 1, -1, None)]


def test_route_key_supports_gc_id():
    request = {
        "session_id": "s",
        "gc_id": "g",
        "meta": {"tenant": "t1"},
    }
    assert _resolve_route_key("req.gc_id", request, "fallback") == "g"
    assert _resolve_route_key("req.meta.tenant", request, "fallback") == "t1"
    assert _resolve_route_key("req.missing", request, "fallback") == "fallback"


def test_service_registry_route_accepts_request_key_without_old_runtime():
    registry = object.__new__(ServiceRegistry)
    registry._redis = MagicMock()
    registry._lb_lock = __import__("threading").RLock()
    registry._lb_strategies = {}
    registry._lb_replicas_hash = {}
    registry.get_roles_by_name = MagicMock(
        return_value={"one": _role("127.0.0.1", 9000, 1)}
    )

    result = registry.get_route_path(
        "session-a",
        {"worker": {"generate": (RoundRobinLoadBalance(), 1)}},
        request_key=RequestKey("session-a", "gc-2"),
    )
    assert result == {
        "worker": {"generate": [("127.0.0.1", 9000, 0, None)]}
    }

    with pytest.raises(ValueError, match="does not match"):
        registry.get_route_path(
            "other",
            {"worker": {"generate": (RoundRobinLoadBalance(), 1)}},
            request_key=RequestKey("session-a", "gc-2"),
        )


def test_service_registry_route_candidates_preserve_each_replica_incarnation():
    registry = object.__new__(ServiceRegistry)
    registry._redis = MagicMock()
    registry._lb_lock = __import__("threading").RLock()
    registry._lb_strategies = {}
    registry._lb_replicas_hash = {}
    replicas = {
        "127.0.0.1:9000": _role(
            "127.0.0.1", 9000, 1, "/tmp/worker-1.ipc", "boot-1"
        ),
        "127.0.0.2:9000": _role(
            "127.0.0.2", 9000, 1, "/tmp/worker-2.ipc", "boot-2"
        ),
    }
    registry._load_role_from_redis = MagicMock(return_value=replicas)

    result = registry.get_route_candidates(
        "session-a",
        {"worker": {"generate": (RoundRobinLoadBalance(), 2)}},
        request_key=RequestKey("session-a", "gc-2"),
    )

    assert result == {"worker": {"generate": [
        RoleRouteCandidate(
            role="worker", instance_id="127.0.0.1:9000", boot_id="boot-1",
            ip="127.0.0.1", port=9000, dp_idx=0,
            ipc_path="/tmp/worker-1.ipc",
        ),
        RoleRouteCandidate(
            role="worker", instance_id="127.0.0.2:9000", boot_id="boot-2",
            ip="127.0.0.2", port=9000, dp_idx=0,
            ipc_path="/tmp/worker-2.ipc",
        ),
    ]}}
    registry._load_role_from_redis.assert_called_once_with("worker")


@pytest.mark.parametrize("value", [0, -1, 2**63 - 1, 1.25, "hello", True])
def test_registry_list_codec_round_trips(value):
    encoded = _encode_elem(value)
    expected_type = str if isinstance(value, bool) else type(value)
    decoded = _decode_elem(encoded, expected_type)
    assert decoded == (str(value) if isinstance(value, bool) else value)
