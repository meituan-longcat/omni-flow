"""Unit tests for discovering a live Redis/Sentinel cluster from any surviving peer IP."""
from __future__ import annotations

import json
from unittest.mock import patch

import redis

from omni_flow.utils.redis_management import deployment


class _FakeClient:
    def __init__(self, *, masters=None, master_addr=None, sentinels=None, role=None, fail=False):
        self._masters = masters
        self._master_addr = master_addr
        self._sentinels = sentinels or []
        self._role = role
        self._fail = fail

    def execute_command(self, *args):
        if self._fail:
            raise redis.ConnectionError("unreachable")
        if args == ("SENTINEL", "masters"):
            return self._masters
        if len(args) == 3 and args[:2] == ("SENTINEL", "get-master-addr-by-name"):
            return self._master_addr
        raise redis.ResponseError(f"unexpected command: {args}")

    def sentinel_sentinels(self, _service):
        if self._fail:
            raise redis.ConnectionError("unreachable")
        return list(self._sentinels)

    def role(self):
        if self._fail:
            raise redis.ConnectionError("unreachable")
        return self._role

    def close(self):
        pass


def test_discover_cluster_from_any_surviving_sentinel_peer_ip_after_master_failover():
    # Original master 10.0.0.1 died; failover promoted 10.0.0.2.
    # New node only knows surviving peer IP 10.0.0.3 (and does NOT know service name or sentinel list).
    def fake_client(host, port, _password):
        if (host, port) == ("10.0.0.3", 26379):
            return _FakeClient(
                masters=[{"name": "omni-app"}],
                master_addr=["10.0.0.2", "6379"],
                sentinels=[
                    {"ip": "10.0.0.2", "port": "26379"},
                    {"ip": "10.0.0.4", "port": "26379"},
                ],
            )
        return _FakeClient(fail=True)

    with patch.object(deployment, "_client", side_effect=fake_client):
        result = deployment.discover_cluster_from_peer("10.0.0.3", password="secret")

    assert result["topology"] == "sentinel"
    assert result["service"] == "omni-app"
    assert result["primary"] == ("10.0.0.2", 6379)
    assert result["endpoints"] == [
        "redis://:secret@10.0.0.3:26379/0",
        "redis://:secret@10.0.0.2:26379/0",
        "redis://:secret@10.0.0.4:26379/0",
    ]
    conn = json.loads(result["connection"])
    assert conn["topology"] == "sentinel"
    assert conn["service"] == "omni-app"
    assert conn["endpoints"] == result["endpoints"]


def test_discover_cluster_falls_back_to_replica_role_then_master_sentinel():
    # Peer 10.0.0.3's sentinel port is down, but its Redis data port is a live replica
    # following new master 10.0.0.2 whose Sentinel is alive.
    def fake_client(host, port, _password):
        if (host, port) == ("10.0.0.3", 26379):
            return _FakeClient(fail=True)
        if (host, port) == ("10.0.0.3", 6379):
            return _FakeClient(role=["slave", "10.0.0.2", 6379, "connected", 100])
        if (host, port) == ("10.0.0.2", 26379):
            return _FakeClient(
                masters=[{"name": "omni-app"}],
                master_addr=["10.0.0.2", "6379"],
                sentinels=[{"ip": "10.0.0.4", "port": "26379"}],
            )
        return _FakeClient(fail=True)

    with patch.object(deployment, "_client", side_effect=fake_client):
        result = deployment.discover_cluster_from_peer("10.0.0.3", password="secret")

    assert result["topology"] == "sentinel"
    assert result["service"] == "omni-app"
    assert result["primary"] == ("10.0.0.2", 6379)
    assert "redis://:secret@10.0.0.2:26379/0" in result["endpoints"]
    assert "redis://:secret@10.0.0.4:26379/0" in result["endpoints"]


def test_discover_cluster_from_peer_list_skips_dead_initial_master_and_non_redis_node():
    # Original master 10.0.0.1 is dead; 10.0.0.4 runs no Redis/Sentinel; 10.0.0.3 is a live Sentinel
    # reporting promoted master 10.0.0.2. Passing the raw machine list auto-discovers 10.0.0.2.
    def fake_client(host, port, _password):
        if (host, port) == ("10.0.0.3", 26379):
            return _FakeClient(
                masters=[{"name": "omni-app"}],
                master_addr=["10.0.0.2", "6379"],
                sentinels=[{"ip": "10.0.0.2", "port": "26379"}],
            )
        return _FakeClient(fail=True)

    assert deployment.parse_peer_hosts("10.0.0.1, http://10.0.0.4:18181, 10.0.0.3:26379, 10.0.0.1") == [
        "10.0.0.1",
        "10.0.0.4",
        "10.0.0.3",
    ]
    with patch.object(deployment, "_client", side_effect=fake_client):
        result = deployment.discover_cluster_from_peers(
            "10.0.0.1,10.0.0.4,10.0.0.3", password="secret"
        )
        via_single_entry = deployment.discover_cluster_from_peer(
            "10.0.0.1,10.0.0.4,10.0.0.3", password="secret"
        )

    assert result["topology"] == "sentinel"
    assert result["primary"] == ("10.0.0.2", 6379)
    assert result["discovered_via"] == "10.0.0.3"
    assert via_single_entry["primary"] == ("10.0.0.2", 6379)


def test_discover_cluster_from_peer_list_prefers_sentinel_over_stale_direct_master():
    # Old master 10.0.0.1 still answers direct Redis port 6379 as master without Sentinel,
    # while 10.0.0.3 runs Sentinel reporting promoted master 10.0.0.2. Must prefer Sentinel quorum.
    def fake_client(host, port, _password):
        if (host, port) == ("10.0.0.1", 6379):
            return _FakeClient(role=["master", 10, []])
        if (host, port) == ("10.0.0.3", 26379):
            return _FakeClient(
                masters=[{"name": "omni-app"}],
                master_addr=["10.0.0.2", "6379"],
                sentinels=[{"ip": "10.0.0.2", "port": "26379"}],
            )
        return _FakeClient(fail=True)

    with patch.object(deployment, "_client", side_effect=fake_client):
        result = deployment.discover_cluster_from_peers(
            ["10.0.0.1", "10.0.0.3"], password="secret"
        )

    assert result["topology"] == "sentinel"
    assert result["primary"] == ("10.0.0.2", 6379)
    assert result["discovered_via"] == "10.0.0.3"
