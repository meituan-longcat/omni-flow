from __future__ import annotations

import time

import pytest

from omni_flow.control_flow.protocol import SYSTEM_FINISH
from omni_flow.control_flow.tests.cluster.harness import (
    running_redis,
    running_role_cluster,
)


pytestmark = pytest.mark.control_flow_cluster


def test_role_cluster_harness_starts_three_processes_and_cleans_them(
    redis_server_binary,
):
    processes = ()
    with running_redis(redis_server_binary) as server:
        with running_role_cluster(server) as cluster:
            processes = tuple(item.process for item in cluster.processes)
            statuses = [item.request("status") for item in cluster.processes]
            assert all(item["ok"] and item["alive"] for item in statuses)
            assert len({item["pid"] for item in statuses}) == 3
            assert len({item["boot_id"] for item in statuses}) == 3
    assert processes and all(not process.is_alive() for process in processes)


def test_real_zmq_first_packet_bootstraps_and_rr_selects_each_replica(
    redis_server_binary,
):
    with running_redis(redis_server_binary) as server:
        with running_role_cluster(server) as cluster:
            responses = [
                cluster.entry.request(
                    "graph_call",
                    session_id="cluster-session",
                    gc_id=f"gc-{index}",
                    value=index + 1,
                )
                for index in range(2)
            ]
            for response in responses:
                assert response["ok"], (
                    f"remote graph call failed before SYSTEM_FINISH: "
                    f"{response.get('error_type')}: {response.get('error')}\n"
                    f"{response.get('traceback', '')}"
                )
                results = response["results"]
                business = [item for item in results if item["wait_outputs_or"]]
                assert business, (
                    "first remote DataEvent was not bootstrapped into a worker "
                    f"context; terminal stream was {results!r}"
                )
                finishes = [
                    index for index, item in enumerate(results)
                    if item["finish_flags_or"] == {SYSTEM_FINISH: []}
                ]
                assert finishes == [len(results) - 1]

            replicas = [
                next(item["wait_outputs_or"]["replica"] for item in response["results"]
                     if item["wait_outputs_or"])
                for response in responses
            ]
            assert set(replicas) == {"worker-a", "worker-b"}


def test_remote_idle_ttl_releases_once_and_leaves_shared_reducer_warm(
    redis_server_binary,
):
    with running_redis(redis_server_binary) as server:
        with running_role_cluster(server) as cluster:
            response = cluster.entry.request(
                "graph_call",
                session_id="resource-session",
                gc_id="resource-gc",
                value=3,
            )
            assert response["ok"], response
            replica = next(
                item["wait_outputs_or"]["replica"]
                for item in response["results"] if item["wait_outputs_or"]
            )
            deadline = time.monotonic() + 5.0
            while True:
                snapshots = {
                    worker.ready["replica"]: worker.request("snapshot")
                    for worker in cluster.workers
                }
                selected = snapshots[replica]
                if (
                    selected["contexts"] == 0
                    and selected["releases"]
                    == [("resource-gc", "resource-session")]
                ):
                    break
                if time.monotonic() >= deadline:
                    pytest.fail(f"remote context did not retire after idle TTL: {selected}")
                time.sleep(0.02)
            assert selected["contexts"] == 0
            assert selected["releases"] == [("resource-gc", "resource-session")]
            assert [
                name for name in selected["tasks"]
                if name.startswith("token-path-reducer:")
            ], selected
            other = next(value for key, value in snapshots.items() if key != replica)
            assert other["contexts"] == 0
            assert other["releases"] == []


def test_active_remote_cancel_uses_registry_endpoint_hook_and_ack(
    redis_server_binary,
):
    processes = ()
    teardown_started = 0.0
    with running_redis(redis_server_binary) as server:
        with running_role_cluster(server) as cluster:
            processes = tuple(item.process for item in cluster.processes)
            started = cluster.entry.request(
                "graph_start",
                session_id="cancel-session",
                gc_id="cancel-gc",
                value=-1,
            )
            assert started["ok"], started

            deadline = time.monotonic() + 5.0
            selected = None
            while time.monotonic() < deadline:
                snapshots = [worker.request("snapshot") for worker in cluster.workers]
                active = [
                    index for index, item in enumerate(snapshots)
                    if (
                        "cancel-session",
                        "cancel-gc",
                        "work",
                    ) in item["cancel_interfaces"]
                ]
                if len(active) == 1:
                    selected = active[0]
                    break
                time.sleep(0.02)
            assert selected is not None, "remote cancel interface never became active"

            cancelled = cluster.entry.request(
                "cancel_gc",
                session_id="cancel-session",
                gc_id="cancel-gc",
                cancel_id="cluster-cancel",
                reason="cluster requested cancel",
                timeout_s=3.0,
            )
            assert cancelled["ok"], cancelled
            assert cancelled["state"] == "drained", cancelled
            assert cancelled["target_gc_ids"] == ["cancel-gc"]

            finished = cluster.entry.request("graph_wait", gc_id="cancel-gc")
            assert finished["ok"], finished
            assert not any(item["wait_outputs_or"] for item in finished["results"])
            assert finished["results"][-1]["finish_flags_or"] == {}
            assert finished["results"][-1]["success"] is False
            assert finished["results"][-1]["error"] == "cluster requested cancel"

            cleanup_deadline = time.monotonic() + 5.0
            while True:
                worker_snapshot = cluster.workers[selected].request("snapshot")
                if worker_snapshot["contexts"] == 0:
                    break
                if time.monotonic() >= cleanup_deadline:
                    raise AssertionError(
                        f"remote context did not retire after idle TTL: {worker_snapshot}"
                    )
                time.sleep(0.02)
            assert worker_snapshot["cancel_hooks"] == [
                ("cancel-session", "cancel-gc")
            ]
            assert worker_snapshot["releases"] == [
                ("cancel-gc", "cancel-session")
            ]
            teardown_started = time.monotonic()

        teardown_elapsed = time.monotonic() - teardown_started
        assert teardown_elapsed < 3.0, teardown_elapsed
        assert processes and all(process.exitcode == 0 for process in processes), [
            process.exitcode for process in processes
        ]
