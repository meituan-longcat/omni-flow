"""Unit tests for the standalone, permission-degradable Kubernetes adapter."""

from __future__ import annotations

import json

from omni_flow.deploy.k8s import (
    DELETION_COST_ANNOTATION,
    K8sPodAnnotationClient,
    K8sScaleInController,
    PodDeletionCostSyncer,
    build_pod_disruption_budget,
    build_prestop_drain_hook,
    build_probes,
)


def test_pod_deletion_cost_syncer_patches_diff_and_detects_terminating_pods():
    calls = []
    pods_payload = {
        "items": [
            {
                "metadata": {
                    "name": "omni-worker-0",
                    "labels": {"omni-flow/node-id": "n0"},
                    "annotations": {},
                },
                "status": {"podIP": "10.0.0.1"},
            },
            {
                "metadata": {
                    "name": "omni-worker-1",
                    "labels": {},
                    "annotations": {DELETION_COST_ANNOTATION: "10000"},
                },
                "status": {"podIP": "10.0.0.2"},
            },
            {
                "metadata": {
                    "name": "omni-worker-2",
                    "labels": {"omni-flow/node-id": "n2"},
                    "deletionTimestamp": "2026-12-17T00:00:00Z",
                },
                "status": {"podIP": "10.0.0.3"},
            },
        ]
    }

    def fake_request(method, url, headers, body, timeout_s):
        calls.append((method, url, json.loads(body.decode()) if body else None))
        if method == "GET":
            return 200, json.dumps(pods_payload).encode()
        if method == "PATCH":
            return 200, b"{}"
        raise AssertionError(method)

    client = K8sPodAnnotationClient(
        api_server="https://k8s.local:6443",
        namespace="inference",
        token="tok",
        request_fn=fake_request,
    )
    syncer = PodDeletionCostSyncer(client, label_selector="app=omni")
    live_nodes = [
        {"node_id": "n0", "host_ip": "10.0.0.1"},
        {"node_id": "n1", "host_ip": "10.0.0.2"},
        {"node_id": "n2", "host_ip": "10.0.0.3"},
    ]
    costs = {"n0": -1000, "n1": 10000, "n2": 500}
    res = syncer.sync_once(costs, live_nodes)
    assert syncer.rbac_permitted is True
    # n0 patched (-1000); n1 patched once to record local cache or skipped when already equal after second sync
    assert res["patched"]["omni-worker-0"] == -1000
    assert res["terminating_node_ids"] == ["n2"]

    # Second sync with unchanged costs performs zero PATCH calls.
    calls.clear()
    pods_payload["items"][0]["metadata"]["annotations"][DELETION_COST_ANNOTATION] = "-1000"
    res2 = syncer.sync_once(costs, live_nodes)
    assert res2["patched"] == {}
    assert all(method == "GET" for method, _, _ in calls)


def test_pod_deletion_cost_syncer_degrades_gracefully_on_403_rbac_denied():
    calls = []

    def deny_request(method, url, headers, body, timeout_s):
        calls.append((method, url))
        return 403, b'{"message":"pods is forbidden"}'

    client = K8sPodAnnotationClient(
        api_server="https://k8s.local:6443",
        namespace="inference",
        token="tok",
        request_fn=deny_request,
    )
    syncer = PodDeletionCostSyncer(client)
    res1 = syncer.sync_once({"n0": -1000}, [{"node_id": "n0", "host_ip": "10.0.0.1"}])
    assert res1["degraded_reason"] == "rbac_denied"
    assert syncer.rbac_permitted is False
    assert len(calls) == 1

    # Subsequent ticks become zero-call no-ops without crashing.
    res2 = syncer.sync_once({"n0": -1000}, [{"node_id": "n0", "host_ip": "10.0.0.1"}])
    assert res2["degraded_reason"] == "rbac_denied"
    assert len(calls) == 1


def test_pod_deletion_cost_syncer_degrades_outside_kubernetes():
    client = K8sPodAnnotationClient(api_server="", namespace="default", token=None)
    syncer = PodDeletionCostSyncer(client)
    res = syncer.sync_once({"n0": 500}, [])
    assert res["degraded_reason"] == "k8s_not_configured"
    assert syncer.status()["configured"] is False


def test_scale_in_controller_proactively_marks_terminating_pod_node_draining():
    marked = []

    class _FakeSched:
        def get_deletion_costs(self):
            return {"n0": -1000, "n1": 10000}

        def live_nodes(self):
            return [
                {"node_id": "n0", "host_ip": "10.0.0.1"},
                {"node_id": "n1", "host_ip": "10.0.0.2"},
            ]

        def list_draining_nodes(self):
            return {}

        def mark_node_draining(self, notice):
            marked.append(notice)

    def fake_request(method, url, headers, body, timeout_s):
        if method == "GET":
            return 200, json.dumps({
                "items": [
                    {
                        "metadata": {
                            "name": "pod-n0",
                            "labels": {"omni-flow/node-id": "n0"},
                            "deletionTimestamp": "2026-12-17T00:00:00Z",
                        },
                        "status": {"podIP": "10.0.0.1"},
                    }
                ]
            }).encode()
        return 200, b"{}"

    client = K8sPodAnnotationClient(
        api_server="https://k8s.local:6443",
        namespace="inference",
        token="tok",
        request_fn=fake_request,
    )
    ctrl = K8sScaleInController(_FakeSched(), PodDeletionCostSyncer(client), drain_grace_seconds=25)
    out = ctrl.sync_once(now_ts=1000)
    assert out["marked_draining"] == ["n0"]
    assert len(marked) == 1
    assert marked[0]["node_id"] == "n0"
    assert marked[0]["reason"] == "k8s_pod_terminating"
    assert marked[0]["deadline_ts"] == 1025


def test_zero_rbac_manifest_helpers_prestop_probes_and_pdb():
    hook = build_prestop_drain_hook(health_port=18080, timeout_seconds=25)
    cmd = hook["exec"]["command"][-1]
    assert "http://127.0.0.1:18080/drain?timeout=25" in cmd

    probes = build_probes(health_port=18080)
    assert probes["readinessProbe"]["httpGet"]["path"] == "/ready"
    assert probes["livenessProbe"]["httpGet"]["path"] == "/health"

    pdb = build_pod_disruption_budget(
        name="omni-qwen4-pdb",
        namespace="inference",
        match_labels={"app": "omni-qwen4"},
        allocation_policy={
            "groups": [
                {"group_name": "prefill", "min_group_count": 2, "nodes_needed": 1},
                {"group_name": "decode", "min_group_count": 1, "nodes_needed": 2},
            ]
        },
    )
    assert pdb["spec"]["minAvailable"] == 4
