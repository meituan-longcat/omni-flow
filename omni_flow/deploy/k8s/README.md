# Kubernetes Scale-In & Graceful Drain Adapter

Standalone, stdlib-only Kubernetes integration bridging OmniFlow's Redis `ClusterScheduler` to Kubernetes Pods with zero third-party `kubernetes` SDK dependency. Core runtime remains completely decoupled from Kubernetes.

## Components

- `pod_deletion_cost.py`: `K8sPodAnnotationClient` (in-cluster ServiceAccount token + CA via `urllib.request`) and `PodDeletionCostSyncer`. Translates Redis `node_deletion_costs` into `controller.kubernetes.io/pod-deletion-cost` annotations so ReplicaSet/Deployment/LWS scale-in evicts idle, cold-cache, ratio-surplus gangs first while protecting `min_group_count` floors. Automatically degrades to a safe no-op outside Kubernetes or when RBAC returns `401`/`403`.
- `scale_in_controller.py`: `K8sScaleInController` sidecar/daemon loop that periodically syncs deletion-cost annotations and detects terminating Pods (`metadata.deletionTimestamp`) to proactively call `scheduler.mark_node_draining(...)` so multi-node gang peers start draining before `preStop` completes.

## Integration Modes

1. **Zero-RBAC local graceful drain (`preStop`)**: Each `NodeAgent` exposes `GET /health`, `GET /ready`, and loopback-guarded `POST /drain?timeout=25&reason=prestop` (non-loopback calls require `OMNI_FLOW_NODE_DRAIN_TOKEN`). Kubernetes `preStop` hooks can call `http://127.0.0.1:18080/drain` with zero K8s API permissions.
2. **Optional RBAC-enabled cost-aware scale-in**: Run the standalone sidecar/controller with `pods` list/patch RBAC:

```bash
python -m omni_flow.deploy.k8s.scale_in_controller \
  --redis-connection "redis://${REDIS_HOST}:${REDIS_PORT}/0" \
  --namespace default \
  --label-selector "app=omni-flow-node" \
  --poll-interval 5.0 \
  --drain-grace-seconds 25
```

## Tests

```bash
pytest --noconftest omni_flow/deploy/k8s/tests/test_k8s_adapter.py
```
