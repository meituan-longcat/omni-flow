"""Standalone optional Kubernetes scale-in bridge sidecar/controller.

Bridges Redis `ClusterScheduler` generic `node_deletion_costs` and `NodeDrainNotice`
to Kubernetes Pods without coupling core OmniFlow runtime to Kubernetes.

- When RBAC (`pods` list/patch) is granted:
  1. Syncs `node_deletion_costs` -> `controller.kubernetes.io/pod-deletion-cost`
     so Kubernetes Deployment/ReplicaSet/LWS scale-in evicts idle, cold-cache,
     ratio-surplus Gangs first while protecting `min_group_count` floors.
  2. Detects terminating Pods (`metadata.deletionTimestamp`) and proactively calls
     `scheduler.mark_node_draining(...)` so multi-node Gang peers begin draining
     immediately even before `preStop` fires.
- When RBAC is NOT granted (or running outside Kubernetes):
  Cleanly degrades to a silent no-op while zero-RBAC `preStop -> POST /drain`
  handles graceful departure locally inside each Pod.
"""

from __future__ import annotations

import argparse
import signal
import threading
import time
from typing import Any, Dict, Optional

from omni_flow.utils import logging

from .pod_deletion_cost import K8sPodAnnotationClient, PodDeletionCostSyncer

logger = logging.getLogger("omni_flow.deploy.k8s.scale_in_controller")


class K8sScaleInController:
    """Optional standalone controller syncing Redis deletion costs <-> Kubernetes Pods."""

    def __init__(
        self,
        scheduler: Any,
        syncer: PodDeletionCostSyncer,
        *,
        poll_interval_s: float = 5.0,
        drain_grace_seconds: int = 25,
    ) -> None:
        self._scheduler = scheduler
        self._syncer = syncer
        self._poll_interval_s = max(0.5, float(poll_interval_s))
        self._drain_grace_seconds = max(5, int(drain_grace_seconds))
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def sync_once(self, now_ts: Optional[int] = None) -> Dict[str, Any]:
        ts = int(time.time()) if now_ts is None else int(now_ts)
        costs = self._scheduler.get_deletion_costs() or {}
        live_nodes = self._scheduler.live_nodes() or []
        result = self._syncer.sync_once(costs, live_nodes)
        marked_draining = []
        marker = getattr(self._scheduler, "mark_node_draining", None)
        if callable(marker):
            existing_draining = {}
            lister = getattr(self._scheduler, "list_draining_nodes", None)
            if callable(lister):
                try:
                    existing_draining = lister() or {}
                except Exception:
                    existing_draining = {}
            for node_id in result.get("terminating_node_ids") or ():
                if node_id in existing_draining:
                    continue
                try:
                    marker({
                        "node_id": str(node_id),
                        "reason": "k8s_pod_terminating",
                        "requested_ts": ts,
                        "deadline_ts": ts + self._drain_grace_seconds,
                        "force": False,
                    })
                    marked_draining.append(str(node_id))
                except Exception:
                    logger.debug("Failed marking terminating k8s node '%s' draining", node_id, exc_info=True)
        result["marked_draining"] = marked_draining
        return result

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="omni-k8s-scale-in-controller",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.sync_once()
            except Exception:
                logger.exception("K8sScaleInController tick failed")
            self._stop.wait(self._poll_interval_s)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Standalone optional Kubernetes pod-deletion-cost & drain bridge for OmniFlow.",
    )
    parser.add_argument("--redis-connection", required=True, help="Redis URL (redis://host:port/db)")
    parser.add_argument("--namespace", default="default", help="ClusterScheduler Redis namespace")
    parser.add_argument("--k8s-namespace", default=None, help="Kubernetes namespace (defaults to ServiceAccount)")
    parser.add_argument("--label-selector", default="", help="Kubernetes Pod labelSelector filter")
    parser.add_argument("--poll-interval", type=float, default=5.0, help="Sync interval in seconds")
    parser.add_argument("--drain-grace-seconds", type=int, default=25, help="Drain deadline budget for terminating Pods")
    args = parser.parse_args(argv)

    from omni_flow.control_flow import native as cf_native

    scheduler = cf_native().ClusterScheduler(args.redis_connection, args.namespace)
    client = K8sPodAnnotationClient(namespace=args.k8s_namespace)
    syncer = PodDeletionCostSyncer(client, label_selector=args.label_selector)
    controller = K8sScaleInController(
        scheduler,
        syncer,
        poll_interval_s=args.poll_interval,
        drain_grace_seconds=args.drain_grace_seconds,
    )
    controller.start()

    stop_flag = threading.Event()

    def _on_sig(_signum, _frame):
        stop_flag.set()

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)
    while not stop_flag.is_set():
        stop_flag.wait(1.0)
    controller.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
