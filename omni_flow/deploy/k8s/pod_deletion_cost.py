"""Standalone Kubernetes `pod-deletion-cost` syncer & manifest helpers.

Uses only the Python standard library (`urllib.request` + in-cluster ServiceAccount
token/CA) with zero third-party `kubernetes` SDK dependency. Automatically degrades
to a safe no-op when running outside Kubernetes or without Pod list/patch RBAC
(`401`/`403`), while local `preStop` + `/ready` + `/health` hooks still work with
zero RBAC permissions.
"""

from __future__ import annotations

import json
import os
import ssl
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from omni_flow.utils import logging

logger = logging.getLogger("omni_flow.deploy.k8s.pod_deletion_cost")

DELETION_COST_ANNOTATION = "controller.kubernetes.io/pod-deletion-cost"
_SA_TOKEN_PATH = Path("/var/run/secrets/kubernetes.io/serviceaccount/token")
_SA_CA_PATH = Path("/var/run/secrets/kubernetes.io/serviceaccount/ca.crt")
_SA_NS_PATH = Path("/var/run/secrets/kubernetes.io/serviceaccount/namespace")


class K8sApiError(RuntimeError):
    """Generic Kubernetes REST API failure."""

    def __init__(self, message: str, *, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class K8sPermissionDenied(K8sApiError):
    """Raised when the ServiceAccount lacks RBAC permission (HTTP 401/403)."""


class K8sPodAnnotationClient:
    """Minimal stdlib-only Kubernetes Pod list/patch client with RBAC awareness."""

    def __init__(
        self,
        *,
        api_server: Optional[str] = None,
        namespace: Optional[str] = None,
        token: Optional[str] = None,
        ca_cert_path: Optional[str] = None,
        timeout_s: float = 5.0,
        request_fn: Optional[Callable[[str, str, Dict[str, str], Optional[bytes], float], tuple[int, bytes]]] = None,
    ) -> None:
        if api_server is None:
            host = os.environ.get("KUBERNETES_SERVICE_HOST", "").strip()
            port = os.environ.get("KUBERNETES_SERVICE_PORT", "443").strip()
            api_server = f"https://{host}:{port}" if host else ""
        self.api_server = api_server.rstrip("/")
        if namespace is None:
            env_ns = os.environ.get("POD_NAMESPACE") or os.environ.get("K8S_NAMESPACE") or ""
            if env_ns.strip():
                namespace = env_ns.strip()
            elif _SA_NS_PATH.is_file():
                namespace = _SA_NS_PATH.read_text(encoding="utf-8").strip()
            else:
                namespace = "default"
        self.namespace = namespace
        self._explicit_token = token
        self._token_path = _SA_TOKEN_PATH if token is None else None
        if ca_cert_path is None and _SA_CA_PATH.is_file():
            ca_cert_path = str(_SA_CA_PATH)
        self._ca_cert_path = ca_cert_path
        self._timeout_s = max(0.5, float(timeout_s))
        self._request_fn = request_fn or self._default_request

    def _current_token(self) -> Optional[str]:
        if self._explicit_token is not None:
            return self._explicit_token
        if self._token_path is not None and self._token_path.is_file():
            try:
                text = self._token_path.read_text(encoding="utf-8").strip()
                return text or None
            except OSError:
                return None
        return None

    @property
    def configured(self) -> bool:
        return bool(self.api_server) and (
            bool(self._current_token()) or self._request_fn is not self._default_request
        )

    def _default_request(
        self,
        method: str,
        url: str,
        headers: Dict[str, str],
        body: Optional[bytes],
        timeout_s: float,
    ) -> tuple[int, bytes]:
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        context = None
        if url.startswith("https://"):
            context = ssl.create_default_context(cafile=self._ca_cert_path) if self._ca_cert_path else ssl.create_default_context()
        try:
            with urllib.request.urlopen(req, timeout=timeout_s, context=context) as resp:
                return int(resp.status), resp.read()
        except urllib.error.HTTPError as exc:
            payload = exc.read() if exc.fp is not None else b""
            return int(exc.code), payload
        except OSError as exc:
            raise K8sApiError(f"k8s api transport error: {exc}") from exc

    def _call_json(
        self,
        method: str,
        path: str,
        *,
        body: Optional[Dict[str, Any]] = None,
        content_type: str = "application/json",
    ) -> Dict[str, Any]:
        if not self.configured:
            raise K8sApiError("kubernetes api server or serviceaccount token unavailable")
        headers = {"Accept": "application/json"}
        token = self._current_token()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        raw_body: Optional[bytes] = None
        if body is not None:
            headers["Content-Type"] = content_type
            raw_body = json.dumps(body).encode("utf-8")
        status, data = self._request_fn(
            method,
            f"{self.api_server}{path}",
            headers,
            raw_body,
            self._timeout_s,
        )
        if status in (401, 403):
            raise K8sPermissionDenied(
                f"kubernetes RBAC denied {method} {path} (HTTP {status})",
                status_code=status,
            )
        if status < 200 or status >= 300:
            detail = data.decode("utf-8", errors="replace")[:400]
            raise K8sApiError(
                f"kubernetes API error {method} {path}: HTTP {status}: {detail}",
                status_code=status,
            )
        return json.loads(data.decode("utf-8")) if data else {}

    def list_pods(self, *, label_selector: str = "") -> List[Dict[str, Any]]:
        qs = ""
        if label_selector.strip():
            qs = "?" + urllib.parse.urlencode({"labelSelector": label_selector.strip()})
        resp = self._call_json("GET", f"/api/v1/namespaces/{self.namespace}/pods{qs}")
        items = resp.get("items")
        return list(items) if isinstance(items, list) else []

    def patch_pod_deletion_cost(self, pod_name: str, cost: int) -> Dict[str, Any]:
        clamped = max(-2_147_483_648, min(2_147_483_647, int(cost)))
        patch = {
            "metadata": {
                "annotations": {
                    DELETION_COST_ANNOTATION: str(clamped),
                }
            }
        }
        return self._call_json(
            "PATCH",
            f"/api/v1/namespaces/{self.namespace}/pods/{urllib.parse.quote(pod_name, safe='')}",
            body=patch,
            content_type="application/merge-patch+json",
        )


class PodDeletionCostSyncer:
    """Synchronizes generic `ClusterScheduler` per-node deletion-cost hints onto
    Kubernetes Pod `controller.kubernetes.io/pod-deletion-cost` annotations.

    Gracefully degrades to no-op if Kubernetes API access or RBAC permissions
    (`pods` list/patch) are unavailable.
    """

    def __init__(
        self,
        client: K8sPodAnnotationClient,
        *,
        label_selector: str = "",
        node_id_label: str = "omni-flow/node-id",
    ) -> None:
        self._client = client
        self._label_selector = str(label_selector or "")
        self._node_id_label = str(node_id_label or "omni-flow/node-id")
        self._rbac_permitted: Optional[bool] = None
        self._last_error: Optional[str] = None
        self._degraded_reason: Optional[str] = None
        self._last_patched: Dict[str, int] = {}

    @property
    def rbac_permitted(self) -> Optional[bool]:
        return self._rbac_permitted

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def status(self) -> Dict[str, Any]:
        return {
            "configured": self._client.configured,
            "rbac_permitted": self._rbac_permitted,
            "last_error": self._last_error,
            "tracked_pods": len(self._last_patched),
        }

    def _resolve_pod_node_id(
        self,
        pod: Mapping[str, Any],
        ip_to_node_id: Mapping[str, str],
        known_node_ids: Sequence[str],
    ) -> Optional[str]:
        meta = pod.get("metadata") or {}
        labels = meta.get("labels") or {}
        pod_name = str(meta.get("name") or "")
        labelled_id = str(labels.get(self._node_id_label) or "").strip()
        if labelled_id and labelled_id in known_node_ids:
            return labelled_id
        if pod_name and pod_name in known_node_ids:
            return pod_name
        # Match hostname prefix (e.g. NodeAgent default `<pod_name>-<8hex>`).
        if pod_name:
            for nid in known_node_ids:
                if nid.startswith(f"{pod_name}-"):
                    return nid
        pod_ip = str((pod.get("status") or {}).get("podIP") or "").strip()
        if pod_ip and pod_ip in ip_to_node_id:
            return ip_to_node_id[pod_ip]
        return None

    def sync_once(
        self,
        node_deletion_costs: Mapping[str, int],
        live_nodes: Sequence[Mapping[str, Any]] = (),
    ) -> Dict[str, Any]:
        """Diff and patch `pod-deletion-cost` annotations; never raises on missing RBAC."""
        summary: Dict[str, Any] = {
            "patched": {},
            "terminating_node_ids": [],
            "degraded_reason": None,
        }
        if not self._client.configured:
            self._rbac_permitted = False
            self._last_error = "k8s_not_configured"
            self._degraded_reason = "k8s_not_configured"
            summary["degraded_reason"] = "k8s_not_configured"
            return summary
        if self._rbac_permitted is False:
            summary["degraded_reason"] = self._degraded_reason or "rbac_denied"
            return summary

        try:
            pods = self._client.list_pods(label_selector=self._label_selector)
        except K8sPermissionDenied as exc:
            self._rbac_permitted = False
            self._last_error = str(exc)
            self._degraded_reason = "rbac_denied"
            logger.warning(
                "K8s RBAC unavailable for listing pods (%s); disabling pod-deletion-cost sync "
                "(permission-free local preStop /drain hook remains fully functional)",
                exc,
            )
            summary["degraded_reason"] = "rbac_denied"
            return summary
        except K8sApiError as exc:
            self._last_error = str(exc)
            logger.debug("K8s list_pods transient error: %s", exc)
            summary["degraded_reason"] = "api_error"
            return summary

        ip_to_node_id: Dict[str, str] = {}
        known_ids: List[str] = list(node_deletion_costs.keys())
        for node in live_nodes:
            nid = str(node.get("node_id") or "")
            hip = str(node.get("host_ip") or "")
            if nid and nid not in known_ids:
                known_ids.append(nid)
            if hip and nid:
                ip_to_node_id[hip] = nid

        for pod in pods:
            meta = pod.get("metadata") or {}
            pod_name = str(meta.get("name") or "")
            if not pod_name:
                continue
            node_id = self._resolve_pod_node_id(pod, ip_to_node_id, known_ids)
            if not node_id:
                continue
            if meta.get("deletionTimestamp"):
                summary["terminating_node_ids"].append(node_id)
                continue
            if node_id not in node_deletion_costs:
                continue
            desired_cost = int(node_deletion_costs[node_id])
            annotations = meta.get("annotations") or {}
            cur_raw = annotations.get(DELETION_COST_ANNOTATION)
            try:
                cur_cost = int(cur_raw) if cur_raw is not None else None
            except ValueError:
                cur_cost = None
            if cur_cost == desired_cost and self._last_patched.get(pod_name) == desired_cost:
                continue
            try:
                self._client.patch_pod_deletion_cost(pod_name, desired_cost)
                self._rbac_permitted = True
                self._last_error = None
                self._degraded_reason = None
                self._last_patched[pod_name] = desired_cost
                summary["patched"][pod_name] = desired_cost
            except K8sPermissionDenied as exc:
                self._rbac_permitted = False
                self._last_error = str(exc)
                self._degraded_reason = "rbac_denied"
                logger.warning(
                    "K8s RBAC denied patching pod '%s' (%s); disabling pod-deletion-cost sync "
                    "(permission-free local preStop /drain hook remains fully functional)",
                    pod_name,
                    exc,
                )
                summary["degraded_reason"] = "rbac_denied"
                return summary
            except K8sApiError as exc:
                self._last_error = str(exc)
                logger.debug("K8s patch_pod_deletion_cost failed for '%s': %s", pod_name, exc)
        if self._rbac_permitted is None:
            self._rbac_permitted = True
        return summary


def build_prestop_drain_hook(
    *,
    health_port: int = 18080,
    timeout_seconds: int = 25,
    reason: str = "k8s_prestop",
) -> Dict[str, Any]:
    """Build a zero-RBAC Kubernetes container `lifecycle.preStop` hook that invokes
    the local `NodeAgent` `POST /drain` endpoint before `SIGTERM` arrives."""
    port = int(health_port)
    timeout_s = max(1, int(timeout_seconds))
    url = f"http://127.0.0.1:{port}/drain?timeout={timeout_s}&reason={urllib.parse.quote(reason)}"
    return {
        "exec": {
            "command": [
                "/bin/sh",
                "-c",
                f"curl -sf -X POST --max-time {timeout_s + 5} '{url}' || true",
            ]
        }
    }


def build_probes(*, health_port: int = 18080) -> Dict[str, Dict[str, Any]]:
    """Build zero-RBAC Kubernetes readiness & liveness probes matching `NodeAgent` HTTP routes."""
    port = int(health_port)
    return {
        "readinessProbe": {
            "httpGet": {"path": "/ready", "port": port},
            "periodSeconds": 5,
            "timeoutSeconds": 3,
            "failureThreshold": 1,
        },
        "livenessProbe": {
            "httpGet": {"path": "/health", "port": port},
            "periodSeconds": 10,
            "timeoutSeconds": 5,
            "failureThreshold": 3,
        },
    }


def build_pod_disruption_budget(
    *,
    name: str,
    namespace: str,
    match_labels: Mapping[str, str],
    allocation_policy: Mapping[str, Any],
) -> Dict[str, Any]:
    """Generate a Kubernetes `PodDisruptionBudget` manifest whose `minAvailable`
    protects the sum of declared `min_group_count * nodes_needed` floors."""
    min_nodes = 0
    for spec in (allocation_policy.get("groups") or ()):
        min_cnt = max(0, int(spec.get("min_group_count", 0)))
        nodes_needed = max(1, int(spec.get("nodes_needed", 1)))
        min_nodes += min_cnt * nodes_needed
    return {
        "apiVersion": "policy/v1",
        "kind": "PodDisruptionBudget",
        "metadata": {
            "name": str(name),
            "namespace": str(namespace),
        },
        "spec": {
            "minAvailable": max(1, min_nodes),
            "selector": {
                "matchLabels": {str(k): str(v) for k, v in match_labels.items()},
            },
        },
    }
