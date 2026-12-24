from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

from .loader import CatalogLoader
from .probe import ServiceStatusProbe
from .types import CatalogIssue, CatalogSnapshot, ModelDefinition, ServiceDefinition
from omni_flow.deploy.webui.security import is_target_allowed


def _as_bool(value: str, *, default: bool) -> bool:
    raw = (value or "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on", "y"}


class CatalogBackend:
    def __init__(
        self,
        *,
        repo_root: Path,
        default_roots: Sequence[Path],
        backend_url: str,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.loader = CatalogLoader(repo_root=self.repo_root, default_roots=default_roots)
        self.probe = ServiceStatusProbe(
            timeout_seconds=float(
                os.environ.get(
                    "OMNI_WEBUI_CATALOG_STATUS_TIMEOUT", str(DEFAULT_CATALOG_STATUS_TIMEOUT_S)
                )
            ),
            max_parallel=int(
                os.environ.get(
                    "OMNI_WEBUI_CATALOG_STATUS_PARALLEL", str(DEFAULT_CATALOG_STATUS_PARALLEL)
                )
            ),
        )

        self.auto_reload = _as_bool(os.environ.get("OMNI_WEBUI_CATALOG_AUTO_RELOAD", "1"), default=True)
        self.status_ttl_seconds = max(
            0.0,
            float(
                os.environ.get(
                    "OMNI_WEBUI_CATALOG_STATUS_TTL_SECONDS", str(DEFAULT_CATALOG_STATUS_TTL_S)
                )
            ),
        )

        backend_host = (urlparse(backend_url).hostname or "").strip().lower()
        default_hosts = list(DEFAULT_PROXY_ALLOWED_HOSTS)
        if backend_host:
            default_hosts.append(backend_host)
        raw_hosts = (os.environ.get("OMNI_WEBUI_CATALOG_ALLOWED_HOSTS") or "").strip()
        if raw_hosts:
            self.allowed_hosts = [item.strip().lower() for item in raw_hosts.split(",") if item.strip()]
        else:
            self.allowed_hosts = default_hosts

        self._lock = asyncio.Lock()
        self._snapshot: Optional[CatalogSnapshot] = None
        self._fingerprint: str = ""
        self._service_status: Dict[str, Dict[str, Any]] = {}
        self._status_checked_at: float = 0.0

    async def get_catalog(self, *, force_reload: bool = False) -> Dict[str, Any]:
        await self._ensure_loaded(force_reload=force_reload)
        assert self._snapshot is not None
        payload = self._snapshot.registry_payload()
        payload["fingerprint"] = self._fingerprint
        payload["auto_reload"] = self.auto_reload
        payload["status_ttl_seconds"] = self.status_ttl_seconds
        return payload

    async def get_models(self) -> List[Dict[str, Any]]:
        await self._ensure_loaded(force_reload=False)
        if not self._snapshot:
            return []
        return [model.to_dict() for model in self._snapshot.models]

    async def get_status(self, *, refresh_probe: bool = False, force_reload: bool = False) -> Dict[str, Any]:
        await self._ensure_service_status(refresh_probe=refresh_probe, force_reload=force_reload)

        assert self._snapshot is not None
        summary = {
            "running": 0,
            "stopped": 0,
            "unhealthy": 0,
            "mismatch": 0,
            "unknown": 0,
        }
        for service in self._snapshot.services.values():
            row = self._service_status.get(service.service_id)
            service_state = (row or {}).get("status", "unknown")
            if service_state not in summary:
                service_state = "unknown"
            summary[service_state] += 1

        return {
            "fingerprint": self._fingerprint,
            "checked_at": self._status_checked_at,
            "summary": summary,
            "services": [self._service_status[key] for key in sorted(self._service_status)],
            "issues": [issue.to_dict() for issue in self._snapshot.issues],
            "roots": self._snapshot.roots,
            "files": self._snapshot.files,
        }

    async def refresh(self) -> Dict[str, Any]:
        await self._ensure_loaded(force_reload=True)
        await self._refresh_status()
        return {
            "ok": True,
            "fingerprint": self._fingerprint,
            "updated_at": time.time(),
            "models": len(self._snapshot.models) if self._snapshot else 0,
            "services": len(self._snapshot.services) if self._snapshot else 0,
            "issues": len(self._snapshot.issues) if self._snapshot else 0,
        }

    async def get_model(self, model_id: str, *, force_reload: bool = False) -> Optional[ModelDefinition]:
        await self._ensure_loaded(force_reload=force_reload)
        if not self._snapshot:
            return None
        model_key = (model_id or "").strip()
        if not model_key:
            return None
        return self._find_model(model_key)

    def _find_model(self, model_id: str) -> Optional[ModelDefinition]:
        """Resolve a canonical catalog id or an explicit compatibility alias.

        Aliases are client-facing only.  The service probe continues to check
        canonical ids so adding a checkpoint/server name does not make the
        backend advertise duplicate models.
        """
        assert self._snapshot is not None
        for model in self._snapshot.models:
            if model.model_id == model_id:
                return model
        matches = []
        for model in self._snapshot.models:
            aliases = model.extra.get("aliases", [])
            if isinstance(aliases, list) and model_id in {
                str(alias).strip() for alias in aliases if str(alias).strip()
            }:
                matches.append(model)
        return matches[0] if len(matches) == 1 else None

    async def get_service(self, service_id: str, *, force_reload: bool = False) -> Optional[ServiceDefinition]:
        await self._ensure_loaded(force_reload=force_reload)
        if not self._snapshot:
            return None
        service_key = (service_id or "").strip()
        if not service_key:
            return None
        return self._snapshot.services.get(service_key)

    async def get_service_status(
        self,
        service_id: str,
        *,
        refresh_probe: bool = False,
        force_reload: bool = False,
    ) -> Optional[Dict[str, Any]]:
        await self._ensure_service_status(refresh_probe=refresh_probe, force_reload=force_reload)
        return self._service_status.get((service_id or "").strip())

    async def resolve_model_route(
        self,
        model_id: str,
        *,
        refresh_probe: bool = False,
        force_reload: bool = False,
    ) -> Tuple[Optional[ModelDefinition], Optional[ServiceDefinition], Optional[Dict[str, Any]], Optional[CatalogIssue]]:
        await self._ensure_service_status(refresh_probe=refresh_probe, force_reload=force_reload)
        assert self._snapshot is not None

        model_key = (model_id or "").strip()
        if not model_key:
            return (
                None,
                None,
                None,
                CatalogIssue(
                    level="error",
                    code="missing_model",
                    message="model is required",
                    field="model",
                ),
            )

        model = self._find_model(model_key)
        if model is None:
            return (
                None,
                None,
                None,
                CatalogIssue(
                    level="error",
                    code="unknown_model",
                    message=f"model '{model_key}' is not in catalog",
                    field="model",
                ),
            )

        service_id = model.service_id.strip()
        if not service_id:
            return (
                model,
                None,
                None,
                CatalogIssue(
                    level="error",
                    code="missing_service_binding",
                    message=f"model '{model.model_id}' has no bound service",
                    field="service_id",
                ),
            )

        service = self._snapshot.services.get(service_id)
        if service is None:
            return (
                model,
                None,
                None,
                CatalogIssue(
                    level="error",
                    code="unknown_service",
                    message=f"service '{service_id}' is not in catalog",
                    field="service_id",
                ),
            )

        status = self._service_status.get(service_id)
        if not status:
            return (
                model,
                service,
                None,
                CatalogIssue(
                    level="error",
                    code="service_status_unavailable",
                    message=f"service '{service_id}' status is unavailable",
                    field="service_id",
                ),
            )

        service_state = str(status.get("status") or "unknown")
        if service_state != "running":
            return (
                model,
                service,
                status,
                CatalogIssue(
                    level="error",
                    code="service_not_running",
                    message=(
                        f"service '{service_id}' for model '{model.model_id}' is {service_state}"
                    ),
                    field="service_id",
                ),
            )

        return model, service, status, None

    async def _ensure_loaded(self, *, force_reload: bool) -> None:
        async with self._lock:
            if self._snapshot is None or force_reload or self.auto_reload:
                snapshot, fingerprint = self.loader.load()
                self._snapshot = snapshot
                changed = fingerprint != self._fingerprint
                self._fingerprint = fingerprint
                if changed:
                    self._service_status = {}
                    self._status_checked_at = 0.0
                self._enforce_host_allowlist()

    async def _ensure_service_status(self, *, refresh_probe: bool, force_reload: bool) -> None:
        await self._ensure_loaded(force_reload=force_reload)
        now = time.time()
        should_probe = (
            refresh_probe
            or not self._service_status
            or (now - self._status_checked_at) > self.status_ttl_seconds
        )
        if should_probe:
            await self._refresh_status()

    async def _refresh_status(self) -> None:
        async with self._lock:
            if self._snapshot is None:
                snapshot, fingerprint = self.loader.load()
                self._snapshot = snapshot
                self._fingerprint = fingerprint
                self._enforce_host_allowlist()

            assert self._snapshot is not None
            allowed_services = {
                service_id: service
                for service_id, service in self._snapshot.services.items()
                if self._is_service_allowed(service.base_url)
            }
            expected = self._snapshot.expected_models_by_service()
            status = await self.probe.probe_services(allowed_services, expected)

            blocked_ids = sorted(set(self._snapshot.services) - set(allowed_services))
            for service_id in blocked_ids:
                service = self._snapshot.services[service_id]
                status[service_id] = {
                    "id": service.service_id,
                    "name": service.name or service.service_id,
                    "base_url": service.base_url,
                    "source": service.source,
                    "status": "stopped",
                    "checked_at": time.time(),
                    "elapsed_ms": 0,
                    "health": {
                        "ok": False,
                        "reachable": False,
                        "status": None,
                        "error": "blocked by allowlist",
                    },
                    "models": {
                        "ok": False,
                        "reachable": False,
                        "status": None,
                        "error": "blocked by allowlist",
                        "expected_count": len(expected.get(service_id, set())),
                        "remote_count": 0,
                        "missing": sorted(expected.get(service_id, set())),
                        "unexpected": [],
                        "remote_model_ids": [],
                    },
                }
            self._service_status = status
            self._status_checked_at = time.time()

    def _enforce_host_allowlist(self) -> None:
        if not self._snapshot:
            return

        for service in self._snapshot.services.values():
            if self._is_service_allowed(service.base_url):
                continue
            self._snapshot.issues.append(
                self._issue_for_blocked_host(service.base_url, service.source, service.service_id)
            )

    def _is_service_allowed(self, base_url: str) -> bool:
        return is_target_allowed(base_url, self.allowed_hosts)

    def _issue_for_blocked_host(self, base_url: str, source: str, service_id: str):
        allow_desc = ",".join(self.allowed_hosts)
        return CatalogIssue(
            level="warning",
            code="service_host_blocked",
            source=source,
            field=f"service.id={service_id}",
            message=(
                f"service URL host is blocked by allowlist: {base_url} "
                f"(allowed: {allow_desc})"
            ),
        )
from omni_flow.deploy.webui.defaults import (
    DEFAULT_CATALOG_STATUS_PARALLEL,
    DEFAULT_CATALOG_STATUS_TIMEOUT_S,
    DEFAULT_CATALOG_STATUS_TTL_S,
    DEFAULT_PROXY_ALLOWED_HOSTS,
)
