from __future__ import annotations

import asyncio
import hashlib
import json
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import aiohttp

from .types import CatalogIssue, CatalogSnapshot, ModelDefinition, ServiceDefinition


class EntryCatalogBackend:
    """A catalog loaded from one running OmniFlow Entry over HTTP."""

    CONFIG_PATH = "/webui/config"

    def __init__(self, *, backend_url: str, timeout_seconds: float = 2.0) -> None:
        self.timeout_seconds = max(0.2, timeout_seconds)
        self.status_ttl_seconds = 3.0
        self.auto_reload = False
        self._entry_url = self.normalize_entry_url(backend_url)
        self._snapshot: Optional[CatalogSnapshot] = None
        self._fingerprint = ""
        self._service_status: Dict[str, Dict[str, Any]] = {}
        self._status_checked_at = 0.0
        self._lock = asyncio.Lock()

    @staticmethod
    def normalize_entry_url(value: str) -> str:
        raw = str(value or "").strip().rstrip("/")
        if raw.isdigit():
            raw = f"http://127.0.0.1:{raw}"
        elif raw.startswith(":") and raw[1:].isdigit():
            raw = f"http://127.0.0.1{raw}"
        elif "://" not in raw:
            raw = f"http://{raw}"
        parsed = urlparse(raw)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("Entry URL must be an http(s) URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Entry URL must not contain credentials, query, or fragment")
        if parsed.path not in {"", "/"}:
            raise ValueError("Entry URL must be an origin without a path")
        return raw

    @property
    def entry_url(self) -> str:
        return self._entry_url

    async def set_entry_url(self, value: str) -> str:
        normalized = self.normalize_entry_url(value)
        async with self._lock:
            if normalized != self._entry_url:
                self._entry_url = normalized
                self._snapshot = None
                self._fingerprint = ""
                self._service_status = {}
                self._status_checked_at = 0.0
        return normalized

    async def get_catalog(self, *, force_reload: bool = False) -> Dict[str, Any]:
        if self._snapshot is None or force_reload:
            await self._refresh_config()
        snapshot = self._snapshot or self._unavailable_snapshot("not connected")
        payload = snapshot.registry_payload()
        payload.update({
            "fingerprint": self._fingerprint,
            "auto_reload": False,
            "status_ttl_seconds": self.status_ttl_seconds,
            "entry_url": self._entry_url,
        })
        return payload

    async def get_status(
        self, *, refresh_probe: bool = False, force_reload: bool = False
    ) -> Dict[str, Any]:
        if force_reload or self._snapshot is None:
            await self._refresh_config()
        now = time.time()
        if (
            refresh_probe
            or not self._service_status
            or now - self._status_checked_at > self.status_ttl_seconds
        ):
            await self._refresh_status()
        snapshot = self._snapshot or self._unavailable_snapshot("not connected")
        rows = [self._service_status[key] for key in sorted(self._service_status)]
        state = rows[0]["status"] if rows else "stopped"
        summary = {
            key: int(key == state)
            for key in ("running", "stopped", "unhealthy", "mismatch", "unknown")
        }
        return {
            "fingerprint": self._fingerprint,
            "checked_at": self._status_checked_at,
            "summary": summary,
            "services": rows,
            "issues": [issue.to_dict() for issue in snapshot.issues],
            "roots": [],
            "files": snapshot.files,
            "entry_url": self._entry_url,
        }

    async def refresh(self) -> Dict[str, Any]:
        await self._refresh_config()
        await self._refresh_status()
        return {
            "ok": bool(self._snapshot and self._snapshot.models),
            "fingerprint": self._fingerprint,
            "updated_at": time.time(),
            "models": len(self._snapshot.models) if self._snapshot else 0,
            "services": len(self._snapshot.services) if self._snapshot else 0,
            "issues": len(self._snapshot.issues) if self._snapshot else 1,
            "entry_url": self._entry_url,
        }

    async def get_model(
        self, model_id: str, *, force_reload: bool = False
    ) -> Optional[ModelDefinition]:
        await self.get_catalog(force_reload=force_reload)
        key = str(model_id or "").strip()
        models = self._snapshot.models if self._snapshot else []
        for model in models:
            if model.model_id == key:
                return model
        matches = []
        for model in models:
            aliases = model.extra.get("aliases", [])
            if isinstance(aliases, list) and key in {
                str(alias).strip() for alias in aliases if str(alias).strip()
            }:
                matches.append(model)
        return matches[0] if len(matches) == 1 else None

    async def get_service(
        self, service_id: str, *, force_reload: bool = False
    ) -> Optional[ServiceDefinition]:
        await self.get_catalog(force_reload=force_reload)
        if not self._snapshot:
            return None
        return self._snapshot.services.get(str(service_id or "").strip())

    async def get_service_status(
        self, service_id: str, *, refresh_probe: bool = False,
        force_reload: bool = False,
    ) -> Optional[Dict[str, Any]]:
        await self.get_status(
            refresh_probe=refresh_probe, force_reload=force_reload
        )
        return self._service_status.get(str(service_id or "").strip())

    async def resolve_model_route(
        self, model_id: str, *, refresh_probe: bool = False,
        force_reload: bool = False,
    ) -> Tuple[
        Optional[ModelDefinition], Optional[ServiceDefinition],
        Optional[Dict[str, Any]], Optional[CatalogIssue],
    ]:
        key = str(model_id or "").strip()
        if not key:
            return None, None, None, CatalogIssue(
                "error", "missing_model", "model is required", field="model"
            )
        await self.get_status(
            refresh_probe=refresh_probe, force_reload=force_reload
        )
        model = await self.get_model(key)
        if model is None:
            return None, None, None, CatalogIssue(
                "error", "unknown_model",
                f"model '{key}' is not in Entry config", field="model",
            )
        service = await self.get_service(model.service_id)
        if service is None:
            return model, None, None, CatalogIssue(
                "error", "unknown_service",
                f"service '{model.service_id}' is unavailable", field="service_id",
            )
        status = self._service_status.get(service.service_id)
        if not status or status.get("status") != "running":
            state = (status or {}).get("status", "unknown")
            return model, service, status, CatalogIssue(
                "error", "service_not_running",
                f"Entry '{self._entry_url}' for model '{key}' is {state}",
                field="service_id",
            )
        return model, service, status, None

    async def _refresh_config(self) -> None:
        url = f"{self._entry_url}{self.CONFIG_PATH}"
        try:
            timeout = aiohttp.ClientTimeout(total=self.timeout_seconds)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(url, allow_redirects=False) as response:
                    if response.status != 200:
                        body = await response.text()
                        raise RuntimeError(f"http {response.status}: {body[:256]}")
                    payload = await response.json(content_type=None)
            snapshot, fingerprint = self._snapshot_from_payload(payload, url)
        except Exception as exc:
            # Config is the Entry identity probe. Never retain a previous
            # snapshot after this probe fails, otherwise a killed Entry can be
            # presented as connected from stale models cached in this process.
            async with self._lock:
                self._snapshot = self._unavailable_snapshot(str(exc))
                self._fingerprint = ""
                self._service_status = {}
                self._status_checked_at = 0.0
            return
        async with self._lock:
            self._snapshot = snapshot
            self._fingerprint = fingerprint

    async def _refresh_status(self) -> None:
        # Retry config while Entry is absent; fetch it once after startup.
        if self._snapshot is None or not self._snapshot.models:
            self._snapshot = None
            await self._refresh_config()
        snapshot = self._snapshot
        service = next(iter(snapshot.services.values()), None) if snapshot else None
        started = time.time()
        reachable = False
        error = ""
        http_status = None
        try:
            timeout = aiohttp.ClientTimeout(total=self.timeout_seconds)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(
                    f"{self._entry_url}/health", allow_redirects=False
                ) as response:
                    http_status = response.status
                    reachable = response.status == 200
                    if not reachable:
                        error = f"http {response.status}: {(await response.text())[:256]}"
        except Exception as exc:
            error = str(exc)
        model_ids = (
            [model.model_id for model in snapshot.models]
            if snapshot and snapshot.models else []
        )
        service_id = service.service_id if service else "entry"
        self._service_status = {
            service_id: {
                "id": service_id,
                "name": service.name if service else "OmniFlow Entry",
                "base_url": self._entry_url,
                "source": f"{self._entry_url}{self.CONFIG_PATH}",
                "status": "running" if reachable and model_ids else "stopped",
                "checked_at": time.time(),
                "elapsed_ms": int((time.time() - started) * 1000),
                "health": {
                    "ok": reachable, "reachable": reachable,
                    "status": http_status, "error": error,
                },
                "models": {
                    "ok": bool(model_ids), "reachable": reachable,
                    "status": 200 if model_ids else None,
                    "error": "" if model_ids else error,
                    "expected_count": len(model_ids),
                    "remote_count": len(model_ids),
                    "missing": [], "unexpected": [],
                    "remote_model_ids": model_ids,
                },
            }
        }
        self._status_checked_at = time.time()

    def _snapshot_from_payload(
        self, payload: Any, source: str
    ) -> Tuple[CatalogSnapshot, str]:
        if not isinstance(payload, dict):
            raise ValueError("Entry WebUI config must be a JSON object")
        entry_node = payload.get("_entry")
        entry_api = str(entry_node.get("api") or "") if isinstance(entry_node, dict) else ""
        service_node = payload.get("service")
        if not isinstance(service_node, dict):
            service_node = {}
        service_id = str(service_node.get("id") or "entry").strip() or "entry"
        service = ServiceDefinition(
            service_id=service_id, base_url=self._entry_url, source=source,
            name=str(service_node.get("name") or service_id),
            description=str(service_node.get("description") or ""),
            capabilities=dict(service_node.get("capabilities") or {}),
            constraints=dict(service_node.get("constraints") or {}),
            request_defaults=dict(service_node.get("request_defaults") or {}),
            extra={"_entry_managed": True, "_entry_api": entry_api},
        )
        models: List[ModelDefinition] = []
        known = {
            "id", "family", "task", "mode", "service_id", "family_label",
            "mode_label", "task_label", "label", "description", "capabilities",
            "constraints", "request_defaults", "parameters",
        }
        for index, node in enumerate(payload.get("models") or []):
            if not isinstance(node, dict):
                continue
            model_id = str(node.get("id") or "").strip()
            if not model_id:
                raise ValueError(f"models[{index}].id is required")
            capabilities = node.get("capabilities")
            realtime = node.get("realtime")
            if not isinstance(capabilities, dict):
                raise ValueError(f"models[{index}].capabilities is required")
            for field in ("input_modalities", "output_modalities"):
                if not isinstance(capabilities.get(field), list) or not capabilities[field]:
                    raise ValueError(f"models[{index}].capabilities.{field} must be a non-empty list")
            if not isinstance(realtime, dict) or not isinstance(realtime.get("enabled"), bool):
                raise ValueError(f"models[{index}].realtime.enabled must be boolean")
            for field in ("vad", "video"):
                value = realtime.get(field)
                if not isinstance(value, dict) or not isinstance(value.get("enabled"), bool):
                    raise ValueError(f"models[{index}].realtime.{field}.enabled must be boolean")
            models.append(ModelDefinition(
                model_id=model_id,
                family=str(node.get("family") or model_id),
                source=source,
                task=str(node.get("task") or "default"),
                mode=str(node.get("mode") or "default"),
                service_id=service_id,
                family_label=str(node.get("family_label") or ""),
                mode_label=str(node.get("mode_label") or ""),
                task_label=str(node.get("task_label") or ""),
                label=str(node.get("label") or ""),
                description=str(node.get("description") or ""),
                capabilities=dict(node.get("capabilities") or {}),
                constraints=dict(node.get("constraints") or {}),
                request_defaults=dict(node.get("request_defaults") or {}),
                parameters=[
                    dict(row) for row in (node.get("parameters") or [])
                    if isinstance(row, dict)
                ],
                extra={
                    key: value for key, value in node.items()
                    if key not in known
                },
            ))
        if not models:
            raise ValueError("Entry WebUI config contains no models")
        snapshot = CatalogSnapshot(
            roots=[], files=[source], services={service_id: service},
            models=models, issues=[], loaded_at=time.time(),
        )
        canonical = json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        fingerprint = hashlib.sha256(
            f"{self._entry_url}\n{canonical}".encode()
        ).hexdigest()
        return snapshot, fingerprint

    def _unavailable_snapshot(self, error: str) -> CatalogSnapshot:
        return CatalogSnapshot(
            roots=[], files=[], loaded_at=time.time(),
            issues=[CatalogIssue(
                "warning", "entry_unavailable",
                f"Entry {self._entry_url} is unavailable: {error}",
                source=self._entry_url,
            )],
        )
