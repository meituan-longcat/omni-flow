from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, Mapping, Set

import aiohttp

from .types import ServiceDefinition


class ServiceStatusProbe:
    def __init__(self, *, timeout_seconds: float = 2.0, max_parallel: int = 8) -> None:
        self.timeout_seconds = max(0.2, timeout_seconds)
        self.max_parallel = max(1, max_parallel)

    async def probe_services(
        self,
        services: Mapping[str, ServiceDefinition],
        expected_models_by_service: Mapping[str, Set[str]],
    ) -> Dict[str, Dict[str, Any]]:
        if not services:
            return {}

        timeout = aiohttp.ClientTimeout(total=self.timeout_seconds)
        connector = aiohttp.TCPConnector(limit=self.max_parallel, ssl=False)
        async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
            tasks = [
                self._probe_service(
                    session=session,
                    service=service,
                    expected_models=expected_models_by_service.get(service_id, set()),
                )
                for service_id, service in services.items()
            ]
            results = await asyncio.gather(*tasks)

        payload: Dict[str, Dict[str, Any]] = {}
        for row in results:
            payload[row["id"]] = row
        return payload

    async def _probe_service(
        self,
        *,
        session: aiohttp.ClientSession,
        service: ServiceDefinition,
        expected_models: Set[str],
    ) -> Dict[str, Any]:
        started_at = time.time()
        health_task = self._fetch_json(session, f"{service.base_url}/health")
        models_task = self._fetch_json(session, f"{service.base_url}/v1/models")
        health_result, models_result = await asyncio.gather(health_task, models_task)

        remote_models = self._extract_model_ids(models_result.get("data"))
        missing = sorted(expected_models - remote_models)
        unexpected = sorted(remote_models - expected_models) if expected_models else []

        status = "running"
        if not health_result["reachable"] and not models_result["reachable"]:
            status = "stopped"
        elif health_result["ok"] and models_result["ok"]:
            if missing:
                status = "mismatch"
            else:
                status = "running"
        else:
            status = "unhealthy"

        finished_at = time.time()
        payload = {
            "id": service.service_id,
            "name": service.name or service.service_id,
            "base_url": service.base_url,
            "source": service.source,
            "status": status,
            "checked_at": finished_at,
            "elapsed_ms": int((finished_at - started_at) * 1000),
            "health": health_result,
            "models": {
                "ok": models_result["ok"],
                "reachable": models_result["reachable"],
                "status": models_result.get("status"),
                "error": models_result.get("error", ""),
                "expected_count": len(expected_models),
                "remote_count": len(remote_models),
                "missing": missing,
                "unexpected": unexpected,
                "remote_model_ids": sorted(remote_models),
            },
        }
        if service.readme_path:
            payload["readme_path"] = service.readme_path
        return payload

    async def _fetch_json(self, session: aiohttp.ClientSession, url: str) -> Dict[str, Any]:
        try:
            async with session.get(url, allow_redirects=False) as response:
                result: Dict[str, Any] = {
                    "ok": response.status == 200,
                    "reachable": True,
                    "status": response.status,
                    "error": "",
                    "data": None,
                }
                if response.status == 200:
                    try:
                        result["data"] = await response.json(content_type=None)
                    except Exception as exc:
                        result["ok"] = False
                        result["error"] = f"invalid json: {exc}"
                else:
                    body = await response.text()
                    result["error"] = f"http {response.status}: {body[:256]}"
                return result
        except asyncio.TimeoutError:
            return {
                "ok": False,
                "reachable": False,
                "status": None,
                "error": "timeout",
                "data": None,
            }
        except aiohttp.ClientError as exc:
            return {
                "ok": False,
                "reachable": False,
                "status": None,
                "error": str(exc),
                "data": None,
            }

    @staticmethod
    def _extract_model_ids(payload: Any) -> Set[str]:
        model_ids: Set[str] = set()
        if not isinstance(payload, dict):
            return model_ids
        rows = payload.get("data")
        if not isinstance(rows, list):
            return model_ids
        for row in rows:
            if not isinstance(row, dict):
                continue
            model_id = row.get("id")
            if isinstance(model_id, str) and model_id.strip():
                model_ids.add(model_id.strip())
        return model_ids
