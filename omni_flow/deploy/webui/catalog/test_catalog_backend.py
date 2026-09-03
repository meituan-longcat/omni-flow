from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
from fastapi.testclient import TestClient

from omni_flow.deploy.webui import server
from .entry_backend import EntryCatalogBackend
from . import (
    CatalogBackend,
    CatalogIssue,
    CatalogLoader,
    CatalogSnapshot,
    ModelDefinition,
    ServiceDefinition,
    ServiceStatusProbe,
)


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_catalog_loader_scans_roots_and_preserves_ui_fields(tmp_path, monkeypatch):
    repo_root = tmp_path / "repo"
    default_root = repo_root / "omni_flow" / "examples"
    override_root = repo_root / "custom_examples"

    model_yaml = override_root / "demo" / "webui" / "model.yaml"
    readme = override_root / "demo" / "README.md"
    _write(readme, "# demo")
    _write(
        model_yaml,
        """
services:
  - id: svc-main
    name: Main Service
    description: Main backend
    base_url: http://127.0.0.1:19001
    readme_path: README.md
    capabilities:
      chat: true
    constraints:
      region: local
    launch:
      command: [python, -m, omni_flow.entry]
      prerequisites: [cuda]
      readme: README.md
      requirements: [torch]
    request_defaults:
      top_p: 0.8
models:
  - id: text-chat-default
    family: text-chat
    task: chat
    mode: default
    service_id: svc-main
    description: Default chat model
    readme_path: README.md
    capabilities:
      output_modalities: [text]
    constraints:
      max_context_tokens: 8192
    launch:
      command: [python, serve.py]
    request_defaults:
      max_tokens: 512
    parameters:
      - id: temperature
        type: number
        default: 0.7
        request_path: temperature
        advanced: false
        readonly: false
        description: Sampling temperature
      - id: max_tokens
        type: integer
        default: 256
        request_path: max_tokens
        advanced: true
        readonly: false
""",
    )

    monkeypatch.setenv("OMNI_WEBUI_CATALOG_ROOTS", str(override_root))

    loader = CatalogLoader(repo_root=repo_root, default_roots=[default_root])
    snapshot, fingerprint = loader.load()

    assert fingerprint
    assert snapshot.roots == ["custom_examples"]
    assert len(snapshot.files) == 1
    assert set(snapshot.services) == {"svc-main"}
    assert [model.model_id for model in snapshot.models] == ["text-chat-default"]

    svc = snapshot.services["svc-main"]
    assert svc.description == "Main backend"
    assert svc.capabilities["chat"] is True
    assert svc.constraints["region"] == "local"
    assert svc.launch["command"] == ["python", "-m", "omni_flow.entry"]
    assert svc.request_defaults["top_p"] == 0.8

    model = snapshot.models[0]
    assert model.readme_path == "custom_examples/demo/README.md"
    assert model.description == "Default chat model"
    assert model.capabilities["output_modalities"] == ["text"]
    assert model.constraints["max_context_tokens"] == 8192
    assert model.request_defaults["max_tokens"] == 512
    assert model.parameters[0]["request_path"] == "temperature"
    assert model.parameters[1]["advanced"] is True
    assert model.parameters[1]["readonly"] is False

    registry = snapshot.registry_payload()
    assert [task["id"] for task in registry["tasks"]] == ["chat"]
    assert [mode["id"] for mode in registry["modes"]] == ["chat:default"]
    assert [row["id"] for row in registry["parameters"]] == [
        "text-chat-default:max_tokens",
        "text-chat-default:temperature",
    ]


def test_catalog_model_alias_routes_without_changing_probe_identity(tmp_path, monkeypatch):
    repo_root = tmp_path / "repo"
    root = repo_root / "omni_flow" / "examples"
    _write(
        root / "demo" / "webui" / "model.yaml",
        """
service:
  id: judge-service
  base_url: http://127.0.0.1:19001
models:
  - id: qwen3-vl
    aliases: [Qwen3-VL-8B-Instruct]
    family: qwen3-vl
    service_id: judge-service
""",
    )
    backend = CatalogBackend(
        repo_root=repo_root,
        default_roots=[root],
        backend_url="http://127.0.0.1:19001",
    )

    async def fake_probe(services, expected_models_by_service):
        assert expected_models_by_service == {"judge-service": {"qwen3-vl"}}
        return {
            "judge-service": {
                "id": "judge-service",
                "status": "running",
                "models": {"missing": []},
            }
        }

    monkeypatch.setattr(backend.probe, "probe_services", fake_probe)
    model, service, status, issue = asyncio.run(
        backend.resolve_model_route("Qwen3-VL-8B-Instruct")
    )

    assert issue is None
    assert model is not None and model.model_id == "qwen3-vl"
    assert service is not None and service.service_id == "judge-service"
    assert status is not None and status["status"] == "running"


def test_catalog_loader_is_strict_but_tolerant(tmp_path):
    repo_root = tmp_path / "repo"
    root = repo_root / "omni_flow" / "examples"

    broken_yaml = root / "broken" / "webui" / "model.yaml"
    _write(broken_yaml, "models: [1, 2")

    noisy_yaml = root / "mixed" / "webui" / "model.yaml"
    _write(
        noisy_yaml,
        """
services:
  - id: bad-service
    base_url: file:///tmp/forbidden.sock
models:
  - family: missing-id
  - id: valid-model
    parameters: bad-type
""",
    )

    loader = CatalogLoader(repo_root=repo_root, default_roots=[root])
    snapshot, _ = loader.load()
    issue_codes = {issue.code for issue in snapshot.issues}

    assert "yaml_parse_error" in issue_codes
    assert "invalid_service_url" in issue_codes
    assert "missing_model_id" in issue_codes
    assert "invalid_parameters" in issue_codes
    assert [model.model_id for model in snapshot.models] == ["valid-model"]


def test_service_probe_classifies_running_stopped_unhealthy_and_mismatch():
    probe = ServiceStatusProbe(timeout_seconds=0.5, max_parallel=4)

    services = {
        "running": ServiceDefinition("running", "http://running.local", "a.yaml"),
        "stopped": ServiceDefinition("stopped", "http://stopped.local", "b.yaml"),
        "unhealthy": ServiceDefinition("unhealthy", "http://unhealthy.local", "c.yaml"),
        "mismatch": ServiceDefinition("mismatch", "http://mismatch.local", "d.yaml"),
    }

    expected = {
        "running": {"model-a"},
        "mismatch": {"model-a", "model-b"},
    }

    async def fake_fetch_json(_session, url: str) -> Dict[str, Any]:
        if "running.local" in url:
            if url.endswith("/health"):
                return {"ok": True, "reachable": True, "status": 200, "error": "", "data": {"ok": True}}
            return {
                "ok": True,
                "reachable": True,
                "status": 200,
                "error": "",
                "data": {"data": [{"id": "model-a"}]},
            }

        if "stopped.local" in url:
            return {"ok": False, "reachable": False, "status": None, "error": "timeout", "data": None}

        if "unhealthy.local" in url:
            if url.endswith("/health"):
                return {"ok": False, "reachable": True, "status": 500, "error": "http 500", "data": None}
            return {
                "ok": True,
                "reachable": True,
                "status": 200,
                "error": "",
                "data": {"data": [{"id": "model-a"}]},
            }

        if "mismatch.local" in url:
            if url.endswith("/health"):
                return {"ok": True, "reachable": True, "status": 200, "error": "", "data": {"ok": True}}
            return {
                "ok": True,
                "reachable": True,
                "status": 200,
                "error": "",
                "data": {"data": [{"id": "model-a"}]},
            }

        return {"ok": False, "reachable": False, "status": None, "error": "unknown", "data": None}

    probe._fetch_json = fake_fetch_json  # type: ignore[assignment]

    result = asyncio.run(probe.probe_services(services, expected))

    assert result["running"]["status"] == "running"
    assert result["stopped"]["status"] == "stopped"
    assert result["unhealthy"]["status"] == "unhealthy"
    assert result["mismatch"]["status"] == "mismatch"
    assert result["mismatch"]["models"]["missing"] == ["model-b"]


def test_entry_catalog_backend_discards_stale_models_after_config_probe_failure(
    monkeypatch,
) -> None:
    backend = EntryCatalogBackend(backend_url="http://127.0.0.1:8181")
    backend._snapshot = CatalogSnapshot(
        services={"svc": ServiceDefinition("svc", backend.entry_url, "fixture")},
        models=[
            ModelDefinition(
                model_id="stale-model",
                family="fixture",
                source="fixture",
                task="fixture",
                mode="fixture",
                service_id="svc",
                family_label="Fixture",
                task_label="Fixture",
                mode_label="Fixture",
            )
        ],
        issues=[],
        roots=[],
    )
    backend._fingerprint = "stale"
    backend._service_status = {"svc": {"status": "running"}}

    class Session:
        async def __aenter__(self):
            raise aiohttp.ClientConnectionError("connection refused")

        async def __aexit__(self, *args):
            return None

    monkeypatch.setattr(
        "omni_flow.deploy.webui.catalog.entry_backend.aiohttp.ClientSession",
        lambda **_: Session(),
    )

    asyncio.run(backend._refresh_config())

    assert backend._snapshot is not None
    assert backend._snapshot.models == []
    assert backend._fingerprint == ""
    assert backend._service_status == {}


def test_entry_catalog_backend_resolves_a_unique_model_alias() -> None:
    backend = EntryCatalogBackend(backend_url="http://127.0.0.1:8181")
    backend._snapshot = CatalogSnapshot(
        services={"svc": ServiceDefinition("svc", backend.entry_url, "fixture")},
        models=[
            ModelDefinition(
                model_id="qwen3-vl",
                family="qwen3-vl",
                source="fixture",
                service_id="svc",
                extra={"aliases": ["Qwen3-VL-8B-Instruct"]},
            )
        ],
        issues=[],
        roots=[],
    )

    resolved = asyncio.run(backend.get_model("Qwen3-VL-8B-Instruct"))

    assert resolved is not None
    assert resolved.model_id == "qwen3-vl"


def test_catalog_backend_public_lookup_and_route_methods(tmp_path, monkeypatch):
    repo_root = tmp_path / "repo"
    svc = ServiceDefinition(
        service_id="svc-main",
        base_url="http://127.0.0.1:19001",
        source="a.yaml",
    )
    model = ModelDefinition(
        model_id="chat-model",
        family="chat-model",
        source="a.yaml",
        task="chat",
        mode="default",
        service_id="svc-main",
    )
    snapshot = CatalogSnapshot(roots=["examples"], services={"svc-main": svc}, models=[model], issues=[])

    backend = CatalogBackend(
        repo_root=repo_root,
        default_roots=[repo_root / "omni_flow" / "examples"],
        backend_url="http://127.0.0.1:8181",
    )

    monkeypatch.setattr(backend.loader, "load", lambda: (snapshot, "fp-1"))

    async def fake_probe(_services, _expected):
        return {
            "svc-main": {
                "id": "svc-main",
                "name": "svc-main",
                "base_url": "http://127.0.0.1:19001",
                "source": "a.yaml",
                "status": "running",
                "checked_at": 0.0,
                "elapsed_ms": 1,
                "health": {"ok": True, "reachable": True, "status": 200, "error": ""},
                "models": {
                    "ok": True,
                    "reachable": True,
                    "status": 200,
                    "error": "",
                    "expected_count": 1,
                    "remote_count": 1,
                    "missing": [],
                    "unexpected": [],
                    "remote_model_ids": ["chat-model"],
                },
            }
        }

    monkeypatch.setattr(backend.probe, "probe_services", fake_probe)

    loaded_model = asyncio.run(backend.get_model("chat-model"))
    assert loaded_model is not None
    assert loaded_model.model_id == "chat-model"

    loaded_service = asyncio.run(backend.get_service("svc-main"))
    assert loaded_service is not None
    assert loaded_service.service_id == "svc-main"

    service_status = asyncio.run(backend.get_service_status("svc-main"))
    assert service_status is not None
    assert service_status["status"] == "running"

    resolved_model, resolved_service, resolved_status, issue = asyncio.run(backend.resolve_model_route("chat-model"))
    assert issue is None
    assert resolved_model is not None and resolved_model.model_id == "chat-model"
    assert resolved_service is not None and resolved_service.service_id == "svc-main"
    assert resolved_status is not None and resolved_status["status"] == "running"

    backend._service_status = {
        "svc-main": {
            "id": "svc-main",
            "status": "mismatch",
            "models": {"missing": ["chat-model"]},
        }
    }
    _, _, _, issue = asyncio.run(backend.resolve_model_route("chat-model"))
    assert issue is not None
    assert issue.code == "service_not_running"


class _FakeCatalogBackend:
    def __init__(self, models: List[Dict[str, Any]]):
        self.models = models
        self.status_calls: List[Dict[str, bool]] = []

    async def get_catalog(self, force_reload: bool = False) -> Dict[str, Any]:
        return {
            "models": self.models,
            "services": [{"id": "svc-main", "base_url": "http://127.0.0.1:19001"}],
            "issues": [],
            "roots": ["omni_flow/examples"],
            "files": ["omni_flow/examples/demo/webui/model.yaml"],
            "fingerprint": "fp-1",
            "auto_reload": True,
            "status_ttl_seconds": 3.0,
            "tasks": [],
            "modes": [],
            "parameters": [],
        }

    async def get_status(self, refresh_probe: bool = False, force_reload: bool = False) -> Dict[str, Any]:
        self.status_calls.append({"refresh": refresh_probe, "reload": force_reload})
        return {
            "fingerprint": "fp-1",
            "summary": {"running": 1, "stopped": 0, "unhealthy": 0, "mismatch": 0, "unknown": 0},
            "services": [{"id": "svc-main", "status": "running"}],
            "issues": [],
            "roots": ["omni_flow/examples"],
            "files": ["omni_flow/examples/demo/webui/model.yaml"],
            "checked_at": 0.0,
        }

    async def refresh(self) -> Dict[str, Any]:
        return {"ok": True, "fingerprint": "fp-2", "models": len(self.models), "services": 1, "issues": 0}


class _RouteCatalogBackend:
    def __init__(self):
        self.services = {
            "svc-main": ServiceDefinition(
                service_id="svc-main",
                base_url="http://127.0.0.1:19001",
                source="demo.yaml",
                request_defaults={"top_p": 0.8},
            ),
            "svc-down": ServiceDefinition(
                service_id="svc-down",
                base_url="http://127.0.0.1:19002",
                source="demo.yaml",
            ),
        }
        self.models = {
            "catalog-model": ModelDefinition(
                model_id="catalog-model",
                family="catalog-model",
                source="demo.yaml",
                task="chat",
                mode="default",
                service_id="svc-main",
                request_defaults={"max_tokens": 512},
            ),
            "down-model": ModelDefinition(
                model_id="down-model",
                family="down-model",
                source="demo.yaml",
                task="chat",
                mode="default",
                service_id="svc-down",
            ),
        }

    async def get_catalog(self, force_reload: bool = False) -> Dict[str, Any]:
        return {
            "models": [row.to_dict() for row in self.models.values()],
            "services": [row.to_dict() for row in self.services.values()],
            "issues": [],
            "roots": ["examples"],
            "files": ["examples/demo/webui/model.yaml"],
            "fingerprint": "fp-route",
            "auto_reload": True,
            "status_ttl_seconds": 3.0,
            "tasks": [],
            "modes": [],
            "parameters": [],
        }

    async def get_status(self, refresh_probe: bool = False, force_reload: bool = False) -> Dict[str, Any]:
        return {
            "fingerprint": "fp-route",
            "summary": {"running": 1, "stopped": 0, "unhealthy": 0, "mismatch": 1, "unknown": 0},
            "services": [
                {"id": "svc-main", "status": "running"},
                {"id": "svc-down", "status": "mismatch"},
            ],
            "issues": [],
            "roots": ["examples"],
            "files": ["examples/demo/webui/model.yaml"],
            "checked_at": 0.0,
        }

    async def refresh(self) -> Dict[str, Any]:
        return {"ok": True, "fingerprint": "fp-route", "models": 2, "services": 2, "issues": 0}

    async def get_service(self, service_id: str, force_reload: bool = False) -> Optional[ServiceDefinition]:
        return self.services.get(service_id)

    async def resolve_model_route(
        self,
        model_id: str,
        *,
        refresh_probe: bool = False,
        force_reload: bool = False,
    ) -> Tuple[Optional[ModelDefinition], Optional[ServiceDefinition], Optional[Dict[str, Any]], Optional[CatalogIssue]]:
        model = self.models.get(model_id)
        if model is None:
            return None, None, None, CatalogIssue(
                level="error",
                code="unknown_model",
                message=f"model '{model_id}' is not in catalog",
                field="model",
            )

        service = self.services.get(model.service_id)
        if service is None:
            return model, None, None, CatalogIssue(
                level="error",
                code="unknown_service",
                message=f"service '{model.service_id}' is not in catalog",
                field="service_id",
            )

        if model_id == "down-model":
            status = {"id": "svc-down", "status": "mismatch"}
            return model, service, status, CatalogIssue(
                level="error",
                code="service_not_running",
                message=f"service '{service.service_id}' for model '{model_id}' is mismatch",
                field="service_id",
            )

        status = {"id": service.service_id, "status": "running"}
        return model, service, status, None


def test_catalog_routes_and_models_from_catalog(monkeypatch):
    fake_backend = _FakeCatalogBackend(models=[{"id": "catalog-model", "family": "catalog-model", "parameters": []}])

    async def fake_catalog_models_payload() -> Dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": "catalog-model", "family": "catalog-model", "parameters": []}],
            "instance_id": "fp-1",
            "catalog": {"roots": [], "files": [], "issues": 0, "auto_reload": True, "status_ttl_seconds": 3.0},
        }

    monkeypatch.setattr(server, "catalog_backend", fake_backend)
    monkeypatch.setattr(server, "_catalog_models_payload", fake_catalog_models_payload)

    client = TestClient(server.app)

    catalog_resp = client.get("/api/catalog")
    assert catalog_resp.status_code == 200
    assert catalog_resp.json()["fingerprint"] == "fp-1"

    status_resp = client.get("/api/catalog/status?refresh=true&reload=true")
    assert status_resp.status_code == 200
    assert status_resp.json()["summary"]["running"] == 1
    assert fake_backend.status_calls == [{"refresh": True, "reload": True}]

    refresh_resp = client.post("/api/catalog/refresh")
    assert refresh_resp.status_code == 200
    assert refresh_resp.json()["fingerprint"] == "fp-2"

    models_resp = client.get("/api/models")
    assert models_resp.status_code == 200
    assert models_resp.json()["data"][0]["id"] == "catalog-model"


def test_api_models_falls_back_to_backend(monkeypatch):
    async def fake_catalog_models_payload() -> Dict[str, Any]:
        return {
            "object": "list",
            "data": [],
            "instance_id": "fp-empty",
            "catalog": {"roots": [], "files": [], "issues": 0, "auto_reload": True, "status_ttl_seconds": 3.0},
        }

    async def fake_fetch_backend_models():
        return 200, {"object": "list", "data": [{"id": "backend-model"}]}

    monkeypatch.setattr(server, "_catalog_models_payload", fake_catalog_models_payload)
    monkeypatch.setattr(server, "_fetch_backend_models", fake_fetch_backend_models)

    client = TestClient(server.app)
    resp = client.get("/api/models")
    assert resp.status_code == 200
    assert resp.json()["data"][0]["id"] == "backend-model"


def test_api_chat_non_stream_routes_by_catalog_model(monkeypatch):
    backend = _RouteCatalogBackend()
    captured: Dict[str, Any] = {}

    async def fake_request_openai_completion(target_url: str, payload: Dict[str, Any]):
        captured["target_url"] = target_url
        captured["payload"] = payload
        body = json.dumps(
            {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            }
        ).encode("utf-8")
        return 200, body, "application/json"

    monkeypatch.setattr(server, "catalog_backend", backend)
    monkeypatch.setattr(server, "_request_openai_completion", fake_request_openai_completion)
    server._SESSION_SERVICE_BINDINGS.clear()

    client = TestClient(server.app)
    payload = {
        "model": "catalog-model",
        "messages": [{"role": "user", "content": "hello"}],
        "temperature": 0.9,
        "extra_body": {"foo": "bar", "temperature": 0.1},
        "metadata": {"session_id": "sess-1"},
    }
    resp = client.post("/api/chat", json=payload)

    assert resp.status_code == 200
    assert resp.json()["id"] == "chatcmpl-1"
    assert captured["target_url"] == "http://127.0.0.1:19001/v1/chat/completions"
    assert captured["payload"]["model"] == "catalog-model"
    assert captured["payload"]["temperature"] == 0.9
    assert captured["payload"]["max_tokens"] == 512
    assert captured["payload"]["top_p"] == 0.8
    assert captured["payload"]["foo"] == "bar"


def test_api_chat_stream_passthrough_sse(monkeypatch):
    backend = _RouteCatalogBackend()
    captured: Dict[str, Any] = {}

    async def fake_stream_openai_completion(target_url: str, payload: Dict[str, Any]):
        captured["target_url"] = target_url
        captured["payload"] = payload
        yield b"data: {\"id\":\"chatcmpl-stream\",\"object\":\"chat.completion.chunk\"}\n\n"
        yield b"data: [DONE]\n\n"

    monkeypatch.setattr(server, "catalog_backend", backend)
    monkeypatch.setattr(server, "_stream_openai_completion", fake_stream_openai_completion)

    client = TestClient(server.app)
    payload = {
        "model": "catalog-model",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": True,
    }
    resp = client.post("/v1/chat/completions", json=payload)

    assert resp.status_code == 200
    assert "text/event-stream" in (resp.headers.get("content-type") or "")
    assert "data: {\"id\":\"chatcmpl-stream\"" in resp.text
    assert "data: [DONE]" in resp.text
    assert captured["target_url"] == "http://127.0.0.1:19001/v1/chat/completions"


def test_api_chat_rejects_forbidden_route_fields(monkeypatch):
    monkeypatch.setattr(server, "catalog_backend", _RouteCatalogBackend())

    client = TestClient(server.app)

    resp = client.post(
        "/api/chat",
        json={
            "model": "catalog-model",
            "messages": [{"role": "user", "content": "hello"}],
            "service_id": "svc-main",
        },
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "forbidden_route_field"
    assert resp.json()["error"]["param"] == "service_id"

    resp = client.post(
        "/api/chat",
        json={
            "model": "catalog-model",
            "messages": [{"role": "user", "content": "hello"}],
            "extra_body": {"backend_url": "http://127.0.0.1:9999"},
        },
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["param"] == "extra_body.backend_url"


def test_api_chat_returns_standard_error_when_service_not_running(monkeypatch):
    monkeypatch.setattr(server, "catalog_backend", _RouteCatalogBackend())

    client = TestClient(server.app)
    resp = client.post(
        "/api/chat",
        json={
            "model": "down-model",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert resp.status_code == 503
    body = resp.json()
    assert body["error"]["type"] == "service_unavailable_error"
    assert body["error"]["code"] == "service_not_running"


def test_api_chat_returns_standard_error_when_model_missing(monkeypatch):
    monkeypatch.setattr(server, "catalog_backend", _RouteCatalogBackend())

    client = TestClient(server.app)
    resp = client.post(
        "/api/chat",
        json={"messages": [{"role": "user", "content": "hello"}]},
    )

    assert resp.status_code == 400
    body = resp.json()
    assert body["error"]["type"] == "invalid_request_error"
    assert body["error"]["code"] == "missing_model"


def test_api_chat_returns_standard_error_when_model_unknown(monkeypatch):
    monkeypatch.setattr(server, "catalog_backend", _RouteCatalogBackend())

    client = TestClient(server.app)
    resp = client.post(
        "/api/chat",
        json={
            "model": "unknown-model",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert resp.status_code == 404
    body = resp.json()
    assert body["error"]["type"] == "invalid_request_error"
    assert body["error"]["code"] == "unknown_model"


def test_api_interrupt_routes_to_session_bound_service(monkeypatch):
    backend = _RouteCatalogBackend()
    captured: Dict[str, Any] = {}

    async def fake_request_openai_completion(target_url: str, payload: Dict[str, Any]):
        captured["chat_target_url"] = target_url
        captured["chat_payload"] = payload
        body = b'{"id":"chatcmpl-1","object":"chat.completion","choices":[]}'
        return 200, body, "application/json"

    async def fake_request_interrupt(target_url: str, body: Dict[str, Any]):
        captured["interrupt_target_url"] = target_url
        captured["interrupt_body"] = body
        return 200, ["{\"ok\":true}"]

    monkeypatch.setattr(server, "catalog_backend", backend)
    monkeypatch.setattr(server, "_request_openai_completion", fake_request_openai_completion)
    monkeypatch.setattr(server, "_request_interrupt", fake_request_interrupt)
    server._SESSION_SERVICE_BINDINGS.clear()

    client = TestClient(server.app)

    chat_resp = client.post(
        "/api/chat",
        json={
            "model": "catalog-model",
            "messages": [{"role": "user", "content": "hello"}],
            "metadata": {"session_id": "sess-42"},
        },
    )
    assert chat_resp.status_code == 200

    interrupt_resp = client.post("/api/interrupt", json={"session_id": "sess-42"})
    assert interrupt_resp.status_code == 200
    assert interrupt_resp.json()["ok"] is True
    assert interrupt_resp.json()["service_id"] == "svc-main"
    assert captured["interrupt_target_url"] == "http://127.0.0.1:19001/request"
    assert captured["interrupt_body"]["meta"]["session_id"] == "sess-42"


def test_api_interrupt_routes_by_model_when_no_session_binding(monkeypatch):
    backend = _RouteCatalogBackend()
    captured: Dict[str, Any] = {}

    async def fake_request_interrupt(target_url: str, body: Dict[str, Any]):
        captured["interrupt_target_url"] = target_url
        captured["interrupt_body"] = body
        return 200, ["{\"ok\":true}"]

    monkeypatch.setattr(server, "catalog_backend", backend)
    monkeypatch.setattr(server, "_request_interrupt", fake_request_interrupt)
    server._SESSION_SERVICE_BINDINGS.clear()

    client = TestClient(server.app)
    interrupt_resp = client.post(
        "/api/interrupt",
        json={"session_id": "sess-99", "model": "catalog-model"},
    )

    assert interrupt_resp.status_code == 200
    assert interrupt_resp.json()["ok"] is True
    assert captured["interrupt_target_url"] == "http://127.0.0.1:19001/request"


def test_api_interrupt_rejects_forbidden_route_fields(monkeypatch):
    monkeypatch.setattr(server, "catalog_backend", _RouteCatalogBackend())

    client = TestClient(server.app)
    resp = client.post("/api/interrupt", json={"session_id": "sess-1", "service_id": "svc-main"})

    assert resp.status_code == 400
    assert "forbidden routing field" in resp.json()["error"]
