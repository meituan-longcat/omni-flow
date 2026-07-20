from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Set


@dataclass
class CatalogIssue:
    level: str
    code: str
    message: str
    source: str = ""
    field: str = ""

    def to_dict(self) -> Dict[str, str]:
        payload = {
            "level": self.level,
            "code": self.code,
            "message": self.message,
        }
        if self.source:
            payload["source"] = self.source
        if self.field:
            payload["field"] = self.field
        return payload


@dataclass
class ServiceDefinition:
    service_id: str
    base_url: str
    source: str
    name: str = ""
    description: str = ""
    readme_path: str = ""
    capabilities: Dict[str, Any] = field(default_factory=dict)
    constraints: Dict[str, Any] = field(default_factory=dict)
    launch: Dict[str, Any] = field(default_factory=dict)
    request_defaults: Dict[str, Any] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "id": self.service_id,
            "base_url": self.base_url,
            "source": self.source,
        }
        if self.name:
            payload["name"] = self.name
        if self.description:
            payload["description"] = self.description
        if self.readme_path:
            payload["readme_path"] = self.readme_path
        if self.capabilities:
            payload["capabilities"] = self.capabilities
        if self.constraints:
            payload["constraints"] = self.constraints
        if self.launch:
            payload["launch"] = self.launch
        if self.request_defaults:
            payload["request_defaults"] = self.request_defaults
        for key, value in self.extra.items():
            payload.setdefault(key, value)
        return payload


@dataclass
class ModelDefinition:
    model_id: str
    family: str
    source: str
    task: str = "default"
    mode: str = "default"
    service_id: str = ""
    family_label: str = ""
    mode_label: str = ""
    task_label: str = ""
    label: str = ""
    description: str = ""
    readme_path: str = ""
    capabilities: Dict[str, Any] = field(default_factory=dict)
    constraints: Dict[str, Any] = field(default_factory=dict)
    launch: Dict[str, Any] = field(default_factory=dict)
    request_defaults: Dict[str, Any] = field(default_factory=dict)
    parameters: List[Dict[str, Any]] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "id": self.model_id,
            "family": self.family,
            "task": self.task,
            "mode": self.mode,
            "parameters": [dict(parameter) for parameter in self.parameters],
            "source": self.source,
        }
        if self.service_id:
            payload["service_id"] = self.service_id
        if self.family_label:
            payload["family_label"] = self.family_label
        if self.mode_label:
            payload["mode_label"] = self.mode_label
        if self.task_label:
            payload["task_label"] = self.task_label
        if self.label:
            payload["label"] = self.label
        if self.description:
            payload["description"] = self.description
        if self.readme_path:
            payload["readme_path"] = self.readme_path
        if self.capabilities:
            payload["capabilities"] = self.capabilities
        if self.constraints:
            payload["constraints"] = self.constraints
        if self.launch:
            payload["launch"] = self.launch
        if self.request_defaults:
            payload["request_defaults"] = self.request_defaults
        for key, value in self.extra.items():
            payload.setdefault(key, value)
        return payload


@dataclass
class CatalogSnapshot:
    roots: List[str]
    files: List[str] = field(default_factory=list)
    services: Dict[str, ServiceDefinition] = field(default_factory=dict)
    models: List[ModelDefinition] = field(default_factory=list)
    issues: List[CatalogIssue] = field(default_factory=list)
    loaded_at: float = 0.0

    def expected_models_by_service(self) -> Dict[str, Set[str]]:
        expected: Dict[str, Set[str]] = {}
        for model in self.models:
            if not model.service_id:
                continue
            expected.setdefault(model.service_id, set()).add(model.model_id)
        return expected

    def registry_payload(self) -> Dict[str, Any]:
        tasks: Dict[str, Dict[str, Any]] = {}
        modes: Dict[str, Dict[str, Any]] = {}
        parameters: Dict[str, Dict[str, Any]] = {}

        for model in self.models:
            task_bucket = tasks.setdefault(
                model.task,
                {
                    "id": model.task,
                    "label": model.task_label or model.task,
                    "models": [],
                    "modes": set(),
                },
            )
            task_bucket["models"].append(model.model_id)
            mode_key = f"{model.task}:{model.mode}"
            task_bucket["modes"].add(mode_key)

            mode_bucket = modes.setdefault(
                mode_key,
                {
                    "id": mode_key,
                    "task": model.task,
                    "mode": model.mode,
                    "label": model.mode_label or model.mode,
                    "models": [],
                },
            )
            mode_bucket["models"].append(model.model_id)

            for parameter in model.parameters:
                parameter_id = str(parameter.get("id") or "").strip()
                if not parameter_id:
                    continue
                scoped_id = f"{model.model_id}:{parameter_id}"
                merged = dict(parameter)
                merged["id"] = scoped_id
                merged["name"] = parameter_id
                merged["model_id"] = model.model_id
                merged["task"] = model.task
                merged["mode"] = model.mode
                parameters[scoped_id] = merged

        task_rows = []
        for task in tasks.values():
            task_rows.append(
                {
                    "id": task["id"],
                    "label": task["label"],
                    "models": sorted(set(task["models"])),
                    "modes": sorted(task["modes"]),
                }
            )

        mode_rows = []
        for mode in modes.values():
            mode_rows.append(
                {
                    "id": mode["id"],
                    "task": mode["task"],
                    "mode": mode["mode"],
                    "label": mode["label"],
                    "models": sorted(set(mode["models"])),
                }
            )

        return {
            "roots": self.roots,
            "files": self.files,
            "models": [model.to_dict() for model in self.models],
            "tasks": sorted(task_rows, key=lambda item: item["id"]),
            "modes": sorted(mode_rows, key=lambda item: item["id"]),
            "parameters": sorted(parameters.values(), key=lambda item: item["id"]),
            "services": sorted(
                [service.to_dict() for service in self.services.values()], key=lambda item: item["id"]
            ),
            "issues": [issue.to_dict() for issue in self.issues],
            "loaded_at": self.loaded_at,
        }
