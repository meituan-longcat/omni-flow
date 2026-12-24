from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import yaml

from .types import CatalogIssue, CatalogSnapshot, ModelDefinition, ServiceDefinition
from omni_flow.deploy.webui.defaults import (
    DEFAULT_CATALOG_DIRNAME,
    DEFAULT_CATALOG_FILE,
    DEFAULT_CATALOG_ROOTS_ENV,
)


class CatalogLoader:
    def __init__(
        self,
        *,
        repo_root: Path,
        default_roots: Sequence[Path],
        roots_env: str = DEFAULT_CATALOG_ROOTS_ENV,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.default_roots = [path.resolve() for path in default_roots]
        self.roots_env = roots_env

    def load(self) -> Tuple[CatalogSnapshot, str]:
        roots = self._resolve_roots()
        snapshot = CatalogSnapshot(roots=[self._display_path(path) for path in roots], loaded_at=time.time())
        fingerprint_lines = ["roots"] + [str(path) for path in roots]

        all_services: Dict[str, ServiceDefinition] = {}
        models: List[ModelDefinition] = []
        seen_models: Dict[str, str] = {}

        for root in roots:
            files = self._scan_model_files(root, snapshot)
            for model_file in files:
                stat = model_file.stat()
                fingerprint_lines.append(f"{model_file}:{int(stat.st_mtime)}:{stat.st_size}")
                snapshot.files.append(self._display_path(model_file))

                parsed = self._parse_yaml(model_file, snapshot)
                if parsed is None:
                    continue

                config_anchor = model_file.parent.parent
                default_launch = self._normalize_optional_mapping(parsed.get("launch"))
                default_readme_value = (
                    parsed.get("readme_path")
                    or parsed.get("readme")
                    or default_launch.get("readme")
                )
                file_services = self._collect_services(
                    parsed,
                    model_file,
                    config_anchor,
                    snapshot,
                    default_launch,
                    default_readme_value,
                )
                for service_id, service in file_services.items():
                    if service_id in all_services:
                        existing = all_services[service_id]
                        if existing.base_url != service.base_url:
                            snapshot.issues.append(
                                CatalogIssue(
                                    level="warning",
                                    code="duplicate_service_id",
                                    source=self._display_path(model_file),
                                    field=f"service.id={service_id}",
                                    message=(
                                        "service id already exists with different base_url; "
                                        "later definition is ignored"
                                    ),
                                )
                            )
                        continue
                    all_services[service_id] = service

                file_models = self._collect_models(
                    parsed,
                    model_file,
                    config_anchor,
                    snapshot,
                    default_launch,
                    default_readme_value,
                )
                for model in file_models:
                    if model.service_id and model.service_id not in all_services:
                        snapshot.issues.append(
                            CatalogIssue(
                                level="warning",
                                code="unknown_service",
                                source=model.source,
                                field=f"model={model.model_id}",
                                message=f"model references unknown service '{model.service_id}'",
                            )
                        )
                    if model.model_id in seen_models:
                        snapshot.issues.append(
                            CatalogIssue(
                                level="warning",
                                code="duplicate_model_id",
                                source=model.source,
                                field=f"model={model.model_id}",
                                message=(
                                    "model id already defined in "
                                    f"{seen_models[model.model_id]}; later definition is ignored"
                                ),
                            )
                        )
                        continue
                    seen_models[model.model_id] = model.source
                    models.append(model)

        snapshot.services = all_services
        snapshot.models = sorted(models, key=lambda item: item.model_id)
        snapshot.files = sorted(set(snapshot.files))
        fingerprint = hashlib.sha256("\n".join(fingerprint_lines).encode("utf-8")).hexdigest()
        return snapshot, fingerprint

    def _resolve_roots(self) -> List[Path]:
        raw = (os.environ.get(self.roots_env) or "").strip()
        if not raw:
            return [root for root in self.default_roots if root.exists()]

        pieces = [segment.strip() for segment in raw.replace(",", os.pathsep).split(os.pathsep)]
        roots: List[Path] = []
        for segment in pieces:
            if not segment:
                continue
            path = Path(segment).expanduser()
            if not path.is_absolute():
                path = (self.repo_root / path).resolve()
            else:
                path = path.resolve()
            if path.exists() and path.is_dir():
                roots.append(path)
        return roots or [root for root in self.default_roots if root.exists()]

    def _scan_model_files(self, root: Path, snapshot: CatalogSnapshot) -> List[Path]:
        root = root.resolve()
        files: List[Path] = []
        for dirpath, dirnames, _filenames in os.walk(root, followlinks=False):
            dirnames[:] = [name for name in dirnames if name != "__pycache__"]
            if DEFAULT_CATALOG_DIRNAME not in dirnames:
                continue
            candidate = Path(dirpath) / DEFAULT_CATALOG_DIRNAME / DEFAULT_CATALOG_FILE
            if not candidate.is_file():
                continue
            resolved = candidate.resolve()
            if not self._is_within(resolved, root):
                snapshot.issues.append(
                    CatalogIssue(
                        level="warning",
                        code="outside_root",
                        source=self._display_path(candidate),
                        message="catalog file resolves outside configured root and is ignored",
                    )
                )
                continue
            files.append(resolved)
        return sorted(files)

    def _parse_yaml(self, file_path: Path, snapshot: CatalogSnapshot) -> Optional[Dict[str, Any]]:
        try:
            text = file_path.read_text(encoding="utf-8")
        except Exception as exc:
            snapshot.issues.append(
                CatalogIssue(
                    level="error",
                    code="read_error",
                    source=self._display_path(file_path),
                    message=f"unable to read file: {exc}",
                )
            )
            return None

        try:
            parsed = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            snapshot.issues.append(
                CatalogIssue(
                    level="error",
                    code="yaml_parse_error",
                    source=self._display_path(file_path),
                    message=str(exc),
                )
            )
            return None

        if not isinstance(parsed, dict):
            snapshot.issues.append(
                CatalogIssue(
                    level="error",
                    code="invalid_yaml_root",
                    source=self._display_path(file_path),
                    message="top-level YAML node must be a mapping",
                )
            )
            return None
        return parsed

    def _collect_services(
        self,
        parsed: Dict[str, Any],
        file_path: Path,
        config_anchor: Path,
        snapshot: CatalogSnapshot,
        default_launch: Dict[str, Any],
        default_readme_value: Any,
    ) -> Dict[str, ServiceDefinition]:
        source = self._display_path(file_path)
        services: Dict[str, ServiceDefinition] = {}
        raw_service_nodes = list(self._iter_service_nodes(parsed))
        if not raw_service_nodes:
            return services

        for index, raw_node in enumerate(raw_service_nodes):
            service = self._normalize_service(
                raw_node,
                index,
                source,
                config_anchor,
                snapshot,
                default_launch,
                default_readme_value,
            )
            if service is None:
                continue
            services[service.service_id] = service
        return services

    def _iter_service_nodes(self, parsed: Dict[str, Any]) -> Iterable[Any]:
        if "service" in parsed:
            yield parsed["service"]

        services = parsed.get("services")
        if isinstance(services, list):
            for item in services:
                yield item
        elif isinstance(services, dict):
            for key, value in services.items():
                if isinstance(value, dict):
                    payload = dict(value)
                    payload.setdefault("id", key)
                    yield payload
                else:
                    yield {"id": key, "base_url": value}

        backends = parsed.get("backends")
        if isinstance(backends, list):
            for item in backends:
                if isinstance(item, dict):
                    payload = dict(item)
                    payload.setdefault("id", payload.get("backend_id"))
                    payload.setdefault("name", payload.get("label") or payload.get("backend_name"))
                    yield payload

    def _normalize_service(
        self,
        raw_node: Any,
        index: int,
        source: str,
        config_anchor: Path,
        snapshot: CatalogSnapshot,
        default_launch: Dict[str, Any],
        default_readme_value: Any,
    ) -> Optional[ServiceDefinition]:
        node: Dict[str, Any]
        if isinstance(raw_node, str):
            node = {"base_url": raw_node}
        elif isinstance(raw_node, dict):
            node = dict(raw_node)
        else:
            snapshot.issues.append(
                CatalogIssue(
                    level="error",
                    code="invalid_service",
                    source=source,
                    field=f"services[{index}]",
                    message="service entry must be a mapping or URL string",
                )
            )
            return None

        base_url_raw = node.get("base_url") or node.get("url") or node.get("endpoint")
        base_url = self._normalize_base_url(base_url_raw)
        if not base_url:
            snapshot.issues.append(
                CatalogIssue(
                    level="error",
                    code="invalid_service_url",
                    source=source,
                    field=f"services[{index}].base_url",
                    message="service base_url must be a plain http(s) origin",
                )
            )
            return None

        service_id = str(node.get("id") or node.get("name") or f"service_{index}").strip()
        if not service_id:
            service_id = f"service_{index}"

        launch = self._merge_optional_mappings(default_launch, node.get("launch"))
        readme_path = self._resolve_readme_path(
            raw_value=(
                node.get("readme_path")
                or node.get("readme")
                or default_readme_value
                or launch.get("readme")
            ),
            source=source,
            field=f"services[{index}].readme_path",
            config_anchor=config_anchor,
            snapshot=snapshot,
        )

        known_keys = {
            "id",
            "name",
            "label",
            "base_url",
            "url",
            "endpoint",
            "readme_path",
            "readme",
            "description",
            "capabilities",
            "constraints",
            "launch",
            "request_defaults",
            "backend_id",
            "backend_name",
            "type",
            "enabled",
            "priority",
            "weight",
            "api_key_env",
            "headers",
            "timeout_sec",
        }

        return ServiceDefinition(
            service_id=service_id,
            base_url=base_url,
            source=source,
            name=str(node.get("name") or node.get("label") or "").strip(),
            description=str(node.get("description") or "").strip(),
            readme_path=readme_path,
            capabilities=self._normalize_optional_mapping(node.get("capabilities")),
            constraints=self._normalize_optional_mapping(node.get("constraints")),
            launch=launch,
            request_defaults=self._normalize_optional_mapping(node.get("request_defaults")),
            extra={key: value for key, value in node.items() if key not in known_keys},
        )

    def _collect_models(
        self,
        parsed: Dict[str, Any],
        file_path: Path,
        config_anchor: Path,
        snapshot: CatalogSnapshot,
        default_launch: Dict[str, Any],
        default_readme_value: Any,
    ) -> List[ModelDefinition]:
        source = self._display_path(file_path)
        model_candidates = self._collect_model_candidates(parsed)
        models: List[ModelDefinition] = []

        for index, candidate in enumerate(model_candidates):
            model = self._normalize_model(
                candidate,
                index,
                source,
                config_anchor,
                snapshot,
                default_launch,
                default_readme_value,
            )
            if model is not None:
                models.append(model)

        if not models:
            snapshot.issues.append(
                CatalogIssue(
                    level="warning",
                    code="no_models",
                    source=source,
                    message="catalog file does not define any model entries",
                )
            )
        return models

    def _collect_model_candidates(self, parsed: Dict[str, Any]) -> List[Dict[str, Any]]:
        candidates: List[Dict[str, Any]] = []

        def push(candidate: Any, extra: Optional[Dict[str, Any]] = None) -> None:
            if isinstance(candidate, str):
                payload: Dict[str, Any] = {"id": candidate}
            elif isinstance(candidate, dict):
                payload = dict(candidate)
            else:
                return
            if extra:
                for key, value in extra.items():
                    payload.setdefault(key, value)
            candidates.append(payload)

        models = parsed.get("models")
        if isinstance(models, list):
            for item in models:
                push(item)
        elif isinstance(models, dict):
            for key, value in models.items():
                if isinstance(value, dict):
                    payload = dict(value)
                    payload.setdefault("id", key)
                    candidates.append(payload)
                elif isinstance(value, str):
                    candidates.append({"id": key, "family": value})

        if "model" in parsed:
            push(parsed.get("model"))

        catalog = parsed.get("catalog")
        if isinstance(catalog, dict):
            catalog_models = catalog.get("models")
            if isinstance(catalog_models, list):
                for item in catalog_models:
                    push(item)
            elif isinstance(catalog_models, dict):
                for key, value in catalog_models.items():
                    if isinstance(value, dict):
                        payload = dict(value)
                        payload.setdefault("id", key)
                        candidates.append(payload)

        tasks = parsed.get("tasks")
        if isinstance(tasks, list):
            for task_node in tasks:
                if not isinstance(task_node, dict):
                    continue
                task_id = task_node.get("id") or task_node.get("task")
                task_label = task_node.get("label") or task_node.get("name")
                modes = task_node.get("modes")
                if isinstance(modes, list):
                    for mode_node in modes:
                        if not isinstance(mode_node, dict):
                            continue
                        mode_id = mode_node.get("id") or mode_node.get("mode")
                        mode_label = mode_node.get("label") or mode_node.get("name")
                        service_id = mode_node.get("service_id") or mode_node.get("service")
                        mode_extra: Dict[str, Any] = {
                            "task": task_id,
                            "task_label": task_label,
                            "mode": mode_id,
                            "mode_label": mode_label,
                        }
                        if service_id:
                            mode_extra["service_id"] = service_id

                        nested_models = mode_node.get("models")
                        if isinstance(nested_models, list):
                            for item in nested_models:
                                push(item, mode_extra)

                        if "model" in mode_node:
                            push(mode_node.get("model"), mode_extra)

                nested_models = task_node.get("models")
                if isinstance(nested_models, list):
                    for item in nested_models:
                        push(
                            item,
                            {
                                "task": task_id,
                                "task_label": task_label,
                            },
                        )

        return candidates

    def _normalize_model(
        self,
        candidate: Dict[str, Any],
        index: int,
        source: str,
        config_anchor: Path,
        snapshot: CatalogSnapshot,
        default_launch: Dict[str, Any],
        default_readme_value: Any,
    ) -> Optional[ModelDefinition]:
        model_id = str(candidate.get("id") or candidate.get("model_id") or "").strip()
        if not model_id:
            snapshot.issues.append(
                CatalogIssue(
                    level="error",
                    code="missing_model_id",
                    source=source,
                    field=f"models[{index}].id",
                    message="model id is required",
                )
            )
            return None

        family = str(candidate.get("family") or candidate.get("family_id") or model_id).strip()
        if not family:
            family = model_id

        task = str(candidate.get("task") or "default").strip() or "default"
        mode = str(candidate.get("mode") or "default").strip() or "default"

        parameters = self._normalize_parameters(candidate.get("parameters"), source, index, snapshot)

        launch = self._merge_optional_mappings(default_launch, candidate.get("launch"))
        readme_path = self._resolve_readme_path(
            raw_value=(
                candidate.get("readme_path")
                or candidate.get("readme")
                or default_readme_value
                or launch.get("readme")
            ),
            source=source,
            field=f"models[{index}].readme_path",
            config_anchor=config_anchor,
            snapshot=snapshot,
        )

        known_keys = {
            "id",
            "model_id",
            "family",
            "family_id",
            "task",
            "mode",
            "service_id",
            "service",
            "family_label",
            "family_name",
            "mode_label",
            "mode_name",
            "task_label",
            "task_name",
            "label",
            "description",
            "readme_path",
            "readme",
            "parameters",
            "capabilities",
            "constraints",
            "launch",
            "request_defaults",
        }

        return ModelDefinition(
            model_id=model_id,
            family=family,
            source=source,
            task=task,
            mode=mode,
            service_id=str(candidate.get("service_id") or candidate.get("service") or "").strip(),
            family_label=str(candidate.get("family_label") or candidate.get("family_name") or "").strip(),
            mode_label=str(candidate.get("mode_label") or candidate.get("mode_name") or "").strip(),
            task_label=str(candidate.get("task_label") or candidate.get("task_name") or "").strip(),
            label=str(candidate.get("label") or "").strip(),
            description=str(candidate.get("description") or "").strip(),
            readme_path=readme_path,
            capabilities=self._normalize_optional_mapping(candidate.get("capabilities")),
            constraints=self._normalize_optional_mapping(candidate.get("constraints")),
            launch=launch,
            request_defaults=self._normalize_optional_mapping(candidate.get("request_defaults")),
            parameters=parameters,
            extra={key: value for key, value in candidate.items() if key not in known_keys},
        )

    def _normalize_parameters(
        self,
        raw_value: Any,
        source: str,
        index: int,
        snapshot: CatalogSnapshot,
    ) -> List[Dict[str, Any]]:
        if raw_value is None:
            return []

        normalized: List[Dict[str, Any]] = []
        items: List[Any]
        if isinstance(raw_value, dict):
            items = []
            for key, value in raw_value.items():
                if isinstance(value, dict):
                    payload = dict(value)
                    payload.setdefault("id", key)
                    items.append(payload)
                else:
                    items.append({"id": key, "default": value})
        elif isinstance(raw_value, list):
            items = raw_value
        else:
            snapshot.issues.append(
                CatalogIssue(
                    level="error",
                    code="invalid_parameters",
                    source=source,
                    field=f"models[{index}].parameters",
                    message="parameters must be a list or mapping",
                )
            )
            return []

        for param_index, item in enumerate(items):
            if isinstance(item, str):
                normalized.append(
                    {
                        "id": item,
                        "label": item,
                        "type": "string",
                        "request_path": item,
                    }
                )
                continue

            if not isinstance(item, dict):
                snapshot.issues.append(
                    CatalogIssue(
                        level="warning",
                        code="invalid_parameter_entry",
                        source=source,
                        field=f"models[{index}].parameters[{param_index}]",
                        message="parameter entry is ignored because it is not a mapping",
                    )
                )
                continue

            parameter_id = str(item.get("id") or "").strip()
            if not parameter_id:
                snapshot.issues.append(
                    CatalogIssue(
                        level="warning",
                        code="missing_parameter_id",
                        source=source,
                        field=f"models[{index}].parameters[{param_index}]",
                        message="parameter entry is ignored because id is missing",
                    )
                )
                continue

            parameter: Dict[str, Any] = dict(item)
            parameter["id"] = parameter_id
            parameter.setdefault("label", str(item.get("name") or parameter_id))

            inferred_type = str(item.get("type") or self._infer_parameter_type(item.get("default")) or "string")
            if inferred_type not in {"string", "number", "integer", "boolean"}:
                inferred_type = "string"
            parameter["type"] = inferred_type

            options = parameter.get("options")
            if options is not None and not isinstance(options, list):
                parameter["options"] = [options]

            if "request_path" not in parameter:
                parameter["request_path"] = str(item.get("path") or item.get("requestPath") or parameter_id)

            normalized.append(parameter)

        return normalized

    @staticmethod
    def _infer_parameter_type(default: Any) -> str:
        if isinstance(default, bool):
            return "boolean"
        if isinstance(default, int) and not isinstance(default, bool):
            return "integer"
        if isinstance(default, float):
            return "number"
        return "string"

    @staticmethod
    def _normalize_optional_mapping(raw_value: Any) -> Dict[str, Any]:
        if isinstance(raw_value, dict):
            return dict(raw_value)
        return {}

    @staticmethod
    def _merge_optional_mappings(base: Any, override: Any) -> Dict[str, Any]:
        merged: Dict[str, Any] = CatalogLoader._normalize_optional_mapping(base)
        override_map = CatalogLoader._normalize_optional_mapping(override)
        for key, value in override_map.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = CatalogLoader._merge_optional_mappings(merged.get(key), value)
            else:
                merged[key] = value
        return merged

    def _resolve_readme_path(
        self,
        *,
        raw_value: Any,
        source: str,
        field: str,
        config_anchor: Path,
        snapshot: CatalogSnapshot,
    ) -> str:
        if raw_value is None:
            return ""

        raw = str(raw_value).strip()
        if not raw:
            return ""

        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = (config_anchor / candidate).resolve()
        else:
            candidate = candidate.resolve()

        if not self._is_within(candidate, self.repo_root):
            snapshot.issues.append(
                CatalogIssue(
                    level="warning",
                    code="readme_outside_repo",
                    source=source,
                    field=field,
                    message="README path is outside repository and is ignored",
                )
            )
            return ""

        if not candidate.name.lower().startswith("readme"):
            snapshot.issues.append(
                CatalogIssue(
                    level="warning",
                    code="readme_name_invalid",
                    source=source,
                    field=field,
                    message="README path must target a README file",
                )
            )
            return ""

        if not candidate.exists() or not candidate.is_file():
            snapshot.issues.append(
                CatalogIssue(
                    level="warning",
                    code="readme_missing",
                    source=source,
                    field=field,
                    message="README path does not exist and is ignored",
                )
            )
            return ""

        return candidate.relative_to(self.repo_root).as_posix()

    @staticmethod
    def _normalize_base_url(raw_value: Any) -> str:
        if raw_value is None:
            return ""
        raw = str(raw_value).strip()
        if not raw:
            return ""

        parsed = urlparse(raw)
        if parsed.scheme not in {"http", "https"}:
            return ""
        if not parsed.hostname:
            return ""
        if parsed.username or parsed.password:
            return ""
        if parsed.query or parsed.fragment:
            return ""

        path = parsed.path.strip()
        if path not in {"", "/"}:
            return ""

        origin = f"{parsed.scheme}://{parsed.hostname}"
        if parsed.port:
            origin += f":{parsed.port}"
        return origin

    def _display_path(self, path: Path) -> str:
        resolved = path.resolve()
        if self._is_within(resolved, self.repo_root):
            return resolved.relative_to(self.repo_root).as_posix()
        return str(resolved)

    @staticmethod
    def _is_within(path: Path, root: Path) -> bool:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False
