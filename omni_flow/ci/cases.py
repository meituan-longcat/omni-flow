"""Model-independent benchmark case records and request rendering."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .context import validate_id
from .manifest import DatasetSpec


class BenchmarkCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    description: str
    input_modalities: list[Literal["text", "image", "audio", "video"]] = Field(
        default_factory=list
    )
    inputs: dict[str, Any] = Field(default_factory=dict)
    request: dict[str, Any] = Field(default_factory=dict)
    asset_ids: list[str] = Field(default_factory=list)
    expected: dict[str, Any] = Field(default_factory=dict)
    synthetic: bool = False
    accuracy_eligible: bool = True
    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_case(self) -> "BenchmarkCase":
        validate_id(self.id, "case.id")
        if self.synthetic and self.accuracy_eligible:
            raise ValueError("synthetic cases must set accuracy_eligible=false")
        return self


def load_benchmark_cases(spec: DatasetSpec) -> list[BenchmarkCase]:
    path = Path(spec.uri)
    if not path.is_file():
        raise FileNotFoundError(f"benchmark dataset not found: {path}")
    if spec.format == "jsonl":
        values = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif spec.format == "json":
        loaded = json.loads(path.read_text(encoding="utf-8"))
        values = loaded.get("cases", loaded) if isinstance(loaded, dict) else loaded
    else:
        raise ValueError("parquet benchmark cases require a dataset plugin")
    if not isinstance(values, list):
        raise ValueError(f"benchmark dataset root must be a list: {path}")
    cases = [BenchmarkCase.model_validate(value) for value in values]
    return cases[: spec.limit] if spec.limit else cases


def render_case_request(
    template: dict[str, Any], case: BenchmarkCase
) -> dict[str, Any]:
    """Render case placeholders, then deep-merge an explicit request patch."""
    variables = {
        "id": case.id,
        "description": case.description,
        "inputs": case.inputs,
        "asset_ids": case.asset_ids,
        "expected": case.expected,
    }
    rendered = _render(copy.deepcopy(template), variables)
    merged = _deep_merge(rendered, case.request)
    merged["_ci"] = case_provenance(case)
    return merged


def split_case_metadata(
    payload: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    request = copy.deepcopy(payload)
    metadata = request.pop("_ci", {})
    if not isinstance(metadata, dict):
        raise ValueError("request _ci metadata must be an object")
    return request, metadata


def case_provenance(case: BenchmarkCase) -> dict[str, Any]:
    return {
        "case_id": case.id,
        "description": case.description,
        "input_modalities": case.input_modalities,
        "asset_ids": case.asset_ids,
        "expected": case.expected,
        "synthetic": case.synthetic,
        "accuracy_eligible": case.accuracy_eligible,
        "tags": case.tags,
    }


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


_PLACEHOLDER = re.compile(r"^\$\{case\.([A-Za-z0-9_.-]+)\}$")


def _render(value: Any, variables: dict[str, Any]) -> Any:
    if isinstance(value, list):
        return [_render(item, variables) for item in value]
    if isinstance(value, dict):
        return {key: _render(item, variables) for key, item in value.items()}
    if not isinstance(value, str):
        return value
    match = _PLACEHOLDER.fullmatch(value)
    if not match:
        return value
    current: Any = variables
    for part in match.group(1).split("."):
        if not isinstance(current, dict) or part not in current:
            raise KeyError(f"unknown case placeholder: {value}")
        current = current[part]
    return copy.deepcopy(current)
