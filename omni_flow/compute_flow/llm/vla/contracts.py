"""Dependency-free wire contracts shared by Compute Flow VLA backends.

Keep this module free of Torch/NumPy so request validation can run in the
entry process and in lightweight CI environments.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


class VLAContractError(ValueError):
    """An external VLA request or response violates the serving contract."""


def unwrap_singleton(value: Any, *, field_name: str) -> Any:
    """Remove the one list level introduced by graph fan-in.

    Image histories and action chunks are themselves lists, so callers must
    use this only at a named graph-interface boundary.
    """

    if isinstance(value, list):
        if len(value) != 1:
            raise VLAContractError(
                f"{field_name} must contain exactly one graph value, got {len(value)}"
            )
        return value[0]
    return value


def decode_graph_object(value: Any, *, field_name: str) -> dict[str, Any]:
    """Decode an object accepted from Entry's graph HTTP adapter."""

    value = unwrap_singleton(value, field_name=field_name)
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise VLAContractError(f"{field_name} is not valid JSON: {exc}") from exc
    if not isinstance(value, Mapping):
        raise VLAContractError(f"{field_name} must be an object")
    return dict(value)


def _finite_vector(value: Any, *, field_name: str) -> tuple[float, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise VLAContractError(f"{field_name} must be a numeric array")
    result = []
    for index, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise VLAContractError(f"{field_name}[{index}] must be numeric")
        number = float(item)
        if not math.isfinite(number):
            raise VLAContractError(f"{field_name}[{index}] must be finite")
        result.append(number)
    if not result:
        raise VLAContractError(f"{field_name} cannot be empty")
    return tuple(result)


def _extract_images(observation: Mapping[str, Any]) -> dict[str, Any]:
    nested = observation.get("images")
    images: dict[str, Any] = {}
    if nested is not None:
        if not isinstance(nested, Mapping):
            raise VLAContractError("observation.images must be an object")
        images.update({str(key): value for key, value in nested.items()})

    prefix = "observation.images."
    for key, value in observation.items():
        key = str(key)
        if key.startswith(prefix):
            images.setdefault(key[len(prefix) :], value)
    if "image" in observation:
        images.setdefault("image", observation["image"])

    images = {key: value for key, value in images.items() if value is not None}
    if not images:
        raise VLAContractError("observation must contain at least one image")
    if any(not key.strip() for key in images):
        raise VLAContractError("camera names cannot be empty")
    return images


@dataclass(frozen=True)
class VLARequest:
    """Canonical request passed from a model processor to a policy actor."""

    model: str
    images: dict[str, Any]
    state: tuple[float, ...]
    task: str
    unnorm_key: str | None = None
    reset: bool = False
    seed: int | None = None
    inference: dict[str, Any] = field(default_factory=dict)
    request_id: str | None = None
    session_id: str | None = None

    @classmethod
    def from_graph_value(
        cls,
        value: Any,
        *,
        expected_model: str,
    ) -> "VLARequest":
        payload = decode_graph_object(value, field_name="input_request")
        expected_model = str(expected_model).strip().lower()
        if not expected_model:
            raise VLAContractError("expected_model cannot be empty")
        model = str(payload.get("model") or expected_model).strip().lower()
        if model != expected_model:
            raise VLAContractError(
                f"request model {model!r} does not match service {expected_model!r}"
            )

        observation_value = payload.get("observation", payload)
        if not isinstance(observation_value, Mapping):
            raise VLAContractError("observation must be an object")
        observation = dict(observation_value)
        images = _extract_images(observation)

        state_value = observation.get(
            "state", observation.get("observation.state", payload.get("state"))
        )
        state = _finite_vector(state_value, field_name="observation.state")

        task_value = observation.get(
            "task",
            payload.get("task", payload.get("instruction", payload.get("prompt"))),
        )
        if not isinstance(task_value, str) or not task_value.strip():
            raise VLAContractError("observation.task must be a non-empty string")

        inference = payload.get("inference") or {}
        if not isinstance(inference, Mapping):
            raise VLAContractError("inference must be an object")
        reset = payload.get("reset", False)
        if not isinstance(reset, bool):
            raise VLAContractError("reset must be boolean")
        seed = payload.get("seed")
        if isinstance(seed, bool) or (seed is not None and not isinstance(seed, int)):
            raise VLAContractError("seed must be an integer")
        unnorm_key = payload.get("unnorm_key")
        if unnorm_key is not None:
            if not isinstance(unnorm_key, str) or not unnorm_key.strip():
                raise VLAContractError("unnorm_key must be a non-empty string")
            unnorm_key = unnorm_key.strip()

        return cls(
            model=model,
            images=images,
            state=state,
            task=task_value.strip(),
            unnorm_key=unnorm_key,
            reset=reset,
            seed=seed,
            inference=dict(inference),
            request_id=_optional_text(payload.get("request_id"), "request_id"),
            session_id=_optional_text(payload.get("session_id"), "session_id"),
        )

    def to_model_payload(self) -> dict[str, Any]:
        """Return the JSON/tensor-neutral portion consumed by preprocessing."""

        return {
            "model": self.model,
            "images": self.images,
            "state": list(self.state),
            "task": self.task,
            "unnorm_key": self.unnorm_key,
            "reset": self.reset,
            "seed": self.seed,
            "inference": self.inference,
            "request_id": self.request_id,
            "session_id": self.session_id,
        }


def _optional_text(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise VLAContractError(f"{field_name} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True)
class ActionResponse:
    """Canonical graph result: one request always returns one action chunk."""

    actions: tuple[tuple[float, ...], ...]
    model: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_graph_value(cls, value: Any) -> "ActionResponse":
        """Validate and canonicalize one public ``action_response`` value."""

        payload = decode_graph_object(value, field_name="action_response")
        model = payload.get("model")
        if not isinstance(model, str) or not model.strip():
            raise VLAContractError("action_response.model must be non-empty")
        response = cls.build(
            payload.get("actions"),
            model=model.strip(),
            metadata=payload.get("metadata") or {},
        )
        for key, actual in (
            ("action_horizon", len(response.actions)),
            ("action_dim", len(response.actions[0])),
        ):
            declared = payload.get(key)
            if declared is None:
                continue
            if isinstance(declared, bool) or not isinstance(declared, int):
                raise VLAContractError(f"action_response.{key} must be an integer")
            if declared != actual:
                raise VLAContractError(
                    f"action_response.{key}={declared} does not match actions {actual}"
                )
        normalized = payload.get("normalized", False)
        if not isinstance(normalized, bool):
            raise VLAContractError("action_response.normalized must be boolean")
        if normalized:
            raise VLAContractError(
                "action_response must contain physical, unnormalized actions"
            )
        return response

    @classmethod
    def build(
        cls,
        actions: Any,
        *,
        model: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> "ActionResponse":
        if hasattr(actions, "detach"):
            actions = actions.detach().to("cpu").tolist()
        elif hasattr(actions, "tolist"):
            actions = actions.tolist()
        # A model actor returns [B, horizon, dim].  Each graph activation owns
        # one request, so remove exactly one batch dimension.
        if (
            isinstance(actions, Sequence)
            and len(actions) == 1
            and isinstance(actions[0], Sequence)
            and actions[0]
            and isinstance(actions[0][0], Sequence)
        ):
            actions = actions[0]
        if not isinstance(actions, Sequence) or isinstance(actions, (str, bytes)):
            raise VLAContractError("actions must have shape [horizon, action_dim]")
        rows = tuple(
            _finite_vector(row, field_name=f"actions[{index}]")
            for index, row in enumerate(actions)
        )
        if not rows:
            raise VLAContractError("actions cannot be empty")
        action_dim = len(rows[0])
        if any(len(row) != action_dim for row in rows):
            raise VLAContractError("all action rows must have the same dimension")
        return cls(rows, model=model, metadata=dict(metadata or {}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "actions": [list(row) for row in self.actions],
            "model": self.model,
            "action_horizon": len(self.actions),
            "action_dim": len(self.actions[0]),
            "normalized": False,
            "metadata": self.metadata,
        }
