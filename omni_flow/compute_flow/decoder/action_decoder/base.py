"""Hook contract for continuous robot-action decoders."""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Sequence


def _to_nested_list(value: Any) -> list[list[float]]:
    """Materialize one finite, rectangular ``[H,D]`` action chunk."""

    if hasattr(value, "detach"):
        value = value.detach().to("cpu").tolist()
    elif hasattr(value, "tolist"):
        value = value.tolist()
    if (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and len(value) == 1
        and isinstance(value[0], Sequence)
        and value[0]
        and isinstance(value[0][0], Sequence)
    ):
        value = value[0]
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise TypeError("decoded actions must have shape [H,D]")
    rows: list[list[float]] = []
    action_dim: int | None = None
    for row_index, row in enumerate(value):
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes, bytearray)):
            raise TypeError(f"decoded action row {row_index} is not an array")
        numbers = [float(item) for item in row]
        if not numbers or any(not math.isfinite(item) for item in numbers):
            raise ValueError(f"decoded action row {row_index} must contain finite values")
        if action_dim is None:
            action_dim = len(numbers)
        elif len(numbers) != action_dim:
            raise ValueError("decoded action chunk must be a rectangular [H,D] array")
        rows.append(numbers)
    if not rows:
        raise ValueError("decoded action chunk cannot be empty")
    return rows


@dataclass(frozen=True)
class ActionDecoderRequest:
    """One normalized request admitted to an action-decoder batch."""

    payload: Any
    context: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class ActionDecoderBatch:
    """A homogeneous model batch and its request-order metadata."""

    tensors: Dict[str, Any]
    metadata: Dict[str, Any]


@dataclass(frozen=True)
class ActionDecoderOutput:
    """Canonical decoder result before graph publication."""

    actions: Any
    model: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


class ActionDecoderHook(ABC):
    """Model hook behind the common ``action_decoder.decode`` interface."""

    model_family = "vla"

    def __init__(self, *, config: Mapping[str, Any], role: Any) -> None:
        self.config = dict(config)
        self.role = role
        self.device = role.device
        self.dtype = role.dtype

    def initialize(self) -> None:
        """Load an optional learned action head after device activation."""

    @abstractmethod
    def normalize_request(
        self, meta: Any, input_params: Mapping[str, Any]
    ) -> ActionDecoderRequest | None:
        """Materialize one graph input, or return ``None`` to skip decoding."""

    @abstractmethod
    def batch_key(self, request: ActionDecoderRequest) -> tuple[Any, ...]:
        """Return a correctness bucket (shape, head type and embodiment)."""

    @abstractmethod
    def collate(
        self, requests: Sequence[ActionDecoderRequest]
    ) -> ActionDecoderBatch:
        """Build one homogeneous device batch."""

    @abstractmethod
    def decode_batch(self, batch: ActionDecoderBatch) -> Any:
        """Apply the learned head and/or deterministic action transforms."""

    @abstractmethod
    def split(
        self, output: Any, batch: ActionDecoderBatch
    ) -> Sequence[ActionDecoderOutput]:
        """Restore request order and return canonical action chunks."""

    def publish(self, output: ActionDecoderOutput) -> Dict[str, Any]:
        """Publish the stable one-request/one-chunk ABI as canonical JSON."""

        actions = _to_nested_list(output.actions)
        response = {
            "actions": actions,
            "model": str(output.model),
            "action_horizon": len(actions),
            "action_dim": len(actions[0]),
            "normalized": False,
            "metadata": dict(output.metadata),
        }
        output_name = str(self.config.get("output_name") or "action_response")
        return {
            output_name: json.dumps(
                response, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
        }


__all__ = [
    "ActionDecoderBatch",
    "ActionDecoderHook",
    "ActionDecoderOutput",
    "ActionDecoderRequest",
]
