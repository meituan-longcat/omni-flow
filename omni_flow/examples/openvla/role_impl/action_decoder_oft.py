"""OpenVLA-OFT learned L1 decoder and deterministic action finalization."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from omni_flow.compute_flow.decoder.action_decoder import (
    ActionDecoderBatch,
    ActionDecoderHook,
    ActionDecoderOutput,
    ActionDecoderRequest,
    register_action_decoder_hook,
    transform_action_tensor,
)
from omni_flow.compute_flow.utils.modeling import (
    load_module_from_torch_checkpoint,
    load_torch_state_dict,
)

from .action_head_oft import L1RegressionActionHead


def _unwrap(value: Any) -> Any:
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value


def _mapping(value: Any, *, name: str) -> dict[str, Any]:
    value = _unwrap(value)
    if value is None:
        return {}
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a JSON object")
    return dict(value)


def _find_action_head(root: str, explicit: Any) -> Path:
    if explicit:
        path = Path(str(explicit)).expanduser()
        if not path.is_absolute() and root:
            path = Path(root) / path
        if not path.is_file():
            raise FileNotFoundError(f"OFT action-head checkpoint not found: {path}")
        return path.resolve()
    if not root:
        raise ValueError("OpenVLA-OFT action decoder requires model_path")
    candidates = sorted(
        path
        for path in Path(root).iterdir()
        if path.is_file()
        and "action_head" in path.name
        and "checkpoint" in path.name
        and path.suffix in {".pt", ".pth", ".bin"}
    )
    if len(candidates) != 1:
        raise ValueError(
            "expected exactly one OpenVLA-OFT action_head checkpoint in "
            f"{root!r}, found {[path.name for path in candidates]}"
        )
    return candidates[0].resolve()


def _load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    return load_torch_state_dict(path, prefix="module.")


def _infer_action_head_shape(state: Mapping[str, torch.Tensor]) -> tuple[int, int, int]:
    """Infer ``(llm_dim, hidden_dim, action_dim)`` from official OFT weights."""

    try:
        fc1 = state["model.fc1.weight"]
        fc2 = state["model.fc2.weight"]
        layer_norm = state["model.layer_norm1.weight"]
    except KeyError as exc:
        raise ValueError(f"OFT action-head checkpoint is missing {exc.args[0]!r}") from exc
    if fc1.ndim != 2 or fc2.ndim != 2 or layer_norm.ndim != 1:
        raise ValueError("OFT action-head checkpoint has invalid projection shapes")
    hidden_dim, fused_input_dim = (int(value) for value in fc1.shape)
    action_dim, fc2_hidden_dim = (int(value) for value in fc2.shape)
    if hidden_dim != fc2_hidden_dim or int(layer_norm.numel()) != fused_input_dim:
        raise ValueError("OFT action-head checkpoint dimensions are inconsistent")
    if action_dim <= 0 or fused_input_dim % action_dim:
        raise ValueError("OFT action-head fused input is not divisible by action_dim")
    return fused_input_dim // action_dim, hidden_dim, action_dim


def _unnormalize(actions: torch.Tensor, context: Mapping[str, Any]) -> torch.Tensor:
    mode = str(context.get("normalization_mode") or "quantiles").lower()
    aliases = {
        "normal": "mean_std",
        "bounds": "min_max",
        "bounds_q99": "quantiles",
    }
    mode = aliases.get(mode, mode)
    stats = context.get("action_stats")
    # Match OpenVLA-OFT's reference inverse span, including its epsilon.
    return transform_action_tensor(
        actions,
        mode=mode,
        stats=stats if isinstance(stats, Mapping) else None,
        inverse=True,
        span_epsilon=1e-8,
    )


@register_action_decoder_hook("openvla-oft", "openvla_oft")
class OpenVLAOFTL1ActionDecoderHook(ActionDecoderHook):
    """Strict checkpoint-backed OFT L1 action decoder."""

    model_family = "openvla-oft"

    def initialize(self) -> None:
        checkpoint = _find_action_head(
            self.role.model_path, self.config.get("action_head_path")
        )
        state = _load_state_dict(checkpoint)
        inferred_input, inferred_hidden, inferred_action = _infer_action_head_shape(state)
        del state
        configured = {
            "input_dim": self.config.get("input_dim"),
            "hidden_dim": self.config.get("hidden_dim"),
            "action_dim": self.config.get("action_dim"),
        }
        inferred = {
            "input_dim": inferred_input,
            "hidden_dim": inferred_hidden,
            "action_dim": inferred_action,
        }
        for name, value in configured.items():
            if value is not None and int(value) != inferred[name]:
                raise ValueError(
                    f"configured OFT {name}={value} does not match action-head "
                    f"checkpoint {inferred[name]}"
                )
        self.input_dim = inferred_input
        self.hidden_dim = inferred_hidden
        self.action_dim = inferred_action
        self.chunk_size = int(self.config.get("chunk_size") or 8)

        def build_model():
            return L1RegressionActionHead(
                input_dim=self.input_dim,
                hidden_dim=self.hidden_dim,
                action_dim=self.action_dim,
                chunk_size=self.chunk_size,
            )

        def load_weights(model):
            load_module_from_torch_checkpoint(
                model,
                checkpoint,
                prefix="module.",
                strict=True,
            )

        def prepare(model):
            model.to(device=self.device, dtype=self.dtype)
            model.eval()

        self.action_head = self.role.load_managed_model(
            build_model=build_model,
            load_weights=load_weights,
            postprocess=prepare,
            weight_root=str(checkpoint),
            target_device=self.device,
        )

    def normalize_request(self, meta, input_params):
        del meta
        payload = input_params.get("action_payload")
        if payload is None:
            payload = input_params.get("action_features")
        payload = _unwrap(payload)
        if payload is None:
            return None
        features = torch.as_tensor(payload)
        if features.ndim == 3:
            if int(features.shape[0]) != 1:
                raise ValueError("one OFT decoder request must have batch size 1")
            features = features[0]
        expected = (self.chunk_size * self.action_dim, self.input_dim)
        if features.ndim != 2 or tuple(features.shape) != expected:
            raise ValueError(
                f"OFT action features must be {expected}, got {tuple(features.shape)}"
            )
        if not bool(torch.isfinite(features).all()):
            raise ValueError("OFT action features contain non-finite values")
        context = _mapping(input_params.get("decode_context"), name="decode_context")
        metadata = _mapping(
            input_params.get("inference_metadata"), name="inference_metadata"
        )
        for name, expected_value in (
            ("action_dim", self.action_dim),
            ("chunk_size", self.chunk_size),
        ):
            actual = int(context.get(name) or expected_value)
            if actual != expected_value:
                raise ValueError(
                    f"OFT request {name}={actual} does not match checkpoint "
                    f"{name}={expected_value}"
                )
            context[name] = actual
        return ActionDecoderRequest(features, context=context, metadata=metadata)

    def batch_key(self, request):
        return tuple(request.payload.shape), str(request.payload.dtype)

    def collate(self, requests):
        if not requests:
            raise ValueError("OFT action decoder batch cannot be empty")
        features = torch.stack([request.payload for request in requests], dim=0).to(
            device=self.device, dtype=self.dtype, non_blocking=True
        )
        return ActionDecoderBatch(
            tensors={"action_features": features},
            metadata={"requests": list(requests)},
        )

    def decode_batch(self, batch):
        return self.action_head.predict_action(batch.tensors["action_features"])

    def split(self, output, batch):
        expected = (
            len(batch.metadata["requests"]),
            self.chunk_size,
            self.action_dim,
        )
        if not torch.is_tensor(output) or tuple(output.shape) != expected:
            raise ValueError(
                f"OFT L1 head output must be {expected}, got "
                f"{getattr(output, 'shape', None)}"
            )
        results = []
        for actions, request in zip(output.unbind(0), batch.metadata["requests"]):
            # The official head runs in BF16, then promotes its result to
            # float32 before applying dataset statistics.
            actions = actions.float()
            actions = _unnormalize(actions, request.context)
            metadata = dict(request.metadata)
            metadata.update({"decoder": "openvla-oft-l1", "head": "l1"})
            if request.context.get("unnorm_key") is not None:
                metadata["unnorm_key"] = str(request.context["unnorm_key"])
            results.append(
                ActionDecoderOutput(
                    actions=actions,
                    model="openvla-oft",
                    metadata=metadata,
                )
            )
        return results


__all__ = ["OpenVLAOFTL1ActionDecoderHook"]
