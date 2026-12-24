"""Compute Flow role for dynamically batched continuous-action encoders."""

from __future__ import annotations

from omni_flow.utils.native_runtime.calls import paired_adapter_call
from omni_flow.compute_flow.utils.resource_program import resource_program

from typing import Any, Dict, Mapping, Tuple

import torch

from omni_flow.compute_flow.encoder.role import packed_output_frames
from omni_flow.compute_flow.encoder.role import BatchedEncoderRoleBase
from omni_flow.compute_flow.encoder.output import preserve_output_declaration
from omni_flow.control_flow.sdk.role import RequestMeta
from omni_flow.utils import logging

from .base import ActionEncoderResult
from .registry import create_action_encoder_hook

logger = logging.getLogger(__name__)

_ACTION_CACHE_BUNDLE_PARAM = "__action_encode_bundle__"


class BatchedActionEncoderRole(BatchedEncoderRoleBase[ActionEncoderResult]):
    """Generic action runtime; a hook owns embodiment-specific transforms."""

    encoder_kind = "action"
    config_section = "action_encoder"
    log_namespace = "action_encoder"
    default_dtype = "bfloat16"
    default_output_name = "action_emb"
    cache_env = "OMNI_FLOW_ACTION_ENCODE_CACHE"
    cache_key_salt = "action-encode-bundle-v1:"
    cache_payload_names = frozenset(("action", "actions"))
    executor_suffix = "action-forward"
    _role_logger = logger

    def _create_hook(
        self,
        *,
        family: str,
        hook_class: str | None,
        model_path: str,
        params: Mapping[str, Any],
    ) -> Any:
        return create_action_encoder_hook(
            family or None,
            model_path,
            hook_class=hook_class,
            device=self.device,
            dtype=self.dtype,
            config=params,
            weight_manager=self.memory_manager,
        )

    @staticmethod
    def _unwrap_action(params: Mapping[str, Any]) -> Any:
        payload = params.get("action", params.get("actions"))
        if isinstance(payload, list) and len(payload) == 1:
            candidate = payload[0]
            if isinstance(candidate, torch.Tensor) or (
                isinstance(candidate, list)
                and candidate
                and isinstance(candidate[0], (list, tuple))
            ):
                payload = candidate
        if payload is None:
            raise ValueError("action encoder input requires 'action' or 'actions'")
        return payload

    def _decode_params(self, params: Mapping[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        return self._unwrap_action(params), dict(params)

    def _normalize_result(self, result: Any) -> ActionEncoderResult:
        if not isinstance(result, ActionEncoderResult):
            raise TypeError(
                "action hook split must return ActionEncoderResult, got "
                f"{type(result)!r}"
            )
        result.embedding = preserve_output_declaration(result.embedding, result.embedding.detach().contiguous())
        result.auxiliary = {
            name: preserve_output_declaration(value, value.detach().contiguous())
            for name, value in result.auxiliary.items()
        }
        return result

    def _result_tensors(self, result: ActionEncoderResult) -> Dict[str, torch.Tensor]:
        tensors = {self.output_name: result.embedding}
        collisions = set(tensors).intersection(result.auxiliary)
        if collisions:
            raise ValueError(
                "action auxiliary output names collide with encoder outputs: "
                f"{sorted(collisions)}"
            )
        tensors.update(result.auxiliary)
        return tensors

    @resource_program
    def _query_cached_result(
        self, meta: RequestMeta, cache_key: str
    ) -> Dict[str, torch.Tensor] | None:
        cached = yield from self._query_resident_tensor_bundle.steps(
            self, meta, storage_name=_ACTION_CACHE_BUNDLE_PARAM, cache_key=cache_key)
        return None if cached is None else cached[0]

    _query_cached_result_async = _query_cached_result.asynchronous

    @resource_program
    def _publish_cached_result(
        self,
        meta: RequestMeta,
        cache_key: str,
        result: ActionEncoderResult | Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        tensors = result if isinstance(result, dict) else self._result_tensors(result)
        pooled, _ = yield from self._publish_resident_tensor_bundle.steps(
            self, meta, storage_name=_ACTION_CACHE_BUNDLE_PARAM,
            cache_key=cache_key, tensors=tensors)
        return pooled

    _publish_cached_result_async = _publish_cached_result.asynchronous

    def _batch_result_output_frame(self, result):
        if not self._is_default_paired_method("_publish_tensor", BatchedActionEncoderRole):
            return None
        return result if isinstance(result, dict) else self._result_tensors(result)

    @packed_output_frames
    @resource_program
    def _wrap_result(
        self,
        meta: RequestMeta,
        result: ActionEncoderResult | Dict[str, torch.Tensor],
        *,
        pool_backed: bool = False,
    ) -> Dict[str, Any]:
        tensors = result if isinstance(result, dict) else self._result_tensors(result)
        if pool_backed:
            return dict(tensors)
        if self._is_default_paired_method("_publish_tensor", BatchedActionEncoderRole):
            return (yield from self._publish_tensors.steps(self, meta, tensors))
        frame = {}
        for name, tensor in tensors.items():
            frame[name] = (
                yield paired_adapter_call(self, "_publish_tensor", name, tensor, meta)
            )
        return frame

    _wrap_result_async = _wrap_result.asynchronous


__all__ = ["BatchedActionEncoderRole"]
