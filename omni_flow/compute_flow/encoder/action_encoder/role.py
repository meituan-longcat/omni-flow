"""Compute Flow role for dynamically batched continuous-action encoders."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

import torch

from omni_flow.compute_flow.encoder.cuda_graph import EncoderCUDAGraphRunner
from omni_flow.compute_flow.encoder.role import BatchedEncoderRoleBase
from omni_flow.control_flow.roles.role import RequestMeta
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
    def _create_cuda_graph(params: Mapping[str, Any]) -> EncoderCUDAGraphRunner:
        return EncoderCUDAGraphRunner(
            enabled=bool(params.get("enable_cuda_graph", False)),
            warmup_steps=int(params.get("cuda_graph_warmup_steps", 2)),
            max_entries=int(params.get("cuda_graph_max_entries", 8)),
            verify_replay=bool(params.get("cuda_graph_verify_replay", False)),
            verify_atol=float(params.get("cuda_graph_verify_atol", 1e-2)),
            verify_rtol=float(params.get("cuda_graph_verify_rtol", 1e-2)),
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
        result.embedding = result.embedding.detach().to("cpu").contiguous()
        result.auxiliary = {
            name: value.detach().to("cpu").contiguous()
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

    def _query_cached_result(
        self, meta: RequestMeta, cache_key: str
    ) -> Dict[str, torch.Tensor] | None:
        cached = self._query_cached_tensor_bundle(
            meta,
            storage_name=_ACTION_CACHE_BUNDLE_PARAM,
            cache_key=cache_key,
            device="cpu",
        )
        return None if cached is None else cached[0]

    def _publish_cached_result(
        self,
        meta: RequestMeta,
        cache_key: str,
        result: ActionEncoderResult | Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        tensors = result if isinstance(result, dict) else self._result_tensors(result)
        pooled, _ = self._publish_cached_tensor_bundle(
            meta,
            storage_name=_ACTION_CACHE_BUNDLE_PARAM,
            cache_key=cache_key,
            tensors=tensors,
            device="cpu",
        )
        return pooled

    def _publish_tensor(
        self, name: str, tensor: torch.Tensor, meta: RequestMeta
    ) -> torch.Tensor:
        shared = self.memory_manager.create_output(
            name,
            req_id=meta.gc_id,
            session_id=meta.session_id,
            shape=tuple(tensor.shape),
            dtype=tensor.dtype,
            device="cpu",
        )
        shared.copy_(tensor)
        return shared

    def _wrap_result(
        self,
        meta: RequestMeta,
        result: ActionEncoderResult | Dict[str, torch.Tensor],
        *,
        pool_backed: bool = False,
    ) -> Dict[str, Any]:
        tensors = result if isinstance(result, dict) else self._result_tensors(result)
        frame = (
            dict(tensors)
            if pool_backed
            else {
                name: self._publish_tensor(name, tensor, meta)
                for name, tensor in tensors.items()
            }
        )
        return self.memory_manager.wrap_output_for_return(frame)

    async def encode(self, batch, batch_rid):
        del batch_rid
        return await self._encode_dynamic_batch(batch)


__all__ = ["BatchedActionEncoderRole"]
