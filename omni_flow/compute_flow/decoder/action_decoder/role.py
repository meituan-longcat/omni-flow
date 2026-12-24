"""Compute Flow role shell for one-shot robot action chunks."""

from __future__ import annotations
from omni_flow.compute_flow.utils.modeling.backend import model_forward

from omni_flow.control_flow.sdk import compute_observability as _compute_obs

import os
from typing import Any, Dict, Mapping

import torch

from omni_flow.compute_flow.utils.device import create_device_adapter, dtype_from_name
from omni_flow.compute_flow.utils.modeling import ModelLoadMixin
from omni_flow.compute_flow.utils.compute_executor import ComputeExecutor
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.compute_flow.decoder.graph import create_decoder_graph_runner
from omni_flow.compute_flow.decoder.role_base import BatchedDecoderRoleMixin

from .base import ActionDecoderBatch, ActionDecoderOutput
from .registry import create_action_decoder_hook


class ActionDecoderRole(BatchedDecoderRoleMixin, ModelLoadMixin, RoleImpl):
    _DEFAULT_HEALTH_STALL_TIMEOUT_S = 180.0
    """Model-independent lifecycle behind ``action_decoder.decode``.

    A model selects a registered family or dotted hook class in
    ``backend_params``.  Hooks may load a learned action head (OFT L1) or only
    apply deterministic postprocessing (SmolVLA and diffusion-head OFT).
    """

    flatten_inputs = True

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        self.backend_params = dict((config or {}).get("backend_params", {}) or {})
        self.backend_params.pop("role_io", None)
        self.model_path = str(
            self.backend_params.get("model_path")
            or os.environ.get("OMNI_FLOW_MODEL_ROOT")
            or ""
        )
        dtype_name = str(self.backend_params.get("dtype") or "bfloat16").lower()
        self.dtype = dtype_from_name(dtype_name, kind="action decoder")
        self.device_adapter = create_device_adapter(self.backend_params.get("device"))
        self.device = self.device_adapter.device
        graph_enabled = self.backend_params.get("enable_graph")
        if graph_enabled is None:
            graph_enabled = self.backend_params.get("enable_cuda_graph", False)
        self.graph_runner = create_decoder_graph_runner(
            self.device,
            enabled=bool(graph_enabled),
            warmup_steps=int(
                self.backend_params.get("cuda_graph_warmup_steps", 2)
            ),
        )
        self._forward_executor = ComputeExecutor(1, device_adapter=self.device_adapter)
        super().__init__(
            name=name,
            graph_path=graph_path,
            config=config,
            only_master_serve=False,
            **kwargs,
        )
        self.initialize_model_loader(self.memory_manager)
        hook_name = str(
            self.backend_params.get("action_decoder_hook")
            or self.backend_params.get("model_family")
            or ""
        )
        hook_class = self.backend_params.get("action_decoder_hook_class")
        if not hook_name and not hook_class:
            raise ValueError(
                "backend_params.action_decoder_hook or "
                "action_decoder_hook_class is required"
            )
        self.hook = create_action_decoder_hook(
            hook_name,
            hook_class=str(hook_class) if hook_class else None,
            config=self.backend_params,
            role=self,
        )
        self.wait_lower_order_roles_ready()
        self.device_adapter.activate()
        self.hook.initialize()
        from omni_flow.utils.startup import freeze_startup_heap, startup_gc_enabled
        freeze_startup_heap(startup_gc_enabled(config or {}))
        self.start()

    @staticmethod
    def _graph_key(batch_key, batch: ActionDecoderBatch, model_family: str):
        tensor_signature = tuple(
            (
                name,
                tuple(value.shape),
                str(value.dtype),
                str(value.device),
            )
            for name, value in sorted(batch.tensors.items())
        )
        return model_family, batch_key, tensor_signature

    def _decode_group(self, requests, batch_key):
        tracker = self._get_health_tracker()
        with tracker.track_work(len(requests)):
            return self._decode_group_body(requests, batch_key)

    def _decode_group_body(self, requests, batch_key):
        self.device_adapter.activate()
        batch = self.hook.collate(requests)
        context = self.device_adapter.autocast(
            dtype=self.dtype, enabled=self.device.type != "cpu"
        )
        with torch.inference_mode(), context:
            graph_key = self._graph_key(
                batch_key, batch, str(self.hook.model_family)
            )

            def graph_forward(tensors):
                return model_forward(self.hook.decode_batch,
                    ActionDecoderBatch(
                        tensors=dict(tensors), metadata=batch.metadata
                    )
                )

            if not self.graph_runner.is_captured(graph_key):
                self.graph_runner.capture(
                    graph_key, batch.tensors, graph_forward
                )
            raw_output = self.graph_runner.run(
                graph_key, batch.tensors, graph_forward
            )
        outputs = list(self.hook.split(raw_output, batch))
        if len(outputs) != len(requests):
            raise RuntimeError(
                f"action decoder returned {len(outputs)} results for "
                f"{len(requests)} requests"
            )
        if any(not isinstance(item, ActionDecoderOutput) for item in outputs):
            raise TypeError("action decoder hook split() returned an invalid result")
        return outputs

    async def _decode_dynamic_batch(self, batch):
        dispatch_ids = list(batch)
        metas = [batch[key][0] for key in dispatch_ids]

        values = await self._resolve_batch_inputs(batch, dispatch_ids)

        def execute_all():
            requests = [
                self.hook.normalize_request(meta, params)
                for meta, params in zip(metas, values)
            ]
            results = [None] * len(requests)
            groups: Dict[tuple[Any, ...], list[int]] = {}
            for index, request in enumerate(requests):
                if request is not None:
                    groups.setdefault(self.hook.batch_key(request), []).append(index)
            for batch_key, indices in groups.items():
                decoded = self._decode_group(
                    [requests[index] for index in indices],
                    batch_key,
                )
                for index, output in zip(indices, decoded):
                    results[index] = output
            return [
                {} if result is None else self.hook.publish(result)
                for result in results
            ]

        published = await self._forward_executor.call(
            (
                _compute_obs.bind(execute_all, "_decode_batch")
                if _compute_obs.enabled()
                else execute_all
            ),
        )
        return dict(zip(dispatch_ids, published))

    def _cleanup_action_decoder(self) -> None:
        try:
            executor = getattr(self, "_forward_executor", None)
            if executor is not None:
                executor.seal()
        finally:
            runner = getattr(self, "graph_runner", None)
            if runner is not None and callable(getattr(runner, "clear", None)):
                runner.clear()

    async def _stop_backend_before_infrastructure(self) -> None:
        try:
            await super()._stop_backend_before_infrastructure()
        finally:
            self._cleanup_action_decoder()

    def stop(self) -> None:
        try:
            super().stop()
        finally:
            self._cleanup_action_decoder()


__all__ = ["ActionDecoderRole"]
