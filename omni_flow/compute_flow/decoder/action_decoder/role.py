"""Compute Flow role shell for one-shot robot action chunks."""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
from typing import Any, Dict, Mapping

import torch

from omni_flow.compute_flow.utils.device import create_device_adapter
from omni_flow.compute_flow.utils.modeling import ModelLoadMixin
from omni_flow.control_flow.roles.role import RequestMeta, RoleImpl
from omni_flow.compute_flow.decoder.graph import create_decoder_graph_runner

from .base import ActionDecoderBatch, ActionDecoderOutput
from .registry import create_action_decoder_hook


class ActionDecoderRole(ModelLoadMixin, RoleImpl):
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
        try:
            self.dtype = {
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "float32": torch.float32,
            }[dtype_name]
        except KeyError as exc:
            raise ValueError(f"unsupported action decoder dtype: {dtype_name!r}") from exc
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
        self._forward_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f"{name}-action-decode"
        )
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
        self.start()

    def _real_input_params(self, input_params: Mapping[str, Any]) -> Mapping[str, Any]:
        try:
            return self.memory_manager.get_real_tensor(
                input_params, flatten=self.flatten_inputs
            )
        except TypeError:
            return self.memory_manager.get_real_tensor(input_params)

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
                return self.hook.decode_batch(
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
        loop = asyncio.get_running_loop()

        def materialize():
            requests = []
            for key, meta in zip(dispatch_ids, metas):
                params = self._real_input_params(batch[key][1])
                requests.append(self.hook.normalize_request(meta, params))
            return requests

        requests = await loop.run_in_executor(self._forward_executor, materialize)
        results = [None] * len(requests)
        groups: Dict[tuple[Any, ...], list[int]] = {}
        for index, request in enumerate(requests):
            if request is not None:
                groups.setdefault(self.hook.batch_key(request), []).append(index)
        for batch_key, indices in groups.items():
            decoded = await loop.run_in_executor(
                self._forward_executor,
                self._decode_group,
                [requests[index] for index in indices],
                batch_key,
            )
            for index, output in zip(indices, decoded):
                results[index] = output

        def publish():
            payloads = []
            for result in results:
                payload = {} if result is None else self.hook.publish(result)
                wrapper = getattr(self.memory_manager, "wrap_output_for_return", None)
                payloads.append(wrapper(payload) if callable(wrapper) else payload)
            return payloads

        published = await loop.run_in_executor(self._forward_executor, publish)
        return dict(zip(dispatch_ids, published))

    async def decode(self, batch_or_meta, input_or_batch_rid=None):
        """Decode one request or one framework-managed dynamic batch."""

        is_single = isinstance(batch_or_meta, RequestMeta)
        batch = (
            {"single": (batch_or_meta, input_or_batch_rid)}
            if is_single
            else batch_or_meta
        )
        output = await self._decode_dynamic_batch(batch)
        return output["single"] if is_single else output

    def stop(self) -> None:
        try:
            super().stop()
        finally:
            executor = getattr(self, "_forward_executor", None)
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)


__all__ = ["ActionDecoderRole"]
