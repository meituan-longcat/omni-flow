"""Hook-backed vision role with true cross-request device batching."""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any, Dict, List, Mapping, Tuple

import torch

from omni_flow.compute_flow.encoder.role import BatchedEncoderRoleBase
from omni_flow.compute_flow.encoder.output import (
    declared_output_device,
    preserve_output_declaration,
)
from omni_flow.control_flow.roles.role import RequestMeta
from omni_flow.control_flow.support import DynamicBatchAdmission
from omni_flow.data_flow.memory_manager_client import (
    create_output_tensors,
    synchronize_output_tensors_for_publication,
)
from omni_flow.utils import logging

from .base import VisionEncoderResult
from .batching import VisionBatchExecutor, VisionPipelineBatchingManager
from ..cuda_graph import EncoderCUDAGraphRunner
from .pipeline import (
    PreparedVisionMember,
    PreparedVisionPayload,
    VisionBatchMember,
    VisionPipeline,
)
from .registry import create_vision_encoder_hook

logger = logging.getLogger(__name__)

_VISION_CACHE_BUNDLE_PARAM = "__vision_encode_bundle__"
_VISION_CACHE_INDEX_PARAM = "__vision_encode_index__"


class BatchedVisionEncoderRole(BatchedEncoderRoleBase[VisionEncoderResult]):
    """Generic vision runtime; model-family behavior is supplied by a hook."""

    encoder_kind = "vision"
    config_section = "vision_encoder"
    log_namespace = "vision"
    default_dtype = "bfloat16"
    default_output_name = "image_emb"
    cache_env = "OMNI_FLOW_VISION_ENCODE_CACHE"
    cache_key_salt = "vision-encode-bundle-v1:"
    cache_payload_names = frozenset(("image", "vit_image", "video", "modality"))
    executor_suffix = "vision-forward"
    _role_logger = logger

    def _initialize_process_runtime(self, config: Mapping[str, Any]) -> None:
        processor_device = str(config.get("processor_device", "cpu")).lower()
        if processor_device == "cpu":
            self._processor_device = torch.device("cpu")
        elif processor_device == "accelerator":
            self._processor_device = self.device
        else:
            raise ValueError(
                "vision_encoder.processor_device must be 'cpu' or 'accelerator'"
            )

        prepare_intraop_threads = config.get(
            "prepare_intraop_threads",
            8 if self._processor_device.type == "cpu" else None,
        )
        if prepare_intraop_threads is not None:
            if self._processor_device.type != "cpu":
                raise ValueError(
                    "vision_encoder.prepare_intraop_threads is only valid when "
                    "processor_device is 'cpu'"
                )
            prepare_intraop_threads = int(prepare_intraop_threads)
            if prepare_intraop_threads < 1:
                raise ValueError(
                    "vision_encoder.prepare_intraop_threads must be >= 1"
                )
            torch.set_num_threads(prepare_intraop_threads)
        self._prepare_intraop_threads = (
            torch.get_num_threads()
            if self._processor_device.type == "cpu"
            else None
        )

    def _initialize_execution_runtime(
        self, name: str, config: Mapping[str, Any]
    ) -> None:
        prepare_workers = int(
            config.get("prepare_workers", min(4, os.cpu_count() or 1))
        )
        if prepare_workers < 1:
            raise ValueError("vision_encoder.prepare_workers must be >= 1")
        batching = dict(
            (config.get("dynamic_batching", {}) or {}).get("encode", {})
        )
        max_batch_size = int(batching.get("max_batch_size", 32))
        prepare_capacity = int(
            config.get(
                "prepare_capacity",
                prepare_workers + max_batch_size,
            )
        )
        if prepare_capacity < max(prepare_workers, max_batch_size):
            raise ValueError(
                "vision_encoder.prepare_capacity must be >= both prepare_workers "
                "and dynamic_batching.encode.max_batch_size"
            )
        self._forward_executor = None
        self._pipeline = VisionPipeline(
            name,
            prepare_workers=prepare_workers,
            prepare_capacity=prepare_capacity,
            device_adapter=(
                self.device_adapter
                if self._processor_device.type != "cpu"
                else None
            ),
        )
        self._batch_executor = VisionBatchExecutor(
            self._pipeline,
            prepare=lambda payload, options: self.hook.prepare(payload, options),
            forward=self._run_prepared_batch,
            query_cache=self._query_cached_result,
            publish=self._publish_batch,
        )

    def _get_batching_manager(self, interface_name, raw_method):
        if interface_name != self.encode_interface_name:
            return super()._get_batching_manager(interface_name, raw_method)
        manager = self._batching_managers.get(interface_name)
        if manager is not None:
            return manager
        with self._batching_managers_lock:
            manager = self._batching_managers.get(interface_name)
            if manager is not None:
                return manager
            settings = (
                (self.config.get("dynamic_batching", {}) or {}).get(
                    interface_name, {}
                )
                if isinstance(self.config, dict)
                else {}
            ) or {}
            manager = VisionPipelineBatchingManager(
                interface_name=f"{self.name}.{interface_name}",
                forward_fn=self._wrap_batch_resource_management(
                    interface_name, raw_method
                ),
                max_batch_size=int(settings.get("max_batch_size", 32)),
                max_wait_ms=float(settings.get("max_wait_ms", 20.0)),
                max_inflight_batches=int(
                    settings.get("max_inflight_batches", 2)
                ),
                loop=getattr(self.http_server, "worker_loop", None),
            )
            self._batching_managers[interface_name] = manager
            return manager

    def stop(self) -> None:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "Role.stop() cannot synchronously drain role work from a "
                "running event loop; use 'await Role.stop_async()'"
            )
        self._pipeline.begin_stop()
        try:
            with self._engine_lock:
                has_engines = bool(self._engines)
            if not has_engines:
                asyncio.run(self._drain_vision_work())
            super().stop()
        finally:
            self._pipeline.shutdown()

    async def stop_async(self) -> None:
        self._pipeline.begin_stop()
        try:
            await self._drain_vision_work()
            close = getattr(getattr(self, "hook", None), "close", None)
            if callable(close):
                close()
            await super().stop_async()
        finally:
            self._pipeline.shutdown()

    async def _drain_vision_work(self) -> None:
        manager = self._batching_managers.get(self.encode_interface_name)
        if isinstance(manager, VisionPipelineBatchingManager):
            await manager.close()
        await self._pipeline.drain()

    def _create_hook(
        self,
        *,
        family: str,
        hook_class: str | None,
        model_path: str,
        params: Mapping[str, Any],
    ) -> Any:
        hook = create_vision_encoder_hook(
            family,
            model_path,
            hook_class=hook_class,
            device=self.device,
            dtype=self.dtype,
            config=params,
            weight_manager=self.memory_manager,
        )
        processor_device_type = self._processor_device.type
        if (
            processor_device_type != "cpu"
            and processor_device_type
            not in hook.supported_processor_accelerators
        ):
            raise ValueError(
                f"{type(hook).__name__} does not support preprocessing on "
                f"{processor_device_type!r}; supported processor accelerators "
                f"are {hook.supported_processor_accelerators}"
            )
        hook.processor_device = self._processor_device
        return hook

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
    def _unwrap_payload(params: Mapping[str, Any]) -> tuple[Any, str]:
        for name, modality in (
            ("image", "image"),
            ("vit_image", "image"),
            ("video", "video"),
        ):
            payload = params.get(name)
            # Graph fan-in adds one list level. A video frame list therefore
            # arrives as ``[[frame0, ...]]`` and remains a list after unwrapping.
            if isinstance(payload, list):
                payload = payload[0] if payload else None
            if payload is not None:
                return payload, modality
        raise ValueError("vision encoder input requires image/vit_image/video")

    def _decode_params(self, params: Mapping[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        payload, modality = self._unwrap_payload(params)
        options = dict(params)
        options["modality"] = modality
        return payload, options

    def _run_prepared_batch(
        self, items: List[PreparedVisionPayload]
    ) -> List[VisionEncoderResult]:
        self.device_adapter.activate()
        batch = self.hook.collate([item.value for item in items])
        with torch.inference_mode():
            key = self.hook.graph_key(batch)
            supports_device = getattr(self.cuda_graph, "supports_device", None)
            graph_supported = (
                bool(supports_device(self.device))
                if callable(supports_device)
                else self.device.type == "cuda"
            )
            if key is not None and not graph_supported:
                key = None
            output = (
                self.hook.forward(batch)
                if key is None
                else self.cuda_graph.run(
                    key, batch.tensors, self.hook.graph_forward
                )
            )
        results = self.hook.split(output, batch)
        if len(results) != len(items):
            raise RuntimeError(
                f"vision hook returned {len(results)} results for "
                f"{len(items)} inputs"
            )
        return [self._normalize_result(result) for result in results]

    def _cache_key(
        self, payload: Any, modality: str, options: Mapping[str, Any]
    ) -> str | None:
        """Compatibility surface retaining modality as an explicit key field."""

        return self._build_cache_key(
            payload, options, context_fields={"modality": modality}
        )

    def _member_cache_key(
        self, payload: Any, options: Mapping[str, Any]
    ) -> str | None:
        return self._cache_key(payload, str(options.get("modality", "image")), options)

    def _prepare_member(self, wrapped: Any) -> VisionBatchMember:
        member = super()._prepare_member(wrapped)
        return VisionBatchMember(
            member.payload, member.options, member.cache_key
        )

    async def _prepare_dynamic_batch(
        self, interface_name: str, meta: RequestMeta, input_params: Any
    ) -> DynamicBatchAdmission | None:
        if interface_name != self.encode_interface_name:
            return None
        if self._pipeline.stopping.is_set():
            raise asyncio.CancelledError("vision encoder is stopping")
        member = self._prepare_member(input_params)
        cached = (
            self._query_cached_result(meta, member.cache_key)
            if member.cache_key is not None
            else None
        )
        if self._pipeline.stopping.is_set():
            raise asyncio.CancelledError("vision encoder is stopping")
        if cached is not None:
            return DynamicBatchAdmission.complete(
                self._wrap_result(meta, cached, pool_backed=True)
            )
        prepared = await self._pipeline.prepare(member, self.hook.prepare)
        return DynamicBatchAdmission.enqueue(prepared)

    @staticmethod
    def _normalize_result(result: Any) -> VisionEncoderResult:
        if not isinstance(result, VisionEncoderResult):
            raise TypeError(
                "vision hook split must return VisionEncoderResult, "
                f"got {type(result)!r}"
            )
        result.embedding = preserve_output_declaration(
            result.embedding, result.embedding.detach().contiguous()
        )
        result.auxiliary = {
            name: preserve_output_declaration(value, value.detach().contiguous())
            for name, value in result.auxiliary.items()
        }
        return result

    def _query_cached_result(
        self, meta: RequestMeta, cache_key: str
    ) -> VisionEncoderResult | None:
        index = self._query_cached_tensor_bundle(
            meta,
            storage_name=_VISION_CACHE_INDEX_PARAM,
            cache_key=cache_key,
            device="cpu",
        )
        if index is None:
            return None
        values, manifest = index
        values.pop("__index__", None)
        for bundle in manifest.get("bundles", ()):
            cached = self._query_cached_tensor_bundle(
                meta,
                storage_name=str(bundle["storage_name"]),
                cache_key=str(bundle["cache_key"]),
                device=str(bundle["device"]),
            )
            if cached is None:
                return None
            bundle_values, _ = cached
            values.update(bundle_values)
        try:
            embedding = values.pop(self.output_name)
        except KeyError as exc:
            raise ValueError(
                f"vision cache entry is missing primary output {self.output_name!r}"
            ) from exc
        return VisionEncoderResult(
            embedding=embedding,
            token_count=int(manifest["token_count"]),
            auxiliary=values,
            metadata=dict(manifest.get("metadata") or {}),
        )

    def _result_tensors(self, result: VisionEncoderResult) -> Dict[str, torch.Tensor]:
        if self.output_name in result.auxiliary:
            raise ValueError(
                "vision auxiliary output name collides with primary output: "
                f"{self.output_name!r}"
            )
        return {self.output_name: result.embedding, **result.auxiliary}

    def _publish_cached_result(
        self, meta: RequestMeta, cache_key: str, result: VisionEncoderResult
    ) -> VisionEncoderResult:
        metadata = self._cache_json_value(result.metadata)
        grouped: Dict[str, Dict[str, torch.Tensor]] = {}
        for name, value in self._result_tensors(result).items():
            device = declared_output_device(value) or "cpu"
            if not self.memory_manager.has_local_tmp_pool(device):
                raise RuntimeError(
                    f"vision output {name!r} declares unavailable device {device!r}"
                )
            grouped.setdefault(device, {})[name] = value

        pooled: Dict[str, torch.Tensor] = {}
        bundles = []
        bundles_published = True
        cpu_tensors = grouped.pop("cpu", {})
        for device, tensors in grouped.items():
            device_name = device.replace(":", "_")
            storage_name = f"{_VISION_CACHE_BUNDLE_PARAM}_{device_name}"
            bundle_key = f"{cache_key}:device:{device}"
            bundle_values, bundle_published = self._publish_cached_tensor_bundle(
                meta,
                storage_name=storage_name,
                cache_key=bundle_key,
                tensors=tensors,
                device=device,
            )
            pooled.update(bundle_values)
            bundles_published = bundles_published and bundle_published
            bundles.append(
                {
                    "device": device,
                    "storage_name": storage_name,
                    "cache_key": bundle_key,
                }
            )

        index_values, index_published = self._publish_cached_tensor_bundle(
            meta,
            storage_name=_VISION_CACHE_INDEX_PARAM,
            cache_key=cache_key,
            tensors=cpu_tensors or {"__index__": torch.zeros(1, dtype=torch.uint8)},
            manifest_fields={
                "token_count": int(result.token_count),
                "metadata": metadata if isinstance(metadata, dict) else {},
                "bundles": bundles,
            },
            device="cpu",
        )
        index_values.pop("__index__", None)
        pooled.update(index_values)
        published = bundles_published and index_published
        if not published:
            logger.warning(
                "[vision.cache] failed to publish rid=%s session=%s key=%s",
                meta.gc_id,
                meta.session_id,
                cache_key,
            )
        embedding = pooled.pop(self.output_name)
        return VisionEncoderResult(
            embedding=embedding,
            token_count=result.token_count,
            auxiliary=pooled,
            metadata=result.metadata,
        )

    def _wrap_result(
        self,
        meta: RequestMeta,
        result: VisionEncoderResult,
        *,
        pool_backed: bool = False,
    ) -> Dict[str, Any]:
        values = self._result_tensors(result)
        if pool_backed:
            frame: Dict[str, Any] = values
        else:
            frame = {}
            output_specs = []
            for name, value in values.items():
                device = declared_output_device(value) or "cpu"
                if not self.memory_manager.has_local_tmp_pool(device):
                    raise RuntimeError(
                        f"vision output {name!r} declares unavailable device {device!r}"
                    )
                output_specs.append(
                    {
                        "param_name": name,
                        "req_id": meta.gc_id,
                        "session_id": meta.session_id,
                        "shape": tuple(value.shape),
                        "dtype": value.dtype,
                        "device": device,
                    }
                )

            # A vision result commonly contains several small tensors. Allocate
            # them in one MemoryManager round trip through the same compatibility
            # boundary used by preprocess and model-specific prefix roles.
            shared_values = create_output_tensors(
                self.memory_manager, output_specs
            )
            for (name, value), shared in zip(
                values.items(), shared_values, strict=True
            ):
                shared.copy_(value)
                frame[name] = shared
            synchronize_output_tensors_for_publication(shared_values)
        if result.metadata:
            logger.debug(
                "[vision.result_metadata] rid=%s session=%s metadata=%s",
                meta.gc_id,
                meta.session_id,
                result.metadata,
            )
        return self.memory_manager.wrap_output_for_return(frame)

    def _publish_batch(
        self,
        dispatch_ids: List[Any],
        metas: List[RequestMeta],
        members: List[VisionBatchMember | PreparedVisionMember],
        results: List[VisionEncoderResult | None],
        pool_backed: List[bool],
    ) -> tuple[Dict[Any, Dict[str, Any]], Dict[str, float]]:
        output: Dict[Any, Dict[str, Any]] = {}
        started = time.perf_counter()
        cache_publish_ms = 0.0
        wrap_output_ms = 0.0
        for index, dispatch_id in enumerate(dispatch_ids):
            result = results[index]
            if result is None:
                raise RuntimeError(
                    f"missing vision result for dispatch {dispatch_id!r}"
                )
            cache_key = members[index].cache_key
            if not pool_backed[index] and cache_key is not None:
                publish_started = time.perf_counter()
                result = self._publish_cached_result(
                    metas[index], cache_key, result
                )
                cache_publish_ms += (
                    time.perf_counter() - publish_started
                ) * 1000.0
                pool_backed[index] = True
            wrap_started = time.perf_counter()
            output[dispatch_id] = self._wrap_result(
                metas[index], result, pool_backed=pool_backed[index]
            )
            wrap_output_ms += (
                time.perf_counter() - wrap_started
            ) * 1000.0
        return output, {
            "output_publish_ms": (time.perf_counter() - started) * 1000.0,
            "cache_publish_ms": cache_publish_ms,
            "wrap_output_ms": wrap_output_ms,
        }

    async def encode(self, batch_or_meta, input_or_batch_rid=None):
        current_task = asyncio.current_task()
        if current_task is not None:
            self._pipeline.active_tasks.add(current_task)
        try:
            return await self._encode(batch_or_meta, input_or_batch_rid)
        finally:
            if current_task is not None:
                self._pipeline.active_tasks.discard(current_task)

    async def _encode(self, batch_or_meta, input_or_batch_rid=None):
        is_single = isinstance(batch_or_meta, RequestMeta)
        batch = (
            {"single": (batch_or_meta, input_or_batch_rid)}
            if is_single
            else batch_or_meta
        )
        dispatch_ids = list(batch)
        metas: List[RequestMeta] = []
        members: List[VisionBatchMember | PreparedVisionMember] = []
        for dispatch_id in dispatch_ids:
            meta, wrapped = batch[dispatch_id]
            metas.append(meta)
            members.append(
                wrapped
                if isinstance(wrapped, (VisionBatchMember, PreparedVisionMember))
                else self._prepare_member(wrapped)
            )

        execution = await self._batch_executor.execute(
            dispatch_ids, metas, members
        )
        return execution.output["single"] if is_single else execution.output


__all__ = ["BatchedVisionEncoderRole"]
