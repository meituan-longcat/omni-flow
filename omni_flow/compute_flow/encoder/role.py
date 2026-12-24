"""Model- and modality-independent runtime for dynamically batched encoders."""

from __future__ import annotations
from omni_flow.compute_flow.utils.modeling.backend import model_forward
from functools import partial as _model_partial

from omni_flow.utils.native_runtime.calls import adapter_call, paired_adapter_call
from omni_flow.compute_flow.utils.resource_program import resource_program

from omni_flow.control_flow.sdk import compute_observability as _compute_obs

import asyncio
import json
import os
import time
from abc import abstractmethod
from dataclasses import dataclass, replace
from typing import Any, Dict, Generic, List, Mapping, Tuple, TypeVar

import torch

from omni_flow.compute_flow.encoder.cache import (
    EncodeCacheMixin,
    UNSUPPORTED_CACHE_VALUE,
    encode_cache_enabled,
    normalize_cache_json_value,
    payload_cache_key,
)
from omni_flow.compute_flow.utils.device import (
    create_device_adapter,
    dtype_from_name as _resolve_dtype_from_name,
)
from omni_flow.compute_flow.encoder.cuda_graph import EncoderCUDAGraphRunner
from omni_flow.compute_flow.encoder.output import publication_device
from omni_flow.data_flow.client.resources import (
    synchronize_output_tensors_for_publication,
)
from omni_flow.control_flow.sdk.role import RequestMeta, RoleImpl
from omni_flow.control_flow.sdk.batching import DynamicBatchAdmission


def packed_output_frames(callback):
    """Permit replacing this exact wrap hook with its declared output frame.

    Real overrides must redeclare the capability and preserve all output semantics.
    Fresh tensors are packed; inline values and existing resource descriptors
    pass to the native publication/handoff contract without tensor copies.
    """
    callback.__packed_output_frames__ = callback
    return callback


ResultT = TypeVar("ResultT")
_UNPREPARED = object()


@dataclass(frozen=True)
class EncoderBatchMember:
    """One decoded graph input and its optional content-cache identity."""

    payload: Any
    options: Mapping[str, Any]
    cache_key: str | None
    prepared: Any = _UNPREPARED


def dtype_from_name(name: str, *, encoder_kind: str) -> torch.dtype:
    """Resolve the small dtype surface shared by encoder actors."""

    return _resolve_dtype_from_name(name, kind=f"{encoder_kind} encoder")


class BatchedEncoderRoleBase(EncodeCacheMixin, RoleImpl, Generic[ResultT]):
    _DEFAULT_HEALTH_STALL_TIMEOUT_S = 120.0
    """Common actor lifecycle, batching, caching and hook execution.

    Modality roles own only their public payload/result protocol and construct
    the matching hook and CUDA-graph runner. Model-family preprocessing,
    weights and forward details live behind the hook contract in each example.
    """

    encoder_kind = "modality"
    config_section = "encoder"
    log_namespace = "encoder"
    default_dtype = "float16"
    default_output_name = "embedding"
    cache_env = "OMNI_FLOW_ENCODE_CACHE"
    cache_key_salt = "encode-bundle-v1:"
    cache_payload_names: frozenset[str] = frozenset()
    executor_suffix = "encoder-forward"
    encode_interface_name = "encode"
    cuda_graph_default_warmup_steps = 2
    cuda_graph_default_max_entries = 8
    cuda_graph_default_min_hits = 2

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        params = dict((config or {}).get("backend_params", {}) or {})
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)
        self.wait_lower_order_roles_ready()

        self.device_adapter = create_device_adapter(params.pop("device", None))
        self.device = self.device_adapter.device
        self.dtype = dtype_from_name(
            str(params.pop("dtype", self.default_dtype)),
            encoder_kind=self.encoder_kind,
        )
        compile_config = params.pop("compile", None)
        model_path = params.pop("model_path", None)
        family = str(params.pop("model_family", ""))
        hook_class = params.pop("hook_class", None)
        if not model_path:
            raise ValueError(
                f"{self.config_section}.backend_params.model_path is required"
            )
        if not family and not hook_class:
            raise ValueError(
                f"{self.config_section}.backend_params requires "
                "model_family or hook_class"
            )

        self._initialize_process_runtime(config or {})
        self.device_adapter.activate()
        self.output_name = str(params.pop("output_name", self.default_output_name))
        self._release_cuda_cache_after_encode = bool(
            params.pop("release_cuda_cache_after_encode", False)
        )
        self.hook = self._create_hook(
            family=family,
            hook_class=hook_class,
            model_path=str(model_path),
            params=params,
        )
        # Preserve the original numerical-close contract before composing
        # graph cleanup with the actual business hook. A sync adapter must not
        # hide an async override from the native registration validator.
        import inspect
        if inspect.iscoroutinefunction(self.hook.close):
            raise RuntimeError(
                'encoder close is a synchronous numerical teardown boundary; '
                'async business cleanup requires the explicit async Role shutdown hook')
        if getattr(self.hook, "media_payload_type", "reference") not in {"reference", "bytes"}:
            raise ValueError("encoder media_payload_type must be 'reference' or 'bytes'")
        bind_adapter = getattr(self.hook, "bind_device_adapter", None)
        if callable(bind_adapter):
            bind_adapter(self.device_adapter)
        self.cuda_graph = self._create_cuda_graph(params)
        self._initialize_compile_runtime(compile_config, params)
        self._initialize_execution_runtime(name, config or {})
        from omni_flow_data_flow_v2_native import NativeComputeClose
        self._compute_close = NativeComputeClose(
            self._encoder_compute_executors(), self._close_encoder_hook,
            self.device_adapter, getattr(self, "_pipeline", None))
        self._compute_close_registration = self._shutdown.register_close_participant(
            self._compute_close.native_participant())
        from omni_flow.utils.startup import freeze_startup_heap, startup_gc_enabled

        gc_counts = freeze_startup_heap(startup_gc_enabled(config or {}))
        if gc_counts is not None:
            self._role_logger.info(
                "[%s.gc] role=%s lifetime=process reason=startup "
                "frozen_before=%d frozen_after=%d",
                self.log_namespace,
                name,
                *gc_counts,
            )
        self.start()

    def _close_encoder_hook(self):
        # The original native shutdown owner has already drained accepted
        # compute and fenced its device before invoking this business cleanup.
        runner = getattr(self, 'compile_runner', None)
        if runner is not None:
            runner.clear()
        cuda_graph = getattr(self, 'cuda_graph', None)
        if cuda_graph is not None and callable(getattr(cuda_graph, 'clear', None)):
            cuda_graph.clear()
        return self.hook.close()

    def _initialize_process_runtime(self, config: Mapping[str, Any]) -> None:
        """Apply process-wide settings before constructing a model hook."""

        del config

    def _initialize_compile_runtime(
        self, compile_config: Any, params: Mapping[str, Any]
    ) -> None:
        """Optional modality-owned startup compilation hook."""

        if isinstance(compile_config, Mapping) and compile_config.get('enabled', False) and compile_config.get('tensor_graph') is not None:
            raise ValueError('encoder has no declared tensor graph regions')
        del compile_config, params

    def _initialize_execution_runtime(
        self, name: str, config: Mapping[str, Any]
    ) -> None:
        from omni_flow.compute_flow.utils.compute_executor import ComputeExecutor
        self._forward_executor = ComputeExecutor(1, device_adapter=self.device_adapter)

    def _encoder_compute_executors(self):
        """Startup snapshot of the actual component workers, never a new owner."""
        return tuple(executor.native for executor in (
            getattr(self, "_forward_executor", None),
            getattr(self, "_prepare_executor", None),
        ) if executor is not None)

    @abstractmethod
    def _create_hook(
        self,
        *,
        family: str,
        hook_class: str | None,
        model_path: str,
        params: Mapping[str, Any],
    ) -> Any:
        """Construct the modality hook."""

    def _create_cuda_graph(self, params: Mapping[str, Any]) -> Any:
        """Construct the modality CUDA-graph runner."""
        return EncoderCUDAGraphRunner(
            enabled=bool(params.get("enable_cuda_graph", False)),
            warmup_steps=int(
                params.get(
                    "cuda_graph_warmup_steps", self.cuda_graph_default_warmup_steps
                )
            ),
            max_entries=int(
                params.get(
                    "cuda_graph_max_entries", self.cuda_graph_default_max_entries
                )
            ),
            min_hits_before_capture=int(
                params.get(
                    "cuda_graph_min_hits", self.cuda_graph_default_min_hits
                )
            ),
            verify_replay=bool(params.get("cuda_graph_verify_replay", False)),
            verify_atol=float(params.get("cuda_graph_verify_atol", 1e-2)),
            verify_rtol=float(params.get("cuda_graph_verify_rtol", 1e-2)),
        )

    @abstractmethod
    def _decode_params(self, params: Mapping[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        """Extract the model payload and request options from graph inputs."""

    def _normalize_result(self, result: Any) -> ResultT:
        """Detach one hook result before it crosses the actor boundary."""

        return result

    def _run_hook_batch(self, items: List[Any]) -> List[ResultT]:
        """Prepare and execute compatible device sub-batches."""

        self.device_adapter.activate()
        prepared = []
        for item in items:
            if isinstance(item, EncoderBatchMember):
                value = item.prepared
                if value is _UNPREPARED:
                    value = self.hook.prepare(item.payload, item.options)
            else:
                payload, options = item
                value = self.hook.prepare(payload, options)
            prepared.append(value)
        return self._run_prepared_hook_items(prepared)

    def _run_prepared_hook_items(self, prepared: List[Any]) -> List[ResultT]:
        """Execute prepared items grouped by hook.batch_key() with graph support."""

        groups: Dict[Any, List[int]] = {}
        for index, value in enumerate(prepared):
            key = self.hook.batch_key(value)
            try:
                hash(key)
            except TypeError as exc:
                raise TypeError(
                    f"{type(self.hook).__name__}.batch_key() must return a "
                    f"hashable value or None, got {type(key).__name__}"
                ) from exc
            groups.setdefault(key, []).append(index)

        results: List[ResultT | None] = [None] * len(prepared)
        for indices in groups.values():
            batch = self.hook.collate([prepared[index] for index in indices])
            with torch.inference_mode():
                key = self.hook.graph_key(batch)
                supports_device = getattr(self.cuda_graph, "supports_device", None)
                supports_capture = getattr(
                    self.device_adapter, "supports_graph_capture", None
                )
                if callable(supports_device):
                    graph_supported = bool(supports_device(self.device))
                elif callable(supports_capture):
                    graph_supported = bool(supports_capture())
                else:
                    from omni_flow.compute_flow.utils.device import get_device_backend

                    graph_supported = bool(
                        get_device_backend(self.device).supports_graph_capture()
                    )
                if key is not None and not graph_supported:
                    key = None
                output = (
                    model_forward(self.hook.forward, batch)
                    if key is None
                    else self.cuda_graph.run(
                        key, batch.tensors, _model_partial(model_forward, self.hook.graph_forward)
                    )
                )
            split = self.hook.split(output, batch)
            if len(split) != len(indices):
                raise RuntimeError(
                    f"{self.encoder_kind} hook returned {len(split)} results for "
                    f"{len(indices)} compatible inputs"
                )
            for index, result in zip(indices, split):
                results[index] = self._normalize_result(result)
            del output, split, batch
            if (
                self.device.type != "cpu"
                and getattr(self, "_release_cuda_cache_after_encode", False)
            ):
                self.device_adapter.synchronize()
                self.device_adapter.empty_cache()
        if any(result is None for result in results):
            raise RuntimeError(f"{self.encoder_kind} hook left a batch result empty")
        return [result for result in results if result is not None]

    _cache_json_value = staticmethod(normalize_cache_json_value)

    def _build_cache_key(
        self,
        payload: Any,
        options: Mapping[str, Any],
        *,
        context_fields: Mapping[str, Any] | None = None,
    ) -> str | None:
        """Build a conservative key covering payload, preprocessing and model."""

        if payload is None or (isinstance(payload, str) and not payload):
            return None
        cache_payload = self._cache_json_value(payload)
        if cache_payload is UNSUPPORTED_CACHE_VALUE:
            return None
        context_options = self._cache_json_value(
            {
                name: value
                for name, value in options.items()
                if name not in self.cache_payload_names
            }
        )
        if context_options is UNSUPPORTED_CACHE_VALUE:
            return None
        hook_config = self._cache_json_value(getattr(self.hook, "config", {}))
        if hook_config is UNSUPPORTED_CACHE_VALUE:
            return None
        normalized_fields = self._cache_json_value(dict(context_fields or {}))
        if normalized_fields is UNSUPPORTED_CACHE_VALUE:
            return None
        hook_type = type(self.hook)
        model_version = (
            os.environ.get("OMNI_FLOW_CACHE_FINGERPRINT")
            or os.environ.get("OMNI_FLOW_MODEL_VERSION")
            or ""
        ).strip()
        context = {
            "payload": cache_payload,
            "options": context_options,
            "hook": f"{hook_type.__module__}.{hook_type.__qualname__}",
            "hook_config": hook_config,
            "model_path": str(getattr(self.hook, "model_path", "")),
            **({"model_version": model_version} if model_version else {}),
            "output_name": self.output_name,
            "role_dtype": str(getattr(self, "dtype", getattr(self.hook, "dtype", ""))),
            **normalized_fields,
        }
        canonical = json.dumps(
            context, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return payload_cache_key(canonical, salt=self.cache_key_salt)

    def _member_cache_key(self, payload: Any, options: Mapping[str, Any]) -> str | None:
        return self._build_cache_key(payload, options)

    async def _resource_hook(self, name, *args, **kwargs):
        from omni_flow.utils.native_runtime.hook_adapters import require_async_override
        return await require_async_override(self, name)(*args, **kwargs)

    @resource_program
    def _prepare_member(self, wrapped: Any) -> EncoderBatchMember:
        params = (yield adapter_call(self.memory_manager, "get_real_tensor", wrapped))
        payload, options = self._decode_params(params)
        cache_key = (
            self._member_cache_key(payload, options)
            if encode_cache_enabled(self.cache_env)
            else None
        )
        return EncoderBatchMember(payload, options, cache_key)

    _prepare_member_async = _prepare_member.asynchronous

    async def _materialize_encoder_payload(self, payload, meta):
        """Native MM adaptation completes before the numerical codec callback."""
        if getattr(self.hook, "media_payload_type", "reference") != "bytes":
            return payload
        if self._media_store is None:
            raise RuntimeError("bytes encoder requires the native media store")
        return await self._media_store.materialize_encoder_payload_async(
            payload, request=meta.gc_id, session_id=meta.session_id)

    @abstractmethod
    def _query_cached_result(self, meta: RequestMeta, cache_key: str) -> ResultT | None:
        """Borrow and decode a cached result for this request."""

    @abstractmethod
    def _publish_cached_result(
        self, meta: RequestMeta, cache_key: str, result: ResultT
    ) -> ResultT:
        """Publish a computed result and return its pool-backed view."""

    def _is_default_paired_method(self, name: str, owner_cls: type) -> bool:
        from omni_flow.compute_flow.utils.resource_program import (
            is_default_resource_program_async,
        )
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook

        default = getattr(owner_cls, name)
        return is_default_hook(getattr(self, name), default) and is_default_resource_program_async(
            getattr(self, f"{name}_async", None), default
        )

    def _uses_default_packed_wrap(self) -> bool:
        from omni_flow.compute_flow.utils.resource_program import (
            is_default_resource_program_async,
        )
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook

        declared = getattr(self._wrap_result, "__packed_output_frames__", None)
        return (
            declared is not None
            and is_default_hook(self._wrap_result, declared)
            and is_default_resource_program_async(
                getattr(self, "_wrap_result_async", None), declared
            )
        )

    def _output_device(self, name: str, tensor: torch.Tensor) -> str:
        del name
        return publication_device(self.memory_manager, tensor)

    @resource_program
    def _publish_tensor(
        self, name: str, tensor: torch.Tensor, meta: RequestMeta
    ) -> torch.Tensor:
        shared = (yield adapter_call(self.memory_manager, "create_output",
            name,
            req_id=meta.gc_id,
            session_id=meta.session_id,
            shape=tuple(tensor.shape),
            dtype=tensor.dtype,
            device=self._output_device(name, tensor),
        ))
        shared.copy_(tensor)
        synchronize_output_tensors_for_publication([shared])
        return shared

    _publish_tensor_async = _publish_tensor.asynchronous

    @resource_program
    def _publish_tensors(
        self,
        meta: RequestMeta,
        tensors: Mapping[str, torch.Tensor],
        *,
        device_resolver=None,
    ) -> Dict[str, torch.Tensor]:
        """Allocate, copy, and synchronize a tensor map in one MM batch."""

        if not tensors:
            return {}
        resolve = (
            device_resolver
            if device_resolver is not None
            else (lambda _name, tensor: publication_device(self.memory_manager, tensor))
        )
        output_specs = [
            {
                "param_name": name,
                "req_id": meta.gc_id,
                "session_id": meta.session_id,
                "shape": tuple(tensor.shape),
                "dtype": tensor.dtype,
                "device": resolve(name, tensor),
            }
            for name, tensor in tensors.items()
        ]
        shared_values = (
            yield adapter_call(self.memory_manager, "create_outputs", output_specs)
        )
        frame: Dict[str, torch.Tensor] = {}
        for (name, tensor), shared in zip(
            tensors.items(), shared_values, strict=True
        ):
            shared.copy_(tensor)
            frame[name] = shared
        synchronize_output_tensors_for_publication(shared_values)
        return frame

    _publish_tensors_async = _publish_tensors.asynchronous

    @abstractmethod
    def _wrap_result(
        self, meta: RequestMeta, result: ResultT, *, pool_backed: bool = False
    ) -> Dict[str, Any]:
        """Convert one result to graph-visible outputs."""

    @resource_program
    def _prepare_dynamic_batch(
        self, interface_name: str, meta: RequestMeta, input_params: Any
    ) -> DynamicBatchAdmission | None:
        """Complete cache hits before they enter the dynamic batch queue."""

        if interface_name != self.encode_interface_name:
            return None
        member = (yield paired_adapter_call(self, "_prepare_member", input_params))
        cached = (
            (yield paired_adapter_call(self, "_query_cached_result", meta, member.cache_key))
            if member.cache_key is not None
            else None
        )
        if cached is not None:
            self._role_logger.info(
                "[%s.cache] HIT rid=%s session=%s key=%s",
                self.log_namespace,
                meta.gc_id,
                meta.session_id,
                member.cache_key,
            )
            return DynamicBatchAdmission.complete(
                (yield paired_adapter_call(self, "_wrap_result", meta, cached, pool_backed=True))
            )
        return DynamicBatchAdmission.enqueue(member)

    _prepare_dynamic_batch_async = _prepare_dynamic_batch.asynchronous

    def _batch_result_output_frame(self, result):
        """Return the complete graph output frame before publication, or None.

        None preserves custom output semantics. A real wrap override must also
        redeclare packed_output_frames to participate in packing.
        """
        return None

    @resource_program
    def _pack_batch_results(self, batch_rid, pending):
        from omni_flow.compute_flow.encoder.packed_output import pack_output_frames
        eligible = []
        frames = []
        for index, (_, result, pool_backed) in enumerate(pending):
            frame = None if pool_backed else self._batch_result_output_frame(result)
            if frame is not None:
                eligible.append(index)
                frames.append(frame)
        packed_frames = {}
        if len(eligible) > 1:
            packed = yield from pack_output_frames.steps(self.memory_manager, batch_rid, frames)
            for index, frame in zip(eligible, packed, strict=True):
                packed_frames[index] = frame
        return packed_frames

    _pack_batch_results_async = _pack_batch_results.asynchronous

    async def _encode_dynamic_batch(
        self, batch: Mapping[Any, Tuple[RequestMeta, Any]], batch_rid=None
    ) -> Dict[Any, Dict[str, Any]]:
        """Run cache misses once, preserving dispatch order and ownership."""

        trace = os.environ.get("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS") == "1"
        started = time.perf_counter() if trace else 0.0
        dispatch_ids = list(batch)
        metas: List[RequestMeta] = []
        members: List[EncoderBatchMember] = []
        for dispatch_id in dispatch_ids:
            meta, wrapped = batch[dispatch_id]
            metas.append(meta)
            members.append(
                wrapped
                if isinstance(wrapped, EncoderBatchMember)
                else (await self._resource_hook("_prepare_member", wrapped))
            )

        results: List[ResultT | None] = [None] * len(dispatch_ids)
        pool_backed = [False] * len(dispatch_ids)
        miss_indices: List[int] = []
        query_indices = [
            index for index, member in enumerate(members) if member.cache_key is not None
        ]
        cached_by_index: Dict[int, Any] = {}
        if len(query_indices) == 1:
            idx = query_indices[0]
            cached_by_index[idx] = await self._resource_hook(
                "_query_cached_result", metas[idx], members[idx].cache_key
            )
        elif query_indices:
            queried = await asyncio.gather(
                *(
                    self._resource_hook(
                        "_query_cached_result", metas[idx], members[idx].cache_key
                    )
                    for idx in query_indices
                ),
                return_exceptions=True,
            )
            for item in queried:
                if isinstance(item, BaseException):
                    raise item
            cached_by_index = dict(zip(query_indices, queried))
        for index in range(len(dispatch_ids)):
            cached = cached_by_index.get(index)
            if cached is None:
                miss_indices.append(index)
            else:
                results[index] = cached
                pool_backed[index] = True

        cached_at = time.perf_counter() if trace else 0.0
        compute_begin = compute_end = 0.0
        compute_indices: List[int] = []
        duplicate_of: Dict[int, int] = {}
        first_miss_by_key: Dict[str, int] = {}
        for index in miss_indices:
            cache_key = members[index].cache_key
            if cache_key is None:
                compute_indices.append(index)
                continue
            representative = first_miss_by_key.get(cache_key)
            if representative is None:
                first_miss_by_key[cache_key] = index
                compute_indices.append(index)
            else:
                duplicate_of[index] = representative

        if compute_indices:
            if len(compute_indices) == 1:
                idx = compute_indices[0]
                member = members[idx]
                payload = await self._materialize_encoder_payload(member.payload, metas[idx])
                if payload is not member.payload:
                    members[idx] = replace(member, payload=payload)
            else:
                materialized = await asyncio.gather(
                    *(
                        self._materialize_encoder_payload(members[idx].payload, metas[idx])
                        for idx in compute_indices
                    ),
                    return_exceptions=True,
                )
                for item in materialized:
                    if isinstance(item, BaseException):
                        raise item
                for idx, payload in zip(compute_indices, materialized):
                    if payload is not members[idx].payload:
                        members[idx] = replace(members[idx], payload=payload)
            compute_begin = time.perf_counter() if trace else 0.0
            tracker = self._get_health_tracker()
            with tracker.track_work(len(compute_indices)):
                computed = await self._forward_executor.call(
                    (
                        _compute_obs.bind(self._run_hook_batch, "_run_hook_batch")
                        if _compute_obs.enabled()
                        else self._run_hook_batch
                    ),
                    [members[index] for index in compute_indices],
                )
            compute_end = time.perf_counter() if trace else 0.0
            for index, result in zip(compute_indices, computed):
                results[index] = result
        for index, representative in duplicate_of.items():
            results[index] = results[representative]

        output_begin = time.perf_counter() if trace else 0.0
        output: Dict[Any, Dict[str, Any]] = {}
        independent = self._uses_default_packed_wrap()
        pending = []
        for index, dispatch_id in enumerate(dispatch_ids):
            if results[index] is None:
                raise RuntimeError(
                    f"missing {self.encoder_kind} encoder result for dispatch "
                    f"{dispatch_id!r}"
                )
        unique_publish_indices = [
            index
            for index in range(len(dispatch_ids))
            if index not in duplicate_of
            and not pool_backed[index]
            and members[index].cache_key is not None
        ]
        if len(unique_publish_indices) == 1:
            idx = unique_publish_indices[0]
            results[idx] = await self._resource_hook(
                "_publish_cached_result", metas[idx], members[idx].cache_key, results[idx]
            )
            pool_backed[idx] = True
        elif unique_publish_indices:
            published_results = await asyncio.gather(
                *(
                    self._resource_hook(
                        "_publish_cached_result",
                        metas[idx],
                        members[idx].cache_key,
                        results[idx],
                    )
                    for idx in unique_publish_indices
                ),
                return_exceptions=True,
            )
            for item in published_results:
                if isinstance(item, BaseException):
                    raise item
            for idx, published_value in zip(unique_publish_indices, published_results):
                results[idx] = published_value
                pool_backed[idx] = True
        dup_query_indices = [
            index
            for index in range(len(dispatch_ids))
            if index in duplicate_of and members[index].cache_key is not None
        ]
        dup_cached_by_index: Dict[int, Any] = {}
        if len(dup_query_indices) == 1:
            idx = dup_query_indices[0]
            dup_cached_by_index[idx] = await self._resource_hook(
                "_query_cached_result", metas[idx], members[idx].cache_key
            )
        elif dup_query_indices:
            dup_queried = await asyncio.gather(
                *(
                    self._resource_hook(
                        "_query_cached_result", metas[idx], members[idx].cache_key
                    )
                    for idx in dup_query_indices
                ),
                return_exceptions=True,
            )
            for item in dup_queried:
                if isinstance(item, BaseException):
                    raise item
            dup_cached_by_index = dict(zip(dup_query_indices, dup_queried))
        for index, dispatch_id in enumerate(dispatch_ids):
            result = results[index]
            cache_key = members[index].cache_key
            if index in dup_cached_by_index:
                cached = dup_cached_by_index[index]
                if cached is not None:
                    result = cached
                    pool_backed[index] = True
            if not pool_backed[index] and cache_key is not None:
                result = (await self._resource_hook("_publish_cached_result", metas[index], cache_key, result))
                pool_backed[index] = True
            if independent:
                pending.append((metas[index], result, pool_backed[index]))
            else:
                output[dispatch_id] = await self._resource_hook("_wrap_result",
                    metas[index], result, pool_backed=pool_backed[index])

        pending_ids = dispatch_ids if pending else []
        if pending and batch_rid is not None:
            packed_frames = await _compute_obs.await_observed(
                self._pack_batch_results_async(batch_rid, pending),
                _compute_obs.capture(), 'encoder/output_pack')
            output.update((dispatch_ids[index], frame) for index, frame in packed_frames.items())
            pending_ids = [key for index, key in enumerate(dispatch_ids) if index not in packed_frames]
            pending = [item for index, item in enumerate(pending) if index not in packed_frames]
        for dispatch_id, (meta, result, is_pooled) in zip(pending_ids, pending, strict=True):
            output[dispatch_id] = await self._resource_hook(
                "_wrap_result", meta, result, pool_backed=is_pooled)

        if trace:
            ended = time.perf_counter()
            self._role_logger.info("[ttft.encoder.batch] sessions=%s begin_mono=%.9f end_mono=%.9f cache_ms=%.3f compute_begin_mono=%.9f compute_end_mono=%.9f compute_ms=%.3f publish_wrap_ms=%.3f", ",".join(meta.session_id for meta in metas), started, ended, (cached_at-started)*1000, compute_begin, compute_end, (compute_end-compute_begin)*1000, (ended-output_begin)*1000)
        self._role_logger.info(
            "[%s.batch] family=%s size=%d compute_size=%d cache_hits=%d "
            "deduplicated_misses=%d graph_keys=%s",
            self.log_namespace,
            self.hook.model_family,
            len(output),
            len(compute_indices),
            len(output) - len(miss_indices),
            len(duplicate_of),
            self.cuda_graph.captured_keys,
        )
        return output

    async def encode(self, batch, batch_rid=None):
        return await self._encode_dynamic_batch(batch, batch_rid)


__all__ = ["BatchedEncoderRoleBase", "EncoderBatchMember", "dtype_from_name"]
