"""Model- and modality-independent runtime for dynamically batched encoders."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
from abc import abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Generic, List, Mapping, Tuple, TypeVar

import torch

from omni_flow.compute_flow.encoder.cache import (
    EncodeCacheMixin,
    UNSUPPORTED_CACHE_VALUE,
    encode_cache_enabled,
    normalize_cache_json_value,
    payload_cache_key,
)
from omni_flow.compute_flow.utils.device import create_device_adapter
from omni_flow.control_flow.roles.role import RequestMeta, RoleImpl
from omni_flow.control_flow.support import DynamicBatchAdmission


ResultT = TypeVar("ResultT")


@dataclass(frozen=True)
class EncoderBatchMember:
    """One decoded graph input and its optional content-cache identity."""

    payload: Any
    options: Mapping[str, Any]
    cache_key: str | None


def dtype_from_name(name: str, *, encoder_kind: str) -> torch.dtype:
    """Resolve the small dtype surface shared by encoder actors."""

    try:
        return {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[name.lower()]
    except KeyError as exc:
        raise ValueError(f"unsupported {encoder_kind} encoder dtype {name!r}") from exc


class BatchedEncoderRoleBase(EncodeCacheMixin, RoleImpl, Generic[ResultT]):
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
        self.hook = self._create_hook(
            family=family,
            hook_class=hook_class,
            model_path=str(model_path),
            params=params,
        )
        bind_adapter = getattr(self.hook, "bind_device_adapter", None)
        if callable(bind_adapter):
            bind_adapter(self.device_adapter)
        self.cuda_graph = self._create_cuda_graph(params)
        self._initialize_compile_runtime(compile_config, params)
        self._initialize_execution_runtime(name, config or {})
        self.start()

    def _initialize_process_runtime(self, config: Mapping[str, Any]) -> None:
        """Apply process-wide settings before constructing a model hook."""

        del config

    def _initialize_compile_runtime(
        self, compile_config: Any, params: Mapping[str, Any]
    ) -> None:
        """Optional modality-owned startup compilation hook."""

        del compile_config, params

    def _initialize_execution_runtime(
        self, name: str, config: Mapping[str, Any]
    ) -> None:
        self._forward_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f"{name}-{self.executor_suffix}"
        )

    def stop(self) -> None:
        try:
            try:
                close = getattr(getattr(self, "hook", None), "close", None)
                if callable(close):
                    close()
            finally:
                super().stop()
        finally:
            executor = getattr(self, "_forward_executor", None)
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)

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

    @abstractmethod
    def _create_cuda_graph(self, params: Mapping[str, Any]) -> Any:
        """Construct the modality CUDA-graph runner."""

    @abstractmethod
    def _decode_params(self, params: Mapping[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        """Extract the model payload and request options from graph inputs."""

    def _normalize_result(self, result: Any) -> ResultT:
        """Detach one hook result before it crosses the actor boundary."""

        return result

    def _run_hook_batch(
        self, items: List[Tuple[Any, Mapping[str, Any]]]
    ) -> List[ResultT]:
        """Prepare and execute compatible device sub-batches."""

        self.device_adapter.activate()
        prepared = [self.hook.prepare(payload, options) for payload, options in items]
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

        results: List[ResultT | None] = [None] * len(items)
        for indices in groups.values():
            batch = self.hook.collate([prepared[index] for index in indices])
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
            split = self.hook.split(output, batch)
            if len(split) != len(indices):
                raise RuntimeError(
                    f"{self.encoder_kind} hook returned {len(split)} results for "
                    f"{len(indices)} compatible inputs"
                )
            for index, result in zip(indices, split):
                results[index] = self._normalize_result(result)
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
        context = {
            "payload": cache_payload,
            "options": context_options,
            "hook": f"{hook_type.__module__}.{hook_type.__qualname__}",
            "hook_config": hook_config,
            "model_path": str(getattr(self.hook, "model_path", "")),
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

    def _prepare_member(self, wrapped: Any) -> EncoderBatchMember:
        params = self.memory_manager.get_real_tensor(wrapped)
        payload, options = self._decode_params(params)
        cache_key = (
            self._member_cache_key(payload, options)
            if encode_cache_enabled(self.cache_env)
            else None
        )
        return EncoderBatchMember(payload, options, cache_key)

    @abstractmethod
    def _query_cached_result(self, meta: RequestMeta, cache_key: str) -> ResultT | None:
        """Borrow and decode a cached result for this request."""

    @abstractmethod
    def _publish_cached_result(
        self, meta: RequestMeta, cache_key: str, result: ResultT
    ) -> ResultT:
        """Publish a computed result and return its pool-backed view."""

    @abstractmethod
    def _wrap_result(
        self, meta: RequestMeta, result: ResultT, *, pool_backed: bool = False
    ) -> Dict[str, Any]:
        """Convert one result to graph-visible outputs."""

    def _prepare_dynamic_batch(
        self, interface_name: str, meta: RequestMeta, input_params: Any
    ) -> DynamicBatchAdmission | None:
        """Complete cache hits before they enter the dynamic batch queue."""

        if interface_name != self.encode_interface_name:
            return None
        member = self._prepare_member(input_params)
        cached = (
            self._query_cached_result(meta, member.cache_key)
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
                self._wrap_result(meta, cached, pool_backed=True)
            )
        return DynamicBatchAdmission.enqueue(member)

    async def _encode_dynamic_batch(
        self, batch: Mapping[Any, Tuple[RequestMeta, Any]]
    ) -> Dict[Any, Dict[str, Any]]:
        """Run cache misses once, preserving dispatch order and ownership."""

        dispatch_ids = list(batch)
        metas: List[RequestMeta] = []
        members: List[EncoderBatchMember] = []
        for dispatch_id in dispatch_ids:
            meta, wrapped = batch[dispatch_id]
            metas.append(meta)
            members.append(
                wrapped
                if isinstance(wrapped, EncoderBatchMember)
                else self._prepare_member(wrapped)
            )

        results: List[ResultT | None] = [None] * len(dispatch_ids)
        pool_backed = [False] * len(dispatch_ids)
        miss_indices: List[int] = []
        for index, (meta, member) in enumerate(zip(metas, members)):
            cached = (
                self._query_cached_result(meta, member.cache_key)
                if member.cache_key is not None
                else None
            )
            if cached is None:
                miss_indices.append(index)
            else:
                results[index] = cached
                pool_backed[index] = True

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
            loop = asyncio.get_running_loop()
            computed = await loop.run_in_executor(
                self._forward_executor,
                self._run_hook_batch,
                [
                    (members[index].payload, members[index].options)
                    for index in compute_indices
                ],
            )
            for index, result in zip(compute_indices, computed):
                results[index] = result
        for index, representative in duplicate_of.items():
            results[index] = results[representative]

        output: Dict[Any, Dict[str, Any]] = {}
        for index, dispatch_id in enumerate(dispatch_ids):
            result = results[index]
            if result is None:
                raise RuntimeError(
                    f"missing {self.encoder_kind} encoder result for dispatch "
                    f"{dispatch_id!r}"
                )
            cache_key = members[index].cache_key
            if index in duplicate_of and cache_key is not None:
                cached = self._query_cached_result(metas[index], cache_key)
                if cached is not None:
                    result = cached
                    pool_backed[index] = True
            if not pool_backed[index] and cache_key is not None:
                result = self._publish_cached_result(metas[index], cache_key, result)
                pool_backed[index] = True
            output[dispatch_id] = self._wrap_result(
                metas[index], result, pool_backed=pool_backed[index]
            )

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


__all__ = ["BatchedEncoderRoleBase", "EncoderBatchMember", "dtype_from_name"]
