"""Hook-backed vision role with true cross-request device batching."""

from __future__ import annotations

from omni_flow.utils.native_runtime.calls import paired_adapter_call
from omni_flow.compute_flow.utils.resource_program import resource_program

import asyncio
from collections import OrderedDict
import hashlib
import inspect
import os
import threading
import time
from typing import Any, Dict, List, Mapping, Tuple

import torch

from omni_flow.compute_flow.encoder.role import (
    BatchedEncoderRoleBase,
    packed_output_frames,
)
from omni_flow.compute_flow.encoder.output import (
    preserve_output_declaration,
)
from omni_flow.control_flow.sdk.role import RequestMeta
from omni_flow.control_flow.sdk.batching import DynamicBatchAdmission
from omni_flow.utils import logging

from .base import VisionEncoderResult
from .batching import VisionBatchExecutor, VisionPipelineBatchingManager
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
    cache_payload_names = frozenset((
        "image",
        "vit_image",
        "video",
        "image_url",
        "hash_id",
        "modality",
        "modality_offset",
        "modality_source_length",
        "pad_token_id",
        "modality_token_len",
    ))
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
            # An accelerator HF processor still consumes CPU-decoded/resized
            # video. Allow an explicit host thread budget for that stage too.
            # Set it once at actor initialization, never in concurrent prepare
            # workers (torch's intra-op setting is process-wide).
            prepare_intraop_threads = int(prepare_intraop_threads)
            if prepare_intraop_threads < 1:
                raise ValueError(
                    "vision_encoder.prepare_intraop_threads must be >= 1"
                )
            torch.set_num_threads(prepare_intraop_threads)
        self._prepare_intraop_threads = torch.get_num_threads()

    def _initialize_execution_runtime(
        self, name: str, config: Mapping[str, Any]
    ) -> None:
        self._l1_cache_lock = threading.Lock()
        self._l1_cache_capacity = max(1, int(config.get("l1_prepare_cache_capacity", 256)))
        self._l1_cache_ttl_s = max(1.0, float(config.get("l1_prepare_cache_ttl_s", 300.0)))
        self._l1_cache_max_bytes = max(
            0,
            int(config.get("l1_prepare_cache_max_bytes", 512 * 1024 * 1024)),
        )
        self._l1_cache_bytes = 0
        self._l1_inflight_inspect: Dict[str, asyncio.Future] = {}
        # Two-level encoder cache L1:
        #   lookup_key (image_url / hash_id / payload_cache_key)
        #     -> (expires_at, prepared_item, content_hash_id, token_len, l2_cache_key,
        #         ready_event, est_bytes, l2_missed_epoch)
        self._l1_prepared_cache: OrderedDict[str, Tuple[Any, ...]] = OrderedDict()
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
            payload_adapter=(
                self._materialize_encoder_payload
                if getattr(self.hook, "media_payload_type", "reference") == "bytes"
                else None
            ),
            compute_device_adapter=self.device_adapter,
        )
        from functools import partial
        self._batch_executor = VisionBatchExecutor(
            self._pipeline,
            prepare=lambda payload, options: self.hook.prepare(payload, options),
            forward=self._run_prepared_batch,
            query_cache=partial(self._resource_hook, "_query_cached_result"),
            publish=partial(self._resource_hook, "_publish_batch"),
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
                forward_fn=raw_method,
                native_resources=self._native_batch_resources(interface_name),
                batch_request_arg=len(inspect.signature(raw_method).parameters) >= 2,
                max_batch_size=int(settings.get("max_batch_size", 32)),
                max_wait_ms=float(settings.get("max_wait_ms", 20.0)),
                max_inflight_batches=int(
                    settings.get("max_inflight_batches", 2)
                ),
                dispatch_immediately_when_idle=bool(
                    settings.get("dispatch_immediately_when_idle", False)
                ),
                loop=getattr(self.http_server, "worker_loop", None),
            )
            self._shutdown.register_batch(manager._native)
            self._batching_managers[interface_name] = manager
            return manager

    def _encoder_compute_executors(self):
        return (self._pipeline.prepare_executor.native, self._pipeline.forward_executor.native)

    def _close_encoder_hook(self):
        lock = getattr(self, "_l1_cache_lock", None)
        cache = getattr(self, "_l1_prepared_cache", None)
        if lock is not None and cache is not None:
            with lock:
                cache.clear()
                self._l1_cache_bytes = 0
        elif cache is not None:
            cache.clear()
            self._l1_cache_bytes = 0
        return super()._close_encoder_hook()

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
        # Stage-2 URL-only invocation after `inspect_meta` populated L1 cache.
        url = params.get("image_url")
        if isinstance(url, list):
            url = url[0] if url else None
        if isinstance(url, str) and url.strip():
            return url.strip(), "image"
        hid = params.get("hash_id")
        if isinstance(hid, list):
            hid = hid[0] if hid else None
        if hid is not None and str(hid).strip():
            return str(hid).strip(), "image"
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
        return self._run_prepared_hook_items([item.value for item in items])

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

    @resource_program
    def _prepare_member(self, wrapped: Any) -> VisionBatchMember:
        member = (yield paired_adapter_call(super(), "_prepare_member", wrapped))
        return VisionBatchMember(
            member.payload, member.options, member.cache_key
        )

    _prepare_member_async = _prepare_member.asynchronous

    @staticmethod
    def _resolve_l1_key(payload: Any, options: Mapping[str, Any], cache_key: str | None) -> str | None:
        import json
        from omni_flow.compute_flow.encoder.cache import (
            UNSUPPORTED_CACHE_VALUE,
            normalize_cache_json_value,
        )

        base_key: str | None = None
        url = options.get("image_url")
        if isinstance(url, list):
            url = url[0] if url else None
        if isinstance(url, str) and url.strip():
            base_key = f"url:{url.strip()}"
        else:
            hid = options.get("hash_id")
            if isinstance(hid, list):
                hid = hid[0] if hid else None
            if hid is not None and str(hid).strip():
                base_key = f"hash:{hid}"
            elif cache_key:
                return f"key:{cache_key}"
            elif isinstance(payload, str) and payload.strip():
                base_key = f"payload:{payload.strip()}"
        if base_key is None:
            return None
        # Include non-default preprocessing/modality options in the L1 key so
        # requests sharing an image_url with different resize/sampling budgets
        # cannot collide, while plain URL-only lookups stay canonical.
        ignored = BatchedVisionEncoderRole.cache_payload_names
        relevant: Dict[str, Any] = {}
        modality = options.get("modality")
        if modality is not None and str(modality) != "image":
            relevant["modality"] = str(modality)
        for name, value in options.items():
            if name in ignored or value is None:
                continue
            relevant[name] = value
        if not relevant:
            return base_key
        normalized = normalize_cache_json_value(relevant)
        if normalized is UNSUPPORTED_CACHE_VALUE:
            return None
        canonical = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        suffix = hashlib.blake2b(canonical.encode("utf-8"), digest_size=8).hexdigest()
        return f"{base_key}|opts:{suffix}"

    @staticmethod
    def _stable_content_hash_id(
        l1_key: str | None, options: Mapping[str, Any], cache_key: str | None
    ) -> int:
        raw_hid = options.get("hash_id")
        if isinstance(raw_hid, list):
            raw_hid = raw_hid[0] if raw_hid else None
        if isinstance(raw_hid, int) and not isinstance(raw_hid, bool):
            return raw_hid
        if isinstance(raw_hid, str):
            try:
                return int(raw_hid.strip(), 0)
            except ValueError:
                pass
        seed = cache_key or l1_key or ""
        digest = hashlib.blake2b(seed.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little", signed=False) & 0x7FFFFFFF

    @staticmethod
    def _estimate_prepared_bytes(value: Any, *, _depth: int = 0) -> int:
        if value is None or _depth > 4:
            return 0
        if isinstance(value, torch.Tensor):
            return int(value.numel()) * int(value.element_size())
        if isinstance(value, (bytes, bytearray, memoryview)):
            return len(value)
        if isinstance(value, Mapping):
            return sum(
                BatchedVisionEncoderRole._estimate_prepared_bytes(v, _depth=_depth + 1)
                for v in value.values()
            )
        if isinstance(value, (list, tuple)):
            return sum(
                BatchedVisionEncoderRole._estimate_prepared_bytes(v, _depth=_depth + 1)
                for v in value
            )
        obj_dict = getattr(value, "__dict__", None)
        if isinstance(obj_dict, Mapping):
            return sum(
                BatchedVisionEncoderRole._estimate_prepared_bytes(v, _depth=_depth + 1)
                for v in obj_dict.values()
            )
        slots = getattr(type(value), "__slots__", None)
        if slots:
            slot_names = (slots,) if isinstance(slots, str) else slots
            return sum(
                BatchedVisionEncoderRole._estimate_prepared_bytes(
                    getattr(value, slot, None), _depth=_depth + 1
                )
                for slot in slot_names
            )
        return 0

    def _l1_get_entry(
        self, key: str | None
    ) -> Tuple[Any, int, int, str | None, Any | None, int | None] | None:
        if not key:
            return None
        lock = getattr(self, "_l1_cache_lock", None)
        cache = getattr(self, "_l1_prepared_cache", None)
        if lock is None or cache is None:
            return None
        now = time.monotonic()
        with lock:
            entry = cache.get(key)
            if entry is None:
                return None
            expires_at = entry[0]
            if expires_at <= now:
                removed = cache.pop(key, None)
                if removed is not None and len(removed) >= 7:
                    self._l1_cache_bytes = max(
                        0, int(getattr(self, "_l1_cache_bytes", 0)) - int(removed[6])
                    )
                return None
            cache.move_to_end(key)
            prepared = entry[1]
            content_hash_id = entry[2]
            token_len = entry[3]
            l2_key = entry[4]
            ready_event = entry[5] if len(entry) >= 6 else None
            l2_missed_epoch = entry[7] if len(entry) >= 8 else None
            return prepared, content_hash_id, token_len, l2_key, ready_event, l2_missed_epoch

    def _l1_get(self, key: str | None) -> Tuple[Any, int, int, str | None] | None:
        entry = self._l1_get_entry(key)
        if entry is None:
            return None
        return entry[0], entry[1], entry[2], entry[3]

    def _l1_put(
        self,
        key: str | None,
        prepared: Any,
        content_hash_id: int,
        token_len: int,
        l2_key: str | None,
        *,
        ready_event: Any | None = None,
        l2_missed_epoch: int | None = None,
    ) -> None:
        if not key:
            return
        lock = getattr(self, "_l1_cache_lock", None)
        cache = getattr(self, "_l1_prepared_cache", None)
        if lock is None or cache is None:
            return
        ttl_s = float(getattr(self, "_l1_cache_ttl_s", 300.0))
        capacity = int(getattr(self, "_l1_cache_capacity", 256))
        max_bytes = int(getattr(self, "_l1_cache_max_bytes", 512 * 1024 * 1024))
        est_bytes = self._estimate_prepared_bytes(prepared)
        if max_bytes > 0 and est_bytes > max_bytes:
            # Single item exceeds total L1 byte budget; store metadata only so
            # inspect_meta stays consistent without blowing up device/host RAM.
            prepared = None
            ready_event = None
            est_bytes = 0
        expires_at = time.monotonic() + ttl_s
        with lock:
            prior = cache.pop(key, None)
            cur_bytes = int(getattr(self, "_l1_cache_bytes", 0))
            if prior is not None and len(prior) >= 7:
                cur_bytes = max(0, cur_bytes - int(prior[6]))
            cache[key] = (
                expires_at,
                prepared,
                int(content_hash_id),
                int(token_len),
                l2_key,
                ready_event,
                est_bytes,
                l2_missed_epoch,
            )
            cur_bytes += est_bytes
            cache.move_to_end(key)
            while len(cache) > capacity or (max_bytes > 0 and cur_bytes > max_bytes and len(cache) > 1):
                _, evicted = cache.popitem(last=False)
                if len(evicted) >= 7:
                    cur_bytes = max(0, cur_bytes - int(evicted[6]))
            self._l1_cache_bytes = cur_bytes

    async def inspect_meta(self, meta: RequestMeta, input_params: Any) -> Dict[str, Any]:
        """Stage-1 two-level encoder interface: `image -> (modality_hash_id, modality_token_len)`.

        Populates L1 `(prepared, hash_id, token_len)` keyed by `image_url` / `hash_id`
        so stage-2 `encode` can be called with just `image_url` (or `hash_id`) and
        reuse the preprocessed patches/grid without downloading or re-patchifying.
        If L2 embedding cache already hits, returns cached token_count directly.
        """
        started_at = time.perf_counter()
        member = await self._resource_hook("_prepare_member", input_params)
        l1_key = self._resolve_l1_key(member.payload, member.options, member.cache_key)
        l1_hit = self._l1_get_entry(l1_key)
        if l1_hit is not None:
            self.record_interface_metrics(
                "inspect_meta",
                {"latency_ms": (time.perf_counter() - started_at) * 1000.0},
            )
            return {
                "modality_hash_id": l1_hit[1],
                "modality_token_len": l1_hit[2],
            }
        inflight_map = getattr(self, "_l1_inflight_inspect", None)
        if inflight_map is None:
            inflight_map = {}
            self._l1_inflight_inspect = inflight_map
        if l1_key is not None:
            existing = inflight_map.get(l1_key)
            if existing is not None:
                return dict(await asyncio.shield(existing))
            loop = asyncio.get_running_loop()
            leader_future: asyncio.Future = loop.create_future()
            inflight_map[l1_key] = leader_future
        else:
            leader_future = None
        try:
            result = await self._inspect_meta_uncached(meta, member, l1_key)
            if leader_future is not None and not leader_future.done():
                leader_future.set_result(result)
            self.record_interface_metrics(
                "inspect_meta",
                {"latency_ms": (time.perf_counter() - started_at) * 1000.0},
            )
            return dict(result)
        except BaseException as exc:
            if leader_future is not None and not leader_future.done():
                if isinstance(exc, asyncio.CancelledError):
                    leader_future.cancel()
                else:
                    leader_future.set_exception(exc)
                    # Mark exception retrieved so unawaited followers do not log warnings.
                    leader_future.exception()
            raise
        finally:
            if l1_key is not None and leader_future is not None and inflight_map.get(l1_key) is leader_future:
                inflight_map.pop(l1_key, None)

    async def _inspect_meta_uncached(
        self, meta: RequestMeta, member: VisionBatchMember, l1_key: str | None
    ) -> Dict[str, Any]:
        checked_epoch = getattr(self._batch_executor, "cache_publish_epoch", None)
        if member.cache_key is not None:
            cached = await self._resource_hook("_query_cached_result", meta, member.cache_key)
            if cached is not None:
                content_hash_id = self._stable_content_hash_id(
                    l1_key, member.options, member.cache_key
                )
                token_len = int(cached.token_count)
                self._l1_put(l1_key, None, content_hash_id, token_len, member.cache_key)
                return {
                    "modality_hash_id": content_hash_id,
                    "modality_token_len": token_len,
                }
        prepared = await self._pipeline.prepare(member, self.hook.prepare, meta)
        try:
            prepared_value = prepared.prepared.value
            ready_event = prepared.prepared.ready_event
            token_len = self.hook.prepared_token_count(prepared_value)
            if token_len is None:
                raise RuntimeError(
                    f"{type(self.hook).__name__} must implement prepared_token_count() for inspect_meta"
                )
            content_hash_id = self._stable_content_hash_id(l1_key, member.options, member.cache_key)
            self._l1_put(
                l1_key,
                prepared_value,
                content_hash_id,
                int(token_len),
                member.cache_key,
                ready_event=ready_event,
                l2_missed_epoch=checked_epoch if member.cache_key is not None else None,
            )
            return {
                "modality_hash_id": content_hash_id,
                "modality_token_len": int(token_len),
            }
        finally:
            prepared.prepared.permit.release()

    async def _prepare_dynamic_batch(
        self, interface_name: str, meta: RequestMeta, input_params: Any
    ) -> DynamicBatchAdmission | None:
        if interface_name != self.encode_interface_name:
            return None
        if self._pipeline.stopping.is_set():
            raise asyncio.CancelledError("vision encoder is stopping")
        member = (await self._resource_hook("_prepare_member", input_params))
        l1_key = self._resolve_l1_key(member.payload, member.options, member.cache_key)
        l1_hit = self._l1_get_entry(l1_key)
        l1_l2_key = l1_hit[3] if l1_hit is not None else None
        l1_ready_event = l1_hit[4] if l1_hit is not None else None
        l1_l2_missed_epoch = l1_hit[5] if l1_hit is not None else None
        effective_l2_key = l1_l2_key or member.cache_key
        checked_epoch = self._batch_executor.cache_publish_epoch
        skip_l2_query = (
            l1_hit is not None
            and l1_hit[0] is not None
            and l1_l2_missed_epoch is not None
            and l1_l2_missed_epoch == checked_epoch
            and effective_l2_key == l1_l2_key
        )
        cached = (
            (await self._resource_hook("_query_cached_result", meta, effective_l2_key))
            if (effective_l2_key is not None and not skip_l2_query)
            else None
        )
        if self._pipeline.stopping.is_set():
            raise asyncio.CancelledError("vision encoder is stopping")
        if cached is not None:
            return DynamicBatchAdmission.complete(
                (await self._resource_hook("_wrap_result", meta, cached, pool_backed=True))
            )
        if effective_l2_key is not None:
            member = VisionBatchMember(
                member.payload,
                member.options,
                effective_l2_key,
                cache_checked_epoch=checked_epoch,
            )
        if l1_hit is not None and l1_hit[0] is not None:
            prepared = await self._pipeline.wrap_cached_prepared(
                member,
                l1_hit[0],
                ready_event=l1_ready_event,
            )
            return DynamicBatchAdmission.enqueue(prepared)
        has_raw_media = any(
            member.options.get(field) is not None
            for field in ("image", "vit_image", "video")
        )
        if not has_raw_media and member.options.get("image_url") is None and member.options.get("hash_id") is not None:
            raise RuntimeError(
                "vision encoder L2 cache missed and stage-2 input contains only hash_id without raw media payload"
            )
        prepared = await self._pipeline.prepare(member, self.hook.prepare, meta)
        prepared_value = prepared.prepared.value
        token_count_fn = getattr(self.hook, "prepared_token_count", None)
        token_len = token_count_fn(prepared_value) if callable(token_count_fn) else None
        expected_len = member.options.get("modality_token_len")
        if isinstance(expected_len, list):
            expected_len = expected_len[0] if expected_len else None
        if (
            token_len is not None
            and expected_len is not None
            and int(expected_len) > 0
            and int(expected_len) != int(token_len)
        ):
            prepared.prepared.permit.release()
            raise ValueError(
                f"vision encoder token_len mismatch: upstream expected {int(expected_len)}, "
                f"actual prepared token count is {int(token_len)}"
            )
        if token_len is not None and l1_key is not None and l1_key.startswith(("url:", "hash:")):
            content_hash_id = self._stable_content_hash_id(l1_key, member.options, effective_l2_key)
            self._l1_put(l1_key, prepared_value, content_hash_id, int(token_len), effective_l2_key)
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

    @resource_program
    def _query_cached_result(
        self, meta: RequestMeta, cache_key: str
    ) -> VisionEncoderResult | None:
        cached = yield from self._query_resident_tensor_bundle.steps(
            self, meta, storage_name=_VISION_CACHE_INDEX_PARAM, cache_key=cache_key)
        if cached is None:
            return None
        values, manifest = cached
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

    _query_cached_result_async = _query_cached_result.asynchronous

    def _result_tensors(self, result: VisionEncoderResult) -> Dict[str, torch.Tensor]:
        if self.output_name in result.auxiliary:
            raise ValueError(
                "vision auxiliary output name collides with primary output: "
                f"{self.output_name!r}"
            )
        return {self.output_name: result.embedding, **result.auxiliary}

    @resource_program
    def _publish_cached_result(
        self, meta: RequestMeta, cache_key: str, result: VisionEncoderResult
    ) -> VisionEncoderResult:
        metadata = self._cache_json_value(result.metadata)
        pooled, published = yield from self._publish_resident_tensor_bundle.steps(
            self, meta, storage_name=_VISION_CACHE_INDEX_PARAM, bundle_prefix=_VISION_CACHE_BUNDLE_PARAM,
            cache_key=cache_key, tensors=self._result_tensors(result),
            manifest_fields={"token_count": int(result.token_count),
                             "metadata": metadata if isinstance(metadata, dict) else {}})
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

    _publish_cached_result_async = _publish_cached_result.asynchronous

    def _batch_result_output_frame(self, result: VisionEncoderResult):
        return self._result_tensors(result)

    @packed_output_frames
    @resource_program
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
            frame = yield from self._publish_tensors.steps(self, meta, values)
        if result.metadata:
            logger.debug(
                "[vision.result_metadata] rid=%s session=%s metadata=%s",
                meta.gc_id,
                meta.session_id,
                result.metadata,
            )
        return frame

    _wrap_result_async = _wrap_result.asynchronous

    @resource_program
    def _publish_batch(
        self,
        dispatch_ids: List[Any],
        metas: List[RequestMeta],
        members: List[VisionBatchMember | PreparedVisionMember],
        results: List[VisionEncoderResult | None],
        pool_backed: List[bool],
        batch_rid=None,
    ) -> tuple[Dict[Any, Dict[str, Any]], Dict[str, float]]:
        output: Dict[Any, Dict[str, Any]] = {}
        started = time.perf_counter()
        cache_publish_ms = 0.0
        wrap_output_ms = 0.0
        independent = self._uses_default_packed_wrap()
        pending = []
        for index, dispatch_id in enumerate(dispatch_ids):
            result = results[index]
            if result is None:
                raise RuntimeError(
                    f"missing vision result for dispatch {dispatch_id!r}"
                )
            cache_key = members[index].cache_key
            if not pool_backed[index] and cache_key is not None:
                publish_started = time.perf_counter()
                result = (yield paired_adapter_call(self, "_publish_cached_result",
                    metas[index], cache_key, result
                ))
                cache_publish_ms += (
                    time.perf_counter() - publish_started
                ) * 1000.0
                self._batch_executor.cache_publish_epoch += 1
                pool_backed[index] = True
            if independent:
                pending.append((metas[index], result, pool_backed[index]))
            else:
                wrap_started = time.perf_counter()
                output[dispatch_id] = (yield paired_adapter_call(self, "_wrap_result",
                    metas[index], result, pool_backed=pool_backed[index]
                ))
                wrap_output_ms += (
                    time.perf_counter() - wrap_started
                ) * 1000.0
        pending_ids = dispatch_ids if pending else []
        if pending and batch_rid is not None:
            wrap_started = time.perf_counter()
            packed_frames = yield from self._pack_batch_results.steps(
                self, batch_rid, pending
            )
            output.update(
                (dispatch_ids[index], frame)
                for index, frame in packed_frames.items()
            )
            pending_ids = [
                key
                for index, key in enumerate(dispatch_ids)
                if index not in packed_frames
            ]
            pending = [
                item
                for index, item in enumerate(pending)
                if index not in packed_frames
            ]
            wrap_output_ms += (time.perf_counter() - wrap_started) * 1000.0
        for dispatch_id, (meta, result, is_pooled) in zip(
            pending_ids, pending, strict=True
        ):
            wrap_started = time.perf_counter()
            output[dispatch_id] = (yield paired_adapter_call(self, "_wrap_result",
                meta, result, pool_backed=is_pooled
            ))
            wrap_output_ms += (time.perf_counter() - wrap_started) * 1000.0
        return output, {
            "output_publish_ms": (time.perf_counter() - started) * 1000.0,
            "cache_publish_ms": cache_publish_ms,
            "wrap_output_ms": wrap_output_ms,
        }

    _publish_batch_async = _publish_batch.asynchronous

    async def encode(self, batch_or_meta, input_or_batch_rid=None):
        if self._pipeline.stopping.is_set():
            raise asyncio.CancelledError("vision encoder is stopping")
        current_task = asyncio.current_task()
        if current_task is not None:
            self._shutdown.admit_close_participant(
                self._compute_close_registration, self._pipeline.capacity.native, current_task)
        try:
            return await self._encode(batch_or_meta, input_or_batch_rid)
        finally:
            if current_task is not None:
                self._compute_close.retire_task(current_task)

    async def _encode(self, batch_or_meta, input_or_batch_rid=None):
        started_at = time.perf_counter()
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
                else (await self._resource_hook("_prepare_member", wrapped))
            )

        execution = await self._batch_executor.execute(
            dispatch_ids,
            metas,
            members,
            batch_rid=None if is_single else input_or_batch_rid,
        )
        self.record_interface_metrics(
            "encode",
            {
                "latency_ms": (time.perf_counter() - started_at) * 1000.0,
                "batch_size": float(len(dispatch_ids)),
            },
        )
        return execution.output["single"] if is_single else execution.output


__all__ = ["BatchedVisionEncoderRole"]
