# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for encoder-output LRU caching.

Audio, vision, text and VAE roles route expensive encoder forwards through the
tmp-buffer pool's cross-request LRU cache. The implementation lives beside the
common encoder role so modality packages only own their transport contracts.
"""

from __future__ import annotations

from omni_flow.utils.native_runtime.calls import (
    adapter_call,
    paired_adapter_call,
    parallel_calls,
)
from omni_flow.compute_flow.utils.resource_program import resource_program

import hashlib
import json
import logging
import os
import threading
from time import perf_counter
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

import torch

from omni_flow.data_flow.client.media import MediaBlobRef, is_media_uri

logger = logging.getLogger(__name__)

_TENSOR_BUNDLE_ALIGNMENT = 8
UNSUPPORTED_CACHE_VALUE = object()


def normalize_cache_json_value(value: Any) -> Any:
    """Return a deterministic JSON-safe value, or a sentinel when unsafe.

    Cache correctness wins over hit rate: callers bypass caching when payload
    or preprocessing context contains a value that cannot be represented
    without losing identity.
    """
    if isinstance(value, str):
        # Request-scoped media URIs contain random object identities. Encoder
        # caches must key on their immutable content identity so the same
        # image/audio/video still hits across separate graph calls.
        if is_media_uri(value):
            return {"__omni_media__": MediaBlobRef.from_uri(value).content_identity}
        return value
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return (
            value
            if value == value and abs(value) != float("inf")
            else UNSUPPORTED_CACHE_VALUE
        )
    if isinstance(value, (list, tuple)):
        normalized = []
        for item in value:
            item = normalize_cache_json_value(item)
            if item is UNSUPPORTED_CACHE_VALUE:
                return UNSUPPORTED_CACHE_VALUE
            normalized.append(item)
        return normalized
    if isinstance(value, Mapping):
        if isinstance(value.get("id"), str) and value["id"] and "url" in value:
            value = {key: item for key, item in value.items() if key != "url"}
        normalized_dict: Dict[str, Any] = {}
        for key in sorted(value, key=lambda item: str(item)):
            if not isinstance(key, str):
                return UNSUPPORTED_CACHE_VALUE
            item = normalize_cache_json_value(value[key])
            if item is UNSUPPORTED_CACHE_VALUE:
                return UNSUPPORTED_CACHE_VALUE
            normalized_dict[key] = item
        return normalized_dict
    return UNSUPPORTED_CACHE_VALUE


def payload_cache_key(payload, salt: str) -> Optional[str]:
    """Derive a stable LRU cache key from a raw image payload string.

    The key is ``sha1(salt + payload)`` so that:
      * identical payloads map to the same key (cache hit on repeat images);
      * ``salt`` namespaces roles (VAE vs Vision) sharing one pool, preventing
        cross-role key collisions.

    Hashing the *raw payload string* (not the decoded pixels) means a hit can
    be decided without decoding the image. Trade-off: a path/URL whose backing
    bytes change is not invalidated — acceptable within a session, where
    base64/data-uri payloads (the common case) are content-stable.

    Returns ``None`` when ``payload`` is not a non-empty string, signalling the
    caller to bypass caching (e.g. PIL/bytes inputs, or absent payloads).
    """
    if isinstance(payload, Mapping):
        if not isinstance(payload.get("id"), str) or not payload["id"] or "url" not in payload:
            return None
        identity = normalize_cache_json_value(payload)
        if identity is UNSUPPORTED_CACHE_VALUE:
            return None
        payload = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    elif isinstance(payload, str) and payload:
        identity = normalize_cache_json_value(payload)
        if not isinstance(identity, str):
            payload = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    else:
        return None
    digest = hashlib.sha1(f"{salt}{payload}".encode("utf-8")).hexdigest()
    return f"{salt}{digest}"


def encode_cache_enabled(env_name: str, default: bool = True) -> bool:
    """Whether encode caching is enabled, honoring an env kill-switch.

    Enabled unless the env var is explicitly set to ``"0"`` (default ON).
    """
    val = os.environ.get(env_name)
    if val is None:
        return default
    return val != "0"


def tensor_bundle_layout(
    tensors: Mapping[str, torch.Tensor],
) -> Tuple[int, Dict[str, Any]]:
    """Describe tensor layouts inside one aligned destination allocation.

    The tmp-pool LRU maps one cache key to one ``AllocationInfo``.  Packing
    model outputs into one physical allocation preserves that proven atomic
    cache unit while allowing modern vision encoders to return several large
    tensors (for example Qwen image embeddings plus deepstack embeddings).
    Tensor shapes and dtypes remain independent; only their backing storage is
    shared.
    """
    offset = 0
    outputs: Dict[str, Any] = {}
    for name, value in tensors.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"tensor bundle output {name!r} is not a torch.Tensor")
        # Source devices may differ when publication resolves them to the
        # same host fallback pool. Layout itself depends only on shape/dtype.
        if value.element_size() > _TENSOR_BUNDLE_ALIGNMENT:
            raise ValueError(
                f"tensor bundle output {name!r} has unsupported "
                f"element_size={value.element_size()}"
            )
        alignment = max(1, value.element_size())
        offset = (offset + alignment - 1) // alignment * alignment
        nbytes = value.numel() * value.element_size()
        outputs[name] = {
            "offset": offset,
            "nbytes": nbytes,
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
        offset += nbytes
    total_nbytes = (
        (offset + _TENSOR_BUNDLE_ALIGNMENT - 1)
        // _TENSOR_BUNDLE_ALIGNMENT
        * _TENSOR_BUNDLE_ALIGNMENT
    )
    return total_nbytes, {"outputs": outputs}


def write_tensor_bundle(
    storage: torch.Tensor,
    tensors: Mapping[str, torch.Tensor],
    manifest: Mapping[str, Any],
) -> None:
    """Copy tensors into an aligned shared-pool storage tensor."""
    if not storage.is_contiguous():
        raise ValueError("tensor bundle storage must be contiguous")
    storage_bytes = storage.reshape(-1).view(torch.uint8)
    for name, spec in manifest.get("outputs", {}).items():
        value = tensors[name].detach().contiguous()
        # PyTorch rejects a dtype-changing view directly on a 0-D tensor.
        # Flatten first so scalar auxiliary outputs use the same byte-bundle
        # contract as vectors and preserve their empty manifest shape.
        source_bytes = value.reshape(-1).view(torch.uint8)
        # Placement is resolved before allocation. A host fallback or an
        # explicit override may differ from the computation device. copy_ uses
        # its blocking transfer contract here; native publication still owns
        # the destination producer stream's physical completion fence.
        offset = int(spec["offset"])
        nbytes = int(spec["nbytes"])
        if source_bytes.numel() != nbytes:
            raise ValueError(
                f"tensor bundle output {name!r} changed size: "
                f"manifest={nbytes}, actual={source_bytes.numel()}"
            )
        storage_bytes[offset : offset + nbytes].copy_(source_bytes)


def read_tensor_bundle(
    storage: torch.Tensor,
    manifest: Mapping[str, Any] | str,
) -> Dict[str, torch.Tensor]:
    """Rebuild typed zero-copy views from a packed shared-pool block."""
    if isinstance(manifest, str):
        manifest = json.loads(manifest)
    storage_bytes = storage.reshape(-1).view(torch.uint8)
    outputs: Dict[str, torch.Tensor] = {}
    for name, spec in manifest.get("outputs", {}).items():
        dtype_name = str(spec["dtype"]).replace("torch.", "")
        dtype = getattr(torch, dtype_name, None)
        if not isinstance(dtype, torch.dtype):
            raise ValueError(f"unsupported tensor bundle dtype {spec['dtype']!r}")
        offset = int(spec["offset"])
        nbytes = int(spec["nbytes"])
        if offset < 0 or nbytes < 0 or offset + nbytes > storage_bytes.numel():
            raise ValueError(
                f"tensor bundle output {name!r} range [{offset}, {offset+nbytes}) "
                f"exceeds storage size {storage_bytes.numel()}"
            )
        if offset % dtype.itemsize or nbytes % dtype.itemsize:
            raise ValueError(
                f"tensor bundle output {name!r} is not aligned for {dtype}"
            )
        view = storage_bytes[offset : offset + nbytes].view(dtype)
        output = view.reshape(tuple(int(x) for x in spec["shape"]))
        # Bind the exact view and native byte offset, as _tensor does for a
        # queried subview. Empty tensors have data_ptr()==0 even when backed
        # by nonempty storage, so pointer subtraction cannot recover their
        # offset. The manifest already carries that validated layout.
        binding = getattr(storage, "__data_flow_v2_output_binding__", None)
        if binding is not None:
            request, physical_name, _base, native_offset = binding
            output.__data_flow_v2_output_binding__ = (
                request, physical_name, output.data_ptr(), native_offset + offset
            )
        outputs[name] = output
    return outputs


class EncodeCacheMixin:
    """Shared tmp-pool cache protocol for expensive encoders.

    Mixed into VAE, vision, text and audio roles so the LRU-cache protocol
    lives in one place. Hosts must expose ``self.memory_manager`` (a
    ``MemoryManagerClient`` with ``create_output``); ``meta`` carries ``gc_id`` /
    ``session_id``.

    The legacy ``_encode_one_cached`` path stores one large primary tensor and
    serializes tiny auxiliary tensors as JSON.  Batched/multi-output encoders
    use the tensor-bundle helpers below so several large outputs share one
    atomic LRU entry without model-specific query/publish code.

    Legacy single-output design
    ---------------------------
    Only the *heavy* output (``primary_name`` — the embeds/latents) is pool
    cache-keyed. The lightweight side outputs (``aux_names`` — spatial shapes)
    ride along inside the **same** LRU cache entry as an opaque JSON blob,
    serialized/deserialized entirely here (the pool treats it as opaque).

    Step 1 — query: ``create_output(..., cache_key=key, query_only=True)`` only
    probes the LRU. On a **hit** it borrows the cached block (ref+1, the block
    stays in the LRU for others) and returns it together with the stored aux
    (on ``alloc_info.aux``), so the forward is **skipped** and the aux tensors
    are rebuilt from JSON. On a **miss** it allocates nothing (the forward
    output shape is not known yet) and returns ``(None, None)``.

    Step 2 — publish (miss only): run the forward, emit the primary as an
    ordinary (uncached) pool block and copy the forward result in, then
    ``publish_output(primary_name, cache_key=key, aux=<aux JSON>)`` registers
    that block into the LRU carrying the aux blob. The block is still held by
    this request (ref>=1) so it is not evictable until released; the next
    identical image hits in step 1.

    Because publish happens strictly *after* a successful forward, no block is
    ever left half-initialized — a forward exception simply propagates with
    nothing cached. An evicted key is just an ordinary step-1 miss.
    """

    def _preferred_resident_cache_device(self) -> Optional[str]:
        device = getattr(self, "device", None)
        if device is None:
            return None
        target = device if isinstance(device, torch.device) else torch.device(device)
        if target.type == "cpu":
            return None
        if target.index is None:
            dev_module = torch.get_device_module(target)
            dev_str = f"{target.type}:{dev_module.current_device()}"
        else:
            dev_str = str(target)
        if not self.memory_manager.has_local_tmp_pool(dev_str):
            return None
        return dev_str

    def _resident_cache_lock(self) -> threading.Lock:
        lock = getattr(self, "_resident_cache_state_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._resident_cache_state_lock = lock
        return lock

    @resource_program
    def _query_resident_tensor_bundle(self, meta, *, storage_name, cache_key):
        """Read the existing host index and its device bundles."""
        preferred = self._preferred_resident_cache_device()
        with self._resident_cache_lock():
            uses_host_index = bool(getattr(self, "_resident_cache_uses_host_index", False))
            has_direct = bool(getattr(self, "_resident_cache_has_direct", False))
        if preferred is not None and not uses_host_index:
            direct = (yield paired_adapter_call(self, "_query_cached_tensor_bundle",
                meta, storage_name=storage_name, cache_key=cache_key, device=preferred))
            if direct is not None:
                values, manifest = direct
                values.pop("__index__", None)
                return values, manifest
        index = (yield paired_adapter_call(self, "_query_cached_tensor_bundle",
            meta, storage_name=storage_name, cache_key=cache_key, device="cpu"))
        if index is None:
            if preferred is not None and uses_host_index and has_direct:
                direct = (yield paired_adapter_call(self, "_query_cached_tensor_bundle",
                    meta, storage_name=storage_name, cache_key=cache_key, device=preferred))
                if direct is not None:
                    values, manifest = direct
                    values.pop("__index__", None)
                    return values, manifest
            return None
        with self._resident_cache_lock():
            self._resident_cache_uses_host_index = True
        values, manifest = index
        values.pop("__index__", None)
        bundles = manifest.get("bundles", ())
        # The host index may outlive a role's device allocation/configuration.
        # Missing local storage is a cache miss, not permission to map another
        # rank's pool or attempt IO against an unavailable device.
        if any(not self.memory_manager.has_local_tmp_pool(str(bundle["device"]))
               for bundle in bundles):
            return None
        for bundle in bundles:
            cached = (yield paired_adapter_call(self, "_query_cached_tensor_bundle",
                meta, storage_name=str(bundle["storage_name"]),
                cache_key=str(bundle["cache_key"]), device=str(bundle["device"])))
            if cached is None:
                return None
            values.update(cached[0])
        return values, manifest

    @resource_program
    def _publish_resident_tensor_bundle(self, meta, *, storage_name, cache_key,
                                       tensors, manifest_fields=None, bundle_prefix=None):
        # Shared extraction of the audio/vision/VAE bundle protocol. Pool
        # ownership, cache publication and physical receipts remain in MM.
        from omni_flow.compute_flow.encoder.output import publication_device
        grouped = {}
        for name, value in tensors.items():
            grouped.setdefault(publication_device(self.memory_manager, value), {})[name] = value
        pooled, bundles, published = {}, [], True
        cpu_tensors = grouped.pop("cpu", {})
        preferred = self._preferred_resident_cache_device()
        if not cpu_tensors and len(grouped) == 1 and preferred in grouped:
            fields = dict(manifest_fields or {})
            fields["bundles"] = []
            with self._resident_cache_lock():
                self._resident_cache_has_direct = True
            outputs, ok = (yield paired_adapter_call(self, "_publish_cached_tensor_bundle",
                meta, storage_name=storage_name, cache_key=cache_key,
                tensors=grouped[preferred], manifest_fields=fields, device=preferred))
            return outputs, ok
        with self._resident_cache_lock():
            self._resident_cache_uses_host_index = True
        device_specs = []
        for device, values in grouped.items():
            name = f"{bundle_prefix or storage_name}_{device.replace(':', '_')}"
            key = f"{cache_key}:device:{device}"
            device_specs.append((device, name, key, values))
            bundles.append(dict(device=device, storage_name=name, cache_key=key))
        fields = dict(manifest_fields or {})
        fields["bundles"] = bundles
        publish_calls = [
            paired_adapter_call(
                self,
                "_publish_cached_tensor_bundle",
                meta,
                storage_name=name,
                cache_key=key,
                tensors=values,
                device=device,
            )
            for device, name, key, values in device_specs
        ]
        publish_calls.append(
            paired_adapter_call(
                self,
                "_publish_cached_tensor_bundle",
                meta,
                storage_name=storage_name,
                cache_key=cache_key,
                tensors=cpu_tensors or {"__index__": torch.zeros(1, dtype=torch.uint8)},
                manifest_fields=fields,
                device="cpu",
            )
        )
        results = (yield parallel_calls(*publish_calls))
        for idx, (outputs, ok) in enumerate(results):
            if idx == len(results) - 1:
                outputs.pop("__index__", None)
            pooled.update(outputs)
            published = published and ok
        return pooled, published and ok

    # ---- aux (de)serialization: opaque JSON carried inside the LRU value ----

    @staticmethod
    def _aux_to_json(aux: Dict[str, "torch.Tensor"]) -> str:
        """Serialize tiny aux tensors to a JSON string (shape+dtype+flat data).

        Aux outputs (spatial shapes) are a handful of ints, so a plain JSON
        list of values is compact and avoids any binary/endianness concern.
        """
        payload: Dict[str, Any] = {}
        for name, t in aux.items():
            tc = t.detach().to("cpu").contiguous()
            payload[name] = {
                "shape": list(tc.shape),
                "dtype": str(tc.dtype),
                "data": tc.flatten().tolist(),
            }
        return json.dumps(payload)

    @staticmethod
    def _aux_from_json(aux_json: Optional[str]) -> Dict[str, "torch.Tensor"]:
        """Inverse of ``_aux_to_json``; rebuild CPU tensors from the JSON blob."""
        if not aux_json:
            return {}
        obj = json.loads(aux_json)
        out: Dict[str, "torch.Tensor"] = {}
        for name, spec in obj.items():
            dt = getattr(torch, str(spec["dtype"]).replace("torch.", ""))
            t = torch.tensor(spec["data"], dtype=dt).reshape(spec["shape"])
            out[name] = t
        return out

    @resource_program
    def _emit_output(self, meta, name, src, device) -> "torch.Tensor":
        """Allocate a fresh (uncached) pool block and copy ``src`` into it."""
        out = (yield adapter_call(self.memory_manager, "create_output",
            name,
            req_id=meta.gc_id,
            session_id=meta.session_id,
            shape=tuple(src.shape),
            dtype=src.dtype,
            device=device,
        ))
        out.copy_(src)
        return out

    _emit_output_async = _emit_output.asynchronous

    @resource_program
    def _query_cached_tensor_bundle(
        self,
        meta,
        *,
        storage_name: str,
        cache_key: str,
        device: str = "cpu",
    ) -> Optional[Tuple[Dict[str, "torch.Tensor"], Dict[str, Any]]]:
        """Borrow one cached bundle and rebuild zero-copy tensor views.

        A miss allocates nothing.  On a hit the memory manager associates the
        cached allocation with the current request before this method returns,
        preserving the normal request-scoped release contract.
        """
        storage, info = (yield adapter_call(self.memory_manager, "create_output",
            storage_name,
            req_id=meta.gc_id,
            session_id=meta.session_id,
            shape=None,
            dtype=None,
            device=device,
            cache_key=cache_key,
            query_only=True,
        ))
        if storage is None or info is None or not getattr(info, "cache_hit", True):
            return None
        raw_manifest = getattr(info, "aux", None)
        if not raw_manifest:
            raise ValueError(f"cached tensor bundle {cache_key!r} has no manifest")
        manifest = (
            json.loads(raw_manifest)
            if isinstance(raw_manifest, str)
            else dict(raw_manifest)
        )
        return read_tensor_bundle(storage, manifest), manifest

    _query_cached_tensor_bundle_async = _query_cached_tensor_bundle.asynchronous

    @resource_program
    def _publish_cached_tensor_bundle(
        self,
        meta,
        *,
        storage_name: str,
        cache_key: str,
        tensors: Mapping[str, "torch.Tensor"],
        manifest_fields: Optional[Mapping[str, Any]] = None,
        device: str = "cpu",
    ) -> Tuple[Dict[str, "torch.Tensor"], bool]:
        """Store several tensors in one allocation and publish it atomically.

        The returned tensors are zero-copy views into the request-owned pool
        allocation.  A failed publish only disables reuse by later requests;
        the current request can still consume and release the allocation.
        """
        trace = os.environ.get("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS") == "1"
        began = perf_counter() if trace else 0.0
        total_nbytes, manifest = tensor_bundle_layout(tensors)
        if total_nbytes <= 0:
            raise ValueError("cannot publish an empty tensor bundle")
        if manifest_fields:
            reserved = {"outputs"}.intersection(manifest_fields)
            if reserved:
                raise ValueError(
                    "tensor bundle manifest fields use reserved names: "
                    + ", ".join(sorted(reserved))
                )
            manifest.update(manifest_fields)

        # float64 is only a byte-storage carrier.  The bundle layout rounds
        # its total capacity to eight bytes and reconstructs typed views from
        # the manifest; no floating-point conversion is involved.
        layout_done = perf_counter() if trace else 0.0
        storage = (yield adapter_call(self.memory_manager, "create_output",
            storage_name,
            req_id=meta.gc_id,
            session_id=meta.session_id,
            shape=(total_nbytes // _TENSOR_BUNDLE_ALIGNMENT,),
            dtype=torch.float64,
            device=device,
        ))
        if storage is None:
            raise MemoryError(
                f"cannot allocate {total_nbytes} bytes for tensor bundle "
                f"{storage_name!r}"
            )
        allocated = perf_counter() if trace else 0.0
        write_tensor_bundle(storage, tensors, manifest)
        copied = perf_counter() if trace else 0.0
        # publish_output finishes this allocation's producer on the captured
        # compute stream and awaits its native receipt before exposing a cache
        # binding. A device-wide fence here also touches unrelated captures on
        # other business workers and can invalidate their CUDA graphs.
        # Other members of this request may reuse storage_name while this
        # coroutine awaits publication. Publish this allocation, not the latest
        # logical alias; the native handle owns its immutable physical name.
        binding = getattr(storage, "__data_flow_v2_output_binding__", None)
        published_name = binding[1] if binding is not None else storage_name
        published = bool(
            (yield adapter_call(self.memory_manager, "publish_output",
                published_name,
                req_id=meta.gc_id,
                session_id=meta.session_id,
                device=device,
                cache_key=cache_key,
                aux=json.dumps(manifest, sort_keys=True, separators=(",", ":")),
            ))
        )
        published_at = perf_counter() if trace else 0.0
        values = read_tensor_bundle(storage, manifest)
        if trace:
            ended = perf_counter()
            logger.info("[ttft.encoder.bundle] session=%s name=%s device=%s bytes=%d begin_mono=%.9f end_mono=%.9f layout_ms=%.3f allocate_ms=%.3f copy_ms=%.3f publish_ms=%.3f views_ms=%.3f", meta.session_id, storage_name, device, total_nbytes, began, ended, (layout_done-began)*1000, (allocated-layout_done)*1000, (copied-allocated)*1000, (published_at-copied)*1000, (ended-published_at)*1000)
        return values, published

    _publish_cached_tensor_bundle_async = _publish_cached_tensor_bundle.asynchronous

    @resource_program
    def _encode_one_cached(
        self,
        meta,
        payload: str,
        forward_fn,
        *,
        primary_name: str,
        aux_names: Iterable[str] = (),
        salt: str,
        device: str = "cpu",
        cache_enabled: bool = True,
    ) -> Dict[str, "torch.Tensor"]:
        """Encode one image, skipping ``forward_fn`` when the image repeats.

        Args:
            payload:      raw image payload string (url/path/base64/data-uri).
            forward_fn:   ``payload -> Dict[name, torch.Tensor]`` pure forward,
                          producing ``primary_name`` plus every ``aux_names``.
            primary_name: the heavy output that is pool-cache-keyed.
            aux_names:    lightweight side outputs carried in the LRU value.
            salt:         role namespace prefix for the cache key.
            device:       pool device for the output blocks.
            cache_enabled: master gate (env kill-switch + payload validity).

        Returns:
            ``Dict[name, torch.Tensor]`` of pool-backed tensors (primary +
            every aux). On a hit the primary reuses the cached block and the
            forward is skipped; aux blocks are always freshly emitted (rebuilt
            from the stored JSON on a hit) so the zero-copy contract holds.
        """
        mm = self.memory_manager
        aux_names = tuple(aux_names)
        key = (
            payload_cache_key(payload, salt=f"{salt}{primary_name}:")
            if cache_enabled
            else None
        )

        # ── Step 1: query the LRU (no allocation on miss). ──────────────────
        if key is not None:
            primary, info = (yield adapter_call(mm, "create_output",
                primary_name,
                req_id=meta.gc_id,
                session_id=meta.session_id,
                shape=None,
                dtype=None,
                device=device,
                cache_key=key,
                query_only=True,
            ))
            if info is not None and info.cache_hit:
                logger.info(
                    "[%s] encode cache HIT salt=%s rid=%s (forward skipped)",
                    type(self).__name__,
                    salt,
                    getattr(meta, "gc_id", "?"),
                )
                out = {primary_name: primary}
                aux_map = self._aux_from_json(getattr(info, "aux", None))
                for an in aux_names:
                    out[an] = (yield paired_adapter_call(self, "_emit_output", meta, an, aux_map[an], device))
                return out

        # ── Step 2: miss (or caching off) → forward, then publish. ──────────
        fwd = forward_fn(payload)
        src = fwd[primary_name].contiguous()
        aux_srcs = {an: fwd[an].contiguous() for an in aux_names}

        # Emit the primary as a NORMAL (uncached) pool block first, copy the
        # forward result in, then publish it under ``key`` so the next identical
        # image hits in step 1. Aux tensors ride inside the cache entry as JSON.
        primary = (yield paired_adapter_call(self, "_emit_output", meta, primary_name, src, device))
        if key is not None:
            aux_json = self._aux_to_json(aux_srcs)
            (yield adapter_call(mm, "publish_output",
                primary_name,
                req_id=meta.gc_id,
                session_id=meta.session_id,
                device=device,
                cache_key=key,
                aux=aux_json,
            ))

        out = {primary_name: primary}
        for an in aux_names:
            out[an] = (yield paired_adapter_call(self, "_emit_output", meta, an, aux_srcs[an], device))
        return out

    _encode_one_cached_async = _encode_one_cached.asynchronous
