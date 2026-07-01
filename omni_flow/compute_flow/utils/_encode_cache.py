# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for image-encode LRU caching (VAE / Vision roles).

Both ``VaeBackend`` (diffusion) and ``VisionRole`` (vision) route their
image-encode forward through the tmp-buffer pool's cross-request LRU cache,
keyed by the *raw image payload string* (url / path / base64 / data-uri).

Kept in ``omni_flow/compute_flow`` (shared parent of both roles) to avoid a
cross-package import edge (vision importing from diffusion or vice versa).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any, Dict, Iterable, Optional

import torch

logger = logging.getLogger(__name__)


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
    if not isinstance(payload, str) or not payload:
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


class EncodeCacheMixin:
    """Cache-aware single-image encode shared by VAE and Vision role bases.

    Mixed into both ``VaeBackend`` and ``VisionRole`` so the LRU-cache logic
    lives in one place (the role base layer) while each subclass supplies only
    its pure forward. Hosts must expose ``self.memory_manager`` (a
    ``MemoryManagerClient`` with ``create_output``); ``meta`` carries ``rid`` /
    ``session_id``.

    Two-step design
    ---------------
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

    def _emit_output(self, meta, name, src, device) -> "torch.Tensor":
        """Allocate a fresh (uncached) pool block and copy ``src`` into it."""
        out = self.memory_manager.create_output(
            name,
            req_id=meta.rid,
            session_id=meta.session_id,
            shape=tuple(src.shape),
            dtype=src.dtype,
            device=device,
        )
        out.copy_(src.to(out.device))
        return out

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
            primary, info = mm.create_output(
                primary_name,
                req_id=meta.rid,
                session_id=meta.session_id,
                shape=None,
                dtype=None,
                device=device,
                cache_key=key,
                query_only=True,
            )
            if info is not None and info.cache_hit:
                logger.info(
                    "[%s] encode cache HIT salt=%s rid=%s (forward skipped)",
                    type(self).__name__, salt, getattr(meta, "rid", "?"),
                )
                out = {primary_name: primary}
                aux_map = self._aux_from_json(getattr(info, "aux", None))
                for an in aux_names:
                    out[an] = self._emit_output(meta, an, aux_map[an], device)
                return out

        # ── Step 2: miss (or caching off) → forward, then publish. ──────────
        fwd = forward_fn(payload)
        src = fwd[primary_name].contiguous()
        aux_srcs = {an: fwd[an].contiguous() for an in aux_names}

        # Emit the primary as a NORMAL (uncached) pool block first, copy the
        # forward result in, then publish it under ``key`` so the next identical
        # image hits in step 1. Aux tensors ride inside the cache entry as JSON.
        primary = self._emit_output(meta, primary_name, src, device)
        if key is not None:
            aux_json = self._aux_to_json(aux_srcs)
            mm.publish_output(
                primary_name,
                req_id=meta.rid,
                session_id=meta.session_id,
                device=device,
                cache_key=key,
                aux=aux_json,
            )

        out = {primary_name: primary}
        for an in aux_names:
            out[an] = self._emit_output(meta, an, aux_srcs[an], device)
        return out
