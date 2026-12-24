# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the shared encode-cache helper (payload key + env gate +
the EncodeCacheMixin's two-step query/publish logic), exercised against a fake
in-memory MemoryManagerClient so no GPU / pool / RPC is needed."""

import json
import os
import unittest

import torch

from omni_flow.compute_flow.encoder.cache import (
    EncodeCacheMixin,
    encode_cache_enabled,
    payload_cache_key,
    read_tensor_bundle,
    tensor_bundle_layout,
    write_tensor_bundle,
)


class TestPayloadCacheKey(unittest.TestCase):
    def test_deterministic(self):
        self.assertEqual(
            payload_cache_key("img.png", salt="vae:"),
            payload_cache_key("img.png", salt="vae:"),
        )

    def test_salt_sensitive(self):
        self.assertNotEqual(
            payload_cache_key("img.png", salt="vae:"),
            payload_cache_key("img.png", salt="vision:"),
        )

    def test_payload_sensitive(self):
        self.assertNotEqual(
            payload_cache_key("a.png", salt="vae:"),
            payload_cache_key("b.png", salt="vae:"),
        )

    def test_prefixed_with_salt(self):
        self.assertTrue(payload_cache_key("x", salt="vae:").startswith("vae:"))

    def test_none_for_non_str_or_empty(self):
        self.assertIsNone(payload_cache_key(None, salt="vae:"))
        self.assertIsNone(payload_cache_key("", salt="vae:"))
        self.assertIsNone(payload_cache_key(123, salt="vae:"))
        self.assertIsNone(payload_cache_key(b"bytes", salt="vae:"))


class TestEncodeCacheEnabled(unittest.TestCase):
    ENV = "OMNI_FLOW_TEST_ENCODE_CACHE_GATE"

    def tearDown(self):
        os.environ.pop(self.ENV, None)

    def test_default_on_when_unset(self):
        os.environ.pop(self.ENV, None)
        self.assertTrue(encode_cache_enabled(self.ENV))

    def test_off_when_zero(self):
        os.environ[self.ENV] = "0"
        self.assertFalse(encode_cache_enabled(self.ENV))

    def test_on_for_other_values(self):
        os.environ[self.ENV] = "1"
        self.assertTrue(encode_cache_enabled(self.ENV))
        os.environ[self.ENV] = "true"
        self.assertTrue(encode_cache_enabled(self.ENV))

    def test_default_override(self):
        os.environ.pop(self.ENV, None)
        self.assertFalse(encode_cache_enabled(self.ENV, default=False))


class TestTensorBundle(unittest.TestCase):
    def test_roundtrip_multiple_shapes_and_dtypes(self):
        tensors = {
            "image_emb": torch.arange(12, dtype=torch.bfloat16).reshape(3, 4),
            "deepstack": torch.arange(18, dtype=torch.float32).reshape(2, 3, 3),
            "grid": torch.tensor([[1, 6, 8]], dtype=torch.int32),
        }
        total_nbytes, manifest = tensor_bundle_layout(tensors)
        self.assertEqual(total_nbytes % 8, 0)
        storage = torch.empty(total_nbytes // 8, dtype=torch.float64)

        write_tensor_bundle(storage, tensors, manifest)
        restored = read_tensor_bundle(storage, manifest)

        self.assertEqual(set(restored), set(tensors))
        for name, expected in tensors.items():
            self.assertEqual(restored[name].dtype, expected.dtype)
            self.assertEqual(tuple(restored[name].shape), tuple(expected.shape))
            self.assertTrue(torch.equal(restored[name], expected))
            self.assertGreaterEqual(restored[name].data_ptr(), storage.data_ptr())
            self.assertLess(
                restored[name].data_ptr() + restored[name].nbytes,
                storage.data_ptr() + storage.nbytes + 1,
            )

    def test_manifest_json_roundtrip_keeps_zero_copy_views(self):
        tensors = {
            "main": torch.tensor([[1, 2]], dtype=torch.int64),
            "side": torch.tensor([True, False], dtype=torch.bool),
        }
        total_nbytes, manifest = tensor_bundle_layout(tensors)
        storage = torch.empty(total_nbytes // 8, dtype=torch.float64)
        write_tensor_bundle(storage, tensors, manifest)

        restored = read_tensor_bundle(storage, json.dumps(manifest))
        restored["main"][0, 0] = 9

        self.assertEqual(read_tensor_bundle(storage, manifest)["main"][0, 0], 9)

    def test_roundtrip_scalar_tensor(self):
        tensors = {"grid_index": torch.tensor(7, dtype=torch.int32)}
        total_nbytes, manifest = tensor_bundle_layout(tensors)
        storage = torch.empty(total_nbytes // 8, dtype=torch.float64)

        write_tensor_bundle(storage, tensors, manifest)
        restored = read_tensor_bundle(storage, manifest)["grid_index"]

        self.assertEqual(restored.shape, torch.Size([]))
        self.assertEqual(restored.dtype, torch.int32)
        self.assertEqual(restored.item(), 7)

    def test_rejects_out_of_range_manifest(self):
        storage = torch.empty(1, dtype=torch.float64)
        manifest = {
            "outputs": {
                "bad": {
                    "offset": 4,
                    "nbytes": 8,
                    "shape": [2],
                    "dtype": "torch.float32",
                }
            },
        }
        with self.assertRaisesRegex(ValueError, "exceeds storage size"):
            read_tensor_bundle(storage, manifest)


class TestAuxJson(unittest.TestCase):
    """The aux (de)serialization is owned by the mixin and round-trips small
    side tensors through a JSON string (shape + dtype + flat data)."""

    def test_roundtrip_preserves_value_shape_dtype(self):
        grid = torch.tensor([[2, 3]], dtype=torch.int32)
        blob = EncodeCacheMixin._aux_to_json({"grid": grid})
        self.assertIsInstance(blob, str)
        back = EncodeCacheMixin._aux_from_json(blob)["grid"]
        self.assertEqual(back.dtype, torch.int32)
        self.assertEqual(tuple(back.shape), (1, 2))
        self.assertTrue(torch.equal(back, grid))

    def test_empty_or_none_blob(self):
        self.assertEqual(EncodeCacheMixin._aux_from_json(None), {})
        self.assertEqual(EncodeCacheMixin._aux_from_json(""), {})


class _FakeMeta:
    def __init__(self, gc_id="r1", session_id="s1"):
        self.gc_id = gc_id
        self.session_id = session_id


class _FakeAllocInfo:
    """Minimal stand-in for the pool's ``AllocationInfo`` as seen by the mixin:
    only ``cache_hit`` and ``aux`` are read."""

    def __init__(self, cache_hit, aux=None):
        self.cache_hit = cache_hit
        self.aux = aux


class _FakeMemoryManager:
    """Minimal in-memory stand-in for MemoryManagerClient's pool surface,
    modeling the two-step ref-counted LRU contract used by ``EncodeCacheMixin``.

    ``create_output`` semantics by mode:
      * ``cache_key is None`` — a fresh uncached tensor (no tuple).
      * ``cache_key`` + ``query_only=True`` — read-only LRU probe: returns
        ``(tensor, info)`` with ``info.cache_hit=True`` on a hit (the cached
        block + its attached aux), or ``(None, None)`` on a miss (allocates
        nothing).
      * ``cache_key`` + ``query_only=False`` — allocates a fresh *uncached*
        block and returns ``(tensor, info)`` with ``info.cache_hit=False``
        (the mixin never calls this; it emits primaries as normal blocks).

    ``publish_output`` registers the most recently emitted ``primary_name``
    block under ``cache_key`` together with ``aux`` — the mixin emits the
    primary via a no-cache_key ``create_output`` (see ``_emit_output``) and then
    publishes it. The fake captures that block so a later query hits.

    The stored value is the ``(tensor, aux_json)`` pair — the aux rides *inside*
    the cache entry, it is never a separate keyed block.
    """

    def __init__(self):
        self._store = {}  # cache_key -> (tensor, aux_json)
        self._last_emitted = {}  # param_name -> tensor (last no-cache emit)

    def create_output(
        self,
        name,
        req_id,
        session_id,
        shape,
        dtype,
        device,
        cache_key=None,
        query_only=False,
    ):
        if cache_key is None:
            t = torch.empty(shape, dtype=dtype)
            self._last_emitted[name] = t
            return t
        if query_only:
            entry = self._store.get(cache_key)
            if entry is None:
                return None, None
            tensor, aux_json = entry
            return tensor, _FakeAllocInfo(cache_hit=True, aux=aux_json)
        # Non-query cache_key create (unused by the mixin): fresh uncached block.
        tensor = torch.empty(shape, dtype=dtype)
        return tensor, _FakeAllocInfo(cache_hit=False, aux=None)

    def publish_output(
        self, name, req_id, device, cache_key, session_id=None, aux=None
    ):
        tensor = self._last_emitted.get(name)
        if tensor is None:
            return False
        # Idempotent / same-key collision: last publish wins (mirrors pool).
        self._store[cache_key] = (tensor, aux)
        return True

    async def create_output_async(self, *args, **kwargs):
        return self.create_output(*args, **kwargs)

    async def publish_output_async(self, *args, **kwargs):
        return self.publish_output(*args, **kwargs)


class _Host(EncodeCacheMixin):
    def __init__(self):
        self.memory_manager = _FakeMemoryManager()


class TestTensorBundleCacheMixin(unittest.TestCase):
    def setUp(self):
        self.host = _Host()
        self.meta = _FakeMeta()
        self.key = "vision-bundle:key"

    def test_miss_allocates_nothing(self):
        self.assertIsNone(
            self.host._query_cached_tensor_bundle(
                self.meta,
                storage_name="vision_bundle",
                cache_key=self.key,
            )
        )
        self.assertEqual(self.host.memory_manager._last_emitted, {})

    def test_publish_then_query_restores_all_large_outputs(self):
        expected = {
            "image_emb": torch.arange(12, dtype=torch.bfloat16).reshape(3, 4),
            "deepstack": torch.arange(24, dtype=torch.float32).reshape(2, 3, 4),
            "grid": torch.tensor([[1, 3, 4]], dtype=torch.int32),
        }
        published_views, published = self.host._publish_cached_tensor_bundle(
            self.meta,
            storage_name="vision_bundle",
            cache_key=self.key,
            tensors=expected,
            manifest_fields={"token_count": 3, "metadata": {"kind": "image"}},
        )
        self.assertTrue(published)

        cached = self.host._query_cached_tensor_bundle(
            _FakeMeta(gc_id="r2"),
            storage_name="vision_bundle",
            cache_key=self.key,
        )
        self.assertIsNotNone(cached)
        cached_views, manifest = cached
        self.assertEqual(manifest["token_count"], 3)
        self.assertEqual(manifest["metadata"], {"kind": "image"})
        for name, value in expected.items():
            self.assertTrue(torch.equal(published_views[name], value))
            self.assertTrue(torch.equal(cached_views[name], value))
            self.assertEqual(
                published_views[name].data_ptr(), cached_views[name].data_ptr()
            )

    def test_bundle_publication_uses_immutable_allocation_name(self):
        class ReboundMemory(_FakeMemoryManager):
            def create_output(inner, name, **kwargs):
                value = super().create_output(name, **kwargs)
                physical = name + "#original"
                inner._last_emitted[physical] = value
                inner._last_emitted[name] = torch.full_like(value, -1)
                value.__data_flow_v2_output_binding__ = (1, physical, value.data_ptr(), 0)
                return value
        self.host.memory_manager = ReboundMemory()
        expected = torch.tensor([17, 29], dtype=torch.int32)
        views, published = self.host._publish_cached_tensor_bundle(
            self.meta, storage_name="bundle", cache_key=self.key,
            tensors={"grid": expected},
        )
        self.assertTrue(published)
        stored, manifest = self.host.memory_manager._store[self.key]
        actual = read_tensor_bundle(stored, manifest)["grid"]
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(views["grid"], expected))

    def test_manifest_extensions_cannot_replace_bundle_schema(self):
        with self.assertRaisesRegex(ValueError, "reserved names"):
            self.host._publish_cached_tensor_bundle(
                self.meta,
                storage_name="vision_bundle",
                cache_key=self.key,
                tensors={"image_emb": torch.ones(2)},
                manifest_fields={"outputs": {}},
            )


class TestEncodeOneCached(unittest.TestCase):
    SALT = "vae:"
    PRIMARY = "embeds"
    AUX = ("grid",)

    def setUp(self):
        self.host = _Host()
        self.meta = _FakeMeta()
        self.calls = []

        def forward_fn(payload):
            self.calls.append(payload)
            return {
                "embeds": torch.full(
                    (2, 3), float(len(self.calls)), dtype=torch.float32
                ),
                "grid": torch.tensor([[2, 3]], dtype=torch.int32),
            }

        self.forward_fn = forward_fn

    def _run(self, payload, cache_enabled=True):
        return self.host._encode_one_cached(
            self.meta,
            payload,
            self.forward_fn,
            primary_name=self.PRIMARY,
            aux_names=self.AUX,
            salt=self.SALT,
            device="cpu",
            cache_enabled=cache_enabled,
        )

    def _primary_key(self, payload):
        return payload_cache_key(payload, salt=f"{self.SALT}{self.PRIMARY}:")

    def test_first_miss_runs_forward(self):
        out = self._run("img.png")
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(tuple(out["embeds"].shape), (2, 3))
        self.assertEqual(tuple(out["grid"].shape), (1, 2))

    def test_second_same_payload_hits_and_skips_forward(self):
        first = self._run("img.png")
        self.assertEqual(len(self.calls), 1)
        second = self._run("img.png")
        # forward NOT called again; primary reuses the cached block, aux rebuilt
        # from the JSON stored inside the same cache entry.
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(torch.equal(first["embeds"], second["embeds"]))
        self.assertTrue(torch.equal(first["grid"], second["grid"]))

    def test_aux_carried_in_cache_value_not_separately_keyed(self):
        # Only the primary gets a pool cache key; the aux ("grid") rides inside
        # that entry's value as a JSON blob, never as its own keyed block.
        self._run("img.png")
        store_keys = list(self.host.memory_manager._store.keys())
        self.assertEqual(store_keys, [self._primary_key("img.png")])
        _, aux_json = self.host.memory_manager._store[self._primary_key("img.png")]
        self.assertIn("grid", EncodeCacheMixin._aux_from_json(aux_json))

    def test_distinct_payloads_each_miss(self):
        self._run("a.png")
        self._run("b.png")
        self.assertEqual(self.calls, ["a.png", "b.png"])

    def test_cache_disabled_always_forwards(self):
        self._run("img.png", cache_enabled=False)
        self._run("img.png", cache_enabled=False)
        self.assertEqual(len(self.calls), 2)
        # Nothing was pool-cache-keyed.
        self.assertEqual(self.host.memory_manager._store, {})

    def test_non_str_payload_bypasses_cache(self):
        # payload_cache_key -> None for non-str, so each call forwards.
        for _ in range(2):
            self.host._encode_one_cached(
                self.meta,
                None,
                self.forward_fn,
                primary_name=self.PRIMARY,
                aux_names=self.AUX,
                salt=self.SALT,
                device="cpu",
            )
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.host.memory_manager._store, {})

    def test_evicted_primary_refetches_via_forward(self):
        # First call publishes the entry. Simulate LRU eviction by dropping it;
        # the next call's step-1 probe is now a plain miss, so the forward
        # re-runs and republishes (no stale reuse).
        self._run("img.png")
        self.assertEqual(len(self.calls), 1)
        self.host.memory_manager._store.pop(self._primary_key("img.png"))

        out = self._run("img.png")
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(tuple(out["embeds"].shape), (2, 3))
        # The republished block holds the *second* forward's value (2.0).
        self.assertTrue(torch.all(out["embeds"] == 2.0))

    def test_forward_exception_propagates(self):
        def boom(payload):
            raise RuntimeError("forward failed")

        with self.assertRaises(RuntimeError):
            self.host._encode_one_cached(
                self.meta,
                "img.png",
                boom,
                primary_name=self.PRIMARY,
                aux_names=self.AUX,
                salt=self.SALT,
                device="cpu",
            )
        # A failed forward publishes nothing.
        self.assertEqual(self.host.memory_manager._store, {})

    def test_hit_reuses_cached_primary_but_reemits_aux(self):
        """Zero-copy contract: on a hit the primary IS the cached block (reused
        by identity, forward skipped), while every aux is *freshly* emitted
        (rebuilt from the stored JSON, a new block each call)."""
        first = self._run("img.png")
        second = self._run("img.png")
        self.assertEqual(len(self.calls), 1)  # forward skipped on 2nd
        # Primary reused: same underlying (cached) block object.
        self.assertIs(
            second["embeds"],
            self.host.memory_manager._store[self._primary_key("img.png")][0],
        )
        self.assertIs(first["embeds"], second["embeds"])
        # Aux re-emitted: a distinct block each time, equal by value.
        self.assertIsNot(first["grid"], second["grid"])
        self.assertTrue(torch.equal(first["grid"], second["grid"]))

    def test_empty_string_payload_bypasses_cache(self):
        # payload_cache_key("") -> None, so each call forwards and nothing caches.
        for _ in range(2):
            self.host._encode_one_cached(
                self.meta,
                "",
                self.forward_fn,
                primary_name=self.PRIMARY,
                aux_names=self.AUX,
                salt=self.SALT,
                device="cpu",
            )
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.host.memory_manager._store, {})


class TestEncodeOneCachedNoAux(unittest.TestCase):
    """Primary-only config (``aux_names=()``): the hit path must handle an
    empty aux blob (``_aux_from_json(None) -> {}``) and the publish must still
    cache the primary so the second call skips the forward."""

    SALT = "vision:"
    PRIMARY = "image_embeds"

    def setUp(self):
        self.host = _Host()
        self.meta = _FakeMeta()
        self.calls = []

        def forward_fn(payload):
            self.calls.append(payload)
            return {"image_embeds": torch.full((4,), float(len(self.calls)))}

        self.forward_fn = forward_fn

    def _run(self, payload):
        return self.host._encode_one_cached(
            self.meta,
            payload,
            self.forward_fn,
            primary_name=self.PRIMARY,
            aux_names=(),
            salt=self.SALT,
            device="cpu",
        )

    def test_miss_then_hit_primary_only(self):
        first = self._run("x.png")
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(list(first.keys()), [self.PRIMARY])

        second = self._run("x.png")
        self.assertEqual(len(self.calls), 1)  # forward skipped
        self.assertEqual(list(second.keys()), [self.PRIMARY])
        self.assertTrue(torch.equal(first[self.PRIMARY], second[self.PRIMARY]))

    def test_no_aux_blob_is_empty(self):
        self._run("x.png")
        key = payload_cache_key("x.png", salt=f"{self.SALT}{self.PRIMARY}:")
        _, aux_json = self.host.memory_manager._store[key]
        self.assertEqual(EncodeCacheMixin._aux_from_json(aux_json), {})


class TestEncodeOneCachedMultiAux(unittest.TestCase):
    """Several aux outputs must all ride inside the single primary cache entry
    and all be restored (by value) on a hit."""

    SALT = "vae:"
    PRIMARY = "latents"
    AUX = ("grid_h", "grid_w")

    def setUp(self):
        self.host = _Host()
        self.meta = _FakeMeta()
        self.calls = []

        def forward_fn(payload):
            self.calls.append(payload)
            return {
                "latents": torch.full((2, 2), float(len(self.calls))),
                "grid_h": torch.tensor([5], dtype=torch.int32),
                "grid_w": torch.tensor([7], dtype=torch.int64),
            }

        self.forward_fn = forward_fn

    def _run(self, payload):
        return self.host._encode_one_cached(
            self.meta,
            payload,
            self.forward_fn,
            primary_name=self.PRIMARY,
            aux_names=self.AUX,
            salt=self.SALT,
            device="cpu",
        )

    def test_all_aux_restored_on_hit(self):
        first = self._run("img")
        second = self._run("img")
        self.assertEqual(len(self.calls), 1)  # forward skipped
        for an in self.AUX:
            self.assertTrue(
                torch.equal(first[an], second[an]), f"aux {an} not restored"
            )
        # dtypes preserved through the JSON round-trip (int32 vs int64).
        self.assertEqual(second["grid_h"].dtype, torch.int32)
        self.assertEqual(second["grid_w"].dtype, torch.int64)

    def test_single_cache_key_holds_all_aux(self):
        self._run("img")
        key = payload_cache_key("img", salt=f"{self.SALT}{self.PRIMARY}:")
        # Only the primary is keyed; both aux live inside that one entry.
        self.assertEqual(list(self.host.memory_manager._store.keys()), [key])
        _, aux_json = self.host.memory_manager._store[key]
        self.assertEqual(
            set(EncodeCacheMixin._aux_from_json(aux_json).keys()), {"grid_h", "grid_w"}
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
