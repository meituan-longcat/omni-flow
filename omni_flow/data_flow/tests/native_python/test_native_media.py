"""M01 media assertions against real request-owned Tmp Host/remote storage."""
import argparse
import base64
from dataclasses import dataclass, replace
import hashlib
import io
import os
import socket
from pathlib import Path
import sys
import threading
import unittest
import wave

import test_native_client as harness
from test_native_grants import configure
from test_native_resources import adapter

# pytest has no CLI main block; an explicit transfer library enables the TCP gate.
tcp = bool(os.environ.get("OMNI_FLOW_V2_TRANSFER_LIBRARY"))


def bind_control_release(coordinator):
    # This fixture owns only a media hold; the test closes its MM request separately.
    import asyncio
    from omni_flow.control_flow import native
    from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher
    binding = CallbackDispatcher(asyncio.get_running_loop(), native().NativeDispatchPort,
                                 native().NativeCompletionPort)
    async def complete(*args):
        return True
    coordinator.set_async_callbacks(binding.port, complete, complete, complete)
    return binding


def fixture_id(value):
    # Test business assigns stable asset IDs; the runtime never hashes bytes.
    if isinstance(value, str): value = value.encode()
    return "test-asset:" + hashlib.sha256(value).hexdigest()


def data_uri(mime, data):
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


class NativeMediaTest(unittest.TestCase):
    def test_async_decoder_read_preserves_original_request_ownership(self):
        import asyncio
        from omni_flow.data_flow.client.media import MediaBlobStore, read_media_bytes_async
        with harness.fixture(configure=configure) as (client, _):
            resource = adapter(client)
            store = MediaBlobStore(memory_manager=resource, capacity_bytes=4096)
            request = client.begin_request("decoder-read")
            async def check():
                scope = await store.new_scope_id_async(request)
                try:
                    uri = await store.put_data_uri_async(scope, data_uri("image/png", b"pixels"), media_id="decoder-image")
                    self.assertEqual(await read_media_bytes_async(uri), b"pixels")
                    with self.assertRaises(ValueError):
                        await read_media_bytes_async(str(uri))
                    self.assertEqual(await read_media_bytes_async(uri), b"pixels")
                finally:
                    await store.release_scope_async(scope)
                with self.assertRaises(Exception):
                    await read_media_bytes_async(uri)
            try:
                asyncio.run(check())
                self.assertEqual(store.used_bytes, 0)
            finally:
                store.close()
                resource.close_resources()
                client.end_request_named("decoder-read")

    def test_encoder_materialization_preserves_local_holder_and_native_guards(self):
        import asyncio
        from omni_flow.data_flow.client.media import (
            MediaBlobStore, MediaBlobRef, LocalizedMediaUri, read_media_bytes_async,
        )
        with harness.fixture(configure=configure) as (client, _):
            resource = adapter(client)
            store = MediaBlobStore(memory_manager=resource, capacity_bytes=4096)
            request = client.begin_request("encoder-holder", "encoder-session")
            client.begin_request("encoder-other", "other-session")

            async def check():
                scope = await store.new_scope_id_async(
                    request)
                value = await store.put_data_uri_async(
                    scope, data_uri("audio/wav", b"encoder-bytes"), media_id="encoder-media")
                value, lease = await store.localize_media_tree_async(
                    value, request=request)
                await store.release_scope_async(scope)
                try:
                    payload = [value, ({"audio": {"url": value, "id": "business"}}, b"local")]
                    outputs = await asyncio.gather(*(
                        store.materialize_encoder_payload_async(
                            payload, request="encoder-holder", session_id="encoder-session")
                        for _ in range(32)))
                    self.assertEqual(outputs, [[b"encoder-bytes", ({"audio": b"encoder-bytes"}, b"local")]] * 32)
                    self.assertEqual(await read_media_bytes_async(value), b"encoder-bytes")
                    # A serialized URI and a different admitted request still
                    # import normally; the original holder must survive both.
                    for source, request_name, session in [
                        (str(value), "encoder-holder", "encoder-session"),
                        (value, "encoder-other", "other-session"),
                    ]:
                        self.assertEqual(await store.materialize_encoder_payload_async(
                            source, request=request_name, session_id=session), b"encoder-bytes")
                    reference = MediaBlobRef.from_uri(value)
                    forged = LocalizedMediaUri(replace(reference, media_id="forged").to_uri(), value._scope)
                    with self.assertRaises(harness.native.NativeStale):
                        await store.materialize_encoder_payload_async(
                            forged, request="encoder-holder", session_id="encoder-session")
                    sibling, sibling_lease = await store.localize_media_tree_async(
                        value, request=request)
                    try:
                        await lease.release_async()
                        # The bytes still exist through sibling, but the stale
                        # supplied holder cannot be silently revived by URI.
                        with self.assertRaises(harness.native.NativeStale):
                            await store.materialize_encoder_payload_async(
                                value, request="encoder-holder", session_id="encoder-session")
                        self.assertEqual(await read_media_bytes_async(sibling), b"encoder-bytes")
                    finally:
                        await sibling_lease.release_async()
                finally:
                    await lease.release_async()

            try:
                asyncio.run(check())
                self.assertEqual(store.used_bytes, 0)
                self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            finally:
                store.close()
                resource.close_resources()
                client.end_request_named("encoder-holder", "encoder-session")
                client.end_request_named("encoder-other", "other-session")

    def test_parser_media_batch_identity_transport_and_terminal_cleanup(self):
        import asyncio
        from omni_flow.control_flow import native
        from omni_flow.control_flow.sdk.protocol import RequestKey
        from omni_flow.data_flow.client.media import MediaBlobStore, MediaBlobRef, read_media_bytes
        # This harness has no manager facade. Explicitly bind its actual native
        # scope provider; never invent a request-name resolver in the fixture.
        class Store(MediaBlobStore):
            def native_scope_service(self):
                return self._native.scope_service()
        with harness.fixture(configure=configure) as (client, _):
            resource = adapter(client)
            client.begin_request("parser-request", "parser-session")
            store = Store(memory_manager=resource, capacity_bytes=4096)
            scopes = native().RoleMediaScopes(store)
            request = RequestKey("parser-session", "parser-request")
            inputs = [{"url": data_uri(mime, raw), "id": kind + ":v2"}
                      for kind, mime, raw in [("image", "image/png", b"image"),
                                              ("audio", "audio/wav", b"audio"),
                                              ("video", "video/mp4", b"video")]]
            try:
                outputs = scopes.stage(request, inputs)
                self.assertEqual(scopes.count, 1)
                for kind, descriptor in zip(("image", "audio", "video"), outputs):
                    self.assertEqual(MediaBlobRef.from_uri(descriptor["url"]).media_id, kind + ":v2")
                consumer = client.begin_request("parser-consumer", "consumer-session")
                # A separate activation imports the wire URI into its original
                # request before the producer scope retires.
                imported, lease = store.localize_media_tree(outputs, request=consumer)
                scopes.release(request)
                async def check():
                    for kind, descriptor in zip(("image", "audio", "video"), imported):
                        result = await store.materialize_encoder_payload_async(
                            {"url": str(descriptor["url"]), "id": descriptor["id"]},
                            request="parser-consumer", session_id="consumer-session")
                        self.assertEqual(result, kind.encode())
                    # Batched VAE/vision inputs retain their sequence layout;
                    # every source is materialized by the same native owner.
                    sources = [descriptor["url"] for descriptor in imported]
                    payload = [sources[0], ({"image": imported[1]}, sources[2]), b"local"]
                    result = await store.materialize_encoder_payload_async(
                        payload, request="parser-consumer", session_id="consumer-session")
                    self.assertEqual(result, [b"image", ({"image": b"audio"}, b"video"), b"local"])
                    self.assertEqual(payload[0], sources[0])
                    class CustomList(list):
                        def __iter__(self):
                            raise AssertionError("Python sequence override must not run")
                    with self.assertRaisesRegex(ValueError, "builtin sequences"):
                        await store.materialize_encoder_payload_async(
                            CustomList(sources), request="parser-consumer", session_id="consumer-session")
                asyncio.run(check())
                for kind, descriptor in zip(("image", "audio", "video"), imported):
                    self.assertEqual(read_media_bytes(descriptor["url"]), kind.encode())
                lease.release()
                self.assertEqual(store.used_bytes, 0)
                self.assertEqual(scopes.count, 0)
                client.end_request_named("parser-consumer", "consumer-session")
            finally:
                scopes.close()
                store.close()
                resource.close_resources()
                client.end_request_named("parser-request", "parser-session")

    def test_native_scope_chunks_large_media_and_never_admits_unknown_request(self):
        import asyncio
        from omni_flow.control_flow import native
        from omni_flow.control_flow.sdk.protocol import RequestKey
        from omni_flow.data_flow.client.media import MediaBlobStore
        class Store(MediaBlobStore):
            def native_scope_service(self):
                return self._native.scope_service()
        def large(config):
            configure(config)
            config["pools"][0].update(slots=1024, page_bytes=131072)
            # This fixture reserves a 128 MiB pool plus staging and service budgets.
            config["max_host_bytes"] = 256 * 1024**2
            # A 33 MiB tensor is one allocation, even when its writes are chunked.
            config["transfers"]["max_active_bytes"] = 64 * 1024**2
            config["tmp"].update(capacity_bytes=64 * 1024**2, max_output_bytes=64 * 1024**2)
        with harness.fixture(configure=large) as (client, _):
            resource = adapter(client)
            store = Store(memory_manager=resource, capacity_bytes=80 * 1024**2)
            scopes = native().RoleMediaScopes(store)
            body = bytes(range(251)) * ((33 * 1024**2) // 251 + 1)
            descriptor = {"url": data_uri("video/mp4", body), "id": "large-clip:v1"}
            key = RequestKey("media-session", "large-media")
            try:
                with self.assertRaises(Exception):
                    scopes.stage(key, descriptor)
                with self.assertRaises(Exception):
                    client.resolve_request("large-media", "media-session")
                self.assertEqual(store.used_bytes, 0)
                client.begin_request("large-media", "media-session")
                staged = scopes.stage(key, descriptor)
                async def check():
                    value = await store.materialize_encoder_payload_async(
                        {"video": {"url": staged["url"], "fps": 2},
                         "metadata": {"url": "omniflow-media://v2/not-a-source-field"}},
                        request="large-media", session_id="media-session")
                    self.assertEqual(value["video"], {"url": body, "fps": 2})
                    self.assertEqual(value["metadata"]["url"], "omniflow-media://v2/not-a-source-field")
                asyncio.run(check())
                scopes.release(key)
                scopes.release(key)
                self.assertEqual(scopes.count, 0)
                self.assertEqual(store.used_bytes, 0)
                client.end_request_named("large-media", "media-session")
            finally:
                scopes.close();store.close();resource.close_resources()

    def test_native_scope_later_stage_failure_retains_prior_bytes_until_release(self):
        from omni_flow.control_flow import native
        from omni_flow.control_flow.sdk.protocol import RequestKey
        from omni_flow.data_flow.client.media import MediaBlobStore
        class Store(MediaBlobStore):
            def native_scope_service(self):
                return self._native.scope_service()
        with harness.fixture(configure=configure) as (client, _):
            resource = adapter(client)
            store = Store(memory_manager=resource, capacity_bytes=4096)
            owner = native().RoleMediaScopes(store)
            key = RequestKey("media-session", "partial-stage")
            client.begin_request("partial-stage", "media-session")
            try:
                with self.assertRaises(Exception):
                    owner.stage(key, [{"url": data_uri("audio/wav", b"first"), "id": "first"},
                                      {"url": "data:audio/wav;base64,not valid", "id": "second"}])
                self.assertEqual(owner.count, 1)
                self.assertGreater(store.used_bytes, 0)
                owner.release(key)
                self.assertEqual(owner.count, 0)
                self.assertEqual(store.used_bytes, 0)
            finally:
                owner.close();store.close();resource.close_resources()
                client.end_request_named("partial-stage", "media-session")

    def test_media_id_is_required_and_staging_never_invents_identity(self):
        from omni_flow.data_flow.client.media import MediaBlobStore, MediaBlobRef, read_media_bytes
        with harness.fixture(configure=configure) as (client, _):
            request = client.begin_request("required-media-id")
            store = MediaBlobStore(memory_manager=adapter(client), capacity_bytes=128)
            scope = store.new_scope_id(request)
            raw = str(data_uri("audio/wav", b"content"))
            with self.assertRaises(TypeError): store.put_data_uri(scope, raw)
            with self.assertRaises(ValueError): store.put_data_uri(scope, raw, media_id="")
            with self.assertRaises(ValueError): store.stage_tree(scope, {"url": raw})
            with self.assertRaises(ValueError): store.stage_tree(scope, {"url": raw, "id": ""})
            self.assertEqual(store.used_bytes, 0)
            staged = store.stage_tree(scope, {"url": raw, "id": "business-asset:v3"})
            self.assertEqual(MediaBlobRef.from_uri(staged["url"]).media_id, "business-asset:v3")
            self.assertEqual(read_media_bytes(staged["url"]), b"content")
            scope.release();store.close();client.end_request_named("required-media-id")

    def test_native_data_uri_matches_strict_python_base64(self):
        import asyncio
        from omni_flow.data_flow.client.media import MediaBlobStore, read_media_bytes
        # Include noncanonical trailing bits/padding accepted by Python, invalid
        # padding/characters, unsupported MIME passthrough and empty payloads.
        encoded_values = ["", "Zg==", "Zh==", "Zm8=", "Zm9v", "Zm9v====", "====",
                          "Zg", "Zg=", "Zg===", "Zm8", "Zm8==", "Zm9v=Zg==",
                          "Zm9v==AAAA", "=Zm9v", "Zm=v", "Zg==\n", "Zg-_", "中文"]
        encoded_values += [base64.b64encode(bytes(range(n))).decode() for n in range(1, 32)]
        with harness.fixture(configure=configure) as (client, _):
            store = MediaBlobStore(memory_manager=adapter(client), capacity_bytes=512)
            request = client.begin_request("data-uri-compatibility")
            async def check(asynchronous):
                for encoded in encoded_values:
                    scope = await store.new_scope_id_async(request)
                    uri = "data:AUDIO/WAV;BASE64," + encoded
                    try:
                        expected = base64.b64decode(encoded, validate=True)
                    except ValueError:
                        with self.assertRaises(ValueError):
                            if asynchronous:
                                await store.put_data_uri_async(scope, uri, media_id=fixture_id(uri))
                            else:
                                store.put_data_uri(scope, uri, media_id=fixture_id(uri))
                    else:
                        result = (await store.put_data_uri_async(scope, uri, media_id=fixture_id(uri))) if asynchronous else store.put_data_uri(scope, uri, media_id=fixture_id(uri))
                        self.assertEqual(read_media_bytes(result), expected)
                    await store.release_scope_async(scope)
                    self.assertEqual(store.used_bytes, 0)
                scope = await store.new_scope_id_async(request)
                for source in ["text", "data:audio/wav;base64", "data:audio/wav,plain", "data:text/plain;base64,invalid"]:
                    result = (await store.put_data_uri_async(scope, source, media_id=fixture_id(source))) if asynchronous else store.put_data_uri(scope, source, media_id=fixture_id(source))
                    self.assertEqual(result, source)
                await store.release_scope_async(scope)
            asyncio.run(check(False))
            asyncio.run(check(True))
            client.end_request_named("data-uri-compatibility")
            store.close()

    def test_localized_scope_holders_release_independently_without_new_names(self):
        from omni_flow.data_flow.client.media import MediaBlobStore, read_media_bytes
        with harness.fixture(configure=configure) as (client, _):
            store = MediaBlobStore(memory_manager=adapter(client), capacity_bytes=512)
            request = client.begin_request("held-media")
            producer = store.new_scope_id(request)
            uri = store.put_data_uri(producer, data_uri("audio/wav", b"held"), media_id=fixture_id(data_uri("audio/wav", b"held")))
            first, first_lease = store.localize_media_tree(uri, request=request)
            producer.release()
            used = store.used_bytes
            second, second_lease = store.localize_media_tree([first, first], request=request)
            self.assertIs(second[0], second[1])
            self.assertEqual(str(uri), str(first))
            self.assertEqual(str(first), str(second[0]))
            self.assertEqual(store.used_bytes, used)
            first_lease.release()
            with self.assertRaises(harness.native.NativeStale):
                read_media_bytes(first)
            self.assertEqual(read_media_bytes(second[0]), b"held")
            third, third_lease = store.localize_media_tree(second[0], request=request)
            second_lease.release()
            self.assertEqual(read_media_bytes(third), b"held")
            third_lease.release()
            third_lease.release()
            self.assertEqual(store.used_bytes, 0)
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            client.end_request_named("held-media")
            store.close()

    def test_retention_rejects_forged_reference_and_cross_request_uses_import(self):
        from omni_flow.data_flow.client.media import MediaBlobStore, MediaBlobRef, LocalizedMediaUri, read_media_bytes
        with harness.fixture(configure=configure) as (client, _):
            store = MediaBlobStore(memory_manager=adapter(client), capacity_bytes=512)
            first_request = client.begin_request("held-first")
            second_request = client.begin_request("held-second")
            producer = store.new_scope_id(first_request)
            uri = store.put_data_uri(producer, data_uri("audio/wav", b"scope"), media_id=fixture_id(data_uri("audio/wav", b"scope")))
            value, lease = store.localize_media_tree(uri, request=first_request)
            producer.release()
            ref = MediaBlobRef.from_uri(value)
            forged = LocalizedMediaUri(replace(ref, media_id="changed-business-id").to_uri(), value._scope)
            with self.assertRaises(harness.native.NativeStale):
                store.localize_media_tree([value, forged], request=first_request)
            self.assertEqual(read_media_bytes(value), b"scope")
            other, other_lease = store.localize_media_tree(value, request=second_request)
            self.assertNotEqual(str(value), str(other))
            lease.release()
            client.end_request_named("held-first")
            self.assertEqual(read_media_bytes(other), b"scope")
            client.cancel_named_request("held-second")
            with self.assertRaises(harness.native.NativeCancelled):
                read_media_bytes(other)
            other_lease.release()
            client.end_request_named("held-second", cancel=True)
            self.assertEqual(store.used_bytes, 0)
            store.close()

    def test_serialization_drops_local_scope_capability(self):
        import pickle
        from omni_flow.data_flow.client.media import MediaBlobStore, read_media_bytes
        with harness.fixture(configure=configure) as (client, _):
            store = MediaBlobStore(memory_manager=adapter(client), capacity_bytes=512)
            request = client.begin_request("held-wire")
            scope = store.new_scope_id(request)
            value = store.put_data_uri(scope, data_uri("audio/wav", b"wire"), media_id=fixture_id(data_uri("audio/wav", b"wire")))
            wire = pickle.loads(pickle.dumps(value))
            self.assertIs(type(wire), str)
            with self.assertRaises(ValueError):
                read_media_bytes(wire)
            imported, lease = store.localize_media_tree(wire, request=request)
            self.assertNotEqual(str(value), str(imported))
            scope.release()
            self.assertEqual(read_media_bytes(imported), b"wire")
            lease.release()
            client.end_request_named("held-wire")
            store.close()

    def test_other_store_imports_and_store_close_invalidates_all_holders(self):
        from omni_flow.data_flow.client.media import MediaBlobStore, read_media_bytes
        with harness.fixture(configure=configure) as (client, _):
            # One client has one immutable CUDA stream/resource binding;
            # independent media stores share it but retain distinct scope owners.
            resource = adapter(client)
            store = MediaBlobStore(memory_manager=resource, capacity_bytes=512)
            other = MediaBlobStore(memory_manager=resource, capacity_bytes=512)
            request = client.begin_request("held-close")
            producer = store.new_scope_id(request)
            uri = store.put_data_uri(producer, data_uri("audio/wav", b"close"), media_id=fixture_id(data_uri("audio/wav", b"close")))
            value, lease = store.localize_media_tree(uri, request=request)
            producer.release()
            held, held_lease = store.localize_media_tree(value, request=request)
            imported, imported_lease = other.localize_media_tree(value, request=request)
            self.assertNotEqual(str(held), str(imported))
            store.close()
            with self.assertRaises(harness.native.NativeStale):
                read_media_bytes(held)
            self.assertEqual(read_media_bytes(imported), b"close")
            lease.release(); held_lease.release(); imported_lease.release()
            self.assertEqual(store.used_bytes, 0)
            other.close()
            client.end_request_named("held-close")

    def test_retaining_localized_scope_races_last_release(self):
        from omni_flow.data_flow.client.media import MediaBlobStore, read_media_bytes
        with harness.fixture(configure=configure) as (client, _):
            store = MediaBlobStore(memory_manager=adapter(client), capacity_bytes=512)
            request = client.begin_request("held-race")
            for _ in range(32):
                producer = store.new_scope_id(request)
                uri = store.put_data_uri(producer, data_uri("audio/wav", b"race"), media_id=fixture_id(data_uri("audio/wav", b"race")))
                value, lease = store.localize_media_tree(uri, request=request)
                producer.release()
                barrier = threading.Barrier(2)
                results, failures = [], []
                def retain():
                    barrier.wait()
                    try: results.append(store.localize_media_tree(value, request=request))
                    except harness.native.NativeStale as error: failures.append(error)
                thread = threading.Thread(target=retain)
                thread.start(); barrier.wait(); lease.release(); thread.join(10)
                self.assertFalse(thread.is_alive())
                self.assertEqual(len(results) + len(failures), 1)
                for retained, retained_lease in results:
                    self.assertEqual(read_media_bytes(retained), b"race")
                    retained_lease.release()
                self.assertEqual(store.used_bytes, 0)
            client.end_request_named("held-race")
            store.close()
    def test_control_hold_releases_media_through_native_service_without_python_callback(self):
        import asyncio
        from omni_flow.control_flow import native as control_native
        from omni_flow.data_flow.client.media import MediaBlobStore
        from omni_flow.utils.native_runtime.asyncio import call_native
        cf = control_native()
        with harness.fixture(configure=configure) as (client, config):
            store = MediaBlobStore(memory_manager=adapter(client), capacity_bytes=512)
            request = client.begin_request("native-media-hold")
            scope = store.new_scope_id(request)
            uri = store.put_data_uri(scope, data_uri("audio/wav", b"owned media"), media_id=fixture_id(data_uri("audio/wav", b"owned media")))
            value, lease = store.localize_media_tree(uri, request=request)
            service = lease.native_release_service()
            lease.release = lambda: self.fail("framework media release reentered Python")
            coordinator = cf.RequestResourceCoordinator()
            key = cf.RequestKey("session", "native-media-hold")
            gate = coordinator.start_generation(key)
            hold = coordinator.acquire_hold(key, lease, native_media=service)
            async def release():
                binding = bind_control_release(coordinator)
                await asyncio.gather(*(call_native(hold.release_async, cf.NativeCompletionPort) for _ in range(32)))
                await asyncio.wrap_future(gate.terminal_release())
                await binding.close()
            asyncio.run(release())
            self.assertTrue(hold._released)
            self.assertEqual(coordinator.hold_count(key), 0)
            self.assertEqual(store.used_bytes, len(b"owned media"))
            scope.release()
            self.assertEqual(store.used_bytes, 0)
            coordinator.close()
            store.close()
            client.end_request_named("native-media-hold")

    def test_payload_media_release_uses_native_capability(self):
        import asyncio
        from omni_flow.control_flow import native as control_native
        from omni_flow.data_flow.client.media import MediaBlobStore
        from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, call_native
        cf = control_native()
        with harness.fixture(configure=configure) as (client, config):
            store = MediaBlobStore(memory_manager=adapter(client), capacity_bytes=512)
            request = client.begin_request("native-payload-media")
            scope = store.new_scope_id(request)
            uri = store.put_data_uri(scope, data_uri("audio/wav", b"owned media"), media_id=fixture_id(data_uri("audio/wav", b"owned media")))
            value, lease = store.localize_media_tree(uri, request=request)
            boundary = cf.PayloadBoundary()
            key = cf.RequestKey("session", "native-payload-media")
            boundary.retain_media_lease(key, lease)
            lease.release = lambda: self.fail("payload media release reentered Python")
            async def release():
                binding = CallbackDispatcher(asyncio.get_running_loop(), cf.NativeDispatchPort, cf.NativeCompletionPort)
                try:
                    await asyncio.gather(*(call_native(boundary.release_inbound_media_async,
                        cf.NativeCompletionPort, dispatcher=binding.port, request_key=key) for _ in range(32)))
                finally:
                    await binding.close()
            asyncio.run(release())
            self.assertEqual(boundary.inbound_snapshot()[0], [])
            self.assertEqual(store.used_bytes, len(b"owned media"))
            scope.release()
            self.assertEqual(store.used_bytes, 0)
            store.close()
            client.end_request_named("native-payload-media")

    def test_native_async_c32_media_lifetime_without_python_executor(self):
        import asyncio
        from unittest.mock import patch
        from omni_flow.data_flow.client.media import MediaBlobStore
        from omni_flow.utils.native_runtime.asyncio import call_native
        def concurrent_config(config):
            configure(config)
            # 32 live source blobs plus consumer bindings, not the 16-slot
            # scalar fixture used by capacity-failure tests below.
            config["pools"][0].update(slots=128, page_bytes=256)
        with harness.fixture(configure=concurrent_config) as (client, config):
            store = MediaBlobStore(memory_manager=adapter(client), capacity_bytes=1 << 20)
            request = client.begin_request("async-media")
            async def run_case():
                async def transfer(index):
                    scope = await store.new_scope_id_async(request)
                    payload = (f"media-{index}-" * 8).encode()
                    uri = await store.put_data_uri_async(scope, data_uri("audio/wav", payload), media_id=fixture_id(data_uri("audio/wav", payload)))
                    value, lease = await store.localize_media_tree_async([uri, uri], request=request)
                    self.assertIs(value[0], value[1])
                    await store.release_scope_async(scope)
                    actual = await call_native(value[0]._scope.read_async,
                        harness.native.NativeCompletionPort, uri=str(value[0]))
                    self.assertEqual(actual, payload)
                    await asyncio.gather(*(lease.release_async() for _ in range(4)))
                with patch("asyncio.to_thread", side_effect=AssertionError("native IO used Python executor")):
                    await asyncio.gather(*(transfer(i) for i in range(32)))
                    self.assertEqual(store.used_bytes, 0)
                    await store.close_async()
            asyncio.run(run_case())
            client.end_request_named("async-media")

    def test_native_release_group_preserves_other_holders_across_multiple_scopes(self):
        import asyncio
        from omni_flow.control_flow import native as control_native
        from omni_flow.data_flow.client.media import MediaBlobStore
        from omni_flow.utils.native_runtime.asyncio import call_native
        cf = control_native()
        with harness.fixture(configure=configure) as (client, _):
            store = MediaBlobStore(memory_manager=adapter(client), capacity_bytes=512)
            request = client.begin_request("group-held-media")
            async def run_case():
                sources = [await store.new_scope_id_async(request) for _ in range(2)]
                uris = [await store.put_data_uri_async(scope, data_uri("audio/wav", payload), media_id=fixture_id(data_uri("audio/wav", payload)))
                        for scope, payload in zip(sources, [b"first", b"second"])]
                values, lease = await store.localize_media_tree_async(uris, request=request)
                kept, kept_lease = await store.localize_media_tree_async(values, request=request)
                self.assertEqual(list(map(str, values)), list(map(str, uris)))
                for scope in sources:
                    await store.release_scope_async(scope)
                coordinator = cf.RequestResourceCoordinator()
                binding = bind_control_release(coordinator)
                key = cf.RequestKey("session", "group-held-media")
                gate = coordinator.start_generation(key)
                service = lease.native_release_service()
                lease.release = lambda: self.fail("release group reentered Python")
                hold = coordinator.acquire_hold(key, lease, native_media=service)
                await asyncio.gather(*(call_native(hold.release_async, cf.NativeCompletionPort) for _ in range(32)))
                await asyncio.wrap_future(gate.terminal_release())
                self.assertEqual(store.used_bytes, 11)
                for value, expected in zip(kept, [b"first", b"second"]):
                    actual = await call_native(value._scope.read_async, harness.native.NativeCompletionPort, uri=str(value))
                    self.assertEqual(actual, expected)
                with self.assertRaises(harness.native.NativeStale):
                    await call_native(values[0]._scope.read_async, harness.native.NativeCompletionPort, uri=str(values[0]))
                await kept_lease.release_async()
                self.assertEqual(store.used_bytes, 0)
                coordinator.close()
                await binding.close()
                await store.close_async()
            asyncio.run(run_case())
            client.end_request_named("group-held-media")

    def test_alias_admission_races_source_release_without_dangling_storage(self):
        from omni_flow.data_flow.client.media import MediaBlobStore, read_media_bytes
        with harness.fixture(configure=configure) as (client, config):
            source_client = harness.native.Client(config["socket"])
            source = MediaBlobStore(memory_manager=adapter(source_client), capacity_bytes=512)
            target = MediaBlobStore(memory_manager=adapter(client), capacity_bytes=512)
            source_request = source_client.begin_request("race-source")
            request = client.begin_request("race-consumer")
            for iteration in range(32):
                scope = source.new_scope_id(source_request)
                data = f"race-{iteration}".encode()
                uri = source.put_data_uri(scope, data_uri("audio/wav", data), media_id=fixture_id(data_uri("audio/wav", data)))
                barrier = threading.Barrier(2)
                result, errors = [], []
                def localize():
                    barrier.wait()
                    try:
                        result.append(target.localize_media_tree(uri, request=request))
                    except (harness.native.NativeStale, harness.native.NativeNotFound) as error:
                        errors.append(error)
                worker = threading.Thread(target=localize)
                worker.start()
                barrier.wait()
                scope.release()
                worker.join(10)
                self.assertFalse(worker.is_alive())
                self.assertEqual(len(result) + len(errors), 1)
                if result:
                    value, lease = result[0]
                    self.assertEqual(read_media_bytes(value), data)
                    lease.release()
                self.assertEqual(target.used_bytes, 0)
            source_client.end_request_named("race-source")
            client.end_request_named("race-consumer")
            source.close()
            target.close()
            source_client.close()

    def test_common_pool_capacity_is_distinct_from_blob_business_quota(self):
        from omni_flow.data_flow.client.media import MediaBlobStore
        with harness.fixture(configure=configure) as (client, _):
            store = MediaBlobStore(memory_manager=adapter(client), capacity_bytes=4096)
            request = client.begin_request("media-capacity")
            scope = store.new_scope_id(request)
            store.put_data_uri(scope, data_uri("video/mp4", bytes(512)), media_id=fixture_id(data_uri("video/mp4", bytes(512))))
            self.assertEqual(store.used_bytes, 512)
            with self.assertRaises(MemoryError):
                store.put_data_uri(scope, data_uri("audio/wav", b"x"), media_id=fixture_id(data_uri("audio/wav", b"x")))
            self.assertEqual(store.used_bytes, 512)
            scope.release()
            self.assertEqual(store.used_bytes, 0)
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            replacement = store.new_scope_id(request)
            store.put_data_uri(replacement, data_uri("video/mp4", bytes(512)), media_id=fixture_id(data_uri("video/mp4", bytes(512))))
            replacement.release()
            client.end_request_named("media-capacity")
            store.close()

    def test_parent_cancel_cleans_media_without_retiring_other_scope(self):
        from omni_flow.data_flow.client.media import MediaBlobStore, read_media_bytes
        with harness.fixture(configure=configure) as (client, config):
            store = MediaBlobStore(memory_manager=adapter(client), capacity_bytes=512)
            request = client.begin_request("media-cancel")
            scope = store.new_scope_id(request)
            uri = store.put_data_uri(scope, data_uri("audio/wav", b"cancel"), media_id=fixture_id(data_uri("audio/wav", b"cancel")))
            localized, lease = store.localize_media_tree(uri, request=request)
            client.cancel_named_request("media-cancel")
            with self.assertRaises(harness.native.NativeCancelled):
                read_media_bytes(localized)
            lease.release()
            scope.release()
            self.assertEqual(store.used_bytes, 0)
            client.end_request_named("media-cancel", cancel=True)
            next_request = client.begin_request("media-next")
            next_scope = store.new_scope_id(next_request)
            store.put_data_uri(next_scope, data_uri("audio/wav", b"reusable"), media_id=fixture_id(data_uri("audio/wav", b"reusable")))
            next_scope.release()
            client.end_request_named("media-next")
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            store.close()

    def test_source_owner_eof_preserves_consumer_alias(self):
        from omni_flow.data_flow.client.media import MediaBlobStore, read_media_bytes
        with harness.fixture(configure=configure) as (client, config):
            source_client = harness.native.Client(config["socket"])
            source = MediaBlobStore(memory_manager=adapter(source_client), capacity_bytes=512)
            target = MediaBlobStore(memory_manager=adapter(client), capacity_bytes=512)
            source_scope = source.new_scope_id(source_client.begin_request("eof-source"))
            request = client.begin_request("eof-consumer")
            uri = source.put_data_uri(source_scope, data_uri("audio/wav", b"owner-eof"), media_id=fixture_id(data_uri("audio/wav", b"owner-eof")))
            localized, lease = target.localize_media_tree(uri, request=request)
            source_client.close()
            self.assertEqual(read_media_bytes(localized), b"owner-eof")
            lease.release()
            client.end_request_named("eof-consumer")
            target.close()

    def test_actual_image_and_audio_decoders_keep_native_scope(self):
        from PIL import Image
        from omni_flow.compute_flow.encoder.vision_encoder.image_io import load_image
        from omni_flow.compute_flow.encoder.audio_encoder.audio_io import load_audio
        from omni_flow.data_flow.client.media import MediaBlobStore
        image = io.BytesIO()
        Image.new("RGB", (7, 5), (10, 20, 30)).save(image, format="PNG")
        audio = io.BytesIO()
        with wave.open(audio, "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(16000)
            writer.writeframes(b"\x00\x00" * 16)
        with harness.fixture(configure=configure) as (client, _):
            store = MediaBlobStore(memory_manager=adapter(client), capacity_bytes=512)
            request = client.begin_request("media-codecs", "codec-session")
            scope = store.new_scope_id(request)
            tree = store.stage_tree(scope, {"image": {"url": data_uri("image/png", image.getvalue()), "id": "image-fixture"},
                "audio": {"url": data_uri("audio/wav", audio.getvalue()), "id": "audio-fixture"}})
            localized, lease = store.localize_media_tree(tree, request=request)
            scope.release()
            import asyncio
            decoded = asyncio.run(store.materialize_encoder_payload_async(
                localized, request="media-codecs", session_id="codec-session"))
            self.assertEqual(load_image(decoded["image"]).size, (7, 5))
            self.assertEqual(load_image(decoded["image"]).getpixel((0, 0)), (10, 20, 30))
            self.assertEqual(load_audio(decoded["audio"]).shape, (16,))
            with self.assertRaisesRegex(ValueError, "native request materialization"):
                load_audio(localized["audio"])
            with self.assertRaisesRegex(ValueError, "native request materialization"):
                load_image(localized["image"])
            lease.release()
            client.end_request_named("media-codecs", "codec-session")
            store.close()

    def test_remote_cross_mm_content_and_source_release(self):
        if not tcp:
            self.skipTest("TCP gate not requested")
        from omni_flow.data_flow.client.media import MediaBlobStore, MediaBlobRef, read_media_bytes
        library = os.environ.get("OMNI_FLOW_V2_TRANSFER_LIBRARY")
        if not library or not Path(library).is_file():
            self.fail("--tcp requires OMNI_FLOW_V2_TRANSFER_LIBRARY pointing to the built transfer engine")
        host = os.environ.get("OMNI_FLOW_V2_TRANSFER_HOST") or socket.gethostbyname(socket.gethostname())
        def port():
            with socket.socket() as probe:
                probe.bind((host, 0))
                return probe.getsockname()[1]
        secret = "DFV2_MEDIA_REMOTE_TEST_SECRET"
        previous = os.environ.get(secret)
        os.environ[secret] = "media-remote-test-credential-00000000000000000000"
        def setup(config):
            configure(config)
            config["endpoint"] = f"{host}:{port()}"
            config["namespace"] = "media-remote-test"
            config["transport"] = dict(kind="mooncake", library=library, host=host,
                port=port(), protocol="tcp", timeout_ms=5000)
            config["remote"] = dict(bind=config["endpoint"], namespace=config["namespace"],
                token_env=secret, allowed_peers=[host], max_connections=16, handshake_ms=5000)
        try:
            with harness.fixture(configure=setup) as (source_client, _), harness.fixture(configure=setup) as (target_client, _):
                source = MediaBlobStore(memory_manager=adapter(source_client), capacity_bytes=256)
                target = MediaBlobStore(memory_manager=adapter(target_client), capacity_bytes=256)
                source_request = source_client.begin_request("remote-media-source")
                target_request = target_client.begin_request("remote-media-target", "remote-session")
                scope = source.new_scope_id(source_request)
                payload = bytes(range(137))
                uri = source.put_data_uri(scope, data_uri("video/mp4", payload), media_id=fixture_id(data_uri("video/mp4", payload)))
                import asyncio
                # A live holder from another store/MM must take the ordinary
                # import path and release only its temporary local alias.
                self.assertEqual(asyncio.run(target.materialize_encoder_payload_async(
                    uri, request="remote-media-target", session_id="remote-session")), payload)
                self.assertEqual(target.used_bytes, 0)
                self.assertEqual(read_media_bytes(uri), payload)
                tree, lease = target.localize_media_tree([uri, uri], request=target_request)
                self.assertIs(tree[0], tree[1])
                self.assertEqual(MediaBlobRef.from_uri(uri).content_identity, MediaBlobRef.from_uri(tree[0]).content_identity)
                self.assertEqual(read_media_bytes(tree[0]), payload)
                source.release_scope(scope)
                source_client.end_request_named("remote-media-source")
                source.close()
                self.assertEqual(read_media_bytes(tree[0]), payload)
                self.assertEqual(asyncio.run(target.materialize_encoder_payload_async(
                    tree[0], request="remote-media-target", session_id="remote-session")), payload)
                self.assertEqual(target.used_bytes, len(payload))
                lease.release()
                self.assertEqual(target.used_bytes, 0)
                self.assertEqual(harness.call(target_client, "health")["tmp_used_bytes"], 0)
                target_client.end_request_named("remote-media-target", "remote-session")
                target.close()
        finally:
            if previous is None:
                os.environ.pop(secret, None)
            else:
                os.environ[secret] = previous

    def test_entry_media_hash_uses_content_and_preprocessing_not_request_binding(self):
        from omni_flow.compute_flow.llm.request_preparation import RequestParsingMixin
        from omni_flow.data_flow.client.media import MediaBlobStore
        import json
        parser = RequestParsingMixin()
        def frame(payload, kind, extra="{}", diffusion="{}"):
            return parser._assemble_run_frame(
                session_id="s", req_id="r", idx=0, is_last=True, modality=kind,
                run_start=0, run_end=1, run_token_ids=[99], payload=payload,
                sampling_params="{}", input_extra_infos=extra, diffusion_params=diffusion,
                max_new_tokens=1, request={})["hash_id"]
        with harness.fixture(configure=configure) as (client, _):
            resource = adapter(client)
            store = MediaBlobStore(memory_manager=resource, capacity_bytes=128)
            hashes = {}
            for index in range(2):
                request = client.begin_request(f"content-hash-{index}")
                scope = store.new_scope_id(request)
                for kind, mime in (("image", "image/png"), ("audio", "audio/wav"), ("video", "video/mp4")):
                    uri = store.put_data_uri(scope, data_uri(mime, b"same-bytes"), media_id=fixture_id(data_uri(mime, b"same-bytes")))
                    different = store.put_data_uri(scope, data_uri(mime, b"different-bytes"), media_id=fixture_id(data_uri(mime, b"different-bytes")))
                    value = frame(uri, kind)
                    if index: self.assertEqual(value, hashes[kind])
                    hashes[kind] = value
                    self.assertNotEqual(value, frame(different, kind))
                    self.assertNotEqual(value, frame(uri, kind, '{"fps":2}'))
                    self.assertNotEqual(value, frame(uri, kind, diffusion='{"height":128}'))
                    self.assertEqual(frame(uri, kind, '{"fps":2,"detail":"high"}'),
                                     frame(uri, kind, '{"detail":"high","fps":2}'))
                    self.assertNotEqual(frame([uri, different], kind), frame([different, uri], kind))
                store.release_scope(scope)
                client.end_request_named(f"content-hash-{index}")
            self.assertEqual(len(set(hashes.values())), 3)
            store.close()
            resource.close_resources()

    def test_stage_tree_content_identity_and_source_release_safe_alias(self):
        from omni_flow.data_flow.client.media import MediaBlobStore, MediaBlobRef, LocalizedMediaUri, read_media_bytes, media_metadata
        with harness.fixture(configure=configure) as (client, config):
            consumer_client = harness.native.Client(config["socket"])
            source = MediaBlobStore(memory_manager=adapter(client), capacity_bytes=128)
            consumer = MediaBlobStore(memory_manager=adapter(consumer_client), capacity_bytes=128)
            request = client.begin_request("media-source")
            target = consumer_client.begin_request("media-consumer")
            scope = source.new_scope_id(request)
            tree = source.stage_tree(scope, {"messages": [{"video_url": {"url": data_uri("video/mp4", b"video"), "id": fixture_id(b"video"), "detail": "high"}, "fps": 2}], "plain": "text"})
            uri = tree["messages"][0]["video_url"]["url"]
            original = MediaBlobRef.from_uri(uri)
            self.assertEqual(original.media_id, fixture_id(b"video"))
            self.assertEqual(tree["messages"][0]["fps"], 2)
            self.assertEqual(tree["plain"], "text")
            physical = harness.call(client, "health")["tmp_used_bytes"]
            localized, lease = consumer.localize_media_tree({"media": uri, "again": [uri]}, request=target)
            value = localized["media"]
            self.assertIsInstance(value, LocalizedMediaUri)
            self.assertIs(value, localized["again"][0])
            imported = MediaBlobRef.from_uri(value)
            self.assertEqual(original.source["allocation"], imported.source["allocation"])
            self.assertNotEqual(original.source["binding"], imported.source["binding"])
            self.assertEqual(original.content_identity, imported.content_identity)
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], physical)
            self.assertEqual(source.used_bytes, 5)
            self.assertEqual(consumer.used_bytes, 5)  # Business limits, not another physical charge.
            source.release_scope(scope)
            client.end_request_named("media-source")
            source.close()
            self.assertEqual(read_media_bytes(value), b"video")
            self.assertEqual(media_metadata(value)["mime_type"], "video/mp4")
            errors = []
            def release():
                try:
                    lease.release()
                except BaseException as error:
                    errors.append(error)
            threads = [threading.Thread(target=release) for _ in range(16)]
            for thread in threads: thread.start()
            for thread in threads: thread.join(5)
            self.assertFalse(errors)
            self.assertEqual(consumer.used_bytes, 0)
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            with self.assertRaises(harness.native.NativeStale):
                read_media_bytes(value)
            consumer_client.end_request_named("media-consumer")
            consumer.close()
            consumer_client.close()

    def test_source_retired_between_layout_and_alias_has_no_phantom_ack(self):
        from omni_flow.data_flow.client.media import MediaBlobStore
        with harness.fixture(configure=configure) as (source_client, config):
            source_request = source_client.begin_request("source-race")
            source_store = MediaBlobStore(memory_manager=adapter(source_client), capacity_bytes=512)
            source = source_store.new_scope_id(source_request)
            uri = source.put("audio", "audio/wav", b"original", media_id=fixture_id(b"original"))
            retired = []
            def intercept(message):
                if message.get("method") == "tmp" and message.get("request", {}).get("operation") == "alias_tensors":
                    source.release()
                    retired.append(True)
            with harness.rpc_barrier_proxy(config["socket"], intercept) as socket_path:
                target_client = harness.native.Client(socket_path)
                request = target_client.begin_request("consumer-race")
                store = MediaBlobStore(memory_manager=adapter(target_client), capacity_bytes=512)
                try:
                    with self.assertRaises(harness.native.NativeNotFound):
                        store.localize_media_tree(uri, request=request)
                    self.assertEqual(retired, [True])
                    self.assertEqual(store.used_bytes, 0)
                    store.close()
                    target_client.end_request_named("consumer-race")
                finally:
                    target_client.close()
            source_store.close()
            source_client.end_request_named("source-race")

    def test_quota_failure_business_ids_empty_bytes_and_failed_tree_rollback(self):
        from omni_flow.data_flow.client.media import MediaBlobStore, MediaBlobRef, LocalizedMediaUri, read_media_bytes
        with harness.fixture(configure=configure) as (client, _):
            request = client.begin_request("media")
            resources = adapter(client)
            limited = MediaBlobStore(memory_manager=resources, capacity_bytes=4)
            scope = limited.new_scope_id(request)
            with self.assertRaises(MemoryError):
                limited.put_data_uri(scope, data_uri("video/mp4", b"12345"), media_id=fixture_id(data_uri("video/mp4", b"12345")))
            self.assertEqual(limited.used_bytes, 0)
            scope.release()
            limited.close()
            store = MediaBlobStore(memory_manager=resources, capacity_bytes=128)
            scope = store.new_scope_id(request)
            uri = store.put_data_uri(scope, data_uri("video/mp4", b"video"), media_id=fixture_id(data_uri("video/mp4", b"video")))
            empty = store.put_data_uri(scope, data_uri("audio/wav", b""), media_id=fixture_id(data_uri("audio/wav", b"")))
            self.assertEqual(read_media_bytes(LocalizedMediaUri(empty, scope)), b"")
            bad = replace(MediaBlobRef.from_uri(uri), media_id="changed-business-id").to_uri()
            # The business ID is opaque metadata, not a checksum claim.
            self.assertEqual(read_media_bytes(LocalizedMediaUri(bad, scope)), b"video")
            before = store.used_bytes
            original = MediaBlobRef.from_uri(uri)
            with self.assertRaises(ValueError):
                replace(original, byte_length=original.byte_length + 1).to_uri()
            wrong_source = dict(original.source)
            wrong_source["allocation"] = dict(original.source["allocation"], generation=original.source["allocation"]["generation"] + 1)
            forged = replace(original, source=wrong_source).to_uri()
            with self.assertRaises(harness.native.NativeStale):
                store.localize_media_tree(forged, request=request)
            self.assertEqual(store.used_bytes, before)
            with self.assertRaises(harness.native.NativeStale):
                store.localize_media_tree([uri, forged], request=request)
            self.assertEqual(store.used_bytes, before)
            with self.assertRaises(ValueError):
                store.stage_tree(scope, [uri])
            with self.assertRaises(ValueError):
                store.new_scope_id("unadmitted")
            scope.release()
            self.assertEqual(store.used_bytes, 0)
            client.end_request_named("media")
            store.close()

    def test_non_media_passthrough_nested_dataclass_and_decoder_file_lifetime(self):
        from omni_flow.data_flow.client.media import MediaBlobStore, read_media_bytes, materialize_media_file, contains_media_uri
        with harness.fixture(configure=configure) as (client, _):
            request = client.begin_request("media-decode")
            store = MediaBlobStore(memory_manager=adapter(client), capacity_bytes=512)
            scope = store.new_scope_id(request)
            values = ["/a/file.png", "file:///a/file.png", "https://example.test/x", "abcd", "data:text/plain;base64,aA==", "data:image/png,not-base64"]
            self.assertEqual(store.stage_tree(scope, values), values)
            self.assertEqual(store.used_bytes, 0)
            uri = store.put_data_uri(scope, data_uri("audio/wav", b"audio"), media_id=fixture_id(data_uri("audio/wav", b"audio")))
            @dataclass
            class Inputs:
                media: str
                untouched: int = 17
            value, lease = store.localize_media_tree((Inputs(uri), [uri]), request=request)
            self.assertIsInstance(value, tuple)
            self.assertEqual(value[0].untouched, 17)
            self.assertTrue(contains_media_uri(value))
            self.assertIs(value[0].media, value[1][0])
            self.assertEqual(read_media_bytes(value[0].media), b"audio")
            with materialize_media_file(value[0].media) as filename:
                self.assertTrue(filename.endswith(".wav"))
                self.assertEqual(Path(filename).read_bytes(), b"audio")
            self.assertFalse(Path(filename).exists())
            lease.release()
            scope.release()
            client.end_request_named("media-decode")
            store.close()

    def test_native_tree_conversion_failure_and_cancel_release_undelivered_holders(self):
        import asyncio
        from omni_flow.data_flow.client.media import MediaBlobStore, LocalizedMediaUri
        with harness.fixture(configure=configure) as (client, _):
            store = MediaBlobStore(memory_manager=adapter(client), capacity_bytes=512)
            request = client.begin_request("tree-conversion")
            scope = store.new_scope_id(request)
            uri = store.put_data_uri(scope, data_uri("audio/wav", b"conversion"), media_id=fixture_id(data_uri("audio/wav", b"conversion")))
            owner = threading.get_ident()
            @dataclass
            class Reject:
                value: object
                def __post_init__(self):
                    if isinstance(self.value, LocalizedMediaUri):
                        self_test.assertEqual(threading.get_ident(), owner)
                        raise ValueError("constructor rejected localized value")
            self_test = self
            payload = Reject(str(uri))
            before = store.used_bytes
            with self.assertRaisesRegex(ValueError, "constructor rejected"):
                store.localize_media_tree(payload, request=request)
            self.assertEqual(store.used_bytes, before)
            async def check():
                with self.assertRaisesRegex(ValueError, "constructor rejected"):
                    await store.localize_media_tree_async(payload, request=request)
                self.assertEqual(store.used_bytes, before)
                observer = None
                @dataclass
                class Cancel:
                    value: object
                    def __post_init__(self):
                        if isinstance(self.value, LocalizedMediaUri):
                            asyncio.get_running_loop().call_soon(observer.cancel)
                observer = asyncio.create_task(store.localize_media_tree_async(
                    Cancel(str(uri)), request=request))
                with self.assertRaises(asyncio.CancelledError):
                    await observer
                self.assertEqual(store.used_bytes, before)
            asyncio.run(check())
            scope.release()
            self.assertEqual(store.used_bytes, 0)
            store.close()
            client.end_request_named("tree-conversion")

    def test_native_tree_batch_preserves_containers_identity_and_dataclass_staging(self):
        import asyncio
        from collections import UserDict
        from omni_flow.data_flow.client.media import MediaBlobStore, read_media_bytes, contains_media_uri
        @dataclass
        class Input:
            values: object
        def configure_batch(config):
            configure(config)
            for pool in config["pools"]:
                if pool["name"] == "cpu":
                    pool["slots"] = 128
        with harness.fixture(configure=configure_batch) as (client, _):
            store = MediaBlobStore(memory_manager=adapter(client), capacity_bytes=4096)
            request = client.begin_request("tree-batch")
            scope = store.new_scope_id(request)
            async def check():
                values = [{"url": data_uri("audio/wav", bytes([i])), "id": fixture_id(bytes([i]))} for i in range(32)]
                staged = await store.stage_tree_async(scope, Input(UserDict(items=tuple(values))))
                self.assertIsInstance(staged, Input)
                self.assertIsInstance(staged.values, dict)
                self.assertIsInstance(staged.values["items"], list)
                opaque = object()
                tree = (staged, staged, opaque)
                self.assertTrue(contains_media_uri(tree))
                localized, lease = await store.localize_media_tree_async(tree, request=request)
                self.assertIsInstance(localized, tuple)
                self.assertIs(localized[2], opaque)
                for i in range(32):
                    first = localized[0].values["items"][i]["url"]
                    self.assertIs(first, localized[1].values["items"][i]["url"])
                    self.assertEqual(read_media_bytes(first), bytes([i]))
                await lease.release_async()
            asyncio.run(check())
            scope.release()
            self.assertEqual(store.used_bytes, 0)
            store.close()
            client.end_request_named("tree-batch")

    def test_multi_input_import_batches_rpc_and_preserves_order(self):
        import asyncio
        from collections import Counter
        from omni_flow.data_flow.client.media import MediaBlobStore, read_media_bytes
        calls = Counter()
        armed = False
        def intercept(message):
            if armed and message.get("method") == "tmp":
                body = message["request"]
                calls[body["operation"]] += 1
        def config(value):
            configure(value)
            value["tmp"]["max_outputs_per_owner"] = 256
            for pool in value["pools"]:
                if pool["name"] == "cpu": pool["slots"] = 128
        with harness.fixture(configure=config) as (_, config_value):
            with harness.rpc_barrier_proxy(config_value["socket"], intercept) as path:
                client = harness.native.Client(path)
                request = client.begin_request("batch-media")
                store = MediaBlobStore(memory_manager=adapter(client), capacity_bytes=8192)
                scope = store.new_scope_id(request)
                uris = [str(scope.put("audio", "audio/wav", bytes([i]), media_id=fixture_id(bytes([i])))) for i in range(65)]
                async def run():
                    nonlocal armed
                    armed = True
                    tree, lease = await store.localize_media_tree_async(uris[:8], request=request)
                    armed = False
                    self.assertEqual(calls["read_tensors"], 2)
                    self.assertEqual(calls["alias_tensors"], 1)
                    self.assertEqual(calls["borrow_tensors"], 0)
                    self.assertEqual(calls["read_tensor"], 0)
                    self.assertEqual([read_media_bytes(v) for v in tree], [bytes([i]) for i in range(8)])
                    await lease.release_async()
                    # Cross the bounded batch limit and preserve caller order.
                    tree, lease = await store.localize_media_tree_async(list(reversed(uris)), request=request)
                    self.assertEqual([read_media_bytes(v) for v in tree], [bytes([i]) for i in reversed(range(65))])
                    await lease.release_async()
                asyncio.run(run())
                self.assertEqual(store.used_bytes, 65)
                scope.release()
                self.assertEqual(store.used_bytes, 0)
                store.close()
                client.end_request_named("batch-media")
                client.close()

    def test_same_scope_independent_io_progresses_and_release_drains(self):
        for kind in ("put", "import", "read"):
            with self.subTest(kind=kind):
                self._assert_scope_io_drain(kind)

    def _assert_scope_io_drain(self, kind):
        from omni_flow.data_flow.client.media import MediaBlobStore
        blocked, second, allow = threading.Event(), threading.Event(), threading.Event()
        finished, released = threading.Event(), threading.Event()
        errors = []
        submits = 0
        armed = False
        target_operation = {"put": "submit_tensor", "import": "alias_tensors", "read": "borrow_tensors"}[kind]
        def intercept(message):
            nonlocal submits
            if armed and message.get("method") == "tmp" and message.get("request", {}).get("operation") == target_operation:
                submits += 1
                if submits == 1:
                    blocked.set()
                    if not allow.wait(10):
                        raise AssertionError("test did not unblock first media IO")
                else:
                    second.set()
        with harness.fixture(configure=configure) as (_, config):
            with harness.rpc_barrier_proxy(config["socket"], intercept) as socket_path:
                client = harness.native.Client(socket_path)
                request = client.begin_request("scope-io-drain")
                store = MediaBlobStore(memory_manager=adapter(client), capacity_bytes=512)
                scope = store.new_scope_id(request)
                producer = store.new_scope_id(request) if kind == "import" else scope
                values = [b"first", b"second"]
                uris = [producer.put("audio", "audio/wav", value, media_id=fixture_id(value)) for value in values] if kind != "put" else []
                armed = True
                def put(index, done=None):
                    try:
                        if kind == "put": scope.put("audio", "audio/wav", values[index], media_id=fixture_id(values[index]))
                        elif kind == "import": scope.import_uri(uris[index])
                        else: self.assertEqual(scope.read(uris[index]), values[index])
                    except BaseException as error:
                        errors.append(error)
                    finally:
                        if done is not None: done.set()
                def release():
                    try: scope.release()
                    except BaseException as error: errors.append(error)
                    finally: released.set()
                first = threading.Thread(target=put, args=(0,))
                other = threading.Thread(target=put, args=(1, finished))
                closer = threading.Thread(target=release)
                first.start()
                try:
                    self.assertTrue(blocked.wait(3), "first IO did not reach the proxy")
                    other.start()
                    self.assertTrue(second.wait(3), "independent IO serialized behind scope lock")
                    self.assertTrue(finished.wait(3), "second IO did not finish independently")
                    closer.start()
                    self.assertFalse(released.wait(0.05), "release overtook accepted physical IO")
                finally:
                    allow.set()
                    for thread in (first, other, closer):
                        if thread.ident is not None: thread.join(10)
                self.assertFalse(first.is_alive() or other.is_alive() or closer.is_alive())
                self.assertEqual(errors, [])
                scope.release()
                if producer is not scope: producer.release()
                self.assertEqual(store.used_bytes, 0)
                self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
                store.close()
                client.end_request_named("scope-io-drain")
                client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--daemon", type=Path, required=True)
    parser.add_argument("--tcp", action="store_true", help="Require real cross-MM TCP transfer-engine media gate")
    args = parser.parse_args()
    if os.environ.get("OMNI_FLOW_TEST_NATIVE_LIBRARY"):
        import importlib.util
        import omni_flow.control_flow as control
        spec = importlib.util.spec_from_file_location("omni_flow.control_flow._native", os.environ["OMNI_FLOW_TEST_NATIVE_LIBRARY"])
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        control._native = module
    harness.native = harness.load_extension(args.library.resolve(strict=True))
    harness.daemon_binary = args.daemon.resolve(strict=True)
    tcp = args.tcp
    unittest.main(argv=[__file__], verbosity=2)
