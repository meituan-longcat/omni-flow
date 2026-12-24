"""Inbound URI adaptation over the real BlobStore and original Host scope."""
import asyncio
import json
import os
from pathlib import Path
import unittest

import test_native_client as harness
from test_native_grants import configure
from test_native_resources import adapter
from test_native_media import data_uri


class NativeInboundMediaTest(unittest.TestCase):
    def test_wire_media_import_keeps_original_scope_after_producer_release(self):
        from omni_flow.control_flow import native
        from omni_flow.control_flow.sdk.protocol import event_from_wire
        from omni_flow.data_flow.client.media import MediaBlobStore, LocalizedMediaUri, read_media_bytes
        from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, call_native
        # The Host harness has no manager facade. Explicitly export its actual
        # original native store, never a fixture localize/release implementation.
        class Store(MediaBlobStore):
            def native_scope_service(self):
                return self._native.scope_service()
        with harness.fixture(configure=configure) as (client, _):
            resource = adapter(client)
            store = Store(memory_manager=resource, capacity_bytes=4096)
            producer = client.begin_request("inbound-source", "source-session")
            client.begin_request("inbound-target", "target-session")
            source = store.new_scope_id(producer)
            uri = store.put_data_uri(source, data_uri("image/png", b"actual-host-media"), media_id="actual-media")
            boundary = native().PayloadBoundary()
            boundary.configure_media(store)
            key = native().RequestKey("target-session", "inbound-target")
            # Runtime localization must not call the legacy Python IO hooks.
            def forbidden(*args, **kwargs):
                raise AssertionError("Python localization was invoked")
            store.localize_media_tree = forbidden
            store.localize_media_tree_async = forbidden
            root = Path(os.environ["OMNI_FLOW_SOURCE_DIR"])
            event = json.loads((root / "omni_flow/control_flow/tests/fixtures/protocol.json").read_text())["events"][0]
            event["request"] = dict(session_id="target-session", gc_id="inbound-target")
            event["payload"] = {"x": {"nested": [str(uri), str(uri)], "plain": 4}}
            carrier = native().protocol_reducer_event(event_from_wire(event))
            async def scenario():
                loop = asyncio.get_running_loop()
                binding = CallbackDispatcher(loop, native().NativeDispatchPort, native().NativeCompletionPort)
                drains = []
                def drain():
                    drains.append(1)
                    binding.port.drain()
                loop.add_reader(binding.port.fileno(), drain)
                try:
                    result = await call_native(boundary.materialize_async, native().NativeCompletionPort,
                        event=carrier, devices={}, dispatcher=binding.port)
                    # No Python URI decode/tree/localize callback for wire JSON.
                    self.assertEqual(drains, [])
                    return result
                finally:
                    await binding.close()
            try:
                result = asyncio.run(scenario())
                snapshot = boundary.inbound_snapshot()[0]
                self.assertEqual(len(snapshot), 1)
                lease = snapshot[0][1][0]
                self.assertIsNotNone(lease.scope)
                self.assertEqual(len(lease.localized_uris), 1)
                store.release_scope(source)
                source = None
                client.end_request_named("inbound-source", "source-session")
                values = boundary.decode(key, result.encoded()["payload"])["x"]["nested"]
                self.assertTrue(all(isinstance(value, LocalizedMediaUri) for value in values))
                self.assertIs(values[0], values[1])
                self.assertEqual([read_media_bytes(value) for value in values], [b"actual-host-media"] * 2)
                # Snapshot/set is a view of the SAME receipt, not a new holder.
                boundary.set_media_leases(key, snapshot[0][1])
                boundary.release_inbound_media(key)
                boundary.release_inbound_media(key)
                self.assertEqual(boundary.inbound_snapshot()[0], [])
                self.assertEqual(store.used_bytes, 0)
                with self.assertRaises(Exception):
                    read_media_bytes(values[0])
            finally:
                boundary.release_inbound_media(key)
                if source is not None:
                    store.release_scope(source)
                    client.end_request_named("inbound-source", "source-session")
                store.close()
                resource.close_resources()
                client.end_request_named("inbound-target", "target-session")

    def test_custom_python_localization_requires_explicit_native_capability(self):
        from omni_flow.control_flow import native
        from omni_flow.data_flow.client.media import MediaBlobStore
        class Store(MediaBlobStore):
            def native_scope_service(self):
                return self._native.scope_service()
            def localize_media_tree(self, *args, **kwargs):
                raise AssertionError("must be rejected at startup")
        with harness.fixture(configure=configure) as (client, _):
            resource = adapter(client)
            store = Store(memory_manager=resource, capacity_bytes=128)
            try:
                with self.assertRaisesRegex(TypeError, "explicit native_inbound_service"):
                    native().PayloadBoundary().configure_media(store)
                self.assertEqual(store.used_bytes, 0)
            finally:
                store.close()
                resource.close_resources()

    def test_partial_import_frame_failure_retains_and_drains_original_host_scope(self):
        from omni_flow.control_flow import native
        from omni_flow.control_flow.sdk.protocol import event_from_wire
        from omni_flow.data_flow.client.media import MediaBlobStore
        class Store(MediaBlobStore):
            def native_scope_service(self):
                return self._native.scope_service()
        def capacity(config):
            configure(config)
            config["pools"][0]["slots"] = 256
            config["tmp"]["max_cache_entries"] = 512
        with harness.fixture(configure=capacity) as (client, _):
            resource = adapter(client)
            store = Store(memory_manager=resource, capacity_bytes=8192)
            producer = client.begin_request("partial-source", "source-session")
            client.begin_request("partial-target", "target-session")
            source = store.new_scope_id(producer)
            uris = [str(store.put_data_uri(source, data_uri("image/png", bytes([i])), media_id=f"part:{i}"))
                    for i in range(64)]
            boundary = native().PayloadBoundary()
            boundary.configure_media(store)
            key = native().RequestKey("target-session", "partial-target")
            event = json.loads((Path(os.environ["OMNI_FLOW_SOURCE_DIR"]) /
                "omni_flow/control_flow/tests/fixtures/protocol.json").read_text())["events"][0]
            event["request"] = dict(session_id="target-session", gc_id="partial-target")
            event["payload"] = {"x": uris + ["omniflow-media://v2/malformed-after-first-frame"]}
            try:
                with self.assertRaises(Exception):
                    boundary.materialize_inline(native().protocol_reducer_event(event_from_wire(event)), {})
                leases = boundary.inbound_snapshot()[0][0][1]
                self.assertEqual(len(leases), 1)
                self.assertEqual(len(leases[0].localized_uris), 64)
                self.assertEqual(store.used_bytes, 128)
                store.release_scope(source)
                source = None
                client.end_request_named("partial-source", "source-session")
                self.assertEqual(store.used_bytes, 64)
                boundary.release_inbound_media(key)
                self.assertEqual(store.used_bytes, 0)
                self.assertEqual(boundary.inbound_snapshot()[0], [])
            finally:
                boundary.release_inbound_media(key)
                if source is not None:
                    store.release_scope(source)
                    client.end_request_named("partial-source", "source-session")
                store.close()
                resource.close_resources()
                client.end_request_named("partial-target", "target-session")

    def test_mixed_wire_tensor_and_opaque_media_preserve_original_objects(self):
        import gc
        from omni_flow.control_flow import native
        from omni_flow.control_flow.sdk.protocol import event_from_wire
        from omni_flow.data_flow.client.media import MediaBlobStore, LocalizedMediaUri, read_media_bytes
        from omni_flow.data_flow.client.types import AllocationInfo
        class Store(MediaBlobStore):
            def native_scope_service(self):
                return self._native.scope_service()
        with harness.fixture(configure=configure) as (client, _):
            resource = adapter(client)
            store = Store(memory_manager=resource, capacity_bytes=4096)
            producer = client.begin_request("mixed-source", "source-session")
            target = client.begin_request("mixed-target", "target-session")
            source = store.new_scope_id(producer)
            uri = str(store.put_data_uri(source, data_uri("audio/wav", b"mixed"), media_id="mixed-media"))
            key = native().RequestKey("target-session", "mixed-target")
            event = json.loads((Path(os.environ["OMNI_FLOW_SOURCE_DIR"]) /
                "omni_flow/control_flow/tests/fixtures/protocol.json").read_text())["events"][0]
            event["request"] = dict(session_id="target-session", gc_id="mixed-target")
            boundaries = []
            try:
                boundary = native().PayloadBoundary()
                boundaries.append(boundary)
                boundary.configure_media(store)
                boundary.configure_memory(resource)
                event["payload"] = boundary.encode(key, {"x": [AllocationInfo([2], "torch.int64", "cpu", value=[5, 9])], "media": uri})
                wire = boundary.adapt_outbound(event)
                result = boundary.materialize_inline(native().protocol_reducer_event(event_from_wire(wire)), {})
                values = boundary.decode(key, result.encoded()["payload"])
                self.assertIsInstance(values["media"], LocalizedMediaUri)
                self.assertEqual(read_media_bytes(values["media"]), b"mixed")
                actual = asyncio.run(resource.get_real_tensor_async({"x": values["x"]}))["x"]
                self.assertEqual(actual.tolist(), [5, 9])
                del actual, values
                gc.collect()
                # Local opaque container conversion preserves its non-media
                # object while imports/read/release remain native.
                opaque = object()
                other = native().PayloadBoundary()
                boundaries.append(other)
                other.configure_media(store)
                event["payload"] = other.encode(key, {"x": (opaque, uri)})
                result = other.materialize_inline(native().protocol_reducer_event(event_from_wire(event)), {})
                pair = other.decode(key, result.encoded()["payload"])["x"]
                self.assertIsInstance(pair, tuple)
                self.assertIs(pair[0], opaque)
                self.assertIsInstance(pair[1], LocalizedMediaUri)
                self.assertEqual(read_media_bytes(pair[1]), b"mixed")
            finally:
                for boundary in boundaries:
                    boundary.release_inbound_media(key)
                    boundary.release(key)
                store.release_scope(source)
                store.close()
                resource.close_resources()
                client.end_request_named("mixed-source", "source-session")
                client.end_request_named("mixed-target", "target-session")
