"""Real history-free allocation, before-forward authority and publication."""
from omni_flow.compute_flow.utils.kv_resource_projection import KvResourceProjection
import argparse
import asyncio
import gc
import json
from pathlib import Path
import unittest
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from threading import Barrier
import test_native_client as base


async def _select_zero(snapshot):
    return 0


class KvSequenceTest(unittest.TestCase):
    def test_interned_allocation_wire_replays_inline_plan_and_keeps_schema_checks(self):
        with base.kv_fixture() as (client, _):
            request = client.begin_request("interned-allocation", "wire")
            for page in (7, 9):
                base.call(client, "initialize", resource="state", component="data",
                          page_id=page, pool="cpu", bytes=[page] * 32)
            branches = [dict(branch=index, resource="state", component="data", source="cpu", target="cpu",
                             read_page_set=0, cow_page_ids=[], scratch_pages=1) for index in (8, 3)]
            def submit(items):
                return base.call(client, "transfer", request=dict(operation="submit_allocation_groups",
                    owner=base.owner(client), request=request, items=items))
            compact = dict(operation=81, branches=branches, read_page_sets=[[9, 7, 9]])
            submit([compact])
            receipt = json.loads(client.operation(request, 81).result(5))
            self.assertEqual(receipt["state"], "prepared_group")
            for branch in receipt["branches"]:
                self.assertEqual(branch["read_pages"], 3)
                slots = branch["assignment"]["read_slots"]
                self.assertEqual(slots[0], slots[2])
                self.assertNotEqual(slots[0], slots[1])
            inline = json.loads(json.dumps(compact))
            del inline["read_page_sets"]
            for branch in inline["branches"]:
                del branch["read_page_set"]
                branch["read_page_ids"] = [9, 7, 9]
            submit([inline])
            self.assertEqual(json.loads(client.operation(request, 81).result(5)), receipt)
            changed = json.loads(json.dumps(compact))
            changed["read_page_sets"][0] = [7, 9, 7]
            with self.assertRaisesRegex(ValueError, "replay|different|changed"):
                submit([changed])
            for field in ("resource", "component", "source", "target"):
                invalid = json.loads(json.dumps(compact))
                invalid["operation"] = 82
                invalid["branches"][0][field] = "unregistered"
                with self.subTest(field=field), self.assertRaises((ValueError, RuntimeError)):
                    submit([invalid])
            base.call(client, "transfer", request=dict(operation="release_prepared_allocation",
                owner=base.owner(client), request=request, allocation_operation=81))
            client.end_request_named("interned-allocation", "wire")
            health = base.call(client, "health")
            self.assertEqual(health["global_private_reserved_pages"], 0)
            self.assertEqual(health["global_held_references"], 0)

    def test_async_integer_rows_preserve_wide_values_and_index_semantics(self):
        from omni_flow.utils.native_runtime.asyncio import call_native
        class Indexed:
            def __init__(self, value):
                self.value, self.calls = value, 0
            def __index__(self):
                self.calls += 1
                return self.value
        with base.kv_fixture() as (client, _):
            request = client.begin_request("integer-rows", "static")
            config = json.dumps(dict(resource="state", component="data", pool="cpu", rank=None, components=[]))
            values = [0, -1, (1 << 63) - 1, 1 << 63, (1 << 64) - 1, 1 << 100, -(1 << 127), (1 << 127) - 1]
            expected = base.native.derive_page_ids(values, 2)
            async def run():
                for constructor in (list, tuple):
                    matched = await call_native(client.kv_input_prepare_async, base.native.NativeCompletionPort,
                        config_json=config, request=request, input_ids=constructor(values), hash_ids=constructor(values), page_size=2)
                    self.assertEqual(json.loads(matched.summary_json)["content_page_ids"], expected)
                items = [Indexed(7), Indexed(8)]
                matched = await call_native(client.kv_input_prepare_async, base.native.NativeCompletionPort,
                    config_json=config, request=request, input_ids=items, hash_ids=items, page_size=2)
                self.assertEqual(json.loads(matched.summary_json)["content_page_ids"], base.native.derive_page_ids([7, 8], 2))
                self.assertEqual([item.calls for item in items], [2, 2])
                for invalid in (1 << 127, -(1 << 127) - 1, 1.25):
                    with self.assertRaises((OverflowError, TypeError)):
                        await call_native(client.kv_input_prepare_async, base.native.NativeCompletionPort,
                            config_json=config, request=request, input_ids=[invalid], hash_ids=[], page_size=2)
            asyncio.run(run())
            client.end_request_named("integer-rows", "static")
            self.assertEqual(base.call(client, "health")["global_held_references"], 0)

    def test_replica_producer_cannot_cross_rank_or_allocation_with_equal_slots(self):
        """Equal slot numbers do not authorize another replica's publication."""
        self._check_replica_producer_isolation(device=False)

    def test_gpu_replica_producer_isolation_and_published_bytes(self):
        if not base.cuda:
            self.skipTest("explicit --cuda required")
        import torch
        if torch.cuda.device_count() < 2:
            self.skipTest("two CUDA devices required")
        self._check_replica_producer_isolation(device=True)

    def _check_replica_producer_isolation(self, *, device):
        import torch
        from contextlib import nullcontext
        pools = ("gpu", "other-replica") if device else ("cpu", "other-replica")
        with base.kv_fixture(device=device) as (client, _):
            if device:
                client.bind_cuda_streams(base.native.NativeCudaStreams(
                    str(Path(torch.__file__).parent / "lib/libtorch_cuda.so"), [0, 1]))
            request = client.begin_request("replica-proofs", "replica-session")
            base.call(client, "register", request=dict(
                owner=base.owner(client), request=request,
                pools=[dict(config=dict(name="other-replica", slots=16,
                    page_bytes=32, storage=(dict(medium="device", ordinal=1) if device
                                            else dict(medium="host"))), domain="global")]))
            leases = []
            for rank, pool in enumerate(pools):
                config = json.dumps(dict(resource="state", component="data", pool=pool,
                    rank=dict(rank=rank, component=0), components=[]))
                leases.append(client.kv_sequence_prepare(config, request,
                    json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=1))))
            try:
                slots = [json.loads(lease.summary_json)["assignment"]["private_slots"]
                         for lease in leases]
                self.assertEqual(slots[0], slots[1])
                for selected, lease in enumerate(leases):
                    producer = lease.begin_kv(slots[selected])
                    ticket = json.loads(producer.ticket_json)
                    self.assertEqual(ticket["participants"], [dict(rank=selected, component=0)])
                    with self.assertRaises(ValueError):
                        leases[1 - selected].import_producer(producer.ticket_json)
                    for invalid in ([1 - selected], [0, 1], [selected, selected], []):
                        with self.subTest(selected=selected, participants=invalid):
                            with self.assertRaises(ValueError):
                                lease.import_producer(json.dumps(dict(ticket, participants=[dict(rank=rank, component=0) for rank in invalid])))
                    # Invalid imports must not consume the valid producer or
                    # acknowledge its still-open physical write fence.
                    imported = lease.import_producer(producer.ticket_json)
                    capabilities = json.loads(producer.capabilities_json)
                    self.assertEqual([c["participant"] for c in capabilities], [dict(rank=selected, component=0)])
                    with torch.cuda.device(selected) if device else nullcontext():
                        grant = client.attach_owned_grant(json.dumps(capabilities[0]),
                            ordinal=selected if device else 0, host=not device)
                        try:
                            tensor = torch.utils.dlpack.from_dlpack(grant.dlpack(
                                0, '{"dtype":"u8","shape":[32]}'))
                            self.assertEqual(tensor.device.type, "cuda" if device else "cpu")
                            if device:
                                self.assertEqual(tensor.device.index, selected)
                            tensor.fill_(selected + 17)
                            del tensor
                            future = lease.publish_many([imported], slots[selected], [901 + selected])
                            self.assertFalse(future.done())
                        finally:
                            # A raw device grant requires the actual producer
                            # stream fence; unlike Host close it cannot infer it.
                            tensor = None
                            if device:
                                grant.record_completion(torch.cuda.current_stream(selected).cuda_stream)
                            grant.close()
                    self.assertEqual(json.loads(future.result(5))["page_count"], 1)
                # Inspect both pages after both producers have run: the second
                # replica must not overwrite the first at the same slot number.
                for rank, pool in enumerate(pools):
                    self.assertEqual(base.call(client, "read", resource="state",
                        component="data", page_id=901 + rank, pool=pool)["bytes"],
                        [rank + 17] * 32)
            finally:
                for lease in leases:
                    lease.close()
                client.end_request_named("replica-proofs", "replica-session")

    def test_unified_aligned_prepare_preserves_resource_group_without_independent_roles(self):
        from omni_flow.utils.native_runtime.asyncio import call_native
        with base.kv_fixture() as (client, _):
            request = client.begin_request("aligned-role-receipt", "session")
            config = json.dumps(dict(resource="state", component="data", pool=None,
                rank=None, components=[dict(component="data", pool="cpu",
                    rank=dict(rank=0, component=0))], independent_groups=False,
                resource_groups=[dict(group_id="full", kind="token_pages", components=[0])]))
            async def prepare():
                matched = await call_native(client.kv_input_prepare_async,
                    base.native.NativeCompletionPort, config_json=config, request=request,
                    input_ids=[11, 12], hash_ids=[11, 12], page_size=2)
                return await call_native(matched.finish_alloc_async,
                    base.native.NativeCompletionPort, prefix_len=0, total_len=2)
            lease = asyncio.run(prepare())
            try:
                wire = json.loads(lease.export_forward())
                self.assertNotIn("resource_demands", wire["receipt"])
                slots = json.loads(lease.summary_json)["assignment"]["private_slots"]
                producer = lease.begin_kv(slots)
                self.assertTrue(json.loads(producer.capabilities_json))
                client.cancel_named_request("aligned-role-receipt", "session")
            finally:
                lease.close()
                client.end_request_named("aligned-role-receipt", "session", cancel=True)

    def test_local_pool_binding_validates_all_selected_pools_and_closed_lease(self):
        with base.kv_fixture() as (client, _):
            request = client.begin_request("aligned-bindings", "bindings")
            base.call(client, "register", request=dict(
                owner=base.owner(client), request=request,
                pools=[dict(config=dict(name="second", slots=16, page_bytes=32,
                                        storage=dict(medium="host")), domain="global")]))
            config = json.dumps(dict(resource="state", component="data", pool=None, rank=None,
                components=[dict(component="data", pool=pool,
                                 rank=dict(rank=0, component=index))
                            for index, pool in enumerate(("cpu", "second"))]))
            intent = '{"read_page_ids":[],"cow_source_page_id":null,"private_pages":2}'
            lease = client.kv_sequence_prepare(config, request, intent)
            expected = json.loads(lease.local_binding_json("cpu"))
            self.assertEqual(lease.local_binding_for_pools(["second", "cpu", "second"]),
                             (expected["rank"], expected["slots"]))
            with self.assertRaises(ValueError):
                lease.local_binding_for_pools([])
            with self.assertRaises(ValueError):
                lease.local_binding_for_pools(["cpu", "missing"])
            authority = json.loads(lease.export_forward())
            authority["receipt"]["branches"][1]["assignment"]["private_slots"][0] += 1
            imported = client.import_kv_forward_for_pool(json.dumps(authority), "cpu")
            try:
                with self.assertRaises(ValueError):
                    imported.local_binding_for_pools(["cpu", "second"])
            finally:
                imported.close()
            lease.close()
            with self.assertRaises(base.native.NativeStale):
                lease.local_binding_for_pools(["cpu", "second"])
            client.end_request_named("aligned-bindings", "bindings")

    def test_high_level_c32_prefix_prepare_suspends_for_capacity_without_python_pool(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
        from omni_flow.data_flow.client.protocol.sequence import SequenceIO, PrepareRequest
        from omni_flow.utils.native_runtime.asyncio import call_native
        with base.kv_fixture() as (client, _):
            provider = DataFlowV2Sequence(SimpleNamespace(parameter_name=lambda name: "resource:" + name, _native_client=client,
                resolve_request=client.resolve_request), dict(kv=dict(resource="state", component="data", pool="cpu",
                rank=dict(rank=0, component=0), components=[]), kv_page_size=2))
            io = SequenceIO(provider)
            for i in range(32):
                client.begin_request(f"prefix-{i}", f"session-{i}")
            async def one(i):
                prepared = await io.prepare_async(PrepareRequest(
                    session_id=f"session-{i}", request_id=f"prefix-{i}", history=False,
                    input_ids=(11, 12), hash_ids=(11, 12), history_output_len=0,
                    select_prefix=_select_zero))
                self.assertEqual(prepared.input_ids, (11, 12))
                self.assertEqual(len(prepared.assignment.private_slots), 1)
                self.assertEqual(prepared.slots_by_rank, json.loads(prepared.lease.rank_slots_json))
                self.assertEqual(prepared.slots_by_pool, json.loads(prepared.lease.pool_slots_json))
                await call_native(prepared.lease.close_async, base.native.NativeCompletionPort)
            async def exercise():
                with patch("concurrent.futures.ThreadPoolExecutor.submit", side_effect=AssertionError("Python IO pool")):
                    await asyncio.wait_for(asyncio.gather(*(one(i) for i in range(32))), 20)
            asyncio.run(exercise())
            for i in range(32):
                client.end_request_named(f"prefix-{i}", f"session-{i}")

    def test_async_prefix_c32_and_duplicate_allocation_share_native_state(self):
        from omni_flow.utils.native_runtime.asyncio import await_native, completion_scope
        with base.kv_fixture() as (client, _):
            requests = [client.begin_request(f"async-prefix-{index}", "session") for index in range(32)]
            config = json.dumps(dict(resource="state", component="data", pool="cpu",
                                     rank=dict(rank=0, component=0), components=[]))
            async def run():
                loop = asyncio.get_running_loop()
                with completion_scope(base.native.NativeCompletionPort) as port:
                    matches = await asyncio.wait_for(asyncio.gather(*(
                        await_native(client.kv_input_prepare_async(config, request, [11, 12], [11, 12], 2, loop, port))
                        for request in requests)), 10)
                    self.assertEqual([json.loads(match.summary_json)["kv_hit_len"] for match in matches], [0] * 32)
                    plans = await asyncio.wait_for(asyncio.gather(*(
                        await_native(matches[0].finish_alloc_plan_async(loop, port, 0, 2)) for _ in range(32))), 10)
                    leases = [item[0] for item in plans]
                    self.assertTrue(all(item[1] == plans[0][1] for item in plans))
                    self.assertEqual(plans[0][1][1:], (json.loads(leases[0].rank_slots_json), json.loads(leases[0].pool_slots_json)))
                    self.assertEqual(matches[0].finish_alloc_plan(0, 2)[1], plans[0][1])
                    operations = {json.loads(lease.summary_json)["operation"] for lease in leases}
                    self.assertEqual(len(operations), 1)
                    leases[0].close()
                    self.assertTrue(all(lease.closed for lease in leases))
                    for index in range(32):
                        receipt = json.loads(await await_native(client.end_request_named_async(
                            f"async-prefix-{index}", loop, port, "session")))
                        self.assertTrue(receipt["released"])
            asyncio.run(run())

    def test_native_writer_failure_covers_another_lease_and_retirement(self):
        with base.kv_fixture() as (client, _):
            request = client.begin_request("writer-scope", "session")
            config = json.dumps(dict(resource="state", component="data", pool="cpu",
                                     rank=dict(rank=0, component=0), components=[]))
            intent = '{"read_page_ids":[],"cow_source_page_id":null,"private_pages":1}'
            first = client.kv_sequence_prepare(config, request, intent)
            second = client.kv_sequence_prepare(config, request, intent)
            writers = base.native.NativePublicationRegistry()
            first_slots = json.loads(first.summary_json)["assignment"]["private_slots"]
            second_slots = json.loads(second.summary_json)["assignment"]["private_slots"]
            rejected = writers.publish_kv("writer-scope", "session", first, [None], first_slots, [123], False)
            # A distinct lease must retain the first writer error, rather than
            # replacing it with this second request's history validation error.
            subsequent = writers.publish_kv("writer-scope", "session", second, [], second_slots, [124], True)
            for future in (rejected, subsequent):
                with self.assertRaisesRegex(ValueError, "before-forward"):
                    future.result(5)
            writers.release(("writer-scope", "session"))
            fresh = writers.publish_kv("writer-scope", "session", second, [], second_slots, [124], True)
            with self.assertRaisesRegex(ValueError, "cannot publish history"):
                fresh.result(5)
            writers.release(("writer-scope", "session"))
            first.close()
            second.close()
            client.end_request_named("writer-scope", "session")

    def test_pp_publication_requires_every_layer_group_with_different_slots(self):
        from omni_flow.data_flow.client.forward import NativeForwardAccess
        with base.kv_fixture() as (client, _):
            request = client.begin_request("pp-complete-coverage", "pp")
            base.call(client, "register", request=dict(
                owner=base.owner(client), request=request,
                pools=[dict(config=dict(name="stage1", slots=16, page_bytes=32,
                                        storage=dict(medium="host")), domain="global")]))
            intent = '{"read_page_ids":[],"cow_source_page_id":null,"private_pages":1}'
            occupied = client.kv_sequence_prepare(json.dumps(dict(
                resource="state", component="data", pool="stage1",
                rank=dict(rank=1, component=0), components=[])), request, intent)
            config = json.dumps(dict(resource="state", component="data", pool=None, rank=None,
                components=[
                    dict(component="data", pool=pool, rank=dict(rank=rank, component=0))
                    for rank, pool in ((0, "cpu"), (1, "stage1"))]))
            matched = client.kv_static_prepare(config, request, intent, 2)
            lease, (assignment, ranks, slots) = matched.finish_alloc_plan(0)
            self.assertEqual((ranks, slots), (json.loads(lease.rank_slots_json), json.loads(lease.pool_slots_json)))
            self.assertNotEqual(slots["cpu"], slots["stage1"])
            authority = lease.export_forward()
            forwards = [client.import_kv_forward_for_pool(authority, pool)
                        for pool in ("cpu", "stage1")]
            producer = forwards[0].begin_kv_for_pool(slots["cpu"], "cpu")
            canonical = json.loads(lease.summary_json)["assignment"]["private_slots"]
            self.assertEqual(producer.canonical_slots, canonical)
            self.assertEqual(len(producer.capabilities), 2)
            with self.assertRaises(ValueError):
                lease.publish_complete([], canonical, [123])
            accesses = [NativeForwardAccess.from_capabilities(client,
                producer.capabilities, device="cpu", rank=rank)
                for rank in range(2)]
            for access in accesses:
                access.record_completion()
                asyncio.run(access.wait_async())
            lease.publish_complete([producer], canonical, [123]).result(5)
            for forward in forwards:
                forward.close()
            lease.close()
            occupied.close()
            client.end_request_named("pp-complete-coverage", "pp")

    def test_pp_producer_keeps_complete_resource_group(self):
        from omni_flow.data_flow.client.forward import NativeForwardAccess
        with base.kv_fixture() as (client, _):
            request = client.begin_request("pp-stage-producers", "pp")
            base.call(client, "register", request=dict(
                owner=base.owner(client), request=request,
                pools=[dict(config=dict(name="stage1", slots=16, page_bytes=32,
                                        storage=dict(medium="host")), domain="global")]))
            config = json.dumps(dict(resource="state", component="data", pool=None, rank=None,
                                     components=[dict(component="data", pool=pool,
                                                      rank=dict(rank=rank, component=0))
                                                 for rank, pool in ((0, "cpu"), (1, "stage1"))]))
            lease = client.kv_sequence_prepare(config, request,
                '{"read_page_ids":[],"cow_source_page_id":null,"private_pages":1}')
            slots = json.loads(lease.pool_slots_json)
            authority = lease.export_forward()
            forward0 = client.import_kv_forward_for_pool(authority, "cpu")
            forward1 = client.import_kv_forward_for_pool(authority, "stage1")
            self.assertEqual(json.loads(forward0.local_binding_json("cpu")),
                             {"slots": slots["cpu"], "rank": 0})
            self.assertEqual(json.loads(forward1.local_binding_json("stage1")),
                             {"slots": slots["stage1"], "rank": 1})
            self.assertEqual(forward0.local_binding_for_pools(["cpu"]), (0, slots["cpu"]))
            # Equal physical slot numbers on different ranks are not one
            # local framework binding.
            with self.assertRaises(ValueError):
                forward0.local_binding_for_pools(["cpu", "stage1"])
            producer = forward0.begin_kv_for_pool(slots["cpu"], "cpu")
            capabilities = json.loads(producer.capabilities_json)
            self.assertEqual(len(capabilities), 2)
            self.assertEqual({item['participant']['rank'] for item in capabilities}, {0, 1})
            for rank in range(2):
                access = NativeForwardAccess.from_capabilities(client, capabilities, device="cpu", rank=rank)
                access.record_completion()
                asyncio.run(access.wait_async())
            producer.finish_private().result(5)
            forward0.close()
            forward1.close()
            lease.close()
            client.end_request_named("pp-stage-producers", "pp")

    def test_tp_producer_uses_slot_positions_across_different_rank_pools(self):
        with base.kv_fixture() as (client, _):
            request = client.begin_request("tp-slot-positions", "tp")
            base.call(client, "register", request=dict(
                owner=base.owner(client), request=request,
                pools=[dict(config=dict(name="rank1", slots=16, page_bytes=32,
                                        storage=dict(medium="host")), domain="global")]))
            intent = json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=1))
            rank1 = json.dumps(dict(resource="state", component="data", pool="rank1",
                                    rank=dict(rank=1, component=0), components=[]))
            occupied = client.kv_sequence_prepare(rank1, request, intent)
            config = json.dumps(dict(resource="state", component="data", pool=None, rank=None,
                                     components=[dict(component="data", pool=pool,
                                                      rank=dict(rank=rank, component=0))
                                                 for rank, pool in ((0, "cpu"), (1, "rank1"))]))
            matched = client.kv_static_prepare(config, request, intent, 2)
            lease, (projected, ranks, pools) = matched.finish_alloc_plan(0)
            assignment = json.loads(lease.summary_json)["assignment"]
            self.assertEqual(projected, (assignment["read_slots"], assignment["cow_slot"], assignment["private_slots"]))
            self.assertEqual(json.loads(lease.rank_slots_json), {"0": [0], "1": [1]})
            # The production compute adapter must translate the canonical
            # index too: rank 1 slot zero still belongs to ``occupied``.
            import torch
            from types import SimpleNamespace
            from omni_flow.data_flow.client.protocol.allocation import PageSlotAssignment
            from omni_flow.compute_flow.utils.paged_kv_slots import slot_bindings, remap_token_locations
            prepared = SimpleNamespace(assignment=PageSlotAssignment(tuple(projected[0]), projected[1], tuple(projected[2])),
                                       slots_by_rank=ranks)
            binding = slot_bindings([prepared], 4)
            self.assertEqual(remap_token_locations(torch.arange(4), binding, 1).tolist(), [4, 5, 6, 7])
            self.assertEqual((ranks, pools),
                             ({"0": [0], "1": [1]}, {"cpu": [0], "rank1": [1]}))
            with self.assertRaises(ValueError):
                lease.begin_kv_for_pools(json.loads(lease.pool_slots_json)["rank1"], ["rank1"])
            producer = lease.begin_kv_for_pool(json.loads(lease.pool_slots_json)["rank1"], "rank1")
            self.assertEqual(len(json.loads(producer.capabilities_json)), 2)
            self.assertEqual(json.loads(producer.ticket_json)["slots"], assignment["private_slots"])
            client.cancel_named_request("tp-slot-positions", "tp")
            lease.close()
            occupied.close()

    def test_large_remote_scratch_keeps_all_original_range_fences(self):
        self._large_scratch_range_fences(remote=True)

    def test_large_local_scratch_keeps_all_original_range_fences(self):
        self._large_scratch_range_fences(remote=False)

    def _large_scratch_range_fences(self, remote):
        from omni_flow.data_flow.client.forward import NativeRemoteForward, NativeForwardAccess
        def configure(config):
            config["pools"][0]["slots"] = 640
        with base.kv_fixture(configure=configure) as (client, _):
            request = client.begin_request("large-scratch", "large-scratch")
            config = json.dumps(dict(resource="state", component="data", pool="cpu", rank=None, components=[]))
            lease = client.kv_sequence_prepare(config, request,
                '{"read_page_ids":[],"cow_source_page_id":null,"private_pages":600}')
            slots = json.loads(lease.summary_json)["assignment"]["private_slots"]
            authority = NativeRemoteForward(client, lease, slots) if remote else NativeForwardAccess(client, lease, slots, device="cpu")
            self.assertEqual(len(authority.producers), 3)
            access = NativeForwardAccess.from_capabilities(client, authority.capabilities, device="cpu", rank=0) if remote else authority
            if not remote:
                # Local finish_private requires the real framework forward's
                # recorded completion before it can submit retirement.
                access.record_completion()
            with ThreadPoolExecutor(max_workers=1) as executor:
                finished = executor.submit(authority.finish_private)
                try:
                    if remote:
                        with self.assertRaises(TimeoutError):
                            finished.result(0.1)
                finally:
                    if remote:
                        access.record_completion()
                    asyncio.run(access.wait_async())
                finished.result(5)
            lease.close()
            client.end_request_named("large-scratch", "large-scratch")
            self.assertEqual(base.call(client, "health")["global_private_reserved_pages"], 0)

    def test_static_match_precedes_reservation_and_selected_partial_prefix_cows(self):
        with base.kv_fixture() as (client, _):
            request = client.begin_request("static-policy", "static")
            base.call(client, "initialize", resource="state", component="data", page_id=91,
                      pool="cpu", bytes=[39] * 32)
            config = json.dumps(dict(resource="state", component="data", pool="cpu", rank=None, components=[]))
            matched = client.kv_static_prepare(config, request, json.dumps(dict(
                read_page_ids=[91, 999], cow_source_page_id=None, private_pages=1)), 2, True)
            self.assertEqual(json.loads(matched.summary_json)["kv_hit_len"], 2)
            self.assertEqual(base.call(client, "health")["global_private_reserved_pages"], 0)
            from omni_flow.utils.native_runtime.asyncio import call_native
            async def allocate():
                return await call_native(matched.finish_alloc_plan_async, base.native.NativeCompletionPort, prefix_len=1)
            lease, plan = asyncio.run(allocate())
            assignment = json.loads(lease.summary_json)["assignment"]
            self.assertEqual(plan, ((assignment["read_slots"], assignment["cow_slot"], assignment["private_slots"]),
                                    json.loads(lease.rank_slots_json), json.loads(lease.pool_slots_json)))
            self.assertEqual(assignment["read_slots"], [])
            self.assertIsNotNone(assignment["cow_slot"])
            self.assertEqual(len(assignment["private_slots"]), 2)
            self.assertEqual(base.call(client, "health")["global_private_reserved_pages"], 3)
            self.assertEqual(json.loads(matched.finish_alloc(1).summary_json), json.loads(lease.summary_json))
            with self.assertRaises(RuntimeError):
                matched.finish_alloc(0)
            with self.assertRaises(ValueError):
                matched.finish_alloc(3)
            lease.close()
            client.end_request_named("static-policy", "static")
            self.assertEqual(base.call(client, "health")["global_private_reserved_pages"], 0)
            self.assertEqual(base.call(client, "health")["global_held_references"], 0)

    def test_aligned_prefix_projection_keeps_cow_source_and_component_bytes(self):
        import torch
        for width in (2, 3):
            with self.subTest(width=width), base.kv_fixture() as (client, _):
                request = client.begin_request("seed-aligned", "seed")
                pools = [f"aligned-{index}" for index in range(width)]
                base.call(client, "register", request=dict(owner=base.owner(client), request=request,
                    pools=[dict(config=dict(name=pool, slots=16, page_bytes=32, storage=dict(medium="host")),
                                domain="global", aligned_group="fields") for pool in pools]))
                base.call(client, "register_aligned_group", request=dict(owner=base.owner(client),
                    request=request, name="fields", pools=pools))
                config = json.dumps(dict(resource="state", component="data", pool=None, rank=None,
                    components=[dict(component="data", pool=pool, rank=dict(rank=0, component=index))
                                for index, pool in enumerate(pools)]))
                seed = client.kv_sequence_prepare(config, request,
                    '{"read_page_ids":[],"cow_source_page_id":null,"private_pages":2}')
                slots = json.loads(seed.summary_json)["assignment"]["private_slots"]
                producer = seed.begin_kv(slots)
                for capability in json.loads(producer.capabilities_json):
                    component = capability["participant"]["component"]
                    grant = client.attach_owned_grant(json.dumps(capability), host=True)
                    for index in range(2):
                        tensor = torch.utils.dlpack.from_dlpack(grant.dlpack(index, '{"dtype":"u8","shape":[32]}'))
                        tensor.fill_(10 + component + index * 20)
                        del tensor
                    grant.close()
                producer.seal(slots, base.native.derive_page_ids([1, 2, 3, 4], 2))
                seed.publish(producer).result(5)
                seed.close()
                client.end_request_named("seed-aligned", "seed")
                request = client.begin_request("projected-cow", "next")
                matched = client.kv_input_prepare(config, request, [1, 2, 3, 4], [], 2, 1)
                self.assertEqual(json.loads(matched.summary_json)["kv_hit_len"], 4)
                lease = matched.finish_alloc(3, 5)
                assignment = json.loads(lease.summary_json)["assignment"]
                self.assertEqual(assignment["read_slots"], slots[:1])
                cow = assignment["cow_slot"]
                self.assertNotIn(cow, slots)
                producer = lease.begin_kv([cow])
                for capability in json.loads(producer.capabilities_json):
                    component = capability["participant"]["component"]
                    grant = client.attach_owned_grant(json.dumps(capability), host=True)
                    tensor = torch.utils.dlpack.from_dlpack(grant.dlpack(0, '{"dtype":"u8","shape":[32]}'))
                    self.assertEqual(tensor.tolist(), [30 + component] * 32)
                    del tensor
                    grant.close()
                producer.seal([cow], base.native.derive_page_ids([1, 2, 3], 2)[-1:])
                lease.publish(producer).result(5)
                lease.close()
                client.end_request_named("projected-cow", "next")
                self.assertEqual(base.call(client, "health")["global_private_reserved_pages"], 0)
                self.assertEqual(base.call(client, "health")["global_held_references"], 0)

    def test_eight_shared_prefix_readers_can_allocate_with_free_capacity(self):
        import torch
        with base.kv_fixture() as (client, _):
            request = client.begin_request("seed-shared", "static")
            base.call(client, "register", request=dict(owner=base.owner(client), request=request,
                pools=[dict(config=dict(name="kv", slots=32, page_bytes=32, storage=dict(medium="host")),
                            domain="global", aligned_group="shared-component")]))
            base.call(client, "register_aligned_group", request=dict(owner=base.owner(client), request=request,
                name="shared-component", pools=["kv"]))
            config = json.dumps(dict(resource="state", component="data", pool="kv", rank=None, components=[]))
            seed = client.kv_sequence_prepare(config, request,
                '{"read_page_ids":[],"cow_source_page_id":null,"private_pages":1}')
            slots = json.loads(seed.summary_json)["assignment"]["private_slots"]
            producer = seed.begin_kv(slots)
            grant = client.attach_owned_grant(json.dumps(json.loads(producer.capabilities_json)[0]), host=True)
            tensor = torch.utils.dlpack.from_dlpack(grant.dlpack(0, '{"dtype":"u8","shape":[32]}'))
            tensor.fill_(37)
            del tensor
            grant.close()
            producer.seal(slots, base.native.derive_page_ids([1, 2], 2))
            seed.publish(producer).result(5)
            seed.close()
            client.end_request_named("seed-shared", "static")
            for iteration in range(5):
                barrier = Barrier(8)
                names = [f"prefix-reader-{iteration}-{index}" for index in range(8)]
                requests = [client.begin_request(name, "static") for name in names]
                def allocate(original_request):
                    matched = client.kv_input_prepare(config, original_request, [1, 2], [], 2, 4)
                    self.assertEqual(json.loads(matched.summary_json)["kv_hit_len"], 2)
                    barrier.wait(10)
                    return matched.finish_alloc(2, 6)
                with ThreadPoolExecutor(max_workers=8) as executor:
                    futures = [executor.submit(allocate, request) for request in requests]
                    try:
                        leases = [future.result(timeout=15) for future in futures]
                    except BaseException:
                        # A broken scheduler must fail the test rather than
                        # strand executor shutdown in its perpetual poll loop.
                        client.close()
                        raise
                self.assertEqual(base.call(client, "health")["global_private_reserved_pages"], 16)
                for name, lease in zip(names, leases):
                    self.assertEqual(json.loads(lease.summary_json)["assignment"]["read_slots"], slots)
                    lease.close()
                    client.end_request_named(name, "static")
                self.assertEqual(base.call(client, "health")["global_private_reserved_pages"], 0)
                self.assertEqual(base.call(client, "health")["global_held_references"], 0)

    def test_repeated_prefix_matching_retires_jobs_but_retains_request_pages(self):
        from test_native_forward_handoff import native_call
        with base.kv_fixture() as (client, _):
            request = client.begin_request("long-match", "static")
            page_id = base.native.derive_page_ids([11, 12], 2)[0]
            base.call(client, "initialize", resource="state", component="data", page_id=page_id,
                      pool="cpu", bytes=[19] * 32)
            config = json.dumps(dict(resource="state", component="data", pool="cpu", rank=None, components=[]))
            for _ in range(320):
                client.next_id()  # External names must not fragment request ACKs.
                matched = client.kv_input_prepare(config, request, [11, 12], [], 2, 0)
                self.assertEqual(json.loads(matched.summary_json)["kv_hit_len"], 2)
                # The exact match receipt is an input to resource preparation.
                # Consume it through the real allocation contract before checking
                # receipt retirement; the original request keeps its read pins.
                lease, _ = asyncio.run(native_call(matched, "finish_alloc_plan", prefix_len=2, total_len=2))
                asyncio.run(native_call(lease, "close"))
            status = base.call(client, "transfer", request=dict(operation="poll_request",
                owner=base.owner(client), request=request))
            self.assertEqual(status["operations"], [])
            self.assertEqual(base.call(client, "health")["global_held_references"], 1)
            with self.assertRaises(RuntimeError):
                base.call(client, "evict", resource="state", component="data", page_id=page_id, pool="cpu")
            client.end_request_named("long-match", "static")
            self.assertEqual(base.call(client, "health")["global_held_references"], 0)
            base.call(client, "evict", resource="state", component="data", page_id=page_id, pool="cpu")

    def test_queued_publication_keeps_failure_and_does_not_publish_later_jobs(self):
        with base.kv_fixture() as (client, _):
            request = client.begin_request("queued-failure", "static")
            config = json.dumps(dict(resource="state", component="data", pool="cpu", rank=None, components=[]))
            lease = client.kv_sequence_prepare(config, request,
                '{"read_page_ids":[],"cow_source_page_id":null,"private_pages":1}')
            slots = json.loads(lease.summary_json)["assignment"]["private_slots"]
            producer = lease.begin_kv(slots)
            invalid = lease.publish_complete_queued([producer], slots, [])
            later = lease.publish_complete_queued([producer], slots, [901])
            for future in (invalid, later, invalid):
                with self.assertRaisesRegex(ValueError, "KV publication batch bounds"):
                    future.result(5)
            with self.assertRaises(RuntimeError):
                base.call(client, "read", resource="state", component="data", page_id=901, pool="cpu")
            client.end_request_named("queued-failure", "static", cancel=True)

    def test_queued_publication_waits_for_real_producer_close(self):
        import torch
        with base.kv_fixture() as (client, _):
            request = client.begin_request("queued-success", "static")
            config = json.dumps(dict(resource="state", component="data", pool="cpu", rank=None, components=[]))
            lease = client.kv_sequence_prepare(config, request,
                '{"read_page_ids":[],"cow_source_page_id":null,"private_pages":1}')
            slots = json.loads(lease.summary_json)["assignment"]["private_slots"]
            producer = lease.begin_kv(slots)
            grant = client.attach_owned_grant(json.dumps(json.loads(producer.capabilities_json)[0]), host=True)
            tensor = torch.utils.dlpack.from_dlpack(grant.dlpack(0, '{"dtype":"u8","shape":[32]}'))
            tensor.fill_(29)
            del tensor
            future = lease.publish_complete_queued([producer], slots, [902])
            future.wait_submitted(5)
            self.assertFalse(future.done())
            before = base.call(client, "transfer", request=dict(operation="poll_request",
                owner=base.owner(client), request=request))["operations"]
            self.assertEqual(len(before), 3)  # original allocation, producer, publication batch
            grant.close()
            result = future.result(5)
            self.assertEqual(json.loads(result)["state"], "native_produced")
            self.assertEqual(json.loads(result)["page_count"], 1)  # group must not double-count
            after = base.call(client, "transfer", request=dict(operation="poll_request",
                owner=base.owner(client), request=request))["operations"]
            self.assertEqual(len(after), 2)  # group ACK retired, original producer preserved
            self.assertEqual(future.result(0), result)  # cached result survives batch ACK
            self.assertEqual(base.call(client, "read", resource="state", component="data", page_id=902, pool="cpu")["bytes"], [29] * 32)
            lease.close()
            client.end_request_named("queued-success", "static")

    def test_async_private_receipt_c32_timeout_cancel_and_cached_retirement(self):
        import torch
        from omni_flow.utils.native_runtime.asyncio import await_native, completion_scope
        with base.kv_fixture() as (client, _):
            request = client.begin_request("async-private", "static")
            config = json.dumps(dict(resource="state", component="data", pool="cpu", rank=None, components=[]))
            lease = client.kv_sequence_prepare(config, request,
                '{"read_page_ids":[],"cow_source_page_id":null,"private_pages":1}')
            slots = json.loads(lease.summary_json)["assignment"]["private_slots"]
            producer = lease.begin_kv(slots)
            grant = client.attach_owned_grant(json.dumps(json.loads(producer.capabilities_json)[0]), host=True)
            tensor = torch.utils.dlpack.from_dlpack(grant.dlpack(0, '{"dtype":"u8","shape":[32]}'))
            tensor.fill_(17)
            del tensor
            future = producer.finish_private()
            async def main():
                with completion_scope(base.native.NativeCompletionPort) as port:
                    loop = asyncio.get_running_loop()
                    with self.assertRaises(TimeoutError):
                        await await_native(future.result_async(loop, port, 0.001))
                    self.assertFalse(future.done())
                    cancelled = asyncio.create_task(await_native(future.result_async(loop, port)))
                    await asyncio.sleep(0)
                    cancelled.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await cancelled
                    waiters = [asyncio.create_task(await_native(future.result_async(loop, port))) for _ in range(32)]
                    # The grant is the physical completion evidence, not waiter cancellation.
                    grant.close()
                    results = await asyncio.wait_for(asyncio.gather(*waiters), 5)
                    self.assertEqual(len(set(results)), 1)
                    self.assertEqual(json.loads(results[0])["state"], "native_produced")
                    self.assertEqual(await await_native(future.result_async(loop, port, 0)), results[0])
                    self.assertTrue(future.done())
            asyncio.run(main())
            operations = base.call(client, "transfer", request=dict(operation="poll_request", owner=base.owner(client), request=request))
            self.assertEqual(len(operations["operations"]), 1)
            lease.close()
            client.end_request_named("async-private", "static")

    def test_private_forward_receipts_retire_beyond_request_operation_limit(self):
        import torch
        with base.kv_fixture() as (client, _):
            request = client.begin_request("long-private", "static")
            base.call(client, "register", request=dict(owner=base.owner(client), request=request,
                pools=[dict(config=dict(name="kv", slots=1, page_bytes=32, storage=dict(medium="host")),
                            domain="global", aligned_group="one-component")]))
            base.call(client, "register_aligned_group", request=dict(owner=base.owner(client), request=request,
                name="one-component", pools=["kv"]))
            config = json.dumps(dict(resource="state", component="data", pool="kv", rank=None, components=[]))
            lease = client.kv_sequence_prepare(config, request,
                '{"read_page_ids":[],"cow_source_page_id":null,"private_pages":1}')
            slots = json.loads(lease.summary_json)["assignment"]["private_slots"]
            for index in range(320):
                producer = lease.begin_kv(slots)
                grant = client.attach_owned_grant(json.dumps(json.loads(producer.capabilities_json)[0]), host=True)
                tensor = torch.utils.dlpack.from_dlpack(grant.dlpack(0, '{"dtype":"u8","shape":[32]}'))
                tensor.fill_(index % 256)
                del tensor
                future = producer.finish_private()
                self.assertFalse(future.done())
                grant.close()
                receipt = future.result(5)
                self.assertEqual(json.loads(receipt)["state"], "native_produced")
                self.assertEqual(future.result(5), receipt)
            status = base.call(client, "transfer", request=dict(operation="poll_request",
                owner=base.owner(client), request=request))
            self.assertEqual(len(status["operations"]), 1, "only the original allocation remains live")
            with self.assertRaises(RuntimeError):
                producer.finish_private()
            lease.close()
            client.end_request_named("long-private", "static")
            self.assertEqual(base.call(client, "health")["global_private_reserved_pages"], 0)

    def test_pd_input_matches_computed_partial_tail_not_sampled_token(self):
        import torch
        with base.kv_fixture() as (client, _):
            request = client.begin_request("prefill-tail", "static")
            base.call(client, "register", request=dict(owner=base.owner(client), request=request,
                pools=[dict(config=dict(name="kv", slots=4, page_bytes=32, storage=dict(medium="host")),
                            domain="global", aligned_group="one-component")]))
            base.call(client, "register_aligned_group", request=dict(owner=base.owner(client), request=request,
                name="one-component", pools=["kv"]))
            config = json.dumps(dict(resource="state", component="data", pool="kv", rank=None, components=[]))
            page_ids = base.native.derive_page_ids([1, 2, 3], 2)
            prefill = client.kv_sequence_prepare(config, request,
                '{"read_page_ids":[],"cow_source_page_id":null,"private_pages":2}')
            slots = json.loads(prefill.summary_json)["assignment"]["private_slots"]
            producer = prefill.begin_kv(slots)
            grant = client.attach_owned_grant(json.dumps(json.loads(producer.capabilities_json)[0]), host=True)
            for row in range(2):
                tensor = torch.utils.dlpack.from_dlpack(grant.dlpack(row, '{"dtype":"u8","shape":[32]}'))
                tensor.fill_(70 + row)
                del tensor
            gc.collect()
            grant.close()
            producer.seal(slots, page_ids)
            prefill.publish(producer).result(5)
            prefill.close()
            client.end_request_named("prefill-tail", "static")

            request = client.begin_request("decode-tail", "static")
            matched = client.kv_input_prepare(config, request, [1, 2, 3, 4], [], 2, 0, kv_end_len=3)
            summary = json.loads(matched.summary_json)
            self.assertEqual(summary["kv_hit_len"], 3)
            self.assertEqual(summary["kv_page_ids"], page_ids)
            self.assertEqual(summary["content_page_ids"], base.native.derive_page_ids([1, 2, 3, 4], 2))
            self.assertNotEqual(summary["content_page_ids"][-1], page_ids[-1])
            with self.assertRaises(ValueError):
                client.kv_input_prepare(config, request, [1, 2, 3, 4], [], 2, 0, kv_end_len=5)
            decode = matched.finish_alloc(3, 4)
            assignment = json.loads(decode.summary_json)["assignment"]
            self.assertEqual(assignment["read_slots"], [slots[0]])
            self.assertNotIn(assignment["cow_slot"], slots)
            mapping = client.map_pool(request, client.next_id(), "kv")
            tensor = torch.utils.dlpack.from_dlpack(mapping.dlpack('{"dtype":"u8","shape":[4,32]}'))
            self.assertEqual(tensor[assignment["cow_slot"]].tolist(), [71] * 32)
            del tensor
            gc.collect()
            mapping.close()
            decode.close()
            client.end_request_named("decode-tail", "static")

    def test_compute_publication_error_still_releases_original_global_scope(self):
        from omni_flow.data_flow.client.manager import NativeDataFlowManager
        with base.kv_fixture() as (client, _):
            request = client.begin_request("failed-publication", "static")
            base.call(client, "register", request=dict(owner=base.owner(client), request=request,
                pools=[dict(config=dict(name="kv", slots=2, page_bytes=32, storage=dict(medium="host")),
                            domain="global", aligned_group="one-component")]))
            base.call(client, "register_aligned_group", request=dict(owner=base.owner(client), request=request,
                name="one-component", pools=["kv"]))
            config = json.dumps(dict(resource="state", component="data", pool="kv", rank=None, components=[]))
            intent = json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=2))
            lease = client.kv_sequence_prepare(config, request, intent)
            slots = json.loads(lease.summary_json)["assignment"]["private_slots"]
            state = base.native.NativeSequenceProviderState()
            publications = base.native.NativePublicationRegistry()
            state.remember(("failed-publication", "static"), lease)
            # Exercise a real rejected publication on the original lease. A
            # missing before-forward proof is an ordinary protocol failure;
            # no Python cleanup callback stands in for the native receipt.
            receipt = publications.publish_kv("failed-publication", "static", lease,
                [None], slots, base.native.derive_page_ids([1, 2], 1), False)
            self.assertIsInstance(receipt, base.native.NativePublicationFuture)
            state.track(("failed-publication", "static"), receipt)

            manager = NativeDataFlowManager.__new__(NativeDataFlowManager)
            from threading import RLock
            manager._model_lock = RLock()
            manager._history_cursor_providers = {}
            manager._sequence_resource_projection = KvResourceProjection
            manager._native_client = client
            manager._sequence_cleanup = base.native.NativeSequenceCleanup()
            manager._sequence_cleanup.register(state, publications)
            resources = client.resources(json.dumps(dict(model="cleanup", revision="v1",
                devices={"cpu": {"weight": "cpu", "tmp": "cpu"}})))
            manager._request_cleanup = base.native.NativeRequestCleanup(resources, manager._sequence_cleanup)
            with self.assertRaisesRegex(ValueError, "before-forward native producer proof") as raised:
                asyncio.run(manager.finish_request_async("failed-publication", "static"))
            # The original native close is attempted despite publication error;
            # a manual lease.close here would hide an omitted cleanup fence.
            self.assertTrue(lease.closed)
            cached = publications.cached_failure("static")
            self.assertIs(type(cached), type(raised.exception))
            self.assertEqual(cached.args, raised.exception.args)
            with self.assertRaises(RuntimeError):
                client.resolve_request("failed-publication", "static")
            # A physically settled cleanup failure may already end the request.
            # Retrying must acknowledge that exact retirement idempotently.
            retired = asyncio.run(manager.finish_request_async("failed-publication", "static", cancel=True))
            self.assertTrue(retired.get("released") or retired.get("already_closed"), retired)
            next_request = client.begin_request("after-failure", "static")
            with ThreadPoolExecutor(max_workers=1) as workers:
                allocating = workers.submit(client.kv_sequence_prepare, config, next_request, intent)
                try:
                    next_lease = allocating.result(5)
                except BaseException:
                    client.cancel_named_request("after-failure", "static")
                    raise
            next_lease.close()
            client.end_request_named("after-failure", "static")
            self.assertEqual(base.call(client, "health")["global_private_reserved_pages"], 0)

    def test_concurrent_duplicate_page_reuses_ready_and_retires_private_slots(self):
        import torch
        with base.kv_fixture() as (client, _):
            requests = [client.begin_request(f"duplicate-{index}", "static") for index in range(2)]
            base.call(client, "register", request=dict(owner=base.owner(client), request=requests[0],
                pools=[dict(config=dict(name="kv", slots=4, page_bytes=32, storage=dict(medium="host")),
                            domain="global", aligned_group="one-component")]))
            base.call(client, "register_aligned_group", request=dict(
                owner=base.owner(client), request=requests[0], name="one-component", pools=["kv"]))
            config = json.dumps(dict(resource="state", component="data", pool="kv", rank=None, components=[]))
            intent = json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=2))
            leases, grants, futures = [], [], []
            for index, request in enumerate(requests):
                lease = client.kv_sequence_prepare(config, request, intent)
                leases.append(lease)
                slots = json.loads(lease.summary_json)["assignment"]["private_slots"]
                producer = lease.begin_kv(slots)
                grant = client.attach_owned_grant(json.dumps(json.loads(producer.capabilities_json)[0]), host=True)
                grants.append(grant)
                for row, value in enumerate((91, 92 + index)):
                    tensor = torch.utils.dlpack.from_dlpack(grant.dlpack(row, '{"dtype":"u8","shape":[32]}'))
                    tensor.fill_(value)
                    del tensor
                producer.seal(slots, [501, 502 + index])
                futures.append(lease.publish(producer))
            gc.collect()
            self.assertTrue(all(not future.done() for future in futures))
            # Both requests have already allocated and sealed private rows;
            # neither may overwrite the other's canonical Ready allocation.
            with ThreadPoolExecutor(max_workers=2) as workers:
                list(workers.map(lambda grant: grant.close(), grants))
                results = list(workers.map(lambda future: json.loads(future.result(5)), futures))
            self.assertTrue(all(result["state"] == "native_produced" for result in results))
            for page, value in ((501, 91), (502, 92), (503, 93)):
                self.assertEqual(base.call(client, "read", resource="state", component="data",
                                           page_id=page, pool="kv")["bytes"], [value] * 32)
            for index, lease in enumerate(leases):
                lease.close()
                client.end_request_named(f"duplicate-{index}", "static")
            health = base.call(client, "health")
            for field in ("global_held_references", "global_private_reserved_pages",
                          "global_private_quarantined_pages", "transfer_quarantined_bytes"):
                self.assertEqual(health[field], 0, field)

    def test_close_retires_only_allocation_and_waits_live_writer(self):
        import torch
        with base.kv_fixture() as (client, _):
            request = client.begin_request("retire", "static")
            base.call(client, "register", request=dict(owner=base.owner(client), request=request,
                pools=[dict(config=dict(name="kv", slots=2, page_bytes=32, storage=dict(medium="host")),
                            domain="global", aligned_group="one-component")]))
            base.call(client, "register_aligned_group", request=dict(
                owner=base.owner(client), request=request, name="one-component", pools=["kv"]))
            config = json.dumps(dict(resource="state", component="data", pool="kv", rank=None, components=[]))
            intent = json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=2))
            lease = client.kv_sequence_prepare(config, request, intent)
            slots = json.loads(lease.summary_json)["assignment"]["private_slots"]
            producer = lease.begin_kv(slots)
            grant = client.attach_owned_grant(json.dumps(json.loads(producer.capabilities_json)[0]), host=True)
            tensor = torch.utils.dlpack.from_dlpack(grant.dlpack(0, '{"dtype":"u8","shape":[32]}'))
            tensor.fill_(83)
            del tensor
            gc.collect()
            with ThreadPoolExecutor(max_workers=1) as worker:
                closing = worker.submit(lease.close)
                try:
                    with self.assertRaises(TimeoutError):
                        closing.result(0.05)
                finally:
                    grant.close()
                self.assertTrue(json.loads(closing.result(5))["released"])
            self.assertTrue(lease.closed)
            self.assertEqual(client.resolve_request("retire", "static"), request)
            # All capacity can be reused without ending the original request.
            with ThreadPoolExecutor(max_workers=1) as worker:
                allocating = worker.submit(client.kv_sequence_prepare, config, request, intent)
                try:
                    next_lease = allocating.result(5)
                except BaseException:
                    client.cancel_named_request("retire", "static")
                    raise
            client.cancel_named_request("retire", "static")
            self.assertTrue(json.loads(next_lease.close())["released"])
            self.assertTrue(json.loads(next_lease.close())["released"])
            client.end_request_named("retire", "static")

    def test_complete_publication_replay_after_batch_ack(self):
        for queued in (False, True):
            with self.subTest(queued=queued), base.kv_fixture() as (client, _):
                request = client.begin_request("publication-replay", "static")
                config = json.dumps(dict(resource="state", component="data", pool="cpu", rank=None, components=[]))
                lease = client.kv_sequence_prepare(config, request,
                    json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=1)))
                slots = json.loads(lease.summary_json)["assignment"]["private_slots"]
                producer = lease.begin_kv(slots)
                grant = client.attach_owned_grant(json.dumps(json.loads(producer.capabilities_json)[0]), host=True)
                publish = lease.publish_complete_queued if queued else lease.publish_complete
                original = publish([producer], slots, [4101])
                original.wait_submitted(5)
                concurrent = publish([producer], slots, [4101])
                concurrent.wait_submitted(5)
                self.assertFalse(concurrent.done())
                grant.close()
                first = json.loads(original.result(5))  # ACK before the other observer
                self.assertEqual(json.loads(concurrent.result(5)), first)
                replay = publish([producer], slots, [4101])
                self.assertEqual(json.loads(replay.result(5)), first)
                operations = base.call(client, "transfer", request=dict(operation="poll_request",
                    owner=base.owner(client), request=request))["operations"]
                self.assertEqual(len(operations), 2)  # no replay resurrected the group job
                lease.close()
                client.end_request_named("publication-replay", "static")

    def test_complete_publication_keeps_one_batch_across_seal_frames(self):
        import torch
        count = 257  # One more than the native seal RPC's producer limit.
        def configure(config):
            config["pools"][0]["slots"] = count
            config["transfers"]["capacity"] = 512
        with base.kv_fixture(configure=configure) as (client, _):
            request = client.begin_request("seal-frames", "static")
            config = json.dumps(dict(resource="state", component="data", pool="cpu", rank=None, components=[]))
            lease = client.kv_sequence_prepare(config, request,
                json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=count)))
            slots = json.loads(lease.summary_json)["assignment"]["private_slots"]
            producers = []
            for index, slot in enumerate(slots):
                producer = lease.begin_kv([slot])
                producers.append(producer)
                grant = client.attach_owned_grant(json.dumps(json.loads(producer.capabilities_json)[0]), host=True)
                tensor = torch.utils.dlpack.from_dlpack(grant.dlpack(0, '{"dtype":"u8","shape":[32]}'))
                tensor.fill_(index % 251)
                del tensor
                if index < count - 1:
                    grant.close()
            # Only the final frame's physical contributor remains unfinished.
            future = lease.publish_complete_queued(producers, slots, list(range(1000, 1000 + count)))
            future.wait_submitted(5)
            self.assertFalse(future.done())
            operations = base.call(client, "transfer", request=dict(operation="poll_request",
                owner=base.owner(client), request=request))["operations"]
            self.assertEqual(len(operations), count + 2)  # allocation + producers + ONE group
            grant.close()
            result = json.loads(future.result(5))
            self.assertEqual(result["page_count"], count)
            self.assertEqual(result["operations"], [producer.operation for producer in producers])
            self.assertEqual(len(result["results"]), count)
            after = base.call(client, "transfer", request=dict(operation="poll_request",
                owner=base.owner(client), request=request))["operations"]
            self.assertEqual(len(after), count + 1)
            self.assertEqual(base.call(client, "read", resource="state", component="data",
                page_id=1000 + count - 1, pool="cpu")["bytes"], [(count - 1) % 251] * 32)
            lease.close()
            client.end_request_named("seal-frames", "static")

    def test_multi_producer_publication_waits_every_real_fence(self):
        import torch
        with base.kv_fixture() as (client, _):
            request = client.begin_request("multi", "static")
            base.call(client, "register", request=dict(owner=base.owner(client), request=request,
                pools=[dict(config=dict(name="kv", slots=16, page_bytes=32, storage=dict(medium="host")),
                            domain="global", aligned_group="one-component")]))
            base.call(client, "register_aligned_group", request=dict(
                owner=base.owner(client), request=request, name="one-component", pools=["kv"]))
            config = json.dumps(dict(resource="state", component="data", pool="kv", rank=None, components=[]))
            lease = client.kv_sequence_prepare(config, request,
                json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=2)))
            slots = json.loads(lease.summary_json)["assignment"]["private_slots"]
            producers = [lease.begin_kv([slot]) for slot in slots]
            grants = []
            for index, producer in enumerate(producers):
                grant = client.attach_owned_grant(json.dumps(json.loads(producer.capabilities_json)[0]), host=True)
                tensor = torch.utils.dlpack.from_dlpack(grant.dlpack(0, '{"dtype":"u8","shape":[32]}'))
                tensor.fill_(71 + index)
                del tensor
                grants.append(grant)
            gc.collect()
            # Invalid batch coverage must not seal any of the valid producers.
            with self.assertRaises(ValueError):
                lease.publish_many([producers[0]], slots, [201, 202])
            with self.assertRaises(ValueError):
                lease.publish_many([producers[0], producers[0]], slots, [201, 202])
            future = lease.publish_many(producers, slots, [201, 202])
            self.assertFalse(future.done())
            grants[0].close()
            self.assertFalse(future.done())
            grants[1].close()
            result = json.loads(future.result(5))
            self.assertEqual(result["operations"], [producer.operation for producer in producers])
            self.assertEqual(len(result["results"]), 2)
            self.assertEqual(result["page_count"], 2)
            self.assertNotIn("pages", result)
            self.assertTrue(all(row["page_count"] == 1 and "pages" not in row
                                for row in result["results"]))
            for index, page in enumerate((201, 202)):
                self.assertEqual(base.call(client, "read", resource="state", component="data", page_id=page, pool="kv")["bytes"], [71 + index] * 32)
            lease.close()
            client.end_request_named("multi", "static")

    def test_native_input_and_cross_client_scratch_forward_keep_original_scope(self):
        import torch
        with base.kv_fixture() as (client, config):
            request = client.begin_request("input", "static")
            base.call(client, "register", request=dict(owner=base.owner(client), request=request,
                pools=[dict(config=dict(name="kv", slots=16, page_bytes=32, storage=dict(medium="host")),
                            domain="global", aligned_group="one-component")]))
            base.call(client, "register_aligned_group", request=dict(
                owner=base.owner(client), request=request, name="one-component", pools=["kv"]))
            binding = json.dumps(dict(resource="state", component="data", pool="kv", rank=None, components=[]))
            preparing = client.kv_input_prepare(binding, request, [11, 12, 13], [], 2, 1)
            summary = json.loads(preparing.summary_json)
            self.assertEqual(summary["kv_hit_len"], 0)
            self.assertEqual(summary["hash_ids"], [11, 12, 13])
            self.assertEqual(len(summary["content_page_ids"]), 2)
            lease = preparing.finish_alloc(0, 4)
            self.assertEqual(preparing.finish_alloc(0, 4).summary_json, lease.summary_json)
            with self.assertRaises(ValueError):
                preparing.finish_alloc(0, 5)
            slots = json.loads(lease.summary_json)["assignment"]["private_slots"]
            child = base.native.Client(config["socket"])
            try:
                delegated = child.import_kv_forward(lease.export_forward())
                # Multiple denoise writes reuse the original private slots;
                # no history manifest or content Ready is fabricated.
                for value in (3, 7):
                    producer = delegated.begin_kv(slots)
                    imported = lease.import_producer(producer.ticket_json)
                    forged = json.loads(producer.ticket_json)
                    forged["allocation_operation"] += 1
                    with self.assertRaises(ValueError):
                        lease.import_producer(json.dumps(forged))
                    capability = json.loads(producer.capabilities_json)[0]
                    self.assertEqual(capability["owner"], base.owner(client))
                    grant = child.attach_owned_grant(json.dumps(capability), host=True)
                    tensor = torch.utils.dlpack.from_dlpack(grant.dlpack(0, '{"dtype":"u8","shape":[32]}'))
                    tensor.fill_(value)
                    del tensor
                    gc.collect()
                    future = imported.finish_private()
                    self.assertFalse(future.done())
                    grant.close()
                    self.assertEqual(json.loads(future.result(5))["page_count"], 0)
                    self.assertEqual(json.loads(future.result(5))["page_count"], 0)
                    # Private completion ACK retires its operation; an old
                    # producer ticket cannot later become a publication proof.
                    with self.assertRaises(RuntimeError):
                        lease.publish(producer).result(5)
                delegated.close()
            finally:
                child.close()
            lease.close()
            with self.assertRaises(RuntimeError):
                preparing.finish_alloc(0, 4)
            client.end_request_named("input", "static")

    def test_static_prefix_native_write_then_shared_hit_and_cow(self):
        import torch
        with base.kv_fixture() as (client, _):
            request = client.begin_request("first", "static")
            base.call(client, "register", request=dict(owner=base.owner(client), request=request,
                pools=[dict(config=dict(name="kv", slots=16, page_bytes=32, storage=dict(medium="host")),
                            domain="global", aligned_group="one-component")]))
            base.call(client, "register_aligned_group", request=dict(
                owner=base.owner(client), request=request, name="one-component", pools=["kv"]))
            config = json.dumps(dict(resource="state", component="data", pool="kv", rank=None, components=[]))
            intent = lambda read=(), cow=None, private=0: json.dumps(dict(
                read_page_ids=list(read), cow_source_page_id=cow, private_pages=private))
            lease = client.kv_sequence_prepare(config, request, intent(private=2))
            slots = json.loads(lease.summary_json)["assignment"]["private_slots"]
            producer = lease.begin_kv(slots)
            capability = json.loads(producer.capabilities_json)[0]
            grant = client.attach_owned_grant(json.dumps(capability), host=True)
            for index in range(2):
                tensor = torch.utils.dlpack.from_dlpack(grant.dlpack(index, '{"dtype":"u8","shape":[32]}'))
                tensor.fill_(41 + index)
                del tensor
            gc.collect()
            producer.seal(slots, [101, 102])
            future = lease.publish(producer)
            self.assertFalse(future.done())  # seal is not a physical fence
            with self.assertRaises(RuntimeError):
                base.call(client, "read", resource="state", component="data", page_id=101, pool="kv")
            grant.close()
            self.assertEqual(json.loads(future.result(5))["state"], "native_produced")
            lease.close()
            client.end_request_named("first", "static")
            required = client.begin_request("required", "static")
            # Recomputable storage permits LLM cold misses; a consumer asking
            # for an exact immutable prefix must still reject an absent page.
            with self.assertRaisesRegex(RuntimeError, "not found: logical page|required.*prefix"):
                client.kv_sequence_prepare(config, required, intent(read=[101, 102, 999], private=1))
            client.end_request_named("required", "static")
            second = client.begin_request("second", "static")
            hit = client.kv_sequence_prepare(config, second, intent(read=[101, 102, 999], private=1), True)
            assignment = json.loads(hit.summary_json)["assignment"]
            self.assertEqual(assignment["read_slots"], slots)
            self.assertEqual(len(assignment["private_slots"]), 2)
            self.assertEqual(base.call(client, "read", resource="state", component="data", page_id=101, pool="kv")["bytes"], [41] * 32)
            hit.close()
            client.end_request_named("second", "static")
            third = client.begin_request("third", "static")
            cow = client.kv_sequence_prepare(config, third, intent(cow=102, private=1))
            assignment = json.loads(cow.summary_json)["assignment"]
            self.assertNotIn(assignment["cow_slot"], slots)
            client.cancel_named_request("third", "static")
            with self.assertRaises(RuntimeError):
                cow.begin_kv([assignment["cow_slot"]])
            cow.close()
            client.end_request_named("third", "static")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--daemon", type=Path, required=True)
    parser.add_argument("--cuda", action="store_true", help="enable the two-device replica check")
    args = parser.parse_args()
    base.native = base.load_extension(args.library)
    base.daemon_binary = args.daemon
    base.cuda = args.cuda
    unittest.main(argv=[__file__], verbosity=2)
