"""Real native prepared writers: held results, early rejection and drain."""
import argparse
import asyncio
import json
from pathlib import Path
import select
import unittest

import test_native_client as base


async def native_call(owner, operation, **kwargs):
    from omni_flow.utils.native_runtime.asyncio import call_native
    return await call_native(getattr(owner, operation + '_async'),
                             base.native.NativeCompletionPort, **kwargs)



async def drain_held_activation(client, request):
    """Use the shared Rust drain for these activation-only held fixtures.

    Their original writer/grants intentionally survive between activations;
    they have no tensor views, compute receipts or private-tail cleanup.
    """
    assert not getattr(request, 'native_activation_accesses', [])
    row = dict(compute=[], batches=[], waits=[],
        activations=list(request.native_worker_activations), checkpoints=[],
        private=[], claims=[], capabilities=[], closes=[])
    outcomes = await native_call(client, 'finish_compute_borrows', rows=[row])
    assert outcomes == [([], False, [])], outcomes

def make_parent(client, name, capacity=2, declared_full=False, participant_rank=0, kv_config=None):
    request = client.begin_request(name, name)
    kv = dict(resource='state', component='data', pool='cpu', rank=None, components=[])
    if declared_full:
        kv.update(pool=None, components=[dict(component='data', pool='cpu', rank=dict(rank=participant_rank, component=0))],
                  resource_groups=[dict(group_id='full', kind='token_pages', components=[0])])
    if kv_config is not None:
        kv = kv_config
    parent = client.kv_sequence_prepare(
        json.dumps(kv),
        request,
        json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=capacity)),
    )
    slots = json.loads(parent.summary_json)['assignment']['private_slots']
    return parent, slots


class ForwardHandoffTest(unittest.TestCase):
    def test_kv_only_retained_resource_group_preserves_owner_and_cursor(self):
        for kind in ("state_slots", "window_pages", "workspace_slots", "token_pages"):
            def configure(config):
                config["pools"].append(dict(name="aux", slots=16, page_bytes=32,
                    storage=dict(medium="host")))
                config.setdefault("pool_domains", {})["aux"] = "global"
            with self.subTest(kind=kind), base.kv_fixture(configure=configure) as (client, _):
                serving = client.begin_request("serving", "revision")
                request = client.begin_request("hybrid", "session")
                config = dict(resource="state", component="data", pool=None, rank=None,
                    independent_groups=True,
                    components=[dict(component="data", pool=pool, rank=dict(rank=0, component=i))
                                for i, pool in enumerate(("cpu", "aux"))],
                    resource_groups=[dict(group_id="full", kind="token_pages", components=[0]),
                                     dict(group_id="auxiliary", kind=kind, components=[1])])
                intents = [dict(component_index=i, intent=dict(read_page_ids=[],
                    cow_source_page_id=None, private_pages=count)) for i, count in enumerate((3, 2))]
                async def scenario():
                    await native_call(client, "register_serving", request=serving,
                        declaration_json=json.dumps(dict(revision="v1", participants=[0])))
                    lease = await native_call(client, "kv_serving_components_prepare",
                        config_json=json.dumps(config), request=request, intents_json=json.dumps(intents),
                        serving_request=serving, epoch=1)
                    slots = json.loads(lease.local_binding_json("aux"))["slots"]
                    writer = client.forward_producer_guard(lease, slots, "aux")
                    await native_call(writer, "prepare")
                    guard = client.forward_worker_guard(lease.export_forward(), writer.ticket_json,
                        writer.capabilities_json, ["aux"], rank=0, ordinal=0, host=True,
                        sequence_has_history=False, import_lease=True)
                    await native_call(guard, "prepare")
                    original_geometry = guard.prepared_component_slots
                    guard.prepare_checkpoints()
                    for wrong in ("missing", "full"):
                        with self.assertRaisesRegex(ValueError, "differs from native placement"):
                            guard.bind_resource_group(wrong)
                    if kind == "token_pages":
                        with self.assertRaisesRegex(ValueError, "differs from native placement"):
                            guard.bind_resource_group("auxiliary")
                        guard.bind_span(0, 8, slots)
                    else:
                        guard.bind_resource_group("auxiliary")
                        with self.assertRaisesRegex(ValueError, "slots/page size"):
                            guard.bind_span(0, 8, slots)
                    self.assertEqual(guard.prepared_component_slots, original_geometry,
                        'binding an active span/group must preserve complete allocation geometry')
                    guard.retain()
                    for start, end in ((0, 4), (4, 10)):
                        # State sequence positions need not fit in two physical slots.
                        activation = guard.begin_activation(start)
                        placements = guard.component_placements(["aux"], 0)
                        self.assertEqual(placements[0].resource_group, "auxiliary")
                        self.assertEqual(placements[0].resource_kind, kind)
                        with self.assertRaisesRegex(ValueError, "idle prepared writer"):
                            guard.bind_resource_group("auxiliary")
                        activation.record_checkpoint(end, None)
                        with self.assertRaisesRegex(RuntimeError, "not ready"):
                            guard.component_placements(["aux"], 0)
                        await native_call(activation, "wait_checkpoint")
                        self.assertIs(guard.component_placements(["aux"], 0), placements)
                        self.assertEqual(guard.prepared_component_slots, original_geometry)
                        self.assertEqual(guard.cursor, end)
                        self.assertEqual(list(guard.slots), slots)
                        self.assertEqual(guard.producer.ticket_json, writer.ticket_json)
                        self.assertIsNotNone(client.held_forward_worker(writer.ticket_json, 0))
                    guard.record_completion(None)
                    await native_call(guard, "wait_completion")
                    receipt = await native_call(guard.producer, "finish_private")
                    await native_call(receipt, "result", timeout=None)
                    await native_call(guard, "close")
                    self.assertIsNone(client.held_forward_worker(writer.ticket_json, 0))
                    await native_call(writer, "close")
                    await native_call(lease, "close")
                    await native_call(client, "end_request_named", name="hybrid", session="session", cancel=False)
                    await native_call(client, "end_request_named", name="serving", session="revision", cancel=False)
                asyncio.run(asyncio.wait_for(scenario(), 15))
                health = base.call(client, "health")
                self.assertEqual(health["global_private_reserved_pages"], 0)
                self.assertEqual(health["global_private_quarantined_pages"], 0)

    def test_kv_only_held_span_keeps_full_table_and_local_suffix(self):
        from types import SimpleNamespace as NS
        from omni_flow.data_flow.client.forward.handoff import prepare_worker_steps
        from omni_flow.utils.native_runtime.calls import run_async
        from omni_flow.compute_flow.llm.backends.sglang.request_cache import RequestCache
        with base.kv_fixture() as (client, _):
            request = client.begin_request("suffix", "suffix")
            config = json.dumps(dict(resource="state", component="data", pool="cpu", rank=None, components=[]))
            async def scenario():
                lease = await native_call(client, "kv_sequence_prepare", config_json=config,
                    request=request, intent_json=json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=3)))
                slots = json.loads(lease.summary_json)["assignment"]["private_slots"]
                owner = client.forward_producer_guard(lease, slots[1:], "cpu")
                await native_call(owner, "prepare")
                cache = RequestCache.__new__(RequestCache)
                cache.__dict__.update(tp_rank=0, request_rank=0, page_size=2, run_device="cpu",
                    _kv_pool_enabled=lambda: True, _get_extra_info=lambda info: info,
                    params_manager=NS(_resources=None, _native_client=client,
                        model_manifests={"kv_cache": {"components": [{"pool": "cpu"}]}}))
                info = dict(prefix_len=2, slots=list(slots), session_hold=True, sequence_has_history=False,
                    native_forward_handoffs=[dict(first=1, slots=slots[1:], authority=lease.export_forward(),
                        ticket=owner.ticket_json, capabilities=owner.capabilities_json,
                        completion_templates=await native_call(owner, "completion_templates"))])
                req = NS(input_extra_infos={"omni_flow": info})
                await run_async(prepare_worker_steps(cache, req, info), base.native)
                span = req.native_request_accesses[0]
                observed = (list(info["slots"]), span["first"], list(span["slots"]))
                span["activation"].record_checkpoint(4, None)
                await drain_held_activation(client, req)
                guard = span["guard"]
                guard.record_completion(None)
                await native_call(guard, "wait_completion")
                receipt = await native_call(guard.producer, "finish_private")
                await native_call(receipt, "result", timeout=None)
                await native_call(guard, "close")
                await native_call(owner, "close")
                await native_call(lease, "close")
                await native_call(client, "end_request_named", name="suffix", session="suffix", cancel=False)
                self.assertEqual(observed, (slots, 1, slots[1:]))
            asyncio.run(asyncio.wait_for(scenario(), 15))
            self.assertEqual(base.call(client, "health")["global_private_reserved_pages"], 0)

    def test_shared_history_worker_imports_nonzero_publication_delegate(self):
        from types import SimpleNamespace as NS
        from omni_flow.data_flow.client.forward.handoff import prepare_worker_steps
        from omni_flow.utils.native_runtime.calls import run_async
        with base.kv_fixture(configure=lambda config: config.update(metadata_domain='stage-history')) as (client, config):
            worker = base.native.Client(config['socket'])
            parent, slots = make_parent(client, 'stage-history', declared_full=True, participant_rank=2)
            producer = client.forward_producer_guard(parent, slots, 'cpu')
            async def scenario():
                await native_call(producer, 'prepare')
                self.assertEqual(json.loads(producer.ticket_json)['publication_delegate'], 2)
                cache = NS(tp_rank=0, request_rank=2, page_size=2, run_device='cpu',
                    _kv_pool_enabled=lambda: True, params_manager=NS(_resources=None, _native_client=worker,
                        model_manifests={'kv_cache': {'components': [{'pool': 'cpu'}]}}))
                info = dict(prefix_len=0, prefill_len=2, slots=slots, sequence_has_history=False,
                    native_forward_handoff=dict(authority=parent.export_forward(),
                        ticket=producer.ticket_json, capabilities=producer.capabilities_json, first=0,
                        completion_templates=await native_call(producer, 'completion_templates')))
                req = NS(input_extra_infos={'omni_flow': info})
                await run_async(prepare_worker_steps(cache, req, info), base.native)
                guard = req.native_forward_guard
                self.assertEqual(guard.participant_rank, 2)
                self.assertEqual(len(req.native_forward_producers), 1)
                self.assertIsNotNone(req.native_publication)
                guard.record_completion(None)
                await native_call(guard, 'wait_completion')
                done = await native_call(guard.producer, 'finish_private')
                await native_call(done, 'result', timeout=None)
                await native_call(guard, 'close')
                await native_call(producer, 'close')
                await native_call(parent, 'close')
                await native_call(client, 'end_request_named', name='stage-history', session='stage-history', cancel=False)
            try:
                asyncio.run(asyncio.wait_for(scenario(), 15))
                self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)
            finally:
                worker.close()

    def test_native_ingestion_advances_original_cursor_even_after_later_proof_error(self):
        for failure in (False, True):
            with self.subTest(failure=failure), base.kv_fixture(
                    configure=lambda config: config.update(metadata_domain="cursor-ingest")) as (client, config):
                parent, slots = make_parent(client, 'cursor-ingest', capacity=1)
                writer = client.forward_producer_guard(parent, slots, 'cpu')
                worker = base.native.Client(config['socket'])
                async def run():
                    await native_call(writer, 'prepare')
                    guard = worker.forward_worker_guard(parent.export_forward(), writer.ticket_json,
                        writer.capabilities_json, ['cpu'], rank=0, ordinal=0, host=True,
                        sequence_has_history=False, import_lease=True)
                    await native_call(guard, 'prepare')
                    rows = await native_call(worker, 'prepare_forward',
                        operations=[(guard.publication, slots, 'cpu', None)], host=True,
                        parents=[guard.producer.operation])
                    proofs, grants = rows[0]
                    for grant in grants:
                        await native_call(grant, 'close')
                    publication = guard.publication.publish_prefill(2, 0, 2, proofs, slots, [101])
                    book = base.native.NativeGenerationBookkeeping()
                    book.set('all_full_paged_hash_ids', [101])
                    book.set('pending_prefill_pages', [101])
                    book.set('prefill_hash_prefix_len', 2)
                    ledger = base.native.NativePrefillLedger(parent, 0)
                    index = base.native.NativeProofIndex()
                    info = dict(native_prefill_proofs=[proofs[0].ticket_json], native_prefill_end=2)
                    if failure:
                        info['native_complete_proofs'] = [dict(ticket='invalid-ticket', end=3)]
                    ingestion = base.native.NativeForwardIngest.for_bookkeeping(
                        info, 1, 1, 2, 2, book, parent, ledger, index)
                    for _ in range(2):
                        if failure:
                            with self.assertRaisesRegex(RuntimeError, "protocol error"):
                                await native_call(ingestion, 'wait')
                        else:
                            await native_call(ingestion, 'wait')
                        self.assertEqual(book.get('kv_session_offset'), 2)
                        self.assertEqual(book.get('next_unmatch_idx'), 1)
                        self.assertEqual(book.get('prefill_hash_prefix_len'), 0)
                        self.assertEqual(list(book.get('pending_prefill_pages')), [])
                        self.assertEqual(book.get('last_page_id'), 101)
                        self.assertEqual(book.get('_verified_kv_len'), 0)
                    # The scheduler terminal path drains its accepted publication
                    # before frontend verification. Submission ingestion above
                    # deliberately did not wait for that physical completion.
                    await native_call(publication, 'result', timeout=None)
                    self.assertEqual(await native_call(ledger, 'finish'), 2)
                    guard.record_completion(None)
                    await native_call(guard, 'wait_completion')
                    done = await native_call(guard.producer, 'finish_private')
                    await native_call(done, 'result', timeout=None)
                    await native_call(guard, 'close')
                    await native_call(writer, 'close')
                    await native_call(parent, 'close')
                    await native_call(client, 'end_request_named', name='cursor-ingest', session='cursor-ingest', cancel=False)
                    health = base.call(client, 'health')
                    self.assertEqual(health['global_private_reserved_pages'], 0)
                    self.assertEqual(health['global_private_quarantined_pages'], 0)
                try:
                    asyncio.run(asyncio.wait_for(run(), 10))
                finally:
                    worker.close()

    def test_terminal_unpublished_proof_waits_for_physical_worker_and_drains(self):
        self._terminal_unpublished_proof_drains(False)

    def test_cancelled_unpublished_proof_waits_for_physical_worker_and_drains(self):
        self._terminal_unpublished_proof_drains(True)

    def _terminal_unpublished_proof_drains(self, cancelled):
        with base.kv_fixture(configure=lambda config: config.update(metadata_domain="terminal-private")) as (client, config):
            parent, slots = make_parent(client, 'terminal-private')
            owner = client.forward_producer_guard(parent, slots, 'cpu')
            worker = base.native.Client(config['socket'])
            async def exercise():
                await native_call(owner, 'prepare')
                guard = worker.forward_worker_guard(parent.export_forward(), owner.ticket_json,
                    owner.capabilities_json, ['cpu'], rank=0, ordinal=0, host=True,
                    sequence_has_history=False, import_lease=True)
                await native_call(guard, 'prepare')
                proofs = base.native.NativeProofIndex()
                ledger = base.native.NativePrefillLedger(parent, 0)
                bookkeeping = base.native.NativeGenerationBookkeeping()
                bookkeeping.set("prefill_hash_prefix_len", 2)
                bookkeeping.set("pending_prefill_pages", [101])
                bookkeeping.set("all_full_paged_hash_ids", [101])
                def ingest(info):
                    return base.native.NativeForwardIngest.for_bookkeeping(info, 1, 1, 2, 2,
                        bookkeeping, parent, ledger, proofs)
                record = dict(ticket=owner.ticket_json, slots=list(slots), end=1)
                # Validate the entire request receipt before importing proofs.
                with self.assertRaisesRegex(ValueError, "receipt boundary"):
                    ingest(dict(native_complete_proofs=[record], native_prefill_end=3))
                self.assertEqual(len(proofs), 0)
                # A producer import error retains the accepted original proof
                # so cancellation/finalization can still join its physical IO.
                ingestion = ingest(dict(native_complete_proofs=[
                    record, dict(ticket='invalid-ticket', end=1)]))
                # Closed-port rejection must not start importing proofs. The
                # same prepared batch can subsequently be registered normally.
                rejected_port = base.native.NativeCompletionPort()
                rejected_port.close()
                with self.assertRaises(RuntimeError):
                    ingestion.wait_async(event_loop=asyncio.get_running_loop(), port=rejected_port)
                await asyncio.sleep(.02)
                self.assertEqual(len(proofs), 0)
                with self.assertRaisesRegex(RuntimeError, "protocol error"):
                    await native_call(ingestion, 'wait')
                self.assertGreater(len(proofs), 0)
                self.assertEqual(ingestion.progress, (0, 0, 0, None))
                replay = ingest(dict(native_complete_proofs=[record]))
                await native_call(replay, 'wait')
                await native_call(replay, 'wait')
                finishing = asyncio.create_task(native_call(proofs, "finish_private", cancelled=cancelled))
                await asyncio.sleep(.02)
                self.assertFalse(finishing.done(), 'private retirement escaped physical worker completion')
                guard.record_completion(None)
                await native_call(guard, 'close')
                await asyncio.wait_for(finishing, 5)
                self.assertEqual(len(proofs), 0)
                await native_call(owner, 'close', cancel=cancelled)
                await native_call(parent, 'close')
                await native_call(client, 'end_request_named', name='terminal-private', session='terminal-private', cancel=cancelled)
            try:
                asyncio.run(asyncio.wait_for(exercise(), 10))
                health = base.call(client, 'health')
                self.assertEqual(health['global_private_reserved_pages'], 0)
                self.assertEqual(health['global_held_references'], 0)
            finally:
                worker.close()

    def test_failed_kv_preparation_does_not_publish_component_geometry(self):
        with base.kv_fixture() as (client, config):
            worker = base.native.Client(config['socket'])
            async def scenario():
                request = await native_call(client, "begin_request", name="failed-kv-cache", session="failed-kv-cache")
                lease = await native_call(client, "kv_sequence_prepare",
                    config_json=json.dumps(dict(resource="state", component="data", pool="cpu", rank=None, components=[])),
                    request=request, intent_json='{"read_page_ids":[],"cow_source_page_id":null,"private_pages":2}')
                slots = json.loads(lease.summary_json)["assignment"]["private_slots"]
                producer = client.forward_producer_guard(lease, slots, "cpu")
                await native_call(producer, "prepare")
                capabilities = json.loads(producer.capabilities_json)
                invalid = dict(capabilities[0]); invalid['operation'] += 100000
                guard = worker.forward_worker_guard(lease.export_forward(), producer.ticket_json,
                    json.dumps(capabilities + [invalid]), ["cpu"], rank=0, ordinal=0,
                    host=True, sequence_has_history=False, import_lease=True)
                with self.assertRaises(Exception):
                    await native_call(guard, "prepare")
                self.assertEqual(len(guard.grants), 1, 'partial original grants must survive failed prepare')
                for read in (lambda: guard.prepared_component_slots,
                             lambda: guard.component_placements(["cpu"], 0)):
                    with self.assertRaisesRegex(RuntimeError, "not ready"):
                        read()
                await native_call(guard, "close")
                for read in (lambda: guard.prepared_component_slots,
                             lambda: guard.component_placements(["cpu"], 0)):
                    with self.assertRaisesRegex(RuntimeError, "not ready"):
                        read()
                await native_call(producer, "close", cancel=True)
                await native_call(lease, "close")
                await native_call(client, "end_request_named", name="failed-kv-cache", session="failed-kv-cache", cancel=True)
            try:
                asyncio.run(asyncio.wait_for(scenario(), 10))
                self.assertEqual(base.call(client, 'health')['global_private_quarantined_pages'], 0)
            finally:
                worker.close()

    def test_prepared_components_preserve_native_pool_identity(self):
        pools = ["component-left", "component-right"]
        def configure(config):
            for pool in pools:
                config["pools"].append(dict(name=pool, slots=16, page_bytes=32, storage=dict(medium="host")))
                config.setdefault("pool_domains", {})[pool] = "global"
        with base.kv_fixture(configure=configure) as (client, _):
            request = client.begin_request("component-placement", "component-placement")
            config = json.dumps(dict(resource="state", component="data", pool=None, rank=None,
                components=[dict(component="data", pool=pool, rank=dict(rank=0, component=index))
                            for index, pool in enumerate(pools)]))
            blocker = client.kv_sequence_prepare(json.dumps(dict(resource="state", component="data",
                pool=pools[0], rank=None, components=[])), request,
                '{"read_page_ids":[],"cow_source_page_id":null,"private_pages":3}')
            lease = client.kv_sequence_prepare(config, request,
                '{"read_page_ids":[],"cow_source_page_id":null,"private_pages":2}')
            slots = json.loads(lease.summary_json)["assignment"]["private_slots"]
            producer = client.forward_producer_guard(lease, slots, pools[0])
            async def scenario():
                await native_call(producer, "prepare")
                guard = client.forward_worker_guard(lease.export_forward(), producer.ticket_json,
                    producer.capabilities_json, list(reversed(pools)), rank=0, ordinal=0,
                    host=True, sequence_has_history=False, import_lease=True)
                with self.assertRaisesRegex(RuntimeError, "not ready"):
                    _ = guard.prepared_component_slots
                with self.assertRaisesRegex(RuntimeError, "not ready"):
                    guard.component_placements(pools, 0)
                await native_call(guard, "prepare")
                # Exercise the local typed consumer before any JSON getter:
                # this path still enforces original pool/rank/access checks.
                projected = guard.component_placements(pools, 0)
                placement = guard.prepared_component_slots
                rows = json.loads(placement)["components"]
                self.assertIs(projected, guard.component_placements(list(reversed(pools)), 0))
                for actual, expected in zip(projected, rows, strict=True):
                    for field in ("pool", "component_index", "rank", "position_space"):
                        self.assertEqual(getattr(actual, field), expected[field])
                    for field in ("slots", "canonical_positions", "slot_access"):
                        self.assertEqual(getattr(actual, field), tuple(expected[field]))
                    with self.assertRaises(AttributeError):
                        actual.pool = "changed"
                    with self.assertRaises(TypeError):
                        actual.slots[0] = 99
                for wrong_pools, wrong_rank in ((pools, 1), (pools[:1], 0), ([pools[0]] * 2, 0)):
                    with self.assertRaises(ValueError):
                        guard.component_placements(wrong_pools, wrong_rank)
                self.assertEqual(guard.prepared_component_slots, placement)
                self.assertEqual([row["pool"] for row in rows], list(reversed(pools)))
                self.assertEqual([row["component_index"] for row in rows], [1, 0])
                self.assertNotEqual(rows[0]["slots"], rows[1]["slots"])
                with self.assertRaisesRegex(ValueError, "different slot"):
                    _ = guard.prepared_slots
                for row in rows:
                    actual = json.loads(lease.local_binding_json(row["pool"]))
                    self.assertEqual(row["rank"], actual["rank"])
                    self.assertEqual(row["slots"], actual["slots"])
                    self.assertEqual(row["canonical_positions"], list(range(len(actual["slots"]))))
                    self.assertEqual(row["position_space"], "logical")
                guard.record_completion(None)
                await native_call(guard, "close")
                with self.assertRaisesRegex(RuntimeError, "not ready"):
                    _ = guard.prepared_component_slots
                with self.assertRaisesRegex(RuntimeError, "not ready"):
                    guard.component_placements(pools, 0)
                # The borrowed rows remain plain immutable geometry after close,
                # and cannot authorize another compute activation.
                self.assertEqual(projected[0].pool, rows[0]["pool"])
                await native_call(producer, "close", cancel=True)
            asyncio.run(scenario())
            lease.close()
            blocker.close()
            client.end_request_named("component-placement", "component-placement", cancel=True)

    def test_placement_access_comes_from_original_prefix_assignment(self):
        with base.kv_fixture() as (client, _):
            request = client.begin_request("prefix-access", "prefix-access")
            base.call(client, "initialize", resource="state", component="data", page_id=91,
                      pool="cpu", bytes=[39] * 32)
            config = json.dumps(dict(resource="state", component="data", pool="cpu", rank=None, components=[]))
            lease = client.kv_sequence_prepare(config, request,
                '{"read_page_ids":[91],"cow_source_page_id":null,"private_pages":2}')
            assignment = json.loads(lease.summary_json)["assignment"]
            producer = client.forward_producer_guard(lease, assignment["private_slots"], "cpu")
            async def exercise():
                await native_call(producer, "prepare")
                guard = client.forward_worker_guard(lease.export_forward(), producer.ticket_json,
                    producer.capabilities_json, ["cpu"], rank=0, ordinal=0, host=True,
                    sequence_has_history=False, import_lease=True)
                await native_call(guard, "prepare")
                row = json.loads(guard.prepared_component_slots)["components"][0]
                self.assertEqual(row["slots"], assignment["read_slots"] + assignment["private_slots"])
                self.assertEqual(row["canonical_positions"], [0, 1, 2])
                self.assertEqual(row["slot_access"], ["read", "write", "write"])
                # Context-managed non-held writers also bind a writable span.
                # This must not replace the complete cached-prefix engine table.
                guard.bind_span(1, 8, assignment["private_slots"])
                self.assertEqual(list(guard.slots), assignment["private_slots"])
                self.assertEqual(json.loads(guard.prepared_component_slots)["components"][0], row)
                guard.record_completion(None)
                await native_call(guard, "close")
                await native_call(producer, "close", cancel=True)
            asyncio.run(exercise())
            lease.close()
            client.end_request_named("prefix-access", "prefix-access", cancel=True)

    def test_request_writer_groups_host_pools_without_losing_publication_coverage(self):
        self._grouped_request_fences([None, None])

    def test_request_writer_groups_cuda_pools_and_drains_cancelled_stream(self):
        if not base.cuda:
            self.skipTest("requires --cuda")
        self._grouped_request_fences([0, 0])
        self._grouped_request_fences([0, 0], cancel=True)

    def test_request_writer_keeps_distinct_devices_of_one_rank_separate(self):
        import torch
        if not base.cuda or torch.cuda.device_count() < 2:
            self.skipTest("requires two CUDA devices")
        self._grouped_request_fences([0, 0, 1])

    def test_joined_activation_keeps_all_components_and_actual_gpu_fence(self):
        if not base.cuda:
            self.skipTest('requires --cuda')
        self._joined_activation_fences([0, 0])

    def test_joined_activation_keeps_distinct_devices_separate(self):
        import torch
        if not base.cuda or torch.cuda.device_count() < 2:
            self.skipTest('requires two CUDA devices')
        self._joined_activation_fences([0, 0, 1])

    def test_joined_activation_keeps_host_channels_independent(self):
        self._joined_activation_fences([None, None])

    def test_joined_activation_keeps_ranks_separate(self):
        if not base.cuda:
            self.skipTest('requires --cuda')
        self._joined_activation_fences([0, 0], ranks=[0, 1])

    def test_cancelled_joined_activation_retains_all_gpu_ranges(self):
        if not base.cuda:
            self.skipTest('requires --cuda')
        self._joined_activation_fences([0, 0], cancel=True)

    def _joined_activation_fences(self, devices, ranks=None, cancel=False):
        import gc
        import torch
        pools = [f'activation-{i}' for i in range(len(devices))]
        ranks = ranks or [0]*len(devices)
        def configure(config):
            for pool, device in zip(pools, devices):
                config['pools'].append(dict(name=pool, slots=16, page_bytes=32,
                    storage=dict(medium='host') if device is None else dict(medium='device', ordinal=device)))
                config.setdefault('pool_domains', {})[pool] = 'global'
        with base.kv_fixture(configure=configure) as (client, _):
            request = client.begin_request('joined', 'joined')
            serving = client.begin_request('serving', 'serving')
            config = dict(resource='state', component='data', pool=None, rank=None,
                components=[dict(component='data', pool=pool, rank=dict(rank=ranks[i], component=i)) for i,pool in enumerate(pools)])
            async def scenario():
                await native_call(client, 'register_serving', request=serving,
                    declaration_json=json.dumps(dict(revision='v1', participants=sorted(set(ranks)))))
                lease = await native_call(client, 'kv_serving_prepare', config_json=json.dumps(config), request=request,
                    intent_json='{"read_page_ids":[],"cow_source_page_id":null,"private_pages":1}', serving_request=serving, epoch=1)
                slots = json.loads(lease.summary_json)['assignment']['private_slots']
                owner = client.forward_producer_guard(lease, slots, pools[0])
                await native_call(owner, 'prepare')
                rows = await native_call(client, 'prepare_activation_fences', operations=[(lease,slots,pools[0],None)],
                    parents=[owner.producer.operation], serving_request=serving, epoch=1, ordinal=0, host=devices[0] is None, attach=False)
                children, empty = rows[0]
                self.assertFalse(empty)
                self.assertEqual(len(children), 1)
                child = children[0]
                self.assertNotIsInstance(child, Exception)
                self.assertEqual(child.component_indices, list(range(len(devices))))
                caps = json.loads(child.capabilities_json)
                expected = len(devices) if devices[0] is None else len(set(zip(ranks,devices)))
                self.assertEqual(len(caps), expected)
                # Identical replay is valid, changing the join promise is not.
                body = dict(operation='submit_publication_fence_v1', owner=base.owner(client), request=request,
                    producer_operation=child.operation, allocation_operation=json.loads(owner.ticket_json)['allocation_operation'],
                    parent_operation=owner.producer.operation, request_staging=False, joined_completion=True,
                    serving=dict(serving_owner=base.owner(client), serving_request=serving, epoch=1),
                    ranks=[dict(participant=dict(rank=ranks[i],component=i),branch=i,indices=[0]) for i in range(len(devices))])
                base.call(client, 'transfer', request=body)
                with self.assertRaises(Exception):
                    base.call(client, 'transfer', request=dict(body, joined_completion=False))
                mappings = [client.map_pool(request,client.next_id(),p,ordinal=d or 0) for p,d in zip(pools,devices)]
                tensors = [torch.utils.dlpack.from_dlpack(m.dlpack('{"dtype":"u8","shape":[16,32]}')) for m in mappings]
                streams = {d:torch.cuda.Stream(device=d) for d in devices if d is not None}
                grants = []
                for cap in caps:
                    device = devices[pools.index(cap['pool'])]
                    grant = await native_call(client,'attach_owned_grant',capability_json=json.dumps(cap),ordinal=device or 0,host=device is None)
                    grant.authorize_pool_access()
                    grants.append((device,grant))
                for tensor,device in zip(tensors,devices):
                    if device is None:
                        tensor[slots[0]].fill_(17)
                    else:
                        with torch.cuda.device(device),torch.cuda.stream(streams[device]):
                            tensor[slots[0]].fill_(17)
                            torch.cuda._sleep(20_000_000)
                del tensor
                receipt = lease.publish_complete_queued([child],slots,[9302])
                publishing = asyncio.create_task(native_call(receipt,'result',timeout=None))
                await asyncio.sleep(.01)
                self.assertFalse(publishing.done(), 'joined coverage still requires real completion')
                self.assertGreater(base.call(client,'health')['global_private_reserved_pages'],0)
                if cancel:
                    await native_call(client,'cancel_named_request',name='joined',session='joined')
                    self.assertGreater(base.call(client,'health')['global_private_reserved_pages'],0,
                        'cancellation cannot release any component before the joined fence')
                for index,(device,grant) in enumerate(grants):
                    if device is None:
                        await native_call(grant,'close')
                    else:
                        grant.record_completion(streams[device].cuda_stream)
                        await native_call(grant,'wait_completion',timeout=None)
                    if not cancel and index+1 < len(grants):
                        await asyncio.sleep(.005)
                        self.assertFalse(publishing.done(), 'another physical participant is still pending')
                if cancel:
                    with self.assertRaisesRegex(RuntimeError,'cancel'):
                        await publishing
                else:
                    await publishing
                    for pool in pools:
                        self.assertEqual(base.call(client,'read',resource='state',component='data',page_id=9302,pool=pool)['bytes'],[17]*32)
                tensors.clear();gc.collect()
                for mapping in mappings:mapping.close()
                await native_call(owner,'close',cancel=True)
                await native_call(lease,'close')
                await native_call(client,'end_request_named',name='joined',session='joined',cancel=cancel)
                await native_call(client,'end_request_named',name='serving',session='serving',cancel=False)
            asyncio.run(asyncio.wait_for(scenario(),20))
            health = base.call(client,'health')
            self.assertEqual(health['global_private_reserved_pages'],0)
            self.assertEqual(health['global_private_quarantined_pages'],0)

    def _grouped_request_fences(self, devices, cancel=False):
        import gc
        import torch
        pools = [f"writer-{index}" for index in range(len(devices))]
        def configure(config):
            for pool, device in zip(pools, devices):
                config["pools"].append(dict(name=pool, slots=16, page_bytes=32,
                    storage=dict(medium="host") if device is None else dict(medium="device", ordinal=device)))
                config.setdefault("pool_domains", {})[pool] = "global"
        with base.kv_fixture(configure=configure) as (client, _):
            request = client.begin_request("grouped-writer", "grouped-writer")
            config = json.dumps(dict(resource="state", component="data", pool=None, rank=None,
                components=[dict(component="data", pool=pool, rank=dict(rank=0, component=index))
                            for index, pool in enumerate(pools)]))
            lease = client.kv_sequence_prepare(config, request,
                '{"read_page_ids":[],"cow_source_page_id":null,"private_pages":1}')
            slots = json.loads(lease.summary_json)["assignment"]["private_slots"]
            mappings = [client.map_pool(request, client.next_id(), pool, ordinal=device or 0)
                        for pool, device in zip(pools, devices)]
            tensors = [torch.utils.dlpack.from_dlpack(mapping.dlpack('{"dtype":"u8","shape":[16,32]}'))
                       for mapping in mappings]
            streams = {device: torch.cuda.Stream(device=device) for device in devices if device is not None}
            owner = client.forward_producer_guard(lease, slots, pools[0])
            async def scenario():
                await native_call(owner, "prepare")
                capabilities = json.loads(owner.capabilities_json)
                self.assertEqual(len(capabilities), len(set(devices)))
                imported = lease.import_producer(owner.ticket_json)
                self.assertEqual(json.loads(imported.capabilities_json), capabilities)
                self.assertEqual(imported.component_indices, list(range(len(devices))))
                grants = []
                for capability in capabilities:
                    device = devices[pools.index(capability['pool'])]
                    grant = await native_call(client, "attach_owned_grant", capability_json=json.dumps({k: v for k, v in capability.items() if k != "pool"}),
                        ordinal=device or 0, host=device is None, read_only=False)
                    grant.authorize_pool_access()
                    grants.append((device, grant))
                for device, tensor in zip(devices, tensors):
                    if device is None:
                        tensor[slots[0]].fill_(17)
                    else:
                        with torch.cuda.device(device), torch.cuda.stream(streams[device]):
                            tensor[slots[0]].fill_(17)
                            torch.cuda._sleep(20_000_000)
                pending = None
                if cancel:
                    pending = asyncio.create_task(native_call(owner, 'close', cancel=True))
                    await asyncio.sleep(.01)
                    self.assertFalse(pending.done(), "cancellation is not physical completion")
                    self.assertGreater(base.call(client, 'health')['global_private_reserved_pages'], 0)
                for device, grant in grants:
                    if device is None:
                        await native_call(grant, 'close')
                    else:
                        grant.record_completion(streams[device].cuda_stream)
                        await native_call(grant, 'wait_completion', timeout=None)
                if cancel:
                    await pending
                else:
                    publication = lease.publish_complete_queued([imported], slots, [9301])
                    await native_call(publication, 'result', timeout=None)
                    for pool in pools:
                        self.assertEqual(base.call(client, 'read', resource='state', component='data',
                            page_id=9301, pool=pool)['bytes'], [17]*32)
                    await native_call(owner, 'close')
            asyncio.run(asyncio.wait_for(scenario(), 15))
            tensors.clear();gc.collect()
            for mapping in mappings: mapping.close()
            lease.close()
            client.end_request_named('grouped-writer', 'grouped-writer', cancel=cancel)
            health = base.call(client, 'health')
            self.assertEqual(health['global_private_reserved_pages'], 0)
            self.assertEqual(health['global_private_quarantined_pages'], 0)

    def test_prepared_worker_reuses_writer_and_closes_before_parent_release(self):
        from types import SimpleNamespace as NS
        from omni_flow.data_flow.client.forward.handoff import prepare_worker_steps
        from omni_flow.utils.native_runtime.calls import run_async
        from omni_flow.compute_flow.llm.backends.sglang.request_cache import RequestCache
        with base.kv_fixture(configure=lambda config: config.update(metadata_domain="forward-handoff")) as (client, config):
            worker = base.native.Client(config['socket'])
            parent, slots = make_parent(client, 'normal', capacity=4, declared_full=True)
            producer = client.forward_producer_guard(parent, slots, 'cpu')
            async def exercise():
                await native_call(producer, 'prepare')
                guard = worker.forward_worker_guard(parent.export_forward(), producer.ticket_json,
                    producer.capabilities_json, ['cpu'], rank=0, ordinal=0, host=True,
                    sequence_has_history=False, import_lease=True)
                with self.assertRaisesRegex(RuntimeError, "not ready for placement"):
                    _ = guard.prepared_slots
                await native_call(guard, 'prepare')
                self.assertEqual(guard.prepared_slots, slots)
                components = json.loads(guard.prepared_component_slots)
                self.assertEqual(set(components), {"components"})
                self.assertEqual(components["components"], [dict(component_index=0, pool="cpu", rank=0,
                    registered_component='data',
                    slots=slots, canonical_positions=list(range(len(slots))), position_space="logical",
                    slot_access=["write"] * len(slots),
                    resource_group=dict(group_id="full", kind="token_pages"))])
                self.assertEqual(len(guard.grants), 1)
                self.assertFalse(guard.recorded)
                with self.assertRaisesRegex(RuntimeError, "prepared live writer"):
                    guard.record_checkpoint(0, None)
                guard.prepare_checkpoints()
                guard.bind_span(0, 2, slots)
                self.assertEqual(guard.slots, slots)
                with self.assertRaisesRegex(ValueError, "slots/page size"):
                    guard.bind_span(0, 2, [slots[0] + 1000, *slots[1:]])
                with self.assertRaisesRegex(ValueError, "slots/page size"):
                    guard.bind_span(0, 3, slots)
                with self.assertRaisesRegex(ValueError, "position changed"):
                    guard.bind_span(1, 2, slots)
                with self.assertRaisesRegex(ValueError, "outside original span"):
                    guard.begin_activation(len(slots) * 2 + 1)
                guard.retain()
                original_ticket = guard.producer.ticket_json
                duplicate = worker.forward_worker_guard(parent.export_forward(), producer.ticket_json,
                    producer.capabilities_json, ['cpu'], rank=0, ordinal=0, host=True,
                    sequence_has_history=False, import_lease=False)
                with self.assertRaisesRegex((base.native.NativeStale, ValueError), 'retention already exposed or retired|already has another owner'):
                    await native_call(duplicate, 'prepare')
                await native_call(duplicate, 'close')
                self.assertIsNotNone(worker.held_forward_worker(original_ticket, 0),
                    'closing a rejected owner must preserve the registered writer')
                # Drop the engine activation reference; the original native
                # registry still owns the writer and grants between calls.
                del guard
                guard = worker.held_forward_worker(original_ticket, 0)
                self.assertIsNotNone(guard)
                cache = RequestCache.__new__(RequestCache)
                cache.__dict__.update(tp_rank=0, request_rank=0, page_size=2, run_device='cpu',
                    _kv_pool_enabled=lambda: True, _get_extra_info=lambda info: info,
                    params_manager=NS(_resources=None, _native_client=worker,
                        model_manifests={'kv_cache': {'components': [{'pool': 'cpu'}]}}))
                templates = json.loads(await native_call(producer, 'completion_templates'))
                wire = json.dumps(templates)
                guard.bind_completion_templates(0, wire)
                # Reusing immutable descriptors must preserve semantic replay
                # and reject changes rather than trusting a warm owner.
                guard.bind_completion_templates(0, wire)
                guard.bind_completion_templates(0, json.dumps(templates, sort_keys=True, indent=2))
                with self.assertRaisesRegex(ValueError, 'templates changed'):
                    guard.bind_completion_templates(1, wire)
                with self.assertRaisesRegex(RuntimeError, 'protocol error'):
                    guard.bind_completion_templates(0, '{')
                changed = json.loads(wire)
                changed[0]['plan']['parent_operation'] += 1
                with self.assertRaisesRegex(ValueError, 'original allocation or parent'):
                    guard.bind_completion_templates(0, json.dumps(changed))
                changed = json.loads(wire)
                changed[0]['operation_base'] += 1
                with self.assertRaisesRegex(ValueError, 'templates changed'):
                    guard.bind_completion_templates(0, json.dumps(changed))
                guard.bind_completion_templates(0, wire)
                def request_for(prefix):
                    info = dict(prefix_len=prefix, slots=slots, session_hold=True,
                        sequence_has_history=False, native_forward_handoffs=[dict(
                            first=0, slots=slots, authority=parent.export_forward(),
                            ticket=original_ticket, capabilities=producer.capabilities_json,
                            completion_templates=wire)])
                    return NS(input_extra_infos={'omni_flow': info}), info
                async def reject_contender(prefix, message):
                    rejected, info = request_for(prefix)
                    with self.assertRaisesRegex((RuntimeError, ValueError), message):
                        await run_async(prepare_worker_steps(cache, rejected, info), base.native)
                    self.assertEqual(rejected.native_forward_guards, [])
                    self.assertNotIn('native_forward_guard', info)
                    # Execute the shared native drain. A failed claimant
                    # owns no activation and cannot close the held writer.
                    await drain_held_activation(worker, rejected)
                    self.assertFalse(guard.recorded)
                    self.assertTrue(all(not grant.closed for grant in guard.grants))
                    self.assertIsNotNone(worker.held_forward_worker(original_ticket, 0))
                receipts = []
                for cursor in range(4):
                    accepted, info = request_for(cursor)
                    await run_async(prepare_worker_steps(cache, accepted, info), base.native)
                    self.assertEqual(len(accepted.native_forward_guards), 1)
                    self.assertEqual(accepted.native_forward_guard.producer.ticket_json, original_ticket)
                    activation = accepted.native_worker_activations[0]
                    for previous in receipts:
                        with self.assertRaisesRegex(ValueError, 'different or completed activation'):
                            previous.record_checkpoint(cursor + 1, None)
                    for previous in receipts:
                        await native_call(previous, 'wait_checkpoint')
                    # Old cleanup receipts cannot consume a newer activation's
                    # unrecorded checkpoint, even on the exact same writer.
                    with self.assertRaisesRegex(RuntimeError, 'no pending activation checkpoint'):
                        await native_call(activation, 'wait_checkpoint')
                    await reject_contender(cursor, 'idle prepared owner')
                    with self.assertRaisesRegex(ValueError, "not idle"):
                        guard.begin_activation(cursor)
                    guard.bind_stream(None)
                    with self.assertRaisesRegex(ValueError, "exceeds original span"):
                        guard.record_checkpoint(len(slots) * 2 + 1, None)
                    self.assertEqual(json.loads(guard.prepared_component_slots), components)
                    activation.record_checkpoint(cursor + 1, None)
                    with self.assertRaisesRegex(RuntimeError, "not ready for placement"):
                        _ = guard.prepared_component_slots
                    with self.assertRaisesRegex(RuntimeError, "not ready for compute"):
                        guard.bind_stream(None)
                    with self.assertRaisesRegex(ValueError, "prepared live writer"):
                        activation.record_checkpoint(cursor + 1, None)
                    await asyncio.gather(native_call(activation, 'wait_checkpoint'),
                                         native_call(activation, 'wait_checkpoint'))
                    await drain_held_activation(worker, accepted)
                    receipts.append(activation)
                    self.assertEqual(guard.cursor, cursor + 1)
                    await reject_contender(cursor, 'cursor changed')
                    with self.assertRaisesRegex(ValueError, "cursor changed"):
                        guard.begin_activation(cursor)
                    self.assertFalse(guard.recorded)
                    self.assertFalse(guard.poll())
                    self.assertEqual(guard.producer.ticket_json, original_ticket)
                    self.assertTrue(all(not grant.closed for grant in guard.grants))
                guard.record_completion(None)
                with self.assertRaisesRegex(RuntimeError, "not ready for placement"):
                    _ = guard.prepared_slots
                await native_call(guard, 'wait_completion')
                result = await native_call(guard.producer, 'finish_private')
                await native_call(result, 'result', timeout=None)
                await native_call(guard, 'close')
                await native_call(guard, 'close')
                for activation in receipts:
                    await native_call(activation, 'wait_checkpoint')
                self.assertTrue(guard.poll())
                with self.assertRaisesRegex(RuntimeError, "not ready for placement"):
                    _ = guard.prepared_component_slots
                with self.assertRaisesRegex(ValueError, "active writer"):
                    guard.bind_completion_templates(0, wire)
                self.assertIsNone(worker.held_forward_worker(original_ticket, 0))
                await native_call(producer, 'close')
                await native_call(producer, 'close')
            asyncio.run(asyncio.wait_for(exercise(), 10))
            parent.close()
            client.end_request_named('normal', 'normal')
            self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)
            self.assertEqual(base.call(client, 'health')['global_private_quarantined_pages'], 0)
            worker.close()

    def test_backend_discards_private_tail_after_worker_completion(self):
        from omni_flow.data_flow.client.forward.handoff import close_producer_steps
        from omni_flow.utils.native_runtime.calls import run_async
        with base.kv_fixture(configure=lambda c: c.update(metadata_domain="private-tail")) as (client, config):
            worker = base.native.Client(config["socket"])
            parent, slots = make_parent(client, "private-tail")
            producer = client.forward_producer_guard(parent, slots, "cpu")
            async def exercise():
                await native_call(producer, "prepare")
                guard = worker.forward_worker_guard(parent.export_forward(), producer.ticket_json,
                    producer.capabilities_json, ["cpu"], rank=0, ordinal=0, host=True,
                    sequence_has_history=False, import_lease=True)
                capability = json.loads(producer.capabilities_json)[0]
                await native_call(guard, "prepare")
                guard.bind_stream(None)
                guard.record_completion(None)
                await native_call(guard, "close")
                await run_async(close_producer_steps(producer, discard_private=True), base.native)
                await native_call(producer, "close")
                return capability
            capability = asyncio.run(asyncio.wait_for(exercise(), 10))
            proof = dict(operation='private_native_producer_retired', owner=capability['owner'],
                         request=capability['request'], producer_operation=capability['operation'])
            self.assertTrue(base.call(client, 'transfer', request=proof)['retired'])
            parent.close()
            client.end_request_named("private-tail", "private-tail")
            with self.assertRaises(base.native.NativeNotFound):
                base.call(client, 'transfer', request=proof)
            health = base.call(client, "health")
            self.assertEqual(health["global_private_reserved_pages"], 0)
            self.assertEqual(health["global_private_quarantined_pages"], 0)
            worker.close()

    def test_worker_borrow_reuses_original_snapshot_without_metadata_rpc(self):
        with base.kv_fixture(configure=lambda c: c.update(metadata_domain="borrow-no-rpc")) as (client, config):
            parent, slots = make_parent(client, 'borrow-no-rpc')
            producer = client.forward_producer_guard(parent, slots, 'cpu')
            calls = []
            with base.rpc_barrier_proxy(config['socket'], calls.append) as endpoint:
                worker = base.native.Client(endpoint)
                async def exercise():
                    await native_call(producer, 'prepare')
                    authority = parent.export_forward()
                    guard = worker.forward_worker_guard(authority, producer.ticket_json,
                        producer.capabilities_json, ['cpu'], rank=0, ordinal=0, host=True,
                        sequence_has_history=False, import_lease=True)
                    calls.clear()
                    await native_call(guard, 'prepare')
                    for _ in range(16):
                        await native_call(guard, 'prepare')
                    self.assertEqual(calls, [], 'prepared authority import submitted metadata IO')
                    self.assertFalse(hasattr(guard, "lease"))
                    self.assertIsNotNone(guard.publication)
                    guard.record_completion(None)
                    await native_call(guard, 'wait_completion')
                    result = await native_call(guard.producer, 'finish_private')
                    await native_call(result, 'result', timeout=None)
                    calls.clear()
                    await native_call(guard, 'close')
                    self.assertEqual(calls, [], 'borrowed close released the parent snapshot')
                    # Backend authority remains intact after the worker closes.
                    self.assertEqual(json.loads(parent.export_forward())['operation'],
                                     json.loads(authority)['operation'])
                    await native_call(producer, 'close')
                asyncio.run(asyncio.wait_for(exercise(), 10))
                worker.close()
            parent.close()
            client.end_request_named('borrow-no-rpc', 'borrow-no-rpc')
            self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)

    def test_opaque_prefill_publication_preserves_backend_snapshot(self):
        with base.kv_fixture(configure=lambda c: c.update(metadata_domain="opaque-prefill")) as (client, config):
            parent, slots = make_parent(client, 'opaque-prefill', capacity=1)
            producer = client.forward_producer_guard(parent, slots, 'cpu')
            import threading
            import time
            entered, release = threading.Event(), threading.Event()
            def before_request(payload):
                if payload.get("request", {}).get("operation") in ("seal_native_producer", "seal_native_producer_batch", "submit_joint") and not release.is_set():
                    entered.set()
                    if not release.wait(3):
                        raise RuntimeError("publication did not return before its MM submission")
            with base.rpc_barrier_proxy(config['socket'], before_request) as endpoint:
                worker = base.native.Client(endpoint)
                async def exercise():
                    await native_call(producer, 'prepare')
                    original = json.loads(parent.export_forward())['operation']
                    guard = worker.forward_worker_guard(parent.export_forward(), producer.ticket_json,
                        producer.capabilities_json, ['cpu'], rank=0, ordinal=0, host=True,
                        sequence_has_history=False, import_lease=True)
                    await native_call(guard, 'prepare')
                    publication = guard.publication
                    self.assertFalse(hasattr(guard, 'lease'))
                    for field in ('summary_json', 'matched', 'version', 'prepare', 'export_forward', 'close'):
                        self.assertFalse(hasattr(publication, field), field)
                    with self.assertRaisesRegex(ValueError, 'only creates request publication receipts'):
                        await native_call(worker, 'prepare_forward',
                            operations=[(publication, slots, 'cpu', None)], host=True)
                    rows = await native_call(worker, 'prepare_forward',
                        operations=[(publication, slots, 'cpu', None)], host=True,
                        parents=[guard.producer.operation])
                    proofs, grants = rows[0]
                    self.assertEqual(len(proofs), 1)
                    self.assertFalse(isinstance(proofs[0], BaseException), repr(proofs[0]))
                    for grant in grants:
                        await native_call(grant, 'close')
                    started = time.perf_counter()
                    future = publication.publish_prefill(2, 0, 2, proofs, slots, [101])
                    elapsed = time.perf_counter() - started
                    self.assertGreater(proofs[0].operation, 0)
                    try:
                        self.assertLess(elapsed, 0.2, "scheduler waited for MM submission")
                        for _ in range(1000):
                            if entered.is_set():
                                break
                            await asyncio.sleep(0.001)
                        self.assertTrue(entered.is_set(), "seal did not reach the real MM boundary")
                    finally:
                        release.set()
                    await native_call(future, 'result', timeout=None)
                    guard.record_completion(None)
                    await native_call(guard, 'wait_completion')
                    result = await native_call(guard.producer, 'finish_private')
                    await native_call(result, 'result', timeout=None)
                    await native_call(guard, 'close')
                    await native_call(producer, 'close')
                    with self.assertRaisesRegex(RuntimeError, 'not active'):
                        publication.publish_prefill(2, 0, 2, [], slots, [])
                    with self.assertRaisesRegex(RuntimeError, 'not active'):
                        await native_call(worker, 'prepare_forward',
                            operations=[(publication, slots, 'cpu', None)], host=True,
                            parents=[guard.producer.operation])
                    self.assertEqual(json.loads(parent.export_forward())['operation'], original)
                asyncio.run(asyncio.wait_for(exercise(), 15))
                parent.close()
                client.end_request_named('opaque-prefill', 'opaque-prefill')
                self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)
                worker.close()

    def test_parent_cancel_waits_for_borrowed_worker_physical_drain(self):
        with base.kv_fixture(configure=lambda c: c.update(metadata_domain="borrow-cancel")) as (client, config):
            parent, slots = make_parent(client, 'borrow-cancel')
            producer = client.forward_producer_guard(parent, slots, 'cpu')
            worker = base.native.Client(config['socket'])
            async def exercise():
                await native_call(producer, 'prepare')
                guard = worker.forward_worker_guard(parent.export_forward(), producer.ticket_json,
                    producer.capabilities_json, ['cpu'], rank=0, ordinal=0, host=True,
                    sequence_has_history=False, import_lease=True)
                await native_call(guard, 'prepare')
                self.assertTrue(producer.defer_private_retirement(producer.ticket_json))
                close = asyncio.create_task(native_call(producer, 'close', cancel=True))
                await asyncio.sleep(0.03)
                self.assertFalse(close.done(), 'parent cancellation bypassed a live writer grant')
                await native_call(guard, 'close')
                await close
            asyncio.run(asyncio.wait_for(exercise(), 10))
            parent.close()
            client.end_request_named('borrow-cancel', 'borrow-cancel', cancel=True)
            self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)
            self.assertEqual(base.call(client, 'health')['global_private_quarantined_pages'], 0)
            worker.close()

    def test_cancelled_prepare_observer_keeps_original_guard_cleanup(self):
        with base.kv_fixture(configure=lambda config: config.update(metadata_domain="forward-handoff")) as (client, _):
            parent, slots = make_parent(client, 'cancel-before-delivery')
            guard = client.forward_producer_guard(parent, slots, 'cpu')
            loop = asyncio.new_event_loop()
            port = base.native.NativeCompletionPort()
            try:
                future = guard.prepare_async(event_loop=loop, port=port)
                ready, _, _ = select.select([port.fileno()], [], [], 5)
                self.assertTrue(ready)
                self.assertTrue(future.cancel())
                port.close()
                # No worker has imported any participant. Cancellation must
                # settle actual native channels without inventing a GPU fence.
                asyncio.run(asyncio.wait_for(native_call(guard, 'close', cancel=True), 10))
                parent.close()
                client.end_request_named('cancel-before-delivery', 'cancel-before-delivery', cancel=True)
                self.assertEqual(base.call(client, 'health')['global_private_quarantined_pages'], 0)
            finally:
                port.close()
                loop.close()

    def test_worker_observer_cancellation_keeps_grants_for_explicit_drain(self):
        with base.kv_fixture(configure=lambda config: config.update(metadata_domain="forward-handoff")) as (client, config):
            parent, slots = make_parent(client, 'worker-cancel')
            producer = client.forward_producer_guard(parent, slots, 'cpu')
            asyncio.run(native_call(producer, 'prepare'))
            worker = base.native.Client(config['socket'])
            guard = worker.forward_worker_guard(parent.export_forward(), producer.ticket_json,
                producer.capabilities_json, ['cpu'], rank=0, ordinal=0, host=True,
                sequence_has_history=False, import_lease=True)
            loop, port = asyncio.new_event_loop(), base.native.NativeCompletionPort()
            try:
                pending = guard.prepare_async(event_loop=loop, port=port)
                self.assertTrue(select.select([port.fileno()], [], [], 5)[0])
                self.assertTrue(pending.cancel())
                port.close()
                self.assertEqual(len(guard.grants), 1)
                asyncio.run(native_call(guard, 'close'))
                # Observer cancellation does not cancel accepted preparation.
                # Actual explicit close/drain makes cached geometry unavailable.
                with self.assertRaisesRegex(RuntimeError, "not ready"):
                    _ = guard.prepared_component_slots
                with self.assertRaisesRegex(RuntimeError, "not ready"):
                    guard.component_placements(['cpu'], 0)
                async def finish():
                    result = await native_call(producer.producer, 'finish_private')
                    await native_call(result, 'result', timeout=None)
                    await native_call(producer, 'close')
                asyncio.run(finish())
                parent.close()
                client.end_request_named('worker-cancel', 'worker-cancel')
                self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)
                self.assertEqual(base.call(client, 'health')['global_private_quarantined_pages'], 0)
            finally:
                port.close(); loop.close(); worker.close()

    def test_failed_attach_keeps_successful_sibling_until_real_close(self):
        with base.kv_fixture(configure=lambda config: config.update(metadata_domain="forward-handoff")) as (client, config):
            parent, slots = make_parent(client, 'partial')
            producer = client.forward_producer_guard(parent, slots, 'cpu')
            worker = base.native.Client(config['socket'])
            async def exercise():
                await native_call(producer, 'prepare')
                caps = json.loads(producer.capabilities_json)
                bad = dict(caps[0]); bad['operation'] += 100000
                guard = worker.forward_worker_guard(parent.export_forward(), producer.ticket_json,
                    json.dumps(caps + [bad]), ['cpu'], rank=0, ordinal=0, host=True,
                    sequence_has_history=False, import_lease=True)
                with self.assertRaises(Exception):
                    await native_call(guard, 'prepare')
                self.assertEqual(len(guard.grants), 1, 'successful sibling was discarded')
                await native_call(guard, 'close')
                await native_call(producer, 'close', cancel=True)
            asyncio.run(asyncio.wait_for(exercise(), 10))
            parent.close()
            client.end_request_named('partial', 'partial', cancel=True)
            self.assertEqual(base.call(client, 'health')['global_private_quarantined_pages'], 0)
            worker.close()

    @unittest.skipUnless(__import__('os').environ.get('HANDOFF_TEST_CUDA') == '1', 'explicit CUDA run')
    def test_gpu_kv_only_guard_keeps_actual_completion_before_release(self):
        import torch
        with base.kv_fixture(device=True) as (client, config):
            worker = base.native.Client(config['socket'])
            request = client.begin_request('gpu-handoff', 'gpu-handoff')
            parent = client.kv_sequence_prepare(json.dumps(dict(resource='state', component='data',
                pool='gpu', rank=None, components=[])), request,
                '{"read_page_ids":[],"cow_source_page_id":null,"private_pages":1}')
            slots = json.loads(parent.summary_json)['assignment']['private_slots']
            mapping = client.map_pool(request, client.next_id(), 'gpu')
            view = torch.utils.dlpack.from_dlpack(mapping.dlpack('{"dtype":"u8","shape":[16,32]}'))
            producer = client.forward_producer_guard(parent, slots, 'gpu')
            async def exercise():
                await native_call(producer, 'prepare')
                guard = worker.forward_worker_guard(parent.export_forward(), producer.ticket_json,
                    producer.capabilities_json, ['gpu'], rank=0, ordinal=0, host=False,
                    sequence_has_history=False, import_lease=True)
                await native_call(guard, 'prepare')
                self.assertEqual(guard.slots, slots)
                stream = torch.cuda.current_stream(0)
                guard.prepare_checkpoints()
                guard.bind_span(0, 8, slots)
                guard.retain()
                previous = None
                for start, end, value in ((0, 2, 31), (2, 4, 73)):
                    activation = guard.begin_activation(start)
                    guard.bind_stream(stream.cuda_stream)
                    if previous is not None:
                        with self.assertRaisesRegex(ValueError, "different or completed activation"):
                            previous.record_checkpoint(end, stream.cuda_stream)
                    torch.cuda._sleep(20_000_000)
                    view[slots[0]].fill_(value)
                    activation.record_checkpoint(end, stream.cuda_stream)
                    await native_call(activation, "wait_checkpoint")
                    self.assertEqual(guard.cursor, end)
                    self.assertFalse(guard.recorded)
                    self.assertTrue(torch.all(view[slots[0]].cpu() == value).item())
                    self.assertIsNotNone(worker.held_forward_worker(producer.ticket_json, 0))
                    previous = activation
                guard.record_completion(stream.cuda_stream)
                await native_call(guard, 'wait_completion')
                self.assertTrue(guard.poll())
                self.assertTrue(torch.all(view[slots[0]].cpu() == 73).item())
                future = await native_call(guard.producer, 'finish_private')
                await native_call(future, 'result', timeout=None)
                await native_call(guard, 'close')
                await native_call(producer, 'close')
            asyncio.run(asyncio.wait_for(exercise(), 10))
            del view
            mapping.close()
            parent.close()
            client.end_request_named('gpu-handoff', 'gpu-handoff')
            self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)
            self.assertEqual(base.call(client, 'health')['global_private_quarantined_pages'], 0)
            worker.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    parser.add_argument('--cuda', action='store_true')
    args = parser.parse_args()
    base.cuda = args.cuda
    base.native = base.load_extension(args.library.resolve(strict=True))
    base.daemon_binary = args.daemon.resolve(strict=True)
    unittest.main(argv=[__file__], verbosity=2)
