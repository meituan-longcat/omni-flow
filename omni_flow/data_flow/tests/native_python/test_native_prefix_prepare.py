"""Native prefix continuation: business contracts and real MM ownership."""
import argparse
import asyncio
import contextvars
import json
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
import test_native_client as base


def provider_for(client):
    from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
    return DataFlowV2Sequence(SimpleNamespace(
        parameter_name=lambda name: 'resource:' + name,
        _native_client=client, resolve_request=client.resolve_request),
        dict(kv=dict(resource='state', component='data', pool='cpu',
                    rank=dict(rank=0, component=0), components=[]), kv_page_size=2))


class PrefixPrepareTest(unittest.TestCase):
    def test_staged_input_validation_retains_rows_until_matching_success(self):
        from omni_flow.data_flow.client.protocol.sequence import SequenceIO, PrepareRequest, PublishRequest
        from omni_flow.utils.native_runtime.asyncio import call_native
        with base.kv_fixture() as (client, _):
            provider = provider_for(client)
            io = SequenceIO(provider)
            client.begin_request('staged', 'staged')
            history = {'ids': [1, 2], 'other': [3]}
            staged = PublishRequest('staged', 'staged', history=history, lease='held-source')
            io.stage_input(staged)
            request = PrepareRequest('staged', 'staged')
            async def exercise():
                async with io._gate.scope_async('staged'):
                    with self.assertRaisesRegex(ValueError, 'inconsistent row counts'):
                        await call_native(io._state.prepare_input_async, base.native.NativeCompletionPort,
                                          request=request, **io._native_lifecycle())
                    self.assertIs(io._state.staged('staged', 'staged'), staged)
                    history['other'].append(4)
                    folded, token = await call_native(io._state.prepare_input_async, base.native.NativeCompletionPort,
                                                     request=request, **io._native_lifecycle())
                    self.assertEqual(folded.extend_len, 2)
                    self.assertEqual(folded.parent_lease, 'held-source')
                    self.assertIs(io._state.staged('staged', 'staged'), staged)
                    # A nonmatching preparation cannot consume the staged owner.
                    io._state.finish_prepare(request, token)
                    self.assertIs(io._state.staged('staged', 'staged'), staged)
                    io._state.finish_prepare(folded, token)
                    self.assertIsNone(io._state.staged('staged', 'staged'))
            asyncio.run(exercise())
            client.end_request_named('staged', 'staged')

    def test_native_batch_rolls_back_partial_allocation_and_can_retry(self):
        from omni_flow.data_flow.client.protocol.sequence import MatchAllocManyRequest, PageListIntent, SequenceIO, PublishRequest
        from omni_flow.data_flow.client.allocation import PageAllocationIntent
        with base.kv_fixture() as (client, _):
            provider = provider_for(client)
            client.begin_request('batch', 'batch')
            io = SequenceIO(provider)
            staged = PublishRequest('batch', 'batch', history={'ids': [1]}, lease='retained-input')
            io.stage_input(staged)
            def item(name, pages):
                return PageListIntent(name, 'kv_cache', 2, PageAllocationIntent((), None, pages))
            async def exercise():
                failed = MatchAllocManyRequest('batch', 'batch', (item('accepted', 1), item('invalid', 65537)))
                with self.assertRaises(Exception):
                    await io.match_alloc_many_async(failed)
                self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)
                valid = MatchAllocManyRequest('batch', 'batch', (item('left', 1), item('right', 2)))
                result = await io.match_alloc_many_async(valid)
                self.assertIs(io._state.staged('batch', 'batch'), staged)
                self.assertEqual(tuple(result), ('left', 'right'))
                left = result['left'].assignment.private_slots
                right = result['right'].assignment.private_slots
                self.assertEqual((len(left), len(right)), (1, 2))
                self.assertFalse(set(left) & set(right))
                for prepared in result.values():
                    self.assertIn(prepared.lease, provider._handles[('batch', 'batch')])
                await provider.prepare_finish_async('batch', 'batch')
                self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)
            asyncio.run(exercise())
            client.end_request_named('batch', 'batch')

    def test_sequence_cancel_uses_native_named_request_owner(self):
        with base.kv_fixture() as (client, _):
            provider = provider_for(client)
            provider.manager.native_cancel_binding = lambda: client
            client.begin_request('cancel-sequence', 'cancel-sequence')
            result = asyncio.run(provider.cancel_async(req_id='cancel-sequence', session_id='cancel-sequence'))
            self.assertIsInstance(result, dict)
            client.end_request_named('cancel-sequence', 'cancel-sequence', cancel=True)

    def test_typed_input_snapshot_preserves_signed_identity_and_is_detached(self):
        from omni_flow.utils.native_runtime.asyncio import call_native
        with base.kv_fixture() as (client, _):
            numeric = client.begin_request('typed', 'typed')
            config = provider_for(client).config['kv']
            ids = (-(1 << 100), 0, (1 << 100))
            async def exercise():
                matched = await call_native(client.kv_input_prepare_async,
                    base.native.NativeCompletionPort, config_json=json.dumps(config),
                    request=numeric, input_ids=ids, hash_ids=(), page_size=2, budget=0)
                first = matched.snapshot
                self.assertEqual(first['input_ids'], ids)
                self.assertEqual(first['hash_ids'], ids)
                self.assertIs(first['input_ids'], first['hash_ids'])
                self.assertEqual(first['total_len'], 3)
                self.assertEqual(first['kv_hit_len'], 0)
                self.assertEqual(len(first['content_page_ids']), 2)
                first['input_ids'] = ()
                self.assertEqual(matched.snapshot['input_ids'], ids)
                self.assertTrue(all(type(x) is int for x in matched.snapshot['hash_ids']))
                static = await call_native(client.kv_static_prepare_async,
                    base.native.NativeCompletionPort, config_json=json.dumps(config),
                    request=numeric, intent_json=json.dumps(dict(read_page_ids=[],
                        cow_source_page_id=None, private_pages=1)), page_size=2)
                self.assertEqual(static.snapshot, dict(kv_hit_len=0, content_page_ids=()))
                distinct = await call_native(client.kv_input_prepare_async,
                    base.native.NativeCompletionPort, config_json=json.dumps(config),
                    request=numeric, input_ids=ids, hash_ids=tuple(reversed(ids)), page_size=2)
                snapshot = distinct.snapshot
                self.assertEqual(snapshot['input_ids'], ids)
                self.assertEqual(snapshot['hash_ids'], tuple(reversed(ids)))
                self.assertIsNot(snapshot['input_ids'], snapshot['hash_ids'])
            asyncio.run(exercise())
            client.end_request_named('typed', 'typed')

    def test_prepare_identity_dto_reuses_only_immutable_normalized_rows(self):
        from omni_flow.data_flow.client.protocol.sequence import PrepareRequest
        with base.kv_fixture() as (client, _):
            provider = provider_for(client)
            for mutable in (False, True):
                for distinct in (False, True):
                    name = f'identity-{mutable}-{distinct}'
                    client.begin_request(name, name)
                    original = (-(1 << 100), 0, 1 << 100)
                    ids = list(original) if mutable else original
                    hashes = tuple(reversed(original)) if distinct else ()
                    async def select(prepared):
                        if mutable:
                            ids[0] = 17
                        self.assertEqual(prepared.input_ids, original)
                        self.assertEqual(prepared.hash_ids, hashes or original)
                        self.assertIsInstance(prepared.input_ids, base.native.NativeSequenceIds)
                        if not distinct:
                            self.assertIs(prepared.hash_ids, prepared.input_ids)
                        self.assertTrue(all(type(value) is int for value in prepared.input_ids))
                        return 0
                    request = PrepareRequest(name, name, history=False, input_ids=ids,
                                             hash_ids=hashes, select_prefix=select)
                    prepared = asyncio.run(provider.prepare_async(request))
                    self.assertEqual(prepared.input_ids, original)
                    self.assertIn(prepared.lease, provider._handles[(name, name)])
                    asyncio.run(provider.prepare_finish_async(name, name))
                    client.end_request_named(name, name)
                    self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)


    def test_integer_buffer_snapshot_layout_range_and_ownership(self):
        import gc
        import numpy as np
        for dtype in (np.int8, np.uint8, np.int16, np.uint16,
                      np.int32, np.uint32, np.int64, np.uint64):
            for stride in (1, 2, -1):
                with self.subTest(dtype=dtype, stride=stride):
                    limits = np.iinfo(dtype)
                    source = np.array([limits.min, 1, 2, limits.max], dtype=dtype)[::stride]
                    expected = source.tolist()
                    rows = base.native.NativeSequenceIds.from_buffer(source)
                    source[:] = 0
                    del source
                    gc.collect()
                    self.assertEqual(rows.tolist(), expected)
        self.assertEqual(base.native.NativeSequenceIds.from_buffer(
            np.array([], dtype=np.int64)).tolist(), [])
        readonly = np.array([-(1 << 63), (1 << 63) - 1], dtype=np.int64)
        readonly.flags.writeable = False
        self.assertEqual(base.native.NativeSequenceIds.from_buffer(readonly).tolist(), readonly.tolist())
        for source in (np.array([1.5]), np.array([True]), np.array([object()]),
                       np.array([1], dtype=np.dtype('i8').newbyteorder('S')), [1, 2]):
            with self.subTest(source=repr(source)):
                with self.assertRaisesRegex(ValueError, 'native-endian'):
                    base.native.NativeSequenceIds.from_buffer(source)
        with self.assertRaisesRegex(ValueError, 'one-dimensional'):
            base.native.NativeSequenceIds.from_buffer(np.zeros((2, 2), dtype=np.int32))



    def test_native_identity_rows_remain_native_across_prepare_and_after_cleanup(self):
        from omni_flow.data_flow.client.protocol.sequence import PrepareRequest
        from omni_flow.utils.native_runtime.asyncio import call_native
        class Index:
            calls = 0
            def __index__(self):
                self.calls += 1
                return -(1 << 100)
        value = Index()
        mutable = [value, 0, (1 << 100)]
        rows = base.native.NativeSequenceIds(mutable)
        mutable[1] = 99
        self.assertEqual(rows.tolist(), [-(1 << 100), 0, (1 << 100)])
        self.assertEqual(value.calls, 1)
        self.assertIsInstance(rows[:], base.native.NativeSequenceIds)
        ids, hashes = base.native.NativeSequenceIds.capture_pair(rows, (), ())
        self.assertEqual(ids, rows)
        self.assertEqual(hashes, rows)
        ids, hashes = base.native.NativeSequenceIds.capture_pair(rows, rows, (7,))
        self.assertEqual(ids, rows.tolist() + [7])
        self.assertEqual(hashes, ids)
        ids, hashes = base.native.NativeSequenceIds.capture_pair(rows, (3, 2, 1), (7,))
        self.assertEqual(ids, rows.tolist() + [7])
        self.assertEqual(hashes, (3, 2, 1, 7))
        self.assertEqual(rows[::-1], ((1 << 100), 0, -(1 << 100)))
        with self.assertRaises(OverflowError):
            base.native.NativeSequenceIds([1 << 127])
        with base.kv_fixture() as (client, _):
            provider = provider_for(client)
            numeric = client.begin_request('native-rows', 'native-rows')
            prepared = asyncio.run(provider.prepare_async(PrepareRequest(
                'native-rows', 'native-rows', history=False, input_ids=rows)))
            self.assertIsInstance(prepared.input_ids, base.native.NativeSequenceIds)
            self.assertIs(prepared.input_ids, prepared.hash_ids)
            self.assertEqual(value.calls, 1)
            async def reuse():
                result = await call_native(client.kv_input_prepare_async,
                    base.native.NativeCompletionPort,
                    config_json=json.dumps(provider.config['kv']), request=numeric,
                    input_ids=prepared.input_ids, hash_ids=prepared.hash_ids, page_size=2)
                self.assertIsInstance(result.snapshot['input_ids'], base.native.NativeSequenceIds)
                self.assertEqual(result.snapshot['input_ids'], rows)
            asyncio.run(reuse())
            asyncio.run(provider.prepare_finish_async('native-rows', 'native-rows'))
            client.end_request_named('native-rows', 'native-rows')
            self.assertEqual(base.call(client, 'health')['global_held_references'], 0)
        self.assertEqual(prepared.input_ids, rows)
        self.assertEqual(value.calls, 1)

    def test_activation_receipt_preserves_routing_and_failure_contracts(self):
        with base.kv_fixture() as (client, _):
            request = client.begin_request("receipt", "receipt-session")
            wire = dict(owner=base.owner(client), request=request,
                        session="receipt-session", service_id="service", ensure=True)
            receipt = base.call(client, "activate_session", **wire, receipt_only=True)
            self.assertEqual(receipt, {"activated": True})
            routing = base.call(client, "activate_session", **wire)
            self.assertTrue(routing["primary"])
            self.assertEqual(routing["routing"]["service"]["service_id"], "service")
            self.assertEqual(base.call(client, "activate_session", **wire, receipt_only=True), receipt)
            with self.assertRaisesRegex(Exception, "service identity changed"):
                base.call(client, "activate_session", **dict(wire, service_id="changed"), receipt_only=True)
            client.end_request_named("receipt", "receipt-session", cancel=True)
            with self.assertRaises(Exception):
                base.call(client, "activate_session", **wire, receipt_only=True)

    def test_no_policy_prepare_uses_native_future_without_business_session(self):
        from unittest.mock import patch
        from omni_flow.data_flow.client.protocol.sequence import PrepareRequest
        from omni_flow.utils.native_runtime.asyncio import call_native
        with base.kv_fixture() as (client, _):
            provider = provider_for(client)
            client.begin_request('direct', 'direct')
            async def exercise():
                with patch.object(base.native, 'NativeBusinessSession',
                                  side_effect=AssertionError('native-only prepare created a business worker')):
                    prepared = await provider.prepare_async(PrepareRequest(
                        'direct', 'direct', history=False, input_ids=(1, 2)))
                    self.assertEqual(prepared.input_ids, (1, 2))
                    self.assertEqual(len(prepared.assignment.private_slots), 1)
                    await call_native(prepared.lease.close_async, base.native.NativeCompletionPort)
            asyncio.run(exercise())
            client.end_request_named('direct', 'direct')

    def test_interleaved_page_chains_do_not_reactivate_retired_stage(self):
        from omni_flow.data_flow.client.protocol.sequence import PrepareRequest
        from omni_flow.data_flow.client.allocation import PageAllocationIntent
        with base.kv_fixture() as (client, config):
            other = base.native.Client(config["socket"])
            leases = []
            try:
                providers = [provider_for(client), provider_for(other)]
                for provider, group in zip(providers, ("first", "second")):
                    provider._host_service_group = group
                ids = [c.begin_request("graph", "session") for c in (client, other)]
                request = PrepareRequest("session", "graph", history=False,
                    purpose="diffusion", allocation_intent=PageAllocationIntent((), None, 1))
                async def run():
                    for index in (0, 1, 0):
                        prepared = await providers[index].prepare_async(request)
                        leases.append(prepared.lease)
                        self.assertEqual(len(prepared.assignment.private_slots), 1)
                asyncio.run(run())
                row = json.loads(client.session_service("session"))
                self.assertEqual(row["service"]["service_id"], providers[1]._service_id(request))
                with self.assertRaisesRegex(Exception, "retired service cannot rejoin"):
                    client.activate_session(ids[0], "session", providers[0]._service_id(request))
            finally:
                for lease in leases:
                    lease.close()
                client.end_request_named("graph", "session")
                other.end_request_named("graph", "session")
                other.close()

    def test_async_input_and_static_keep_callback_order_and_thread(self):
        from omni_flow.data_flow.client.protocol.sequence import PrepareRequest
        from omni_flow.data_flow.client.allocation import PageAllocationIntent
        marker = contextvars.ContextVar('native-prefix-context')
        with base.kv_fixture() as (client, _):
            provider = provider_for(client)
            for asynchronous in (True,):
                for static in (False, True):
                    with self.subTest(asynchronous=asynchronous, static=static):
                        name = f'{asynchronous}-{static}'
                        client.begin_request(name, name)
                        seen = []
                        marker.set('caller')
                        caller = threading.get_ident()
                        async def select(p):
                            self.assertEqual(marker.get(), 'caller')
                            self.assertIsNone(p.assignment)
                            self.assertEqual(p.kv_hit_len, 0)
                            seen.append(('select', threading.get_ident()))
                            marker.set('policy')
                            return 0
                        async def before(p):
                            self.assertEqual(marker.get(), 'policy')
                            self.assertIsNone(p.assignment)
                            self.assertEqual(p.prefix_len, 0)
                            seen.append(('before', threading.get_ident()))
                        request = PrepareRequest(name, name, history=False,
                            purpose='diffusion' if static else 'generate',
                            input_ids=() if static else (1, 2, 3), extend_len=4 if static else 0,
                            history_output_len=1,
                            allocation_intent=PageAllocationIntent((), None, 2) if static else None,
                            select_prefix=select, before_allocate=before)
                        prepared = asyncio.run(provider.prepare_async(request))
                        self.assertEqual([s[0] for s in seen], ['select', 'before'])
                        self.assertEqual(seen[0][1], seen[1][1])
                        self.assertEqual(seen[0][1], caller)
                        self.assertEqual(marker.get(), 'caller')
                        self.assertEqual(len(prepared.assignment.private_slots), 2)
                        self.assertEqual(prepared.slots_by_pool, json.loads(prepared.lease.pool_slots_json))
                        self.assertIn(prepared.lease, provider._handles[(name, name)])
                        prepared.lease.close()
                        client.end_request_named(name, name)

    def test_async_hooks_wait_in_order_preserve_context_and_gate_ownership(self):
        from omni_flow.data_flow.client.protocol.sequence import PrepareRequest
        from omni_flow.data_flow.client.allocation import PageAllocationIntent
        marker = contextvars.ContextVar('async-prefix-context')
        with base.kv_fixture() as (client, _):
            provider = provider_for(client)
            for static in (False, True):
                name = f'async-hooks-{static}'
                client.begin_request(name, name)
                async def run():
                    entered, release = asyncio.Event(), asyncio.Event()
                    seen = []
                    loop_thread = threading.get_ident()
                    marker.set('caller')
                    class Policy:
                        async def __call__(inner, prepared):
                            self.assertEqual(marker.get(), 'caller')
                            self.assertEqual(threading.get_ident(), loop_thread)
                            async with provider._bookkeeping.scope_async('held'):
                                marker.set('selected')
                                seen.append('select')
                                await asyncio.sleep(0)
                                return 0
                    async def before(prepared):
                        self.assertEqual(marker.get(), 'selected')
                        self.assertIsNone(prepared.assignment)
                        seen.append('before')
                        entered.set()
                        await release.wait()
                    request = PrepareRequest(name, name, history=False,
                        purpose='diffusion' if static else 'generate',
                        input_ids=() if static else (1, 2), extend_len=2 if static else 0,
                        allocation_intent=PageAllocationIntent((), None, 1) if static else None,
                        select_prefix=Policy(), before_allocate=before)
                    async def prepare():
                        async with provider._bookkeeping.scope_async('held'):
                            return await provider.prepare_async(request)
                    task = asyncio.create_task(prepare())
                    try:
                        await asyncio.wait_for(entered.wait(), 5)
                        self.assertFalse(task.done())
                        self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)
                    finally:
                        release.set()
                    prepared = await asyncio.wait_for(task, 5)
                    self.assertEqual(seen, ['select', 'before'])
                    self.assertEqual(marker.get(), 'caller')
                    prepared.lease.close()
                asyncio.run(run())
                client.end_request_named(name, name)

    def test_async_before_cancel_waits_for_physical_prepare_and_retains_lease(self):
        self._exercise_prepare_cancel(False)

    def test_native_io_prepare_cancel_preserves_gate_and_allocation_fence(self):
        self._exercise_prepare_cancel(True)

    def _exercise_prepare_cancel(self, use_io):
        from omni_flow.data_flow.client.protocol.sequence import PrepareRequest, SequenceIO
        with base.kv_fixture() as (client, _):
            provider = provider_for(client)
            prepare = SequenceIO(provider).prepare_async if use_io else provider.prepare_async
            client.begin_request('async-cancel', 'async-cancel')
            async def run():
                entered, release = asyncio.Event(), asyncio.Event()
                async def before(prepared):
                    entered.set()
                    await release.wait()
                task = asyncio.create_task(prepare(PrepareRequest(
                    'async-cancel', 'async-cancel', history=False, input_ids=(1, 2),
                    before_allocate=before)))
                try:
                    await asyncio.wait_for(entered.wait(), 5)
                    task.cancel()
                    await asyncio.sleep(.01)
                    self.assertFalse(task.done())
                finally:
                    release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 5)
            asyncio.run(run())
            leases = provider._handles[('async-cancel', 'async-cancel')]
            self.assertTrue(leases)
            for lease in leases:
                lease.close()
            client.end_request_named('async-cancel', 'async-cancel')
            self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)

    def test_async_policy_errors_prevent_allocation(self):
        from omni_flow.data_flow.client.protocol.sequence import PrepareRequest
        with base.kv_fixture() as (client, _):
            provider = provider_for(client)
            for stage in ('select', 'before'):
                client.begin_request(stage, stage)
                seen = []
                async def select(prepared):
                    await asyncio.sleep(0)
                    if stage == 'select':
                        return True
                    return 0
                async def before(prepared):
                    seen.append('before')
                    await asyncio.sleep(0)
                    raise ValueError('async admission rejected')
                with self.assertRaisesRegex(ValueError, 'unheld KV prefix|async admission rejected'):
                    asyncio.run(provider.prepare_async(PrepareRequest(stage, stage, history=False,
                        input_ids=(1, 2), select_prefix=select, before_allocate=before)))
                self.assertEqual(seen, [] if stage == 'select' else ['before'])
                self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)
                client.end_request_named(stage, stage)

    def test_native_callback_scope_restores_compute_thread_context(self):
        from contextlib import contextmanager
        from omni_flow.data_flow.client.protocol.sequence import PrepareRequest
        from omni_flow.utils.native_runtime.calls import run_async
        local = threading.local()
        seen = []
        class ScopedSession:
            def __init__(self):
                self.session = base.native.NativeBusinessSession()
            def export_native_executor(self):
                return self.session.export_native_executor()
            @contextmanager
            def native_callback_scope(self):
                self_outer.assertFalse(getattr(local, 'active', False))
                local.active = True
                try:
                    yield
                finally:
                    local.active = False
        self_outer = self
        with base.kv_fixture() as (client, _):
            provider = provider_for(client)
            client.begin_request('scoped', 'scoped')
            async def select(prepared):
                self.assertFalse(getattr(local, 'active', False))
                seen.append(threading.get_ident())
                return 0
            async def before(prepared):
                self.assertFalse(getattr(local, 'active', False))
                seen.append(threading.get_ident())
            def demand(prepared):
                self.assertTrue(local.active)
                seen.append(threading.get_ident())
                return ()
            async def run():
                session = ScopedSession()
                result = await run_async(provider._prepare_steps(PrepareRequest(
                    'scoped', 'scoped', history=False, input_ids=(1, 2),
                    select_prefix=select, before_allocate=before,
                    resource_demands_for_snapshot=demand)), base.native,
                    business_session=session)
                from omni_flow.utils.native_runtime.asyncio import call_business
                await call_business(session.session, base.native.NativeCompletionPort,
                    lambda: self.assertFalse(local.active))
                return result
            prepared = asyncio.run(run())
            self.assertEqual(len(seen), 3)
            self.assertEqual(seen[0], seen[1])
            self.assertNotEqual(seen[0], seen[2])
            prepared.lease.close()
            client.end_request_named('scoped', 'scoped')

    def test_hot_input_and_static_policy_rollback_cows_held_page(self):
        from omni_flow.data_flow.client.protocol.sequence import PrepareRequest
        from omni_flow.data_flow.client.allocation import PageAllocationIntent
        with base.kv_fixture() as (client, _):
            provider = provider_for(client)
            page_id = base.native.derive_page_ids([1, 2], 2)[0]
            base.call(client, 'initialize', resource='state', component='data',
                      page_id=page_id, pool='cpu', bytes=[39] * 32)
            for static in (False, True):
                for end in (None, 2):
                    name = f'hot-{static}-{end}'
                    client.begin_request(name, name)
                    async def select(p):
                        self.assertEqual(p.kv_hit_len, 2)
                        self.assertEqual(p.content_page_ids[0], page_id)
                        self.assertIsNone(p.assignment)
                        return 1
                    async def before(p):
                        self.assertEqual(p.prefix_len, 1)
                        self.assertIsNone(p.assignment)
                        from omni_flow.utils.native_runtime.asyncio import call_native
                        health = json.loads(await call_native(client.call_json_async,
                            base.native.NativeCompletionPort, request=json.dumps({'method': 'health'})))
                        self.assertEqual(health['global_private_reserved_pages'], 0)
                    request = PrepareRequest(name, name, history=False,
                        purpose='diffusion' if static else 'generate',
                        input_ids=() if static else (1, 2, 3),
                        extend_len=4 if static else 0, history_output_len=1,
                        kv_input_len=end,
                        allocation_intent=PageAllocationIntent((page_id,), None, 1) if static else None,
                        select_prefix=select, before_allocate=before)
                    prepared = asyncio.run(provider.prepare_async(request))
                    self.assertEqual(prepared.assignment.read_slots, ())
                    self.assertIsNotNone(prepared.assignment.cow_slot)
                    self.assertEqual(len(prepared.assignment.private_slots), 1)
                    self.assertEqual(prepared.slots_by_rank, json.loads(prepared.lease.rank_slots_json))
                    prepared.lease.close()
                    client.end_request_named(name, name)
                    self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)

    def test_native_callback_keeps_context_for_later_business_steps(self):
        from omni_flow.data_flow.client.protocol.sequence import PrepareRequest
        from omni_flow.utils.native_runtime.calls import business_call, run_async
        marker = contextvars.ContextVar('continued-prefix-context')
        marker.set('caller')
        with base.kv_fixture() as (client, _):
            provider = provider_for(client)
            client.begin_request('context', 'context')
            seen = []
            def demand(p):
                marker.set('selected')
                seen.append(threading.get_ident())
                return ()
            def later():
                self.assertEqual(marker.get(), 'selected')
                self.assertEqual(threading.get_ident(), seen[0])
            request = PrepareRequest('context', 'context', history=False,
                                     input_ids=(1, 2), resource_demands_for_snapshot=demand)
            def program():
                prepared = yield from provider._prepare_steps(request)
                yield business_call(later)
                return prepared
            prepared = asyncio.run(run_async(program(), base.native))
            self.assertEqual(marker.get(), 'caller')
            prepared.lease.close()
            client.end_request_named('context', 'context')

    def test_gpu_allocation_and_callback_cuda_stream_stay_on_business_worker(self):
        if not base.cuda:
            self.skipTest('requires --cuda')
        import torch
        from omni_flow.data_flow.client.protocol.sequence import PrepareRequest
        with base.kv_fixture(device=True) as (client, _):
            provider = provider_for(client)
            provider.config['kv']['pool'] = 'gpu'
            client.begin_request('gpu', 'gpu')
            streams = {}
            from omni_flow.utils.native_runtime.asyncio import call_business
            session = base.native.NativeBusinessSession()
            def select_compute():
                streams['old'] = torch.cuda.current_stream()
                streams['selected'] = torch.cuda.Stream()
                torch.cuda.set_stream(streams['selected'])
                streams['thread'] = threading.get_ident()
                return 0
            def before_compute():
                try:
                    self.assertEqual(threading.get_ident(), streams['thread'])
                    self.assertEqual(torch.cuda.current_stream(), streams['selected'])
                finally:
                    torch.cuda.set_stream(streams['old'])
            async def select(p):
                return await call_business(session, base.native.NativeCompletionPort, select_compute)
            async def before(p):
                self.assertNotEqual(threading.get_ident(), streams['thread'])
                await call_business(session, base.native.NativeCompletionPort, before_compute)
            prepared = asyncio.run(provider.prepare_async(PrepareRequest(
                'gpu', 'gpu', history=False, input_ids=(1, 2),
                select_prefix=select, before_allocate=before)))
            self.assertEqual(len(prepared.slots_by_pool['gpu']), 1)
            prepared.lease.close()
            client.end_request_named('gpu', 'gpu')

    def test_executor_rejects_short_foreign_or_unknown_abi_before_callback(self):
        import ctypes
        import os
        from omni_flow.data_flow.client.protocol.sequence import PrepareRequest
        from omni_flow.utils.native_runtime.calls import NativeCallbackCall
        from omni_flow.utils.native_runtime.asyncio import call_native
        class Header(ctypes.Structure):
            _fields_ = [('version', ctypes.c_uint32), ('size', ctypes.c_uint32), ('pid', ctypes.c_uint32)]
        make_capsule = ctypes.pythonapi.PyCapsule_New
        make_capsule.restype = ctypes.py_object
        make_capsule.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
        name = b'omni.python_rust_bridge.business_executor.v1'
        with base.kv_fixture() as (client, _):
            provider = provider_for(client)
            client.begin_request('abi', 'abi')
            request = PrepareRequest('abi', 'abi', history=False, input_ids=(1, 2),
                resource_demands_for_snapshot=lambda p: self.fail('invalid ABI reached policy'))
            program = provider._prepare_steps(request)
            value = None
            try:
                while True:
                    step = program.send(value)
                    if isinstance(step, NativeCallbackCall):
                        break
                    value = step.run()
                async def reject_missing_executor():
                    await call_native(getattr(base.native, step.name + "_async"),
                        base.native.NativeCompletionPort, **step.kwargs)
                with self.assertRaisesRegex(RuntimeError, 'requires its native business executor'):
                    asyncio.run(reject_missing_executor())
                for version, size, pid in ((1, ctypes.sizeof(Header), os.getpid()),
                                           (99, 4096, os.getpid()), (1, 4096, os.getpid() + 1)):
                    header = Header(version, size, pid)
                    capsule = make_capsule(ctypes.addressof(header), name, None)
                    async def reject():
                        await call_native(getattr(base.native, step.name + "_async"),
                            base.native.NativeCompletionPort, executor=capsule,
                            callback_owners=(), **step.kwargs)
                    with self.assertRaisesRegex(RuntimeError, 'unsupported business executor ABI'):
                        asyncio.run(reject())
            finally:
                program.close()
            self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)
            client.end_request_named('abi', 'abi')

    def test_invalid_policy_and_callback_failure_never_allocate(self):
        from omni_flow.data_flow.client.protocol.sequence import PrepareRequest
        with base.kv_fixture() as (client, _):
            provider = provider_for(client)
            for index, value in enumerate((-1, True, 1, None)):
                for callable_object in (False, True):
                    name = f'invalid-{index}-{callable_object}'
                    client.begin_request(name, name)
                    async def select(p):
                        return value
                    class Policy:
                        async def __call__(self, p):
                            return value
                    async def reject_before(p):
                        self.fail('invalid policy reached admission')
                    request = PrepareRequest(name, name, history=False, input_ids=(1, 2),
                        select_prefix=Policy() if callable_object else select,
                        before_allocate=reject_before)
                    with self.assertRaisesRegex(ValueError, 'unheld KV prefix'):
                        asyncio.run(provider.prepare_async(request))
                    self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)
                    client.end_request_named(name, name)
            client.begin_request('failure', 'failure')
            failure = RuntimeError('business admission failure')
            async def fail(p):
                raise failure
            request = PrepareRequest('failure', 'failure', history=False, input_ids=(1, 2), before_allocate=fail)
            with self.assertRaises(RuntimeError) as caught:
                asyncio.run(provider.prepare_async(request))
            self.assertIs(caught.exception, failure)
            self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)
            client.end_request_named('failure', 'failure')

    def test_sync_business_overrides_are_rejected_without_invocation(self):
        from omni_flow.data_flow.client.protocol.sequence import PrepareRequest
        with base.kv_fixture() as (client, _):
            provider = provider_for(client)
            for hook in ('select_prefix', 'before_allocate'):
                client.begin_request(hook, hook)
                def forbidden(prepared):
                    self.fail('synchronous business fallback was invoked')
                with self.assertRaisesRegex(ValueError, hook + ' must be an asynchronous'):
                    asyncio.run(provider.prepare_async(PrepareRequest(
                        hook, hook, history=False, input_ids=(1, 2), **{hook: forbidden})))
                self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)
                client.end_request_named(hook, hook)

    def test_observer_cancel_waits_for_callback_and_owned_allocation(self):
        from omni_flow.data_flow.client.protocol.sequence import PrepareRequest
        from omni_flow.data_flow.client.protocol.sequence import SequenceIO
        entered, release = asyncio.Event(), asyncio.Event()
        with base.kv_fixture() as (client, _):
            provider = provider_for(client)
            client.begin_request('cancel', 'cancel')
            async def before(p):
                entered.set()
                await asyncio.wait_for(release.wait(), 5)
            async def run():
                task = asyncio.create_task(SequenceIO(provider).prepare_async(PrepareRequest(
                    'cancel', 'cancel', history=False, input_ids=(1, 2), before_allocate=before)))
                try:
                    async with asyncio.timeout(5):
                        while not entered.is_set():
                            await asyncio.sleep(.001)
                    task.cancel()
                    await asyncio.sleep(.01)
                    self.assertFalse(task.done(), 'observer must join its physical body')
                finally:
                    release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 5)
            asyncio.run(run())
            leases = provider._handles[('cancel', 'cancel')]
            self.assertTrue(leases, 'accepted allocation must be retained before cancellation ACK')
            for lease in leases:
                lease.close()
            client.end_request_named('cancel', 'cancel')
            self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    parser.add_argument('--cuda', action='store_true')
    args = parser.parse_args()
    base.cuda = args.cuda
    base.native = base.load_extension(args.library)
    base.daemon_binary = args.daemon
    unittest.main(argv=[__file__], verbosity=2)
