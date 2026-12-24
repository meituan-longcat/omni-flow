"""Model pool alignment/dummy rows and explicit named request integration."""
import argparse
import gc
import json
from pathlib import Path
import unittest
import test_native_client as base


async def _select_zero(snapshot):
    return 0


class ModelPoolTest(unittest.TestCase):
    def test_failed_mapping_close_receipt_is_retained_until_explicit_retirement_joins(self):
        for device in (False, True):
            if device and not base.cuda:
                continue
            with self.subTest(device=device), base.fixture(device=device) as (_, config):
                attempts, observed = [], []
                deny_receipt = [True]
                def override(request):
                    if request.get('method') == 'transfer' and request.get('request', {}).get('operation') == 'submit_pool_mappings':
                        attempts.append(request['request'])
                        if len(attempts) == 3:
                            return dict(status='error', kind='invalid', message='injected third mapping failure')
                def after_response(request, reply):
                    if request.get('method') != 'observe_operations' or not attempts:
                        return
                    operations = request.get('operations', [])
                    observed.extend(operations)
                    if attempts[0]['mappings'][0]['operation'] in operations and deny_receipt[0]:
                        return dict(status='error', kind='invalid', message='injected mapping completion observation failure')
                with base.rpc_barrier_proxy(config['socket'], lambda _: None, reply_override=override,
                                            after_response=after_response, observe=True) as endpoint:
                    client = base.native.Client(endpoint)
                    model = client.model_pools(json.dumps(dict(resource=dict(name='receipt-drain', parameter='receipt-drain',
                        revision='r', schema='u8', layout='kv', components=[]))))
                    layout = dict(version=2, sub_axes=[['a', 'b', 'c']], slice_axes=[['0']],
                        tensor=dict(page_size=1, mid_shape=[], post_shape=[2], dtype='u8',
                                    dummy_prefix_rows=0, sliding_window=None), codec=dict(kind='l1_block'))
                    description = json.dumps(dict(layout=layout, canonical_layout=layout, page_count=2,
                        device=0 if device else None,
                        resource_group=dict(group_id='full', kind='token_pages', same_slots=True)))
                    try:
                        with self.assertRaisesRegex(Exception, 'imported mapping drain failed'):
                            model.add_named_components(description)
                        self.assertEqual(len(attempts), 3)
                        self.assertIn(attempts[1]['mappings'][0]['operation'], observed,
                                      'one failed close receipt must not skip the other imported mapping')
                        with self.assertRaisesRegex(Exception, 'sealed or retiring'):
                            model.add_named_components(description)
                        with self.assertRaisesRegex(Exception, 'mapping completion observation failure'):
                            model.retire()
                        deny_receipt[0] = False
                        self.assertTrue(model.retire())
                        self.assertGreaterEqual(observed.count(attempts[0]['mappings'][0]['operation']), 3)
                        model.close()
                    finally:
                        client.close()

    def test_later_mapping_failure_drains_earlier_import_before_retry(self):
        for device in (False, True):
            if device and not base.cuda:
                continue
            with self.subTest(device=device), base.fixture(device=device) as (_, config):
                attempts = []
                completions = []
                def override(request):
                    if request.get('method') == 'transfer' and request.get('request', {}).get('operation') == 'submit_pool_mappings':
                        attempts.append(request)
                        if len(attempts) == 2:
                            return dict(status='error', kind='invalid', message='injected second mapping failure')
                def after_response(request, reply):
                    if attempts and request.get('method') == 'observe_operations':
                        completions.append((request, reply))
                with base.rpc_barrier_proxy(config['socket'], lambda _: None, reply_override=override,
                                            after_response=after_response, observe=True) as endpoint:
                    client = base.native.Client(endpoint)
                    model = client.model_pools(json.dumps(dict(resource=dict(name='batch-drain', parameter='batch-drain',
                        revision='r', schema='u8', layout='kv', components=[]))))
                    layout = dict(version=2, sub_axes=[['k', 'v']], slice_axes=[['0']],
                        tensor=dict(page_size=1, mid_shape=[], post_shape=[2], dtype='u8',
                                    dummy_prefix_rows=0, sliding_window=None), codec=dict(kind='l1_block'))
                    description = json.dumps(dict(layout=layout, canonical_layout=layout, page_count=2,
                        device=0 if device else None,
                        resource_group=dict(group_id='full', kind='token_pages', same_slots=True)))
                    import torch
                    warm_config = json.loads(description)
                    warm_config['layout']['sub_axes'] = [['warm']]
                    warm_config['canonical_layout']['sub_axes'] = [['warm']]
                    warm = model.add_component(json.dumps(warm_config))
                    alias = torch.utils.dlpack.from_dlpack(warm.dlpack())
                    attempts.clear()
                    completions.clear()
                    try:
                        with self.assertRaisesRegex(Exception, 'injected second mapping failure'):
                            model.add_named_components(description)
                        self.assertEqual(len(attempts), 2)
                        self.assertTrue(any('pool_closed' in json.dumps(reply) for _, reply in completions),
                                        'batch failure must join the original mapping completion before returning')
                        # Reuse the registered pools after their unexposed
                        # imports really close; no new model owner is needed.
                        handles = model.add_named_components(description)
                        self.assertEqual(len(handles), 2)
                        for handle in handles:
                            handle.close()
                        # An already installed tensor with an external alias
                        # must never enter failed-batch cleanup.
                        del alias
                        gc.collect()
                        warm.close()
                        self.assertTrue(model.retire(), 'earlier failed-batch import must not retain backing')
                        model.close()
                    finally:
                        client.close()

    def test_invalid_tensor_geometry_does_not_register_or_map_backing(self):
        import copy
        def configure(config):
            config['registration']['max_pools'] = len(config['pools']) + 1
        with base.fixture(configure=configure) as (client, _):
            model = client.model_pools(json.dumps(dict(resource=dict(name='preflight', parameter='preflight',
                revision='r', schema='u8', layout='kv', components=[]))))
            layout = dict(version=2, sub_axes=[['k']], slice_axes=[['0']],
                tensor=dict(page_size=1, mid_shape=[1] * 16, post_shape=[], dtype='u8',
                            dummy_prefix_rows=0, sliding_window=None), codec=dict(kind='l1_block'))
            config = dict(layout=layout, canonical_layout=copy.deepcopy(layout), page_count=2, device=None,
                          resource_group=dict(group_id='full', kind='token_pages', same_slots=True))
            with self.assertRaisesRegex(ValueError, 'tensor shape'):
                model.add_component(json.dumps(config))
            # There is capacity for exactly one new pool. Invalid geometry must
            # neither consume that budget nor leave an imported mapping behind.
            config['layout']['tensor']['mid_shape'] = []
            config['canonical_layout']['tensor']['mid_shape'] = []
            tensor = model.add_component(json.dumps(config))
            self.assertEqual(tensor.page_count, 2)
            tensor.close()
            model.close()

    def test_component_requires_explicit_resource_kind_and_alignment(self):
        with base.fixture() as (client, _):
            model = client.model_pools(json.dumps(dict(resource=dict(name='explicit', parameter='kv',
                revision='r', schema='u8', layout='kv', components=[]))))
            layout = dict(version=2, sub_axes=[['k']], slice_axes=[['0']],
                tensor=dict(page_size=1, mid_shape=[], post_shape=[2], dtype='u8',
                            dummy_prefix_rows=1, sliding_window=None), codec=dict(kind='l1_block'))
            config = dict(layout=layout, canonical_layout=layout, page_count=4, device=None)
            for group in (None, dict(group_id='full', kind='token_pages')):
                bad = dict(config)
                if group is not None:
                    bad['resource_group'] = group
                with self.assertRaisesRegex(ValueError, 'missing field'):
                    model.add_component(json.dumps(bad))
            model.close()

    def test_model_padding_is_aligned_and_rejects_duplicate_live_registration(self):
        with base.fixture(configure=lambda config: config.update(metadata_domain="padding-native")) as (client, server):
            peer = base.native.Client(server["socket"])
            models, handles = [], []
            try:
                for owner in (client, peer):
                    resource=dict(name="padding",parameter="padding-kv",revision="r",schema="u8",layout="kv-state",components=[])
                    model=owner.model_pools(json.dumps(dict(resource=resource)))
                    models.append(model)
                    for name, count, group in (("k",4,"tokens"),("v",4,"tokens"),("state",3,"state")):
                        layout=dict(version=2,sub_axes=[[name]],slice_axes=[["0"]],
                            tensor=dict(page_size=1,mid_shape=[],post_shape=[2],dtype="u8",dummy_prefix_rows=1,sliding_window=None),codec=dict(kind="l1_block"))
                        handles.append(model.add_component(json.dumps(dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), layout=layout,canonical_layout=layout,page_count=count,device=None,slot_group=group))))
                    model.seal()
                counts={handle.pool:(2 if i < 2 else 1) for i,handle in enumerate(handles[:3])}
                with self.assertRaisesRegex(ValueError,"cover every"):
                    models[1].reserve_padding(json.dumps({}))
                bad=dict(counts);bad[handles[0].pool]=1
                with self.assertRaisesRegex(ValueError,"slot_group"):
                    models[1].reserve_padding(json.dumps(bad))
                first=json.loads(models[0].reserve_padding(json.dumps(counts)))
                self.assertEqual(first,json.loads(models[0].reserve_padding(json.dumps(counts))))
                with self.assertRaisesRegex(ValueError,"geometry cannot change"):
                    models[0].reserve_padding()
                # A second live initialization cannot mutate scratch already
                # borrowed by the first registration of these physical pools.
                with self.assertRaisesRegex(RuntimeError,"another registration scope"):
                    models[1].reserve_padding(json.dumps(counts))
                slots={row["pool"]:row["slots"] for row in first["components"]}
                for pool, values in slots.items():
                    self.assertEqual(len(values),counts[pool])
                    self.assertGreater(values[0],0)
                self.assertEqual(slots[handles[0].pool],slots[handles[1].pool])
            finally:
                handles.clear()
                gc.collect()
                for model in models:
                    model.close()
                self.assertEqual(base.call(client,"health")["global_private_reserved_pages"],0)
                self.assertEqual(base.call(client,"health")["global_held_references"],0)
                with self.assertRaisesRegex(ValueError,"sealed, live"):
                    models[0].reserve_padding()
                peer.close()
    def test_identical_logical_model_name_isolated_by_immutable_revision(self):
        import time
        with base.fixture() as (client, _):
            models, handles = [], []
            layout=dict(version=2,sub_axes=[["k"]],slice_axes=[["0"]],
                        tensor=dict(page_size=1,mid_shape=[],post_shape=[2],dtype="u8",
                                    dummy_prefix_rows=1,sliding_window=None),codec=dict(kind="l1_block"))
            for revision in ("old", "new"):
                resource=dict(name="same-logical-model",parameter="kv",revision=revision,
                              schema="u8",layout="same",components=[])
                model=client.model_pools(json.dumps(dict(resource=resource)))
                models.append(model)
                handles.append(model.add_component(json.dumps(dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), layout=layout,
                    canonical_layout=layout,page_count=4,device=None))))
                base.seal_model(model)
            self.assertNotEqual(handles[0].pool,handles[1].pool)
            import torch
            old,new=[torch.utils.dlpack.from_dlpack(handle.dlpack()) for handle in handles]
            old.fill_(11)
            new.fill_(37)
            self.assertTrue(torch.all(old==11).item())
            self.assertTrue(torch.all(new==37).item())
            del old,new
            for handle,model in zip(handles,models):
                handle.close()
                # Mapping close sends the real completion fence; the original
                # scheduler still has to consume it before retirement succeeds.
                deadline = time.monotonic() + 3
                while not model.retire():
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.005)
                model.close()

    def test_async_model_registration_seal_padding_and_retirement(self):
        import asyncio
        from omni_flow.utils.native_runtime.asyncio import call_native
        with base.fixture() as (client, _):
            resource=dict(name="async-model",parameter="async-model",revision="r",
                          schema="u8",layout="named",components=[])
            model=client.model_pools(json.dumps(dict(resource=resource)))
            layout=dict(version=2,sub_axes=[["k","v"]],slice_axes=[["0"]],
                        tensor=dict(page_size=1,mid_shape=[],post_shape=[2],dtype="u8",
                                    dummy_prefix_rows=1,sliding_window=None),codec=dict(kind="l1_block"))
            async def call(owner, method, **kwargs):
                return await call_native(getattr(owner, method+"_async"),base.native.NativeCompletionPort,**kwargs)
            async def scenario():
                handles=await call(model,"add_named_components",config_json=json.dumps(dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False),
                    layout=layout,canonical_layout=layout,page_count=4,device=None)))
                self.assertEqual(len(handles),2)
                manifest=json.loads(await call(model,"seal"))
                self.assertEqual(len(manifest["components"]),2)
                first=await call(model,"reserve_padding")
                self.assertEqual(first,await call(model,"reserve_padding"))
                # Release padding through its original scope first, then mappings.
                # Explicit registration retirement is tested independently below;
                # release_request is terminal and must not reopen that scope.
                await call(model,"close")
                for handle in handles:
                    await call(handle,"close")
                self.assertEqual(base.call(client,"health")["global_private_reserved_pages"],0)
                plain=client.model_pools(json.dumps(dict(resource=dict(resource,name="async-retire"))))
                single=dict(layout,sub_axes=[["x"]])
                handle=await call(plain,"add_component",config_json=json.dumps(dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False),
                    layout=single,canonical_layout=single,page_count=4,device=None)))
                await call(plain,"seal")
                await call(handle,"close")
                self.assertTrue(await call(plain,"retire"))
                self.assertTrue(await call(plain,"retire"))
                await call(plain,"close")
            asyncio.run(scenario())

    def test_padding_submitted_close_joins_original_scope(self):
        import asyncio
        from omni_flow.utils.native_runtime.asyncio import call_native
        with base.fixture() as (client, _):
            resource=dict(name="padding-submit",parameter="padding-submit",revision="r",
                          schema="u8",layout="scalar",components=[])
            model=client.model_pools(json.dumps(dict(resource=resource)))
            layout=dict(version=2,sub_axes=[["x"]],slice_axes=[["0"]],
                        tensor=dict(page_size=1,mid_shape=[],post_shape=[2],dtype="u8",
                                    dummy_prefix_rows=1,sliding_window=None),codec=dict(kind="l1_block"))
            handle=model.add_component(json.dumps(dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), layout=layout,canonical_layout=layout,
                                                       page_count=4,device=None)))
            base.seal_model(model)
            model.reserve_padding()
            self.assertGreater(base.call(client,"health")["global_private_reserved_pages"],0)
            async def close_scope():
                submitted=model.submit_close()
                await asyncio.gather(asyncio.wrap_future(submitted),
                    call_native(model.close_async,base.native.NativeCompletionPort))
            asyncio.run(close_scope())
            self.assertEqual(base.call(client,"health")["global_private_reserved_pages"],0)
            self.assertEqual(base.call(client,"health")["global_held_references"],0)
            del handle

    def test_physical_slot_domains_seal_independent_backing_and_keep_content_shared(self):
        import asyncio
        import torch
        from omni_flow.utils.native_runtime.asyncio import call_native
        def configure(config):
            config["registration"]["max_pools"] = 24
            config["registration"]["max_resources"] = 16
        with base.fixture(configure=configure) as (client, _):
            resource = dict(name="physical-domains", parameter="same-content", revision="r",
                schema="u8", layout="kv", components=[])
            layout = dict(version=2, sub_axes=[["k"]], slice_axes=[["0"]],
                tensor=dict(page_size=4, mid_shape=[], post_shape=[2], dtype="u8",
                    dummy_prefix_rows=4, sliding_window=None), codec=dict(kind="l1_block"))
            # Host-resident model fields let CPU validate distinct worker/device
            # rosters without allocating any accelerator storage.
            domains = [[json.loads(client.model_slot_member(rank=0, device=device))] for device in (0, 1)]
            models = [client.model_pools(json.dumps(dict(resource=resource, data_parallel_rank=0,
                slot_domain=domain, tiers=[dict(storage=dict(medium="host"), ratio=1,
                    high_percent=80, low_percent=60)]))) for domain in domains]
            async def invoke(target, method, **kwargs):
                return await call_native(getattr(target, method + "_async"), base.native.NativeCompletionPort, **kwargs)
            async def scenario():
                handles, views = [], []
                try:
                    for model in models:
                        handles.append(await invoke(model, "add_component", config_json=json.dumps(dict(
                            resource_group=dict(group_id="full", kind="token_pages", same_slots=True),
                            layout=layout, canonical_layout=layout, page_count=4, device=None))))
                    manifests = [json.loads(await invoke(model, "seal", rank=0)) for model in models]
                    self.assertNotEqual(handles[0].pool, handles[1].pool)
                    self.assertNotEqual(manifests[0]["components"][0]["slot_group"], manifests[1]["components"][0]["slot_group"])
                    self.assertEqual(manifests[0]["resource"], manifests[1]["resource"])
                    self.assertEqual(manifests[0]["cold_tiers"], manifests[1]["cold_tiers"])
                    self.assertEqual([manifest["slot_domain"] for manifest in manifests], domains)
                    # Replay uses the same physical registration and complete group.
                    self.assertEqual(json.loads(await invoke(models[0], "seal", rank=0)), manifests[0])
                    views = [torch.utils.dlpack.from_dlpack(handle.dlpack()) for handle in handles]
                    views[0].fill_(17); views[1].fill_(29)
                    self.assertTrue(torch.all(views[0] == 17).item())
                    self.assertTrue(torch.all(views[1] == 29).item())
                    views.clear()
                finally:
                    views.clear()
                    for handle in handles:
                        await invoke(handle, "close")
                    for model in reversed(models):
                        self.assertTrue(await invoke(model, "retire"))
                        await invoke(model, "close", streams_json="{}")
            asyncio.run(scenario())

    def test_independent_slot_groups_keep_native_atomic_request_ownership(self):
        import asyncio
        from omni_flow.utils.native_runtime.asyncio import call_native
        from test_native_sequence_generate import _fixture_sequence_resources
        with base.fixture(configure=lambda config: config.update(metadata_domain="hybrid-native")) as (client, _), _fixture_sequence_resources(client) as resources:
            resource = dict(name="hybrid", parameter="hybrid-kv", revision="r",
                            schema="u8", layout="kv-state", components=[])
            model = client.model_pools(json.dumps(dict(resource=resource)))
            handles = []
            for name, count, page, group in (("k", 4, 4, "tokens"),
                    ("v", 4, 4, "tokens"), ("state", 2, 1, "state")):
                layout = dict(version=2, sub_axes=[[name]], slice_axes=[["0"]],
                    tensor=dict(page_size=page, mid_shape=[1], post_shape=[2],
                        dtype="u8", dummy_prefix_rows=page, sliding_window=None),
                    codec=dict(kind="l1_block"))
                handles.append(model.add_component(json.dumps(dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), layout=layout,
                    canonical_layout=layout, page_count=count, device=None, slot_group=group))))
            manifest = json.loads(base.seal_model(model))
            registered = {row["pool"]: row for row in manifest["components"]}
            self.assertEqual(registered[handles[0].pool]["slot_group"], registered[handles[1].pool]["slot_group"])
            self.assertNotEqual(registered[handles[0].pool]["slot_group"], registered[handles[2].pool]["slot_group"])
            request = client.begin_request("hybrid", "hybrid")
            config = dict(resource=manifest["resource"]["name"], component="unused", pool=None, rank=None,
                independent_groups=True, resource_groups=[dict(group_id="full", kind="token_pages", components=[0, 1]),
                                 dict(group_id="linear", kind="state_slots", components=[2])],
                components=[dict(component=handle.component, pool=handle.pool,
                    rank=dict(rank=0, component=index)) for index, handle in enumerate(handles)])
            intents = [dict(component_index=index, intent=dict(read_page_ids=[],
                cow_source_page_id=None, private_pages=3 if index < 2 else 1)) for index in range(3)]
            async def call(owner, operation, **kwargs):
                return await call_native(getattr(owner, operation + "_async"),
                    base.native.NativeCompletionPort, **kwargs)
            async def scenario():
                invalid = json.loads(json.dumps(intents))
                invalid[1]["intent"]["private_pages"] = 2
                with self.assertRaisesRegex(ValueError, "identical intents"):
                    await call(client, "kv_components_prepare", config_json=json.dumps(config),
                        request=request, intents_json=json.dumps(invalid))
                lease = await call(client, "kv_components_prepare", config_json=json.dumps(config),
                    request=request, intents_json=json.dumps(intents))
                bindings = [json.loads(lease.local_binding_json(handle.pool)) for handle in handles]
                self.assertEqual(bindings[0]["slots"], bindings[1]["slots"])
                self.assertEqual([len(row["slots"]) for row in bindings], [3, 3, 1])
                # Each group has its own producer capability and logical positions.
                for indices in ((0, 1), (2,)):
                    anchor = indices[0]
                    producer = client.forward_producer_guard(lease, bindings[anchor]["slots"], handles[anchor].pool)
                    await call(producer, "prepare")
                    worker = client.forward_worker_guard(lease.export_forward(), producer.ticket_json,
                        producer.capabilities_json, [handles[index].pool for index in indices],
                        rank=0, ordinal=0, host=True, sequence_has_history=False, import_lease=True)
                    await call(worker, "prepare")
                    rows = json.loads(worker.prepared_component_slots)["components"]
                    self.assertEqual([row["component_index"] for row in rows], list(indices))
                    worker.record_completion(None)
                    await call(worker, "wait_completion")
                    if anchor == 0:
                        done = lease.publish_group_queued("full", [worker.producer],
                            bindings[anchor]["slots"], [1001, 1002, 1003])
                        await call(done, "result", timeout=None)
                    else:
                        # Token proofs cannot authorize a state checkpoint,
                        # nor may the page API publish temporary workspace.
                        rejected = lease.publish_group_queued("linear", [worker.producer],
                            bindings[anchor]["slots"], [2001])
                        with self.assertRaisesRegex(ValueError, "checkpoint contract"):
                            await call(rejected, "result", timeout=None)
                        done = await call(worker.producer, "finish_private")
                        await call(done, "result", timeout=None)
                    await call(worker, "close")
                    await call(producer, "close")
                await call(lease, "close")
                # End the initial request scope so handoff protection on its
                # published pages releases before reusing the 4-slot pool below.
                client.end_request_named("hybrid", "hybrid", cancel=False)
                # The public sequence API carries group demands through the
                # native prefix continuation; it must not allocate in Python.
                from types import SimpleNamespace
                from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
                from omni_flow.data_flow.client.protocol.sequence import PrepareRequest, ResourceDemand
                from omni_flow.data_flow.client.allocation import PageAllocationIntent
                client.begin_request("hybrid", "hybrid")
                provider = DataFlowV2Sequence(SimpleNamespace(
                    parameter_name=lambda name: "hybrid:" + name,
                    _native_client=client, _resources=resources, resolve_request=client.resolve_request),
                    dict(kv=dict(config, components=[config["components"][2], *config["components"][:2]],
                        resource_groups=[dict(group_id="linear", kind="state_slots", components=[0]),
                                         dict(group_id="full", kind="token_pages", components=[1, 2])]),
                         kv_page_size=4))
                for static in (False, True):
                    events = []
                    async def before(snapshot):
                        events.append("before")
                    def demand_for_snapshot(snapshot):
                        self.assertEqual(events, ["before"])
                        self.assertEqual(snapshot.prefix_len, 0)
                        events.append("demand")
                        return (ResourceDemand("full", 3), ResourceDemand("linear", 1, 1))
                    prepared = await provider.prepare_async(PrepareRequest("hybrid", "hybrid",
                        history=False, purpose="diffusion" if static else "generate",
                        input_ids=() if static else tuple(range(9)), extend_len=12 if static else 0,
                        history_output_len=0 if static else 3,
                        allocation_intent=PageAllocationIntent((), None, 3) if static else None,
                        before_allocate=before if static else None,
                        resource_demands_for_snapshot=demand_for_snapshot if static else None,
                        resource_demands=() if static else (ResourceDemand("full", 3), ResourceDemand("linear", 1, 1))))
                    if static:
                        self.assertEqual(events, ["before", "demand"])
                    self.assertEqual(len(prepared.assignment.private_slots), 3)
                    self.assertEqual(len(prepared.slots_by_rank["0"]), 3)
                    self.assertEqual([len(prepared.slots_by_pool[h.pool]) for h in handles], [3, 3, 2])
                    for group_handles, group_name, expected_roles in (
                        (handles[:2], "full", ["resident"] * 3),
                        (handles[2:], "linear", ["resident", "workspace"]),
                    ):
                        pools = [handle.pool for handle in group_handles]
                        producer = client.forward_producer_guard(prepared.lease, prepared.slots_by_pool[pools[0]], pools[0])
                        await call(producer, "prepare")
                        worker = client.forward_worker_guard(prepared.lease.export_forward(), producer.ticket_json,
                            producer.capabilities_json, pools, rank=0, ordinal=0, host=True,
                            sequence_has_history=False, import_lease=True)
                        await call(worker, "prepare")
                        rows = json.loads(worker.prepared_component_slots)["components"]
                        self.assertTrue(all(row["resource_group"]["group_id"] == group_name for row in rows))
                        self.assertTrue(all(row["slot_roles"] == expected_roles for row in rows))
                        from omni_flow.data_flow.client.forward.placement import parse_component_placements
                        projected = parse_component_placements(worker.prepared_component_slots, pools=pools, rank=0)
                        self.assertTrue(all(row.slot_roles == tuple(expected_roles) for row in projected))
                        worker.record_completion(None)
                        await call(worker, "wait_completion")
                        await call(worker, "finish_private")
                        await call(worker, "finish_private")  # Original close is idempotent.
                        await call(worker, "close")
                        await call(producer, "close")
                    await provider.close_prepared_async(prepared)
            asyncio.run(scenario())
            client.end_request_named("hybrid", "hybrid", cancel=True)
            for handle in handles:
                handle.close()
            model.close()

    def test_opaque_arena_prepare_has_no_synthetic_token_assignment(self):
        import asyncio
        import torch
        from types import SimpleNamespace
        from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
        from omni_flow.data_flow.client.protocol.sequence import PrepareRequest, ResourceDemand
        from omni_flow.utils.native_runtime.asyncio import call_native
        from test_native_sequence_generate import _fixture_sequence_resources
        with base.fixture(configure=lambda config: config.update(metadata_domain="opaque-native")) as (client, _), _fixture_sequence_resources(client) as resources:
            model = client.model_pools(json.dumps(dict(resource=dict(name="opaque", parameter="packed-arena",
                revision="r", schema="bytes", layout="packed", components=[]))))
            handles = []
            for index, count in enumerate((5, 3)):
                layout = dict(version=2, sub_axes=[[str(index)]], slice_axes=[["0"]],
                    tensor=dict(page_size=1, mid_shape=[1], post_shape=[16], dtype="u8",
                                dummy_prefix_rows=1, sliding_window=None), codec=dict(kind="l1_block"))
                handles.append(model.add_component(json.dumps(dict(layout=layout, canonical_layout=layout,
                    page_count=count, device=None, slot_group=f"arena{index}",
                    resource_group=dict(same_slots=False, group_id=f"arena{index}", kind="arena_slots")))))
            manifest = json.loads(base.seal_model(model))
            config = dict(resource=manifest["resource"]["name"], component=handles[0].component,
                pool=None, rank=None, independent_groups=True,
                resource_groups=[dict(group_id=f"arena{i}", kind="arena_slots", components=[i]) for i in range(2)],
                components=[dict(component=handle.component, pool=handle.pool,
                    rank=dict(rank=0, component=i)) for i, handle in enumerate(handles)])
            manager = SimpleNamespace(parameter_name=lambda name: "opaque:" + name,
                _native_client=client, _resources=resources, resolve_request=client.resolve_request)
            async def call(owner, operation, **kwargs):
                return await call_native(getattr(owner, operation + "_async"), base.native.NativeCompletionPort, **kwargs)
            async def scenario():
                for with_history in (False,):
                    name = "opaque-kv"
                    numeric = client.begin_request(name, name)
                    provider_config = dict(kv=config, kv_page_size=1)
                    provider = DataFlowV2Sequence(manager, provider_config)
                    prepared = await provider.prepare_async(PrepareRequest(name, name, history=False,
                        input_ids=(1, 2, 3), history_output_len=2,
                        input_tensors={},
                        resource_demands=(ResourceDemand("arena0", 0, 3), ResourceDemand("arena1", 0, 2))))
                    self.assertEqual(prepared.allocation_layout, "opaque_slots")
                    self.assertIsNone(prepared.assignment)
                    self.assertIsNone(prepared.slots_by_rank)
                    self.assertEqual([len(prepared.slots_by_pool[h.pool]) for h in handles], [3, 2])
                    for group in json.loads(prepared.lease.forward_groups_json):
                        pools = [component["pool"] for component in group["components"]]
                        producer = client.forward_producer_guard(prepared.lease, group["slots"], pools[0])
                        await call(producer, "prepare")
                        worker = client.forward_worker_guard(prepared.lease.export_forward(), producer.ticket_json,
                            producer.capabilities_json, pools, rank=0, ordinal=0, host=True,
                            sequence_has_history=with_history, import_lease=True)
                        await call(worker, "prepare")
                        rows = json.loads(worker.prepared_component_slots)["components"]
                        self.assertTrue(all(row["resource_group"]["kind"] == "arena_slots" for row in rows))
                        self.assertTrue(all(set(row["slot_roles"]) == {"workspace"} for row in rows))
                        worker.bind_stream(None)
                        reserved = base.call(client, "health")["global_private_reserved_pages"]
                        with self.assertRaisesRegex(RuntimeError, "record actual compute stream"):
                            await call(worker, "finish_private")
                        self.assertEqual(base.call(client, "health")["global_private_reserved_pages"], reserved)
                        worker.record_completion(None)
                        await call(worker, "finish_private")
                        await call(producer, "close")
                    await provider.close_prepared_async(prepared)
                    client.end_request_named(name, name, cancel=True)
            asyncio.run(scenario())
            for handle in handles:
                handle.close()
            model.close()

    def test_aligned_group_binding_retry_is_selective(self):
        for reason, retryable in (("model group binding", True), ("pool retiring", False)):
            with self.subTest(reason=reason), base.fixture() as (_, config):
                attempts = []
                def override(request):
                    if request.get("method") == "register_aligned_group":
                        attempts.append(request)
                        if len(attempts) <= 2:
                            return dict(status="error", kind="busy", message="resource busy: " + reason)
                with base.rpc_barrier_proxy(config["socket"], lambda _: None,
                                            reply_override=override) as proxy:
                    peer = base.native.Client(proxy)
                    resource = dict(name="retry-model", parameter="retry-kv", revision="r",
                                    schema="u8", layout="kv", components=[])
                    layout = dict(version=2, sub_axes=[["k"]], slice_axes=[["0"]],
                                  tensor=dict(page_size=4, mid_shape=[1], post_shape=[2], dtype="u8",
                                              dummy_prefix_rows=4, sliding_window=None), codec=dict(kind="l1_block"))
                    model = peer.model_pools(json.dumps(dict(resource=resource)))
                    handle = model.add_component(json.dumps(dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), layout=layout, canonical_layout=layout,
                                                                 page_count=2, device=None)))
                    try:
                        if retryable:
                            manifest = json.loads(base.seal_model(model))
                            self.assertEqual(manifest["resource"]["parameter"], "retry-kv")
                            self.assertEqual(len(attempts), 3)
                            self.assertTrue(all(request == attempts[0] for request in attempts))
                        else:
                            with self.assertRaisesRegex(base.native.NativeBusy, reason):
                                base.seal_model(model)
                            self.assertEqual(len(attempts), 1)
                    finally:
                        handle.close()
                        model.close()
                        peer.close()

    def test_concurrent_owners_share_one_cold_registered_pool(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        import torch
        def configure(config):
            config["registration"]["max_slots"] = 8192
        with base.fixture(configure=configure) as (client, config):
            peers = [client] + [base.native.Client(config["socket"]) for _ in range(7)]
            resource = dict(name="concurrent-model", parameter="concurrent-kv", revision="r",
                            schema="u8", layout="kv", components=[])
            layout = dict(version=2, sub_axes=[["k"]], slice_axes=[["0"]],
                          tensor=dict(page_size=4, mid_shape=[1], post_shape=[1024], dtype="u8",
                                      dummy_prefix_rows=4, sliding_window=None), codec=dict(kind="l1_block"))
            declaration = json.dumps(dict(resource=resource))
            component = dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), layout=layout, canonical_layout=layout, page_count=4096, device=None)
            models = [peer.model_pools(declaration) for peer in peers]
            barrier = Barrier(len(models))
            def register(model):
                barrier.wait(timeout=10)
                handle = model.add_component(json.dumps(component))
                base.seal_model(model)
                return handle
            with ThreadPoolExecutor(max_workers=len(models)) as executor:
                handles = list(executor.map(register, models))
            tensors = [torch.utils.dlpack.from_dlpack(handle.dlpack()) for handle in handles]
            tensors[0].fill_(73)
            self.assertTrue(all(torch.all(tensor == 73).item() for tensor in tensors))
            conflicting = client.model_pools(declaration)
            with self.assertRaisesRegex(ValueError, "geometry/domain"):
                conflicting.add_component(json.dumps(component | dict(page_count=4097)))
            conflicting.close()
            tensors.clear()
            gc.collect()
            for handle in handles:
                handle.close()
            for model in models:
                model.close()
            for peer in peers[1:]:
                peer.close()

    def test_async_mapping_retirement_keeps_alias_and_joins_c32_closers(self):
        import asyncio
        import torch
        from unittest.mock import patch
        from omni_flow.utils.native_runtime.asyncio import call_native
        with base.fixture() as (client, _):
            resource = dict(name="async-retire", parameter="async-retire-kv", revision="r",
                            schema="u8", layout="kv", components=[])
            layout = dict(version=2, sub_axes=[["k"]], slice_axes=[["0"]],
                          tensor=dict(page_size=4, mid_shape=[1], post_shape=[2], dtype="u8",
                                      dummy_prefix_rows=4, sliding_window=None), codec=dict(kind="l1_block"))
            model = client.model_pools(json.dumps(dict(resource=resource)))
            handle = model.add_component(json.dumps(dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), layout=layout, canonical_layout=layout,
                                                         page_count=2, device=None)))
            base.seal_model(model)
            tensor = torch.utils.dlpack.from_dlpack(handle.dlpack())
            tensor.fill_(47)
            async def retire():
                with patch('asyncio.to_thread', side_effect=AssertionError('Python IO executor used')):
                    await call_native(handle.retire_async, base.native.NativeCompletionPort)
                    with self.assertRaisesRegex(RuntimeError, 'still alive'):
                        await call_native(handle.close_async, base.native.NativeCompletionPort)
            asyncio.run(retire())
            self.assertFalse(model.retire())
            self.assertTrue(torch.all(tensor == 47).item())
            del tensor
            gc.collect()
            async def close():
                with patch('asyncio.to_thread', side_effect=AssertionError('Python IO executor used')):
                    await asyncio.gather(*(call_native(handle.close_async, base.native.NativeCompletionPort)
                                           for _ in range(32)))
                    await call_native(model.close_async, base.native.NativeCompletionPort)
            asyncio.run(close())

    def test_explicit_cuda_retirement_keeps_real_alias_until_confirmed_close(self):
        if not base.cuda:
            self.skipTest("explicit serial CUDA retirement gate")
        import time
        import torch
        with base.fixture() as (client, _):
            resource = dict(name="retire-device", parameter="retire-device-kv", revision="r",
                            schema="u8", layout="kv", components=[])
            layout = dict(version=2, sub_axes=[["k"]], slice_axes=[["0"]],
                          tensor=dict(page_size=4, mid_shape=[1], post_shape=[2], dtype="u8",
                                      dummy_prefix_rows=4, sliding_window=None), codec=dict(kind="l1_block"))
            component = dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), layout=layout, canonical_layout=layout, page_count=2, device=0)
            model = client.model_pools(json.dumps(dict(resource=resource)))
            handle = model.add_component(json.dumps(component)); base.seal_model(model)
            tensor = torch.utils.dlpack.from_dlpack(handle.dlpack())
            tensor.fill_(43)
            handle.retire()
            self.assertFalse(model.retire())
            self.assertTrue(torch.all(tensor == 43).item())
            del tensor
            gc.collect()
            handle.close()
            deadline = time.monotonic() + 3
            while not model.retire():
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.005)
            model.close()
            replacement = client.model_pools(json.dumps(dict(resource=resource)))
            next_handle = replacement.add_component(json.dumps(component | dict(page_count=3)))
            base.seal_model(replacement); next_handle.close()
            deadline = time.monotonic() + 3
            while not replacement.retire():
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.005)
            replacement.close()

    def test_explicit_retire_is_shared_busy_retryable_and_reclaims_registration_budget(self):
        import time
        import torch
        def configure(config):
            config["registration"]["max_pools"] = 2  # static cpu + one model arena
        with base.fixture(configure=configure) as (first, config):
            second = base.native.Client(config["socket"])
            resource = dict(name="retire-model", parameter="retire-kv", revision="r",
                            schema="u8", layout="kv", components=[])
            declaration = json.dumps(dict(resource=resource, capacity_groups=["retire-capacity"]))
            first_capacity, second_capacity = first.next_request_id(), second.next_request_id()
            first.negotiate_capacity(first_capacity, "retire-capacity", 4, 2, 1, "first")
            second.negotiate_capacity(second_capacity, "retire-capacity", 4, 2, 1, "second")
            layout = dict(version=2, sub_axes=[["k"]], slice_axes=[["0"]],
                          tensor=dict(page_size=4, mid_shape=[1], post_shape=[2], dtype="u8",
                                      dummy_prefix_rows=4, sliding_window=None), codec=dict(kind="l1_block"))
            component = dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), layout=layout, canonical_layout=layout, page_count=2, device=None)
            a, b = first.model_pools(declaration), second.model_pools(declaration)
            ah, bh = a.add_component(json.dumps(component)), b.add_component(json.dumps(component))
            base.seal_model(a); base.seal_model(b)
            at = torch.utils.dlpack.from_dlpack(ah.dlpack())
            bt = torch.utils.dlpack.from_dlpack(bh.dlpack())
            at.fill_(29)
            self.assertTrue(torch.all(bt == 29).item())
            ah.retire()
            self.assertTrue(a.retire())  # unsubscribe only; the second client owns it
            with self.assertRaisesRegex(ValueError, "below already finalized"):
                second.negotiate_capacity(second_capacity, "retire-capacity", 4, 1, 1, "second")
            self.assertTrue(torch.all(bt == 29).item())
            del at
            gc.collect()
            ah.close(); a.close()
            bh.retire()
            self.assertFalse(b.retire())  # a real tensor alias still owns the mapping
            successor = first.model_pools(declaration)
            with self.assertRaisesRegex(RuntimeError, "retiring"):
                successor.add_component(json.dumps(component | dict(page_count=1)))
            del bt
            gc.collect()
            bh.close()
            deadline = time.monotonic() + 3
            while not b.retire():
                self.assertLess(time.monotonic(), deadline, "actual native mapping drain")
                time.sleep(0.005)
            self.assertTrue(b.retire())
            capacity = json.loads(first.negotiate_capacity(first_capacity, "retire-capacity", 4, 1, 1, "first"))
            self.assertEqual(capacity["page_count"], 1)
            # Budget and the same physical name can be reused with new geometry.
            ch = successor.add_component(json.dumps(component | dict(page_count=1)))
            base.seal_model(successor)
            self.assertEqual(ch.pool, bh.pool)
            self.assertEqual(ch.page_count, 1)
            ch.close()
            deadline = time.monotonic() + 3
            while not successor.retire():
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.005)
            successor.close(); b.close(); second.close()

    def test_native_model_page_one_remains_supported_within_slot_budget(self):
        import torch
        with base.fixture() as (client, _):
            resource = dict(name="page-one", parameter="small-model", revision="r",
                            schema="u8", layout="kv", components=[])
            model = client.model_pools(json.dumps(dict(resource=resource)))
            layout = dict(version=2, sub_axes=[["k"]], slice_axes=[["0"]],
                          tensor=dict(page_size=1, mid_shape=[1], post_shape=[2], dtype="u8",
                                      dummy_prefix_rows=1, sliding_window=None), codec=dict(kind="l1_block"))
            handle = model.add_component(json.dumps(dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), layout=layout, canonical_layout=layout,
                                                        page_count=128, device=None)))
            manifest = json.loads(base.seal_model(model))
            self.assertEqual(manifest["components"][0]["slots"], 129)
            tensor = torch.utils.dlpack.from_dlpack(handle.dlpack())
            self.assertEqual(tuple(tensor.shape), (129, 1, 1, 2))
            tensor.fill_(9)
            self.assertTrue(torch.all(tensor == 9).item())
            del tensor
            gc.collect()
            handle.close()
            model.close()

    def test_restart_capacity_keeps_independent_resource_group_units(self):
        import torch
        from threading import RLock
        from omni_flow.data_flow.client.manager import NativeDataFlowManager
        with base.fixture() as (client, config):
            manager = object.__new__(NativeDataFlowManager)
            manager._native_client = client
            manager._native_cuda_streams = None
            manager.model, manager.revision = "hybrid-restart", "r"
            manager._equivalents, manager._mm_ordinals = {}, {}
            manager._models, manager._model_tensors = {}, {}
            manager._model_lock = RLock()
            manager._restored_model_manifests, manager.model_manifests, manager.config = {}, {}, {}
            manager.configure_model_layout(1, [["0"]])
            tensors = []
            for group, kind, pages, page_size in (("full", "token_pages", 4, 4),
                    ("window", "window_pages", 3, 4), ("linear", "state_slots", 2, 1)):
                tensor, count = manager.alloc_global_params("kv_cache", sub_names_list=[[group]],
                    page_count=pages, page_size=page_size, mid_shape=[1], slice_names_list=[["0"]],
                    post_shape=[2], dtype=torch.uint8, device="cpu", first_n_token_for_dummy_output=page_size,
                    slot_group=group, resource_group={'same_slots': False, "group_id": group, "kind": kind})
                tensors.append(tensor)
                self.assertEqual(count, pages)
            manager.global_params_final_handle()
            self.assertEqual(manager.finalized_global_params_page_count(
                name="kv_cache", page_size=4, device="cpu", rank=0, tp_size=1), 4)
            groups = {item['group_id']: item for item in manager.restored_global_params_resource_capacities(
                name="kv_cache", device="cpu")}
            self.assertEqual({key: (row['slots'], row['page_size']) for key, row in groups.items()},
                             {"full": (4, 4), "window": (3, 4), "linear": (2, 1)})
            del tensor
            tensors.clear()
            gc.collect()
            for handle in manager._model_tensors["kv_cache"]:
                handle.close()
            for model in manager._models.values():
                model.close()

    def test_restart_capacity_uses_sealed_bindings_and_rejects_layout_changes(self):
        import torch
        from threading import RLock
        from omni_flow.data_flow.client.manager import NativeDataFlowManager
        with base.fixture() as (client, config):
            manager = object.__new__(NativeDataFlowManager)
            manager._native_client = client
            manager._native_cuda_streams = None
            manager.model = "restart-checkpoint"
            manager.revision = "r"
            manager._equivalents = {}
            manager._mm_ordinals = {}
            manager._models = {}
            manager._model_tensors = {}
            manager._model_lock = RLock()
            manager._restored_model_manifests = {}
            manager.model_manifests = {}
            manager.config = {}
            manager.configure_model_layout(1, [["0"]])
            query = dict(name="kv_cache", page_size=4, device="cpu", rank=0, tp_size=1)
            self.assertIsNone(manager.finalized_global_params_page_count(**query))
            geometry = dict(resource_group=dict(group_id="full", kind="token_pages", same_slots=True),
                            sub_names_list=[["kv"]], page_count=4, page_size=4,
                            mid_shape=[1], slice_names_list=[["0"]], post_shape=[2],
                            dtype=torch.uint8, device="cpu", first_n_token_for_dummy_output=4)
            tensor, count = manager.alloc_global_params("kv_cache", **geometry)
            manager.global_params_final_handle()
            self.assertEqual(manager.finalized_global_params_page_count(**query), count)
            for changed in (dict(page_size=8), dict(rank=1), dict(tp_size=2), dict(device="cuda:0")):
                with self.assertRaises(RuntimeError):
                    manager.finalized_global_params_page_count(**(query | changed))
            with self.assertRaisesRegex(RuntimeError, "layout differs"):
                manager.alloc_global_params("kv_cache", **(geometry | dict(post_shape=[3])))
            # A new role's handle maps the same physical pool, without a second
            # allocation. Exact complete layout must match before attachment.
            old_pool = manager._model_tensors["kv_cache"][0].pool
            tensor.fill_(7)
            del tensor
            gc.collect()
            for handle in manager._model_tensors["kv_cache"]:
                handle.close()
            for model in manager._models.values():
                model.close()
            client.close()
            manager._native_client = base.native.Client(config["socket"])
            manager._models = {}
            manager._model_tensors = {}
            manager._restored_model_manifests = {}
            self.assertEqual(manager.finalized_global_params_page_count(**query), count)
            second, second_count = manager.alloc_global_params("kv_cache", **geometry)
            self.assertEqual(second_count, count)
            self.assertEqual(manager._model_tensors["kv_cache"][0].pool, old_pool)
            self.assertTrue(torch.all(second == 7).item())
            del second
            gc.collect()
            for handle in manager._model_tensors["kv_cache"]:
                handle.close()
            for model in manager._models.values():
                model.close()
            manager._native_client.close()

    def test_multiple_sub_names_are_distinct_real_pools_in_one_aligned_group(self):
        import torch
        with base.fixture() as (client, _):
            resource = dict(name="named-model", parameter="named-checkpoint", revision="r",
                            schema="named-u8", layout="kv-family", components=[])
            model = client.model_pools(json.dumps(dict(resource=resource)))
            layout = dict(version=2, sub_axes=[["k", "v"], ["layer0", "layer1"]], slice_axes=[["h1", "h0"]],
                          tensor=dict(page_size=4, mid_shape=[1], post_shape=[2], dtype="u8",
                                      dummy_prefix_rows=4, sliding_window=None), codec=dict(kind="l1_block"))
            config = json.dumps(dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), layout=layout, canonical_layout=layout, page_count=4, device=None))
            with self.assertRaisesRegex(ValueError, "add_named_components"):
                model.add_component(config)
            handles = model.add_named_components(config)
            self.assertEqual([json.loads(h.component) for h in handles],
                             [["k", "layer0"], ["k", "layer1"], ["v", "layer0"], ["v", "layer1"]])
            self.assertEqual(len({h.pool for h in handles}), 4)
            manifest = json.loads(base.seal_model(model))
            tensors = [torch.utils.dlpack.from_dlpack(h.dlpack()) for h in handles]
            self.assertEqual(len({t.data_ptr() for t in tensors}), 4)
            self.assertTrue(all(tuple(t.shape) == (20, 1, 2, 2) for t in tensors))
            request = client.begin_request("named-forward", "session")
            operation = client.next_id()
            branches = [dict(branch=i, resource=manifest["resource"]["name"], component=h.component,
                             source=h.pool, target=h.pool, read_page_ids=[], cow_page_ids=[], scratch_pages=3)
                        for i, h in enumerate(handles)]
            base.call(client, "transfer", request=dict(operation="submit_allocation_groups", owner=base.owner(client),
                      request=request, items=[dict(operation=operation, branches=branches, aligned=True)]))
            receipt = json.loads(client.operation(request, operation).result(5))
            assignments = receipt.get("branches", receipt.get("allocations"))
            self.assertEqual([a["assignment"]["private_slots"] for a in assignments], [[1, 2, 3]] * 4)
            client.end_request_named("named-forward", "session", True)
            tensors.clear()
            gc.collect()
            for handle in handles:
                handle.close()
            model.close()

    def test_mapping_close_joins_original_mm_operation_before_retirement(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        entered, release, hold = threading.Event(), threading.Event(), threading.Event()
        def before(request):
            if hold.is_set() and request.get('method') == 'observe_operations':
                entered.set()
                if not release.wait(10):
                    raise RuntimeError('test mapping completion barrier timed out')
        with base.fixture() as (_, service):
            with base.rpc_barrier_proxy(service['socket'], before, control=True) as endpoint:
                client = base.native.Client(endpoint)
                model = client.model_pools(json.dumps(dict(resource=dict(name='mapping-close',
                    parameter='mapping-close', revision='r', schema='u8', layout='kv', components=[]))))
                layout = dict(version=2, sub_axes=[['kv']], slice_axes=[['0']],
                    tensor=dict(page_size=4, mid_shape=[], post_shape=[2], dtype='u8',
                                dummy_prefix_rows=4, sliding_window=None), codec=dict(kind='l1_block'))
                handle = model.add_component(json.dumps(dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), layout=layout, canonical_layout=layout,
                                                            page_count=4, device=None)))
                base.seal_model(model)
                try:
                    with ThreadPoolExecutor(max_workers=1) as workers:
                        hold.set()
                        closed = workers.submit(handle.close)
                        try:
                            self.assertTrue(entered.wait(5), 'close must observe its original MM operation')
                            self.assertFalse(closed.done(), 'close returned before the MM completion receipt')
                        finally:
                            release.set()
                        closed.result(timeout=10)
                    self.assertTrue(model.retire())
                    handle.close()  # A confirmed close is idempotent after retirement.
                finally:
                    release.set()
                    hold.clear()
                    handle.close()
                    model.close()
                    client.close()

    def test_single_shard_dp_models_share_canonical_cold_inventory(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory, base.fixture() as (client, _):
            resource = dict(name="shared-cold", parameter="shared-cold", revision="r",
                            schema="u8", layout="kv", components=[])
            layout = dict(version=2, sub_axes=[["kv"]], slice_axes=[["0"]],
                          tensor=dict(page_size=4, mid_shape=[], post_shape=[2], dtype="u8",
                                      dummy_prefix_rows=4, sliding_window=None), codec=dict(kind="l1_block"))
            models, handles, manifests = [], [], []
            try:
                for dp in range(2):
                    model = client.model_pools(json.dumps(dict(resource=resource, data_parallel_rank=dp,
                        tiers=[dict(storage=dict(medium="host"), ratio=1,
                                    high_percent=80, low_percent=60),
                               dict(storage=dict(medium="file", directory=directory, volume="shared-cold",
                                                 durability="sync_data"), ratio=2, high_percent=80, low_percent=60)])))
                    models.append(model)
                    handles.append(model.add_component(json.dumps(dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), layout=layout, canonical_layout=layout,
                                                                       page_count=4, device=None))))
                    manifests.append(json.loads(base.seal_model(model)))
                self.assertNotEqual(handles[0].pool, handles[1].pool)
                self.assertEqual(manifests[0]["cold_tiers"], manifests[1]["cold_tiers"])
                self.assertEqual(len(manifests[0]["cold_tiers"]), 2)
                self.assertTrue(manifests[0]["cold_tiers"][0]["targets"])
                legacy = dict(manifests[0], canonical_tier=manifests[0]["cold_tiers"][0])
                with self.assertRaisesRegex(RuntimeError, "unknown field"):
                    base.call(client, "register_model", owner=base.owner(client), request=1, manifest=legacy)
                # Shared registration is immutable and must survive one DP owner retiring.
                handles[0].close()
                self.assertTrue(models[0].retire())
                models[0].close()
                self.assertEqual(json.loads(base.seal_model(models[1]))["cold_tiers"], manifests[1]["cold_tiers"])
            finally:
                for handle in handles:
                    handle.close()
                for model in models:
                    model.close()

    def test_tp_tiers_exclude_private_state_with_distinct_capacity(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory, base.fixture(
                configure=lambda config: config['registration'].update(max_pools=32)) as (client, _):
            resource=dict(name='hybrid-tier',parameter='hybrid-tier',revision='r',
                          schema='u8',layout='heads',components=[])
            tiers=[dict(storage=dict(medium='host'),ratio=1,high_percent=75,low_percent=25),
                   dict(storage=dict(medium='file',directory=directory,volume='cold',
                                     durability='buffered'),ratio=2,high_percent=75,low_percent=25)]
            models=[client.model_pools(json.dumps(dict(resource=resource,tp_size=2,tiers=tiers)))
                    for _ in range(2)]
            handles=[]
            for rank,model in enumerate(models):
                for name,kind,slots in [('kv','token_pages',8),('state','state_slots',2)]:
                    full=dict(version=2,sub_axes=[[name]],slice_axes=[['0','1']],
                              tensor=dict(page_size=1,mid_shape=[],post_shape=[2],dtype='u8',
                                          dummy_prefix_rows=1,sliding_window=None),codec=dict(kind='l1_block'))
                    handles.append(model.add_component(json.dumps(dict(
                        layout=dict(full,slice_axes=[[str(rank)]]),canonical_layout=full,
                        page_count=slots,device=None,slot_group=name,resource_group=dict(same_slots=False, group_id=name,kind=kind)))))
            declarations=[json.loads(model.declaration_json(rank)) for rank,model in enumerate(models)]
            manifests=[json.loads(base.seal_model(model, rank,json.dumps(declarations)))
                       for rank,model in enumerate(models)]
            first=manifests[0]
            self.assertEqual(len(first['components']),2)
            for tier in first["cold_tiers"]:
                self.assertEqual(set(tier['targets']),{'["kv"]'})
            import asyncio
            from omni_flow.utils.native_runtime.asyncio import call_native
            async def reserve_all():
                return await asyncio.gather(*(call_native(model.reserve_padding_async,
                    base.native.NativeCompletionPort) for model in models))
            for encoded in asyncio.run(reserve_all()):
                self.assertEqual(len(json.loads(encoded)['components']),2)
            for model in models:
                model.close()
            for handle in handles:
                handle.close()
            self.assertEqual(base.call(client,'health')['global_private_reserved_pages'],0)

    def test_tp_canonical_cpu_file_chain_roundtrip(self):
        self._tp_canonical_cpu_file_chain_roundtrip(device=False)

    def test_two_gpu_tp_canonical_cpu_file_chain_roundtrip(self):
        import torch
        if not base.cuda or torch.cuda.device_count() < 2:
            self.skipTest("explicit two-device CUDA tier gate")
        self._tp_canonical_cpu_file_chain_roundtrip(device=True)

    def _tp_canonical_cpu_file_chain_roundtrip(self, *, device):
        import asyncio
        import copy
        import tempfile
        import torch
        from omni_flow.utils.native_runtime.asyncio import call_native

        # Host-backed rank pools exercise the exact TP layout/metadata path on
        # CPU CI. Reordered complete layouts exercise equivalent TP replicas.
        for replicated in (False, True):
            for extra_tier in (False, True):
                with self.subTest(replicated=replicated, extra_tier=extra_tier), tempfile.TemporaryDirectory() as directory:
                    def configure(config):
                        config["registration"]["max_pools"] = 32
                        config["max_host_bytes"] = 128 * 1024**2
                        config["local_staging_pool"] = "cpu"
                        config["matching"] = dict()
                    with base.fixture(configure=configure) as (client, _):
                        async def invoke(obj, method, **kwargs):
                            return await call_native(getattr(obj, method + "_async"),
                                                     base.native.NativeCompletionPort, **kwargs)
                        async def rpc(method, **kwargs):
                            return json.loads(await invoke(client, "call_json",
                                request=json.dumps(dict(method=method, **kwargs))))
                        async def scenario():
                            resource = dict(name="tp-cold", parameter="tp-cold", revision="r",
                                            schema="u8", layout="heads", components=[])
                            host = dict(storage=dict(medium="host"), ratio=1, high_percent=25, low_percent=0)
                            disk = dict(storage=dict(medium="file", directory=directory,
                                        volume="cold", durability="sync_data"), ratio=2, high_percent=10, low_percent=0)
                            with self.assertRaisesRegex(ValueError, "CPU first tier"):
                                client.model_pools(json.dumps(dict(resource=resource, tp_size=2, tiers=[disk])))
                            tiers = [host, disk]
                            if extra_tier:
                                tiers.append(dict(disk, storage=dict(disk["storage"], volume="colder"), ratio=3))
                            models = [client.model_pools(json.dumps(dict(resource=resource, tp_size=2,
                                      tiers=tiers, watermark_batch_pages=2))) for _ in range(2)]
                            full = dict(version=2, sub_axes=[["k", "v"]], slice_axes=[["h0", "h1"]],
                                        tensor=dict(page_size=2, mid_shape=[], post_shape=[1], dtype="u8",
                                                    dummy_prefix_rows=2, sliding_window=None), codec=dict(kind="l1_block"))
                            heads = ([['h0', 'h1'], ['h1', 'h0']] if replicated else [['h0'], ['h1']])
                            if device and replicated:
                                # MLA-like physical replicas: identical single
                                # latent slice on distinct CUDA devices.
                                full["slice_axes"] = [["h0"]]
                                heads = [["h0"], ["h0"]]
                            handles = []
                            for rank, (model, local) in enumerate(zip(models, heads)):
                                layout = dict(full, slice_axes=[local])
                                handles.append(await invoke(model, "add_named_components", config_json=json.dumps(
                                    dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), layout=layout, canonical_layout=full, page_count=4, device=rank if device else None))))
                            declarations = [json.loads(model.declaration_json(rank)) for rank, model in enumerate(models)]
                            manifests = [json.loads(await invoke(model, "seal", rank=rank,
                                coverage_json=json.dumps(declarations))) for rank, model in enumerate(models)]
                            await asyncio.gather(*(invoke(model, 'activate', streams_json=base.initialization_streams(force_cuda=device)) for model in models))
                            tensors = [[torch.utils.dlpack.from_dlpack(h.dlpack()) for h in group] for group in handles]
                            configs = [dict(resource=manifest["resource"]["name"], component="",
                                components=[dict(component=h.component, pool=h.pool, rank=dict(rank=rank, component=i))
                                            for i, h in enumerate(group)])
                                       for rank, (manifest, group) in enumerate(zip(manifests, handles))]
                            first = manifests[0]
                            self.assertEqual(len(first["cold_tiers"]), len(tiers))
                            self.assertFalse(manifests[1]["cold_tiers"])
                            cpu = first["cold_tiers"][0]["targets"]
                            ssd = first["cold_tiers"][-1]["targets"]
                            self.assertEqual(set(cpu), set(ssd))
                            # Invalid chains are rejected by the daemon, not only the SDK.
                            request = await invoke(client, "begin_request", name="cold-test", session="cold-test")
                            invalid = []
                            bad = copy.deepcopy(first)
                            bad["cold_tiers"][1]["targets"] = cpu
                            invalid.append(bad)  # repeated pools would form a cycle
                            bad = copy.deepcopy(first)
                            bad["cold_tiers"].pop(0)
                            invalid.append(bad)
                            bad = copy.deepcopy(first)
                            bad["cold_tiers"][1]["targets"].pop(next(iter(cpu)))
                            invalid.append(bad)  # incomplete component group
                            bad = copy.deepcopy(first)
                            bad["cold_tiers"] *= 8
                            invalid.append(bad)  # bounded tier depth
                            bad = copy.deepcopy(first)
                            bad["cold_tiers"][0]["targets"] = ssd
                            invalid.append(bad)  # canonical first tier must be Host
                            for bad in invalid:
                                with self.assertRaisesRegex(ValueError, "canonical tier"):
                                    await rpc("register_model", owner=base.owner(client), request=request, manifest=bad, domain=declarations)
                            def payload(rank, component):
                                offset = 30 if component == '["v"]' else 10
                                return [offset + token * 2 + int(head[1:]) for token in range(2) for head in heads[rank]]
                            for rank, group in enumerate(handles):
                                lease = await invoke(client, "kv_sequence_prepare", config_json=json.dumps(configs[rank]),
                                    request=request, intent_json=json.dumps(dict(read_page_ids=[],
                                    cow_source_page_id=None, private_pages=1)), allow_prefix_miss=False)
                                slots = json.loads(lease.pool_slots_json)[group[0].pool]
                                producer = client.forward_producer_guard(lease, slots, group[0].pool)
                                await invoke(producer, "prepare")
                                worker = client.forward_worker_guard(lease.export_forward(), producer.ticket_json,
                                    producer.capabilities_json, [h.pool for h in group], rank=rank, ordinal=rank if device else 0,
                                    host=not device, sequence_has_history=False, import_lease=True)
                                await invoke(worker, "prepare")
                                for handle, tensor in zip(group, tensors[rank]):
                                    tensor[slots[0]*2:(slots[0]+1)*2].copy_(
                                        torch.tensor(payload(rank, handle.component), dtype=torch.uint8).reshape(2, -1, 1))
                                del tensor
                                worker.record_completion(torch.cuda.current_stream(rank).cuda_stream if device else None)
                                await invoke(worker, "wait_completion")
                                receipt = lease.publish_complete_queued([worker.producer], slots, [7])
                                await invoke(receipt, "result", timeout=None)
                                await invoke(worker, "close")
                                await invoke(producer, "close")
                                await invoke(lease, "close")
                            # End the producing request scope before explicit
                            # cold-tier eviction so request handoff protection
                            # releases cleanly, then open a fresh reader scope.
                            await invoke(client, "end_request_named", name="cold-test", session="cold-test")
                            request = await invoke(client, "begin_request", name="cold-test", session="cold-test")
                            async def snapshots():
                                return {component: await rpc("snapshot", resource=first["resource"]["name"],
                                        component=component, page_id=7) for component in cpu}
                            deadline = asyncio.get_running_loop().time() + 20
                            while True:
                                rows = await snapshots()
                                if all(any(value["phase"] == "ready"
                                           and value["key"]["location"]["pool"] == ssd[component]
                                           for value in values) for component, values in rows.items()):
                                    break
                                self.assertLess(asyncio.get_running_loop().time(), deadline, rows)
                                await asyncio.sleep(0.1)
                            # Watermark backs up without releasing any source.
                            for rank_handles in handles:
                                for handle in rank_handles:
                                    self.assertTrue(any(value["key"]["location"]["pool"] == handle.pool
                                                        for value in rows[handle.component]))
                            for component, values in rows.items():
                                disk_row = next(value for value in values
                                                if value["key"]["location"]["pool"] == ssd[component])
                                self.assertEqual(disk_row["allocation"]["bytes"], 2 * len(full["slice_axes"][0]))
                            # Explicit capacity eviction establishes a true cold
                            # restore. Retire rank pools before canonical tiers;
                            # aligned eviction can remove several components.
                            rank_resources = {handle.pool: manifests[rank]["resource"]["name"]
                                              for rank, group in enumerate(handles) for handle in group}
                            rank_pools = set(rank_resources)
                            # Drain sources before their downstream backups.
                            # Snapshot order is not tier order: evicting a file
                            # copy while its CPU source remains lets the active
                            # watermark worker recreate that copy indefinitely.
                            # Keep watermark enabled and all cold-restore/data
                            # assertions; only order this explicit test cleanup.
                            eviction_order = {pool: 0 for pool in rank_pools}
                            for tier_index, tier in enumerate(
                                first["cold_tiers"], 1
                            ):
                                for pool in tier["targets"].values():
                                    eviction_order.setdefault(pool, tier_index)
                            canonical = dict(first["resource"], name="canonical-eviction-probe",
                                             layout=next(value["key"]["layout"] for value in next(iter(rows.values()))
                                                         if value["key"]["location"]["pool"] not in rank_pools),
                                             component_layouts=declarations[0]["coverage"]["canonical_component_layouts"],
                                             layout_coverage=None)
                            canonical["layout_coverage"] = dict(declarations=[dict(declarations[0]["coverage"],
                                rank=0, tp_size=1, layout=canonical["layout"],
                                component_layouts=canonical["component_layouts"])])
                            existing = next((manifest["resource"] for manifest in manifests
                                             if manifest["resource"]["layout"] == canonical["layout"]), None)
                            if existing is not None:
                                canonical = existing
                            else:
                                await rpc("register", request=dict(owner=base.owner(client), request=request,
                                                                   resources=[canonical]))
                            while True:
                                rows = await snapshots()
                                victims = [(component, value["key"]["location"]["pool"])
                                           for component, values in rows.items() for value in values
                                           if value["key"]["location"]["pool"] != ssd[component]]
                                if not victims:
                                    break
                                component, pool = min(victims, key=lambda item: eviction_order[item[1]])
                                try:
                                    await rpc("evict", resource=rank_resources.get(pool, canonical["name"]),
                                              component=component, page_id=7, pool=pool)
                                except base.native.NativeBusy:
                                    # Ready publication can precede release of
                                    # the background transfer's temporary pins.
                                    await asyncio.sleep(0.005)
                                self.assertLess(asyncio.get_running_loop().time(), deadline, rows)
                            # All CPU/rank copies are gone: demand must read the
                            # file replica and project it into each local layout.
                            for rank, local_handles in enumerate(handles):
                                config = configs[rank]
                                for _ in range(2):  # cold restore followed by a warm hit
                                    matched = await invoke(client, "kv_static_prepare", config_json=json.dumps(config),
                                        request=request, intent_json=json.dumps(dict(read_page_ids=[7],
                                        cow_source_page_id=None, private_pages=0)), page_size=2, allow_prefix_miss=False)
                                    self.assertEqual(json.loads(matched.summary_json)["kv_hit_len"], 2)
                                    lease = await invoke(matched, "finish_alloc", prefix_len=2)
                                    for handle in local_handles:
                                        actual = await rpc("read", resource=manifests[rank]["resource"]["name"],
                                                           component=handle.component, page_id=7, pool=handle.pool)
                                        self.assertEqual(actual["bytes"], payload(rank, handle.component))
                                    await invoke(lease, "close")
                            await invoke(client, "end_request_named", name="cold-test", session="cold-test")
                            tensors.clear()
                            gc.collect()
                            for group in handles:
                                for handle in group:
                                    await invoke(handle, "close")
                            for model in reversed(models):
                                deadline = asyncio.get_running_loop().time() + 3
                                while not await invoke(model, "retire"):
                                    self.assertLess(asyncio.get_running_loop().time(), deadline)
                                    await asyncio.sleep(0.005)
                                await invoke(model, "close")
                            health = await rpc("health")
                            self.assertEqual(health["transfer_quarantined_bytes"], 0)
                            self.assertEqual(health["global_held_references"], 0)
                        asyncio.run(scenario())

    def test_tp_cold_tier_registration_survives_disabled_watermark(self):
        self.test_real_tp_declarations_require_all_ranks_and_explicit_full_heads(False)

    def test_real_tp_declarations_require_all_ranks_and_explicit_full_heads(self, watermark_enabled=True):
        import copy
        with base.fixture() as (client, _):
            resource = dict(name="tp-model", parameter="tp-checkpoint", revision="r",
                            schema="heads-u8", layout="kv-family", components=[])
            models = [client.model_pools(json.dumps(dict(resource=resource, tp_size=2, watermark_enabled=watermark_enabled,
                tiers=[dict(storage=dict(medium="host"), ratio=1.0, high_percent=80, low_percent=60)]))) for _ in range(2)]
            full = dict(version=2, sub_axes=[["kv"]], slice_axes=[["h0", "h1", "h2", "h3"]],
                        tensor=dict(page_size=4, mid_shape=[1], post_shape=[2], dtype="u8",
                                    dummy_prefix_rows=4, sliding_window=None), codec=dict(kind="l1_block"))
            handles = []
            for rank, heads in enumerate((["h0", "h2"], ["h1", "h3"])):
                shard = copy.deepcopy(full)
                shard["slice_axes"] = [heads]
                handles.append(models[rank].add_component(json.dumps(dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), layout=shard, canonical_layout=full,
                                                                          page_count=4, device=None))))
            declarations = [json.loads(model.declaration_json(rank)) for rank, model in enumerate(models)]
            self.assertNotEqual(declarations[0]["coverage"]["layout"], declarations[1]["coverage"]["layout"])
            master = declarations[0]["mm_endpoint"]
            self.assertEqual(master, base.call(client, "health")["endpoint"])
            placement = json.loads(base.native.compile_model_management_groups(json.dumps([
                dict(master_endpoint=master, members=declarations)])))
            self.assertEqual(len(placement), 1)
            self.assertEqual(placement[0]["master_endpoint"], master)
            self.assertEqual(placement[0]["machines"][0]["epoch"], declarations[0]["mm_epoch"])
            self.assertEqual(len(placement[0]["machines"][0]["members"]), 2)
            with self.assertRaisesRegex((RuntimeError, ValueError), "all-rank"):
                base.seal_model(models[0], 0)
            with self.assertRaises((RuntimeError, ValueError)):
                base.seal_model(models[0], 0, json.dumps(declarations[:1]))
            forged = copy.deepcopy(declarations)
            forged[1]["coverage"]["layout"] = forged[0]["coverage"]["layout"]
            with self.assertRaises((RuntimeError, ValueError)):
                base.seal_model(models[0], 0, json.dumps(forged))
            for field, value in [('mm_socket', '/different-mm.sock'),
                                 ('mm_endpoint', 'another-machine'),
                                 ('mm_epoch', declarations[1]['mm_epoch'] + 1)]:
                foreign = copy.deepcopy(declarations)
                foreign[1][field] = value
                with self.assertRaisesRegex((RuntimeError, ValueError), 'one local MM incarnation'):
                    base.seal_model(models[0], 0, json.dumps(foreign))
            foreign = copy.deepcopy(declarations)
            foreign[1]['data_parallel_rank'] = 1
            with self.assertRaisesRegex((RuntimeError, ValueError), 'DP or parallel topology'):
                base.seal_model(models[0], 0, json.dumps(foreign))
            altered = copy.deepcopy(declarations)
            altered[0]['components'][0]['slots'] += 1
            with self.assertRaisesRegex((RuntimeError, ValueError), 'capacity/resource-group geometry differs'):
                base.seal_model(models[0], 0, json.dumps(altered))
            with self.assertRaises((RuntimeError, ValueError)):
                base.seal_model(models[0], 0, json.dumps([row['coverage'] for row in declarations]))
            manifests = [json.loads(base.seal_model(model, rank, json.dumps(declarations))) for rank, model in enumerate(models)]
            self.assertEqual(set(manifests[0]["cold_tiers"][0]["targets"]), {"[\"kv\"]"})
            self.assertEqual(manifests[0]["cold_tiers"][0]["watermark_enabled"], watermark_enabled)
            self.assertEqual(manifests[1]["cold_tiers"], [])
            self.assertNotEqual(manifests[0]["resource"]["name"], manifests[1]["resource"]["name"])
            actual = base.call(client, "describe_models", parameter="tp-checkpoint", revision="r")["models"]
            self.assertEqual([m["rank"] for m in actual], [0, 1])
            self.assertEqual([len(m["resource"]["layout_coverage"]["declarations"]) for m in actual], [2, 2])
            # A complete TP1 alternative extends the same logical resource;
            # it must neither conflict with nor replace the existing TP2 group.
            combined = client.model_pools(json.dumps(dict(resource=resource, tp_size=1)))
            combined_handle = combined.add_component(json.dumps(dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), layout=full, canonical_layout=full, page_count=4, device=None)))
            combined_manifest = json.loads(base.seal_model(combined))
            self.assertNotIn(combined_manifest["resource"]["layout"], [m["resource"]["layout"] for m in manifests])
            self.assertEqual(len(base.call(client, "describe_models", parameter="tp-checkpoint", revision="r")["models"]), 3)
            combined_handle.close()
            combined.close()
            for handle in handles:
                handle.close()
            for model in models:
                model.close()

    def test_named_scope_is_explicit_and_late_callbacks_do_not_reopen(self):
        with base.fixture() as (client, _):
            with self.assertRaises(RuntimeError):
                client.resolve_request("request", "session")
            first = client.begin_request("request", "session")
            self.assertEqual(first, client.begin_request("request", "session"))
            self.assertEqual(first, client.resolve_request("request", "session"))
            client.end_request_named("request", "session", True)
            with self.assertRaises(RuntimeError):
                client.resolve_request("request", "session")
            self.assertGreater(client.begin_request("request", "session"), first)
            client.end_request_named("request", "session")

    def test_real_component_maps_share_slot_geometry_and_skip_dummy_page(self):
        import torch
        with base.fixture(device=base.cuda) as (client, _):
            resource = dict(name="model-kv", parameter="checkpoint-kv", revision="test-v1",
                            schema="two-layer-u8", layout="tp1", components=[])
            model = client.model_pools(json.dumps(dict(resource=resource)))
            handles = []
            for layer in range(2):
                layout = dict(version=2, sub_axes=[["kv"], [str(layer)]], slice_axes=[["0", "1"]],
                              tensor=dict(page_size=4, mid_shape=[1], post_shape=[2], dtype="u8",
                                          dummy_prefix_rows=4, sliding_window=None), codec=dict(kind="l1_block"))
                handles.append(model.add_component(json.dumps(dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), layout=layout, canonical_layout=layout, page_count=4,
                                                                     device=0 if base.cuda else None))))
            manifest = json.loads(base.seal_model(model))
            resource = manifest["resource"]
            tensors = [torch.utils.dlpack.from_dlpack(h.dlpack()) for h in handles]
            self.assertEqual(tuple(tensors[0].shape), (20, 1, 2, 2))
            request = client.begin_request("forward", "session")
            operation = client.next_id()
            branches = [dict(branch=i, resource=resource["name"], component=h.component,
                             source=h.pool, target=h.pool, read_page_ids=[], cow_page_ids=[], scratch_pages=2)
                        for i, h in enumerate(handles)]
            base.call(client, "transfer", request=dict(operation="submit_allocation_groups", owner=base.owner(client),
                        request=request, items=[dict(operation=operation, branches=branches, aligned=True)]))
            result = json.loads(client.operation(request, operation).result(5))
            self.assertEqual(result["state"], "prepared_group")
            # Keep tensor mappings separate from request ownership; both layer
            # grants are allocated by the MM's one aligned admission.
            assignments = result["branches"] if "branches" in result else result["allocations"]
            first = assignments[0]["assignment"]["private_slots"]
            self.assertEqual(first, assignments[1]["assignment"]["private_slots"])
            self.assertNotIn(0, first)
            client.end_request_named("forward", "session", True)
            for handle in handles:
                handle.retire()
                with self.assertRaisesRegex(RuntimeError, "retiring"):
                    handle.dlpack()
            tensors.clear()
            gc.collect()
            for handle in handles:
                handle.close()
            model.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--daemon", type=Path, required=True)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    base.native = base.load_extension(args.library)
    base.daemon_binary = args.daemon
    base.cuda = args.cuda
    unittest.main(argv=[__file__], verbosity=2)
