"""Real MM backing votes; local registration never substitutes for activation."""
import asyncio
import copy
import json
import unittest

import test_native_client as base
from omni_flow.utils.native_runtime.asyncio import call_native


async def invoke(obj, method, **kw):
    if method == 'register_management' and 'domains_json' in kw:
        domains = json.loads(kw.pop('domains_json'))
        endpoints = sorted({row['mm_endpoint'] for domain in domains for row in domain['members']})
        kw['deployment_json'] = json.dumps(dict(domains=domains,
            expected_machines=kw.pop('expected_machines', len(endpoints)),
            master_endpoint=kw.pop('master_endpoint', endpoints[0])))
    value = await call_native(getattr(obj, method + '_async'), base.native.NativeCompletionPort, **kw)
    return json.loads(value) if isinstance(value, str) else value


def model(client, dp, rank=0, width=1, seal=True, tiers=(), pipeline=None, component="kv",
          *, slot_domain=None, cold_slot_domain=None):
    resource = dict(name='management', parameter='management-test', revision='r', schema='bytes',
                    layout='kv', components=[])
    configuration = dict(resource=resource, data_parallel_rank=dp, tp_size=width, tiers=list(tiers))
    if slot_domain is not None:
        configuration['slot_domain'] = slot_domain
    if cold_slot_domain is not None:
        configuration['cold_slot_domain'] = cold_slot_domain
    if pipeline is not None:
        configuration.update(pipeline=pipeline, replica=dict(participants=[rank for stage in pipeline['stages'] for rank in stage]))
    pools = client.model_pools(json.dumps(configuration))
    canonical = dict(version=2, sub_axes=[[component]], slice_axes=[[str(i) for i in range(width)]],
        tensor=dict(page_size=4, mid_shape=[], post_shape=[], dtype='u8', dummy_prefix_rows=0,
                    sliding_window=None), codec=dict(kind='l1_block'))
    local = dict(canonical, slice_axes=[[str(rank)]])
    description = dict(layout=local, canonical_layout=canonical,
        page_count=4, device=None, resource_group=dict(group_id='full', kind='token_pages', same_slots=True))
    planned = json.loads(pools.plan_declaration_json(json.dumps([description]), rank=rank))
    tensor = pools.add_component(json.dumps(description))
    declaration = json.loads(pools.declaration_json(rank=rank))
    assert declaration == planned, 'physical registration must preserve the pure startup declaration'
    if seal:
        pools.seal(rank=rank)
    return pools, tensor, declaration


class ManagementRegistrationTest(unittest.TestCase):
    def test_independent_engines_on_one_mm_keep_distinct_cold_backing(self):
        with base.fixture(metadata_mode='redis') as (client, _):
            receipts = []
            rows = []
            try:
                for device in (0, 1):
                    member = json.loads(client.model_slot_member(rank=0, device=device))
                    rows.append(model(client, None, tiers=[dict(storage=dict(medium='host'), ratio=2)],
                                      slot_domain=[member], cold_slot_domain=[member]))
                self.assertEqual(rows[0][2]['coverage'], rows[1][2]['coverage'])
                self.assertNotEqual(rows[0][2]['cold_tiers'], rows[1][2]['cold_tiers'])

                async def freeze_both():
                    for pools, _, member in rows:
                        deployment = base.native.assemble_local_model_deployment(json.dumps([member]))
                        receipt = await invoke(pools, 'register_management', deployment_json=deployment)
                        receipts.append(await invoke(pools, 'freeze_management',
                            deployment_id=receipt['deployment_id']))

                asyncio.run(freeze_both())
                self.assertTrue(all(receipt['phase'] == 'active' for receipt in receipts))
                self.assertNotEqual(receipts[0]['deployment_id'], receipts[1]['deployment_id'])
            finally:
                for pools, tensor, _ in rows:
                    tensor.close()
                    pools.close()

    def test_independent_dp_domains_freeze_across_two_original_mm_owners(self):
        with base.fixture(metadata_mode='redis', configure=lambda cfg: cfg.update(endpoint='dp-a')) as (first, cfg):
            with base.fixture(metadata_mode='redis', redis_url=base.fixture_redis_url(cfg),
                    configure=lambda cfg: cfg.update(endpoint='dp-b')) as (second, _):
                rows = [model(client, dp, tiers=[dict(storage=dict(medium='host'), ratio=2)])
                        for dp, client in enumerate((first, second))]
                members = [row[2] for row in rows]
                async def run():
                    deployment = base.native.assemble_local_model_deployment(json.dumps(members))
                    self.assertEqual(json.loads(deployment)['expected_machines'], 2)
                    receipts = [await invoke(row[0], 'register_management', deployment_json=deployment)
                                for row in rows]
                    self.assertEqual(receipts[0]['deployment_id'], receipts[1]['deployment_id'])
                    frozen = await asyncio.gather(*(invoke(row[0], 'freeze_management',
                        deployment_id=receipts[0]['deployment_id']) for row in rows))
                    self.assertTrue(all(item['phase'] == 'active' for item in frozen))
                    self.assertTrue(all(item['expected_machines'] == 2 for item in frozen))
                    split = copy.deepcopy(members)
                    split[1]['data_parallel_rank'] = 0
                    with self.assertRaisesRegex(Exception, 'cross-MM DP domain'):
                        base.native.assemble_local_model_deployment(json.dumps(split))
                try:
                    asyncio.run(run())
                finally:
                    for pools, tensor, _ in rows:
                        tensor.close()
                        pools.close()

    def test_multi_component_dp_cold_declarations_have_canonical_order(self):
        with base.fixture(metadata_mode='local') as (client, _):
            declarations = []
            owners = []
            names = [f'layer-{index}' for index in range(8)]
            layout = dict(version=2, sub_axes=[names], slice_axes=[['0']],
                tensor=dict(page_size=4, mid_shape=[], post_shape=[], dtype='u8',
                            dummy_prefix_rows=0, sliding_window=None), codec=dict(kind='l1_block'))
            description = dict(layout=layout, canonical_layout=layout, page_count=4,
                device=None, resource_group=dict(group_id='full', kind='token_pages', same_slots=True))
            engine = [json.loads(client.model_slot_member(rank=rank, device=rank))
                      for rank in range(2)]
            try:
                for dp in range(2):
                    pools = client.model_pools(json.dumps(dict(data_parallel_rank=dp,
                        slot_domain=[dict(engine[dp], rank=0)], cold_slot_domain=engine,
                        resource=dict(name='multi-component', parameter='shared-content', revision='r',
                                      schema='bytes', layout='kv', components=[]),
                        tiers=[dict(storage=dict(medium='host'), ratio=2)])))
                    owners.append(pools)
                    declarations.append(json.loads(pools.plan_declaration_json(json.dumps([description]))))
                tiers = [member['cold_tiers'] for member in declarations]
                self.assertEqual(tiers[0], tiers[1])
                self.assertEqual([c['component'] for c in tiers[0][0]['components']],
                                 sorted(json.dumps([name], separators=(',', ':')) for name in names))
                # Complete DP startup must still validate physical isolation and
                # common cold backing through the production native compiler.
                deployment = json.loads(base.native.assemble_local_model_deployment(json.dumps(declarations)))
                self.assertEqual(len(deployment['domains']), 2)
            finally:
                for pools in owners:
                    pools.close()

    def test_planned_tensor_import_preserves_startup_ownership_and_batch_drain(self):
        for device in (False, True):
            if device and not base.cuda:
                continue
            with self.subTest(device=device), base.fixture(device=device, metadata_mode='local') as (client, cfg):
                importer = base.native.Client(cfg['socket'])
                configuration = dict(data_parallel_rank=0, resource=dict(name='planned-import',
                    parameter='planned-import', revision='r', schema='bytes', layout='kv',
                    components=[]))
                planner = importer.model_pools(json.dumps(configuration))
                layout = dict(version=2, sub_axes=[['k', 'v']], slice_axes=[['0']],
                    tensor=dict(page_size=4, mid_shape=[], post_shape=[], dtype='u8',
                                dummy_prefix_rows=0, sliding_window=None), codec=dict(kind='l1_block'))
                config = dict(layout=layout, canonical_layout=layout, page_count=4,
                    device=0 if device else None,
                    resource_group=dict(group_id='full', kind='token_pages', same_slots=True))
                description = json.dumps(config)
                planned = json.loads(planner.plan_declaration_json(json.dumps([config])))
                async def run():
                    async def call(method, **fields):
                        return await invoke(client, 'call_json', request=json.dumps(dict(method=method, **fields)))
                    request = client.begin_request('planned-startup', 'planned-startup')
                    owner = base.owner(client)
                    deployment = dict(expected_machines=1, master_endpoint=planned['mm_endpoint'],
                        domains=[dict(master_endpoint=planned['mm_endpoint'], members=[planned])])
                    await call('register_management_pools', owner=owner, request=request, deployment=deployment)
                    async def capabilities():
                        rows = []
                        for component in sorted(planned['components'], key=lambda row: row['component']):
                            operation = client.next_id()
                            rows.append(dict(owner=owner, request=request, operation=operation, pool=component['pool']))
                        items = [dict(operation=row['operation'], pool=row['pool']) for row in rows]
                        async def submit(items):
                            return await call('transfer', request=dict(operation='submit_pool_mappings',
                                owner=owner, request=request, mappings=items))
                        with self.assertRaises(Exception):
                            await submit([items[0], dict(items[1], pool='missing-backing')])
                        # Failure must not admit the valid prefix of a batch.
                        with self.assertRaises(Exception):
                            await invoke(importer, 'attach_owned_pool', capability_json=json.dumps(rows[0]))
                        with self.assertRaisesRegex(Exception, 'duplicate request operation'):
                            await submit([items[0], dict(items[1], operation=items[0]['operation'])])
                        with self.assertRaises(Exception):
                            await invoke(importer, 'attach_owned_pool', capability_json=json.dumps(rows[0]))
                        receipt = await submit(items)
                        replay = await submit(items)
                        self.assertEqual(len(receipt['operations']), 2)
                        self.assertEqual([row['operation'] for row in receipt['operations']],
                                         [row['operation'] for row in replay['operations']])
                        return rows
                    rows = await capabilities()
                    async def attach(rows):
                        return await invoke(planner, 'import_named_components', config_json=description,
                                            capabilities_json=json.dumps(rows))
                    wrong = copy.deepcopy(rows)
                    wrong[-1]['pool'] = 'not-in-local-plan'
                    with self.assertRaisesRegex(Exception, 'planned mapping capability identity'):
                        await attach(wrong)
                    with self.assertRaisesRegex(Exception, 'duplicate planned mapping pool|capability identity'):
                        await attach([rows[0], rows[0]])
                    # A later unknown operation must drain the first imported
                    # mapping before failure; the correct remaining grant lives.
                    broken = copy.deepcopy(rows)
                    broken[-1]['operation'] = client.next_id()
                    with self.assertRaises(Exception):
                        await attach(broken)
                    receipt = await invoke(client.operation(request, rows[0]['operation']), 'result', timeout=5)
                    self.assertEqual(receipt['state'], 'pool_closed')
                    # Replace only the consumed first export and retry. Input
                    # ordering does not define component-to-backing association.
                    rows[0]['operation'] = client.next_id()
                    await call('transfer', request=dict(operation='submit_pool_mappings', owner=owner,
                        request=request, mappings=[dict(operation=rows[0]['operation'], pool=rows[0]['pool'])]))
                    with self.assertRaisesRegex(Exception, 'differs from declared geometry'):
                        await invoke(planner, 'import_named_components',
                            config_json=json.dumps(dict(config, page_count=5)), capabilities_json=json.dumps(rows))
                    receipt = await invoke(client.operation(request, rows[0]['operation']), 'result', timeout=5)
                    self.assertEqual(receipt['state'], 'pool_closed')
                    rows[0]['operation'] = client.next_id()
                    await call('transfer', request=dict(operation='submit_pool_mappings', owner=owner,
                        request=request, mappings=[dict(operation=rows[0]['operation'], pool=rows[0]['pool'])]))
                    tensors = await attach(list(reversed(rows)))
                    self.assertEqual({tensor.pool for tensor in tensors}, {row['pool'] for row in rows})
                    self.assertTrue(all(tensor.page_count == 4 for tensor in tensors))
                    self.assertEqual(json.loads(planner.declaration_json()), planned)
                    with self.assertRaisesRegex(Exception, 'cannot be mixed'):
                        await invoke(planner, 'add_named_components', config_json=description)
                    with self.assertRaisesRegex(Exception, 'original startup owner'):
                        await invoke(planner, 'seal')
                    with self.assertRaisesRegex(Exception, 'original startup owner'):
                        await invoke(planner, 'retire')
                    # One physical pool can be mapped independently by several
                    # consumers; batch admission must not deduplicate the pool.
                    extra = [dict(operation=client.next_id(), pool=rows[0]['pool']) for _ in range(2)]
                    await call('transfer', request=dict(operation='submit_pool_mappings', owner=owner,
                        request=request, mappings=extra))
                    mappings = []
                    for item in extra:
                        capability = json.dumps(dict(item, owner=owner, request=request))
                        mappings.append(await invoke(importer, 'attach_owned_pool', capability_json=capability))
                        with self.assertRaises(Exception):
                            await invoke(importer, 'attach_owned_pool', capability_json=capability)
                    for mapping in mappings:
                        await invoke(mapping, 'close')
                    with self.assertRaisesRegex(Exception, 'retirement awaits|pool still has'):
                        await call('retire_registration', owner=owner, request=request)
                    import torch
                    alias = torch.utils.dlpack.from_dlpack(tensors[0].dlpack())
                    self.assertEqual(list(alias.shape), [16, 1])
                    self.assertEqual(alias.device.type, 'cuda' if device else 'cpu')
                    with self.assertRaisesRegex(Exception, 'views are still alive'):
                        await invoke(planner, 'close')
                    # One live alias must not prevent the other import from
                    # closing through its original startup owner's receipt.
                    other = next(row for row in rows if row['pool'] == tensors[1].pool)
                    receipt = await invoke(client.operation(request, other['operation']), 'result', timeout=5)
                    self.assertEqual(receipt['state'], 'pool_closed')
                    del alias
                    await invoke(planner, 'close')
                    for tensor in tensors:
                        spec = json.loads(tensor.spec_json)
                        self.assertEqual(spec['shape'], [16, 1])
                        with self.assertRaises(Exception):
                            tensor.dlpack()
                    await call('retire_registration', owner=owner, request=request)
                    await invoke(client, 'end_request_named', name='planned-startup', session='planned-startup', cancel=True)
                    await invoke(planner, 'close')
                try:
                    asyncio.run(run())
                finally:
                    planner.close()
                    importer.close()

    def test_rank_import_joins_original_owner_after_startup_request_cancellation(self):
        for device in (False, True):
            if device and not base.cuda:
                continue
            def configure(config):
                config['pools'].append(dict(config['pools'][0], name='same-sized-other-pool'))
            with self.subTest(device=device), base.fixture(device=device, metadata_mode='local', configure=configure) as (client, config):
                importer = base.native.Client(config['socket'])
                async def run():
                    request = client.begin_request('mapping-source', 'mapping-source')
                    operation = client.next_id()
                    owner = base.owner(client)
                    await invoke(client, 'call_json', request=json.dumps(dict(method='transfer', request=dict(
                        operation='submit_pool_mappings', owner=owner, request=request,
                        mappings=[dict(operation=operation, pool='gpu' if device else 'cpu')]))))
                    capability = json.dumps(dict(owner=owner, request=request, operation=operation, pool='gpu' if device else 'cpu'))
                    wrong_pool = json.loads(capability)
                    wrong_pool['pool'] = 'same-sized-other-pool'
                    with self.assertRaisesRegex(Exception, 'different registered pool'):
                        await invoke(importer, 'attach_owned_pool', capability_json=json.dumps(wrong_pool))
                    mapping = await invoke(importer, 'attach_owned_pool', capability_json=capability)
                    self.assertNotEqual(base.owner(importer), owner)
                    await invoke(client, 'cancel_named_request', name='mapping-source', session='mapping-source')
                    released = await invoke(client, 'end_request_named',
                        name='mapping-source', session='mapping-source', cancel=True)
                    self.assertFalse(released['released'], 'cancellation must retain the exported physical mapping')
                    await asyncio.wait_for(invoke(mapping, 'close'), timeout=5)
                    released = await invoke(client, 'end_request_named',
                        name='mapping-source', session='mapping-source', cancel=True)
                    self.assertTrue(released['released'])
                    with self.assertRaises(Exception):
                        await invoke(importer, 'attach_owned_pool', capability_json=capability)
                try:
                    asyncio.run(run())
                finally:
                    importer.close()

    def test_managed_backing_registration_opens_shared_catalog_only_after_all_members_ready(self):
        with base.fixture(metadata_mode='redis', configure=lambda cfg: cfg.update(endpoint='slot-master')) as (master, cfg):
            with base.fixture(metadata_mode='redis', redis_url=base.fixture_redis_url(cfg),
                    configure=lambda cfg: cfg.update(endpoint='copy-member')) as (child, child_cfg):
                planners = []
                async def run():
                    async def call(client, method, **fields):
                        return await invoke(client, 'call_json', request=json.dumps(dict(method=method, **fields)))
                    members = []
                    for rank, client in enumerate((master, child)):
                        planner = client.model_pools(json.dumps(dict(data_parallel_rank=0, tp_size=2,
                            resource=dict(name='declaration-first', parameter='declaration-first', revision='r',
                                          schema='u8', layout='kv', components=[]))))
                        planners.append(planner)
                        canonical = dict(version=2, sub_axes=[['kv']], slice_axes=[['0', '1']],
                            tensor=dict(page_size=4, mid_shape=[], post_shape=[], dtype='u8',
                                        dummy_prefix_rows=0, sliding_window=None), codec=dict(kind='l1_block'))
                        local = dict(canonical, slice_axes=[[str(rank)]])
                        description = dict(layout=local, canonical_layout=canonical, page_count=4, device=None,
                            resource_group=dict(group_id='full', kind='token_pages', same_slots=True))
                        member = json.loads(planner.plan_declaration_json(json.dumps([description]), rank=rank))
                        self.assertEqual(member, json.loads(planner.plan_declaration_json(json.dumps([description]), rank=rank)))
                        with self.assertRaisesRegex(Exception, 'duplicate planned model component'):
                            planner.plan_declaration_json(json.dumps([description, description]), rank=rank)
                        with self.assertRaisesRegex(Exception, 'registered pool'):
                            await call(client, 'pool_load', pools=[member['components'][0]['pool']])
                        members.append(member)
                    pool_names = {id(client): member['components'][0]['pool'] for client, member in zip((master, child), members)}
                    declaration = dict(expected_machines=2, master_endpoint='slot-master',
                        domains=[dict(master_endpoint='slot-master', members=members)])
                    contexts = [dict(owner=base.owner(client), request=client.begin_request('managed', 'managed')) for client in (master, child)]
                    receipts = [await call(client, 'register_management_pools', deployment=declaration, **context)
                                for client, context in zip((master, child), contexts)]
                    self.assertTrue(all(receipt['registration']['local_complete'] for receipt in receipts))
                    identity = receipts[0]['deployment_id']
                    # Physical mapping is startup-scoped, independent of slot
                    # ownership and of the all-machine readiness barrier.
                    for client, context in zip((master, child), contexts):
                        pool_name = pool_names[id(client)]
                        outsider = client.begin_request('unregistered', 'unregistered')
                        with self.assertRaisesRegex(Exception, 'original model registration'):
                            client.map_pool(outsider, client.next_id(), pool_name)
                        await invoke(client, 'end_request_named', name='unregistered', session='unregistered', cancel=True)
                        mapping = client.map_pool(context['request'], client.next_id(), pool_name)
                        self.assertGreater(mapping.bytes, 0)
                        await invoke(mapping, 'close')
                    first = await call(master, 'freeze_management_deployment', deployment_id=identity)
                    self.assertEqual(first['phase'], 'collecting')
                    layout = first['dp_groups'][0]['layouts'][0]['id']
                    with self.assertRaisesRegex(Exception, 'startup is incomplete'):
                        await call(master, 'describe_management_layout', layout_id=layout)
                    # An ended original registration cannot acknowledge startup.
                    await invoke(child, 'end_request_named', name='managed', session='managed', cancel=True)
                    with self.assertRaisesRegex(Exception, 'awaits local registrations'):
                        await call(child, 'freeze_management_deployment', deployment_id=identity)
                    contexts[1]['request'] = child.begin_request('managed', 'managed')
                    await call(child, 'register_management_pools', deployment=declaration, **contexts[1])
                    self.assertEqual((await call(child, 'freeze_management_deployment', deployment_id=identity))['phase'], 'active')
                    self.assertEqual((await call(master, 'freeze_management_deployment', deployment_id=identity))['phase'], 'active')
                    descriptors = [await call(client, 'describe_management_layout', layout_id=layout) for client in (master, child)]
                    self.assertEqual(descriptors[0], descriptors[1])
                    self.assertEqual({machine['endpoint'] for machine in descriptors[0]['machines']}, {'slot-master', 'copy-member'})
                    transfers = [await call(client, 'describe_management_transfer', source_layout_id=layout,
                        target_layout_id=layout) for client in (master, child)]
                    self.assertEqual(transfers[0], transfers[1])
                    self.assertEqual(set(transfers[0]['machines']), {'slot-master', 'copy-member'})
                    self.assertEqual(sum(map(len, transfers[0]['machines'].values())), len(transfers[0]['targets']))
                    # Catalog readiness does not grant either node an ordinary
                    # unscoped allocator handle for the managed backing.
                    for client, context in zip((master, child), contexts):
                        pool_name = pool_names[id(client)]
                        with self.assertRaisesRegex(Exception, 'no local allocation authority'):
                            await call(client, 'pool_load', pools=[pool_name])
                        operation = client.next_id()
                        await call(client, 'transfer', request=dict(operation='submit_pool_mappings',
                            owner=context['owner'], request=context['request'], mappings=[dict(operation=operation, pool=pool_name)]))
                        capability = dict(owner=context['owner'], request=context['request'], operation=operation, pool=pool_name)
                        socket = cfg['socket'] if client is master else child_cfg['socket']
                        importer = base.native.Client(socket)
                        try:
                            self.assertNotEqual(base.owner(importer), context['owner'])
                            invalid = copy.deepcopy(capability)
                            invalid['owner']['epoch'] += 1
                            with self.assertRaisesRegex(Exception, 'capability identity'):
                                await invoke(importer, 'attach_owned_pool', capability_json=json.dumps(invalid))
                            wrong_pool = dict(capability, pool='different-pool')
                            with self.assertRaisesRegex(Exception, 'different registered pool'):
                                await invoke(importer, 'attach_owned_pool', capability_json=json.dumps(wrong_pool))
                            missing_pool = dict(capability)
                            missing_pool.pop('pool')
                            with self.assertRaisesRegex(Exception, 'missing field'):
                                await invoke(importer, 'attach_owned_pool', capability_json=json.dumps(missing_pool))
                            mapping = await invoke(importer, 'attach_owned_pool', capability_json=json.dumps(capability))
                            self.assertGreater(mapping.bytes, 0)
                            with self.assertRaises(Exception):
                                await invoke(importer, 'attach_owned_pool', capability_json=json.dumps(capability))
                            with self.assertRaisesRegex(Exception, 'retirement awaits|pool still has'):
                                await call(client, 'retire_registration', **context)
                            # The importer must join the original startup owner's
                            # operation, not its own unrelated request namespace.
                            await asyncio.wait_for(invoke(mapping, 'close'), timeout=5)
                        finally:
                            importer.close()
                        await call(client, 'retire_registration', **context)
                        with self.assertRaisesRegex(Exception, 'backing was retired'):
                            await call(client, 'freeze_management_deployment', deployment_id=identity)
                        with self.assertRaisesRegex(Exception, 'backing was retired'):
                            await call(client, 'register_management_pools', deployment=declaration, **context)
                        await invoke(client, 'end_request_named', name='managed', session='managed', cancel=True)
                try:
                    asyncio.run(run())
                finally:
                    for planner in planners:
                        planner.close()

    def test_master_and_members_register_same_pool_names_in_separate_node_lifetimes(self):
        from contextlib import ExitStack
        for mode in ('local', 'redis'):
            with self.subTest(metadata_mode=mode), ExitStack() as stack:
                master, master_config = stack.enter_context(base.fixture(metadata_mode=mode,
                    configure=lambda cfg: cfg.update(endpoint='slot-master')))
                peers = [base.native.Client(master_config['socket']) for _ in range(2)]
                rows = [model(client, 0, rank=rank, width=3, seal=False)
                        for rank, client in enumerate([master] + peers)]
                children = []
                for index in range(2):
                    def configure(cfg, index=index):
                        cfg['endpoint'] = 'copy-member-' + str(index)
                        cfg['pools'][0]['name'] = 'bootstrap'
                    children.append(stack.enter_context(base.fixture(metadata_mode=mode, configure=configure)))
                async def run():
                    async def call(client, method, **fields):
                        return await invoke(client, 'call_json', request=json.dumps(dict(method=method, **fields)))
                    members = copy.deepcopy([row[2] for row in rows])
                    for component in members[0]['components']:
                        component['pool'] = 'managed-master'
                    for row, (child, cfg) in zip(members[1:], children):
                        health = await call(child, 'health')
                        row.update(mm_endpoint=health['endpoint'], mm_epoch=int(health['epoch']), mm_socket=cfg['socket'])
                        for component in row['components']:
                            component['pool'] = 'cpu'
                    declaration = dict(expected_machines=3, master_endpoint='slot-master',
                        domains=[dict(master_endpoint='slot-master', members=members)])
                    clients = [master] + [child for child, _ in children]
                    contexts = [dict(owner=base.owner(client), request=client.begin_request('startup', 'startup'))
                                for client in clients]
                    receipts = []
                    for client, fields in zip(clients, contexts):
                        receipt = await call(client, 'register_management_pools', deployment=declaration, **fields)
                        self.assertEqual(receipt, await call(client, 'register_management_pools', deployment=declaration, **fields))
                        receipts.append(receipt)
                    self.assertEqual(len({receipt['deployment_id'] for receipt in receipts}), 1)
                    self.assertEqual(len(receipts[0]['pools']), 3)
                    self.assertEqual({pool['config']['name'] for pool in receipts[0]['pools']}, {'cpu', 'managed-master'})
                    self.assertEqual({pool['ownership']['endpoint'] for pool in receipts[0]['pools'] if pool['ownership']['kind'] == 'master_remote'},
                                     {'copy-member-0', 'copy-member-1'})
                    self.assertEqual([pool['ownership']['kind'] for pool in receipts[0]['pools']].count('master_local'), 1)
                    self.assertEqual(len({pool['aligned_group'] for pool in receipts[0]['pools']}), 1)
                    for receipt in receipts[1:]:
                        self.assertEqual(len(receipt['pools']), 1)
                        self.assertEqual(receipt['pools'][0]['ownership']['kind'], 'member')
                    local = (await call(master, 'pool_load', pools=['cpu']))['pools']['cpu']
                    self.assertEqual(local['location']['endpoint'], 'slot-master')
                    self.assertEqual(local['load']['capacity'], 16)
                    stale = copy.deepcopy(declaration)
                    stale['domains'][0]['members'][0]['mm_epoch'] += 1
                    with self.assertRaisesRegex(Exception, 'incarnation differs'):
                        await call(master, 'register_management_pools', deployment=stale, **contexts[0])
                    with self.assertRaisesRegex(Exception, 'complete management declaration'):
                        await call(master, 'register', request=dict(**contexts[0], pools=receipts[0]['pools']))
                    # A logical master retirement does not delete same-name local
                    # backing or impersonate a member's physical retirement.
                    self.assertEqual((await call(master, 'retire_registration', **contexts[0]))['released_pools'], 3)
                    after = (await call(master, 'pool_load', pools=['cpu']))['pools']['cpu']
                    self.assertEqual(after['location'], local['location'])
                    self.assertEqual(after['load']['capacity'], 16)
                    for (child, _), fields, expected in zip(children, contexts[1:], receipts[1:]):
                        self.assertEqual(expected, await call(child, 'register_management_pools', deployment=declaration, **fields))
                        self.assertEqual((await call(child, 'retire_registration', **fields))['released_pools'], 1)
                    for client in clients:
                        await invoke(client, 'end_request_named', name='startup', session='startup', cancel=True)
                asyncio.run(run())
                for pools, _, _ in rows:
                    pools.close()
                for peer in peers:
                    peer.close()

    def test_member_backing_startup_uses_complete_declaration_and_original_retirement(self):
        for mode in ('local', 'redis'):
            with self.subTest(metadata_mode=mode), base.fixture(metadata_mode=mode,
                    configure=lambda cfg: cfg.update(endpoint='slot-master')) as (master, master_config):
                peer = base.native.Client(master_config['socket'])
                rows = [model(master, 0, rank=0, width=2, seal=False),
                        model(peer, 0, rank=1, width=2, seal=False)]
                with base.fixture(metadata_mode=mode,
                        configure=lambda cfg: cfg.update(endpoint='copy-member')) as (child, child_config):
                    async def run():
                        async def call(method, **fields):
                            return await invoke(child, 'call_json', request=json.dumps(dict(method=method, **fields)))
                        health = await call('health')
                        members = copy.deepcopy([row[2] for row in rows])
                        members[1].update(mm_endpoint=health['endpoint'], mm_epoch=int(health['epoch']),
                                          mm_socket=child_config['socket'])
                        for component in members[1]['components']:
                            component['pool'] += '-copy'
                        deployment = dict(expected_machines=2, master_endpoint='slot-master',
                            domains=[dict(master_endpoint='slot-master', members=members)])
                        request = child.begin_request('backing-startup', 'backing-startup')
                        fields = dict(owner=base.owner(child), request=request)
                        result = await call('register_management_pools', deployment=deployment, **fields)
                        self.assertEqual(result, await call('register_management_pools', deployment=deployment, **fields))
                        self.assertEqual(len(result['pools']), 1)
                        pool = result['pools'][0]
                        self.assertEqual(pool['ownership']['binding']['deployment_id'], result['deployment_id'])
                        self.assertEqual(pool['ownership']['binding']['master_endpoint'], 'slot-master')
                        self.assertIsNone(pool['aligned_group'])
                        self.assertIsNone(pool['load_scope'])
                        with self.assertRaisesRegex(Exception, 'no local allocation authority'):
                            await call('pool_load', pools=[pool['config']['name']])
                        self.assertFalse((await call('admission_pressure', pools=[pool['config']['name']], recovery_ns=1000))['blocked'])
                        stale = copy.deepcopy(deployment)
                        stale['domains'][0]['members'][1]['mm_epoch'] += 1
                        with self.assertRaisesRegex(Exception, 'incarnation differs'):
                            await call('register_management_pools', deployment=stale, **fields)
                        changed = copy.deepcopy(deployment)
                        changed['domains'][0]['members'][0]['mm_epoch'] += 1
                        with self.assertRaisesRegex(Exception, 'changed geometry/domain'):
                            await call('register_management_pools', deployment=changed, **fields)
                        with self.assertRaisesRegex(Exception, 'complete management declaration'):
                            await call('register', request=dict(**fields, pools=[pool]))
                        owned = dict(pool)
                        owned.pop('ownership')
                        with self.assertRaisesRegex(Exception, 'changed geometry/domain'):
                            await call('register', request=dict(**fields, pools=[owned]))
                        # A rejected replay neither poisons the original identity
                        # nor creates an untracked pool outside normal retirement.
                        self.assertEqual(result, await call('register_management_pools', deployment=deployment, **fields))
                        retired = await call('retire_registration', **fields)
                        self.assertEqual(retired['released_pools'], 1)
                        local_request = child.begin_request('local-startup', 'local-startup')
                        local = dict(owner=base.owner(child), request=local_request)
                        await call('register', request=dict(**local, pools=[owned]))
                        self.assertEqual((await call('retire_registration', **local))['released_pools'], 1)
                        await invoke(child, 'end_request_named', name='backing-startup', session='backing-startup', cancel=True)
                        await invoke(child, 'end_request_named', name='local-startup', session='local-startup', cancel=True)
                    asyncio.run(run())
                for pools, tensor, _ in rows:
                    pools.close()
                peer.close()

    def test_shared_cpu_ssd_catalog_deduplicates_dp_backing(self):
        import tempfile
        for metadata_mode in ('local', 'redis'):
            with self.subTest(metadata_mode=metadata_mode), tempfile.TemporaryDirectory() as directory, base.fixture(metadata_mode=metadata_mode) as (client, config):
                tiers = [dict(storage=dict(medium='host'), ratio=2),
                         dict(storage=dict(medium='file', directory=directory, volume='cold', durability='sync_data'), ratio=3)]
                peers = [base.native.Client(config['socket']) for _ in range(2)]
                rows = [model(peer, dp, tiers=tiers) for dp, peer in enumerate(peers)]
                declarations = [row[2] for row in rows]
                domains = [dict(master_endpoint=row['mm_endpoint'], members=[row]) for row in declarations]
                async def run():
                    receipts = [await invoke(row[0], 'register_management', domains_json=json.dumps(domains)) for row in rows]
                    frozen = await invoke(client, 'call_json', request=json.dumps(dict(
                        method='freeze_management_deployment', deployment_id=receipts[0]['deployment_id'])))
                    group = frozen['dp_groups'][0]
                    self.assertEqual(len(group['layouts']), 2)
                    self.assertEqual(len(group['shared_layouts']), 2)
                    descriptors = []
                    for tier, registration in enumerate(group['shared_layouts']):
                        descriptor = await invoke(client, 'call_json', request=json.dumps(dict(
                            method='describe_management_layout', layout_id=registration['id'])))
                        descriptors.append(descriptor)
                        self.assertEqual(descriptor['tier_index'], tier)
                        self.assertEqual(len(descriptor['machines']), 1)
                        components = descriptor['machines'][0]['components']
                        self.assertEqual(len(components), 1)
                        self.assertEqual(components[0]['slots'], (tier + 2) * 4)
                        self.assertIsNone(components[0]['device'])
                        self.assertEqual(components[0]['layout']['slice_axes'], [['0']])
                    self.assertNotEqual(descriptors[0]['machines'][0]['components'][0]['pool'],
                                        descriptors[1]['machines'][0]['components'][0]['pool'])
                    if metadata_mode == 'redis':
                        with base.fixture(redis_url=base.fixture_redis_url(config), metadata_mode='redis',
                                configure=lambda cfg: cfg.update(endpoint='cold-layout-receiver')) as (receiver, _):
                            for descriptor in descriptors:
                                resolved = await invoke(receiver, 'call_json', request=json.dumps(dict(
                                    method='describe_management_layout', layout_id=descriptor['layout_id'])))
                                self.assertEqual(resolved, descriptor)
                    for pools, tensor, _ in rows:
                        await invoke(tensor, 'close')
                        await invoke(pools, 'close')
                    # An unchanged compute restart reuses both physical cold
                    # pools and the immutable IDs; this is not a reconfiguration.
                    restarted = [model(peer, dp, tiers=tiers) for dp, peer in enumerate(peers)]
                    for pools, _, _ in restarted:
                        await invoke(pools, 'register_management', domains_json=json.dumps(domains))
                    again = await invoke(client, 'call_json', request=json.dumps(dict(
                        method='freeze_management_deployment', deployment_id=receipts[0]['deployment_id'])))
                    self.assertEqual(again['dp_groups'][0]['shared_layouts'], group['shared_layouts'])
                    for pools, tensor, _ in restarted:
                        await invoke(tensor, 'close')
                        await invoke(pools, 'close')
                try:
                    asyncio.run(run())
                finally:
                    for peer in peers:
                        peer.close()

    def test_inconsistent_dp_cold_tiers_reject_before_registration(self):
        with base.fixture() as (client, config):
            peers = [base.native.Client(config['socket']) for _ in range(2)]
            rows = [model(peers[0], 0, tiers=[dict(storage=dict(medium='host'), ratio=1)]),
                    model(peers[1], 1)]
            domains = [dict(master_endpoint=row[2]['mm_endpoint'], members=[row[2]]) for row in rows]
            async def run():
                # Inconsistent startup geometry is rejected before any
                # membership vote/catalog is installed, not at freeze time.
                for row in rows:
                    with self.assertRaisesRegex(Exception, 'shared cold layout differs'):
                        await invoke(row[0], 'register_management', domains_json=json.dumps(domains))
                self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)
                # Rejected combined registration must not poison a valid
                # subsequent declaration using the same original backing.
                receipt = await invoke(rows[0][0], 'register_management', domains_json=json.dumps(domains[:1]))
                frozen = await invoke(client, 'call_json', request=json.dumps(dict(
                    method='freeze_management_deployment', deployment_id=receipt['deployment_id'])))
                self.assertEqual(frozen['phase'], 'active')
                for pools, tensor, _ in rows:
                    await invoke(tensor, 'close')
                    await invoke(pools, 'close')
            try:
                asyncio.run(run())
            finally:
                for peer in peers:
                    peer.close()

    def test_shared_cold_layout_covers_every_pipeline_stage(self):
        for complete in (True, False):
            with self.subTest(complete=complete), base.fixture() as (client, config):
                peers = [base.native.Client(config['socket']) for _ in range(4)]
                rows = [model(peer, 0, rank=rank % 2, width=2, seal=False,
                    tiers=[dict(storage=dict(medium='host'), ratio=1)] if complete or rank < 2 else [],
                    pipeline=dict(stage=rank // 2, stages=[[0, 1], [2, 3]]), component=f'layer-{rank // 2}')
                    for rank, peer in enumerate(peers)]
                declarations = [row[2] for row in rows]
                domains = [dict(master_endpoint=declarations[0]['mm_endpoint'], members=declarations)]
                async def run():
                    for rank, row in enumerate(rows):
                        await invoke(row[0], 'seal', rank=rank % 2, coverage_json=json.dumps(declarations))
                    if complete:
                        receipts = [await invoke(row[0], 'register_management', rank=rank % 2,
                            domains_json=json.dumps(domains)) for rank, row in enumerate(rows)]
                        request = json.dumps(dict(method='freeze_management_deployment', deployment_id=receipts[0]['deployment_id']))
                        frozen = await invoke(client, 'call_json', request=request)
                        shared = frozen['dp_groups'][0]['shared_layouts']
                        self.assertEqual(len(shared), 1)
                        descriptor = await invoke(client, 'call_json', request=json.dumps(dict(
                            method='describe_management_layout', layout_id=shared[0]['id'])))
                        components = descriptor['machines'][0]['components']
                        self.assertEqual(len(components), 2)
                        self.assertEqual(len(descriptor['canonical_components']), 2)
                        for component in components:
                            self.assertEqual(component['layout']['slice_axes'], [['0', '1']])
                            self.assertEqual(component['slots'], 4)
                    else:
                        for rank, row in enumerate(rows):
                            with self.assertRaisesRegex(Exception, 'requires every pipeline stage'):
                                await invoke(row[0], 'register_management', rank=rank % 2,
                                    domains_json=json.dumps(domains))
                        self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)
                    for pools, tensor, _ in rows:
                        await invoke(tensor, 'close')
                        await invoke(pools, 'close')
                try:
                    asyncio.run(run())
                finally:
                    for peer in peers:
                        peer.close()

    def test_active_catalog_rejects_new_cold_backing_before_reattachment(self):
        with base.fixture() as (client, _):
            pools, tensor, declaration = model(client, 0)
            domains = [dict(master_endpoint=declaration['mm_endpoint'], members=[declaration])]
            async def run():
                first = await invoke(pools, 'register_management', domains_json=json.dumps(domains))
                await invoke(client, 'call_json', request=json.dumps(dict(
                    method='freeze_management_deployment', deployment_id=first['deployment_id'])))
                await invoke(tensor, 'close')
                await invoke(pools, 'retire')
                await invoke(pools, 'close')
                restarted, handle, current = model(client, 0, tiers=[dict(storage=dict(medium='host'), ratio=1)])
                self.assertNotEqual(current['cold_tiers'], declaration['cold_tiers'])
                with self.assertRaisesRegex(Exception, 'omits original local member'):
                    await invoke(restarted, 'register_management', domains_json=json.dumps(domains))
                old = await invoke(client, 'call_json', request=json.dumps(dict(
                    method='describe_management_layout', layout_id=first['layouts'][0]['id'])))
                self.assertEqual(old['layout_id'], first['layouts'][0]['id'])
                await invoke(handle, 'close')
                await invoke(restarted, 'close')
            asyncio.run(run())

    def test_cold_declaration_cannot_authorize_forged_local_backing(self):
        with base.fixture() as (client, _):
            pools, tensor, declaration = model(client, 0, tiers=[dict(storage=dict(medium='host'), ratio=1)])
            domains = [dict(master_endpoint=declaration['mm_endpoint'], members=[declaration])]
            async def run():
                receipt = await invoke(pools, 'register_management', domains_json=json.dumps(domains))
                scope = receipt['registered_members'][0]
                for field, value in (('slots', 5), ('pool', 'unregistered-cold-pool')):
                    forged = copy.deepcopy(declaration)
                    forged['cold_tiers'][0]['components'][0][field] = value
                    deployment = dict(expected_machines=1, master_endpoint=forged['mm_endpoint'],
                        domains=[dict(master_endpoint=forged['mm_endpoint'], members=[forged])])
                    with self.assertRaisesRegex(Exception, 'cold declaration differs from local backing|cold backing differs from sealed policy'):
                        await invoke(client, 'call_json', request=json.dumps(dict(method='register_management_member',
                            owner=scope['owner'], request=scope['request'], member=forged, deployment=deployment)))
                frozen = await invoke(client, 'call_json', request=json.dumps(dict(
                    method='freeze_management_deployment', deployment_id=receipt['deployment_id'])))
                self.assertEqual(frozen['phase'], 'active')
                self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)
                await invoke(tensor, 'close')
                await invoke(pools, 'close')
            asyncio.run(run())

    def test_registered_transfer_resolves_tp_and_shared_layouts_without_slot_authority(self):
        for metadata_mode in ('local', 'redis'):
            with self.subTest(metadata_mode=metadata_mode), base.fixture(metadata_mode=metadata_mode) as (client, config):
                peers = [base.native.Client(config['socket']) for _ in range(2)]
                rows = [model(peer, 0, rank=rank, width=2, seal=False,
                    tiers=[dict(storage=dict(medium='host'), ratio=1)]) for rank, peer in enumerate(peers)]
                declarations = [row[2] for row in rows]
                domains = [dict(master_endpoint=declarations[0]['mm_endpoint'], members=declarations)]
                async def run():
                    for rank, row in enumerate(rows):
                        await invoke(row[0], 'seal', rank=rank, coverage_json=json.dumps(declarations))
                    receipts = [await invoke(row[0], 'register_management', rank=rank,
                        domains_json=json.dumps(domains)) for rank, row in enumerate(rows)]
                    frozen = await invoke(client, 'call_json', request=json.dumps(dict(
                        method='freeze_management_deployment', deployment_id=receipts[0]['deployment_id'])))
                    group = frozen['dp_groups'][0]
                    primary, shared = group['layouts'][0]['id'], group['shared_layouts'][0]['id']
                    async def inspect(peer):
                        for source, target, source_count, target_count in ((primary, shared, 2, 1), (shared, primary, 1, 2)):
                            plan = await invoke(peer, 'call_json', request=json.dumps(dict(
                                method='describe_management_transfer', source_layout_id=source,
                                target_layout_id=target)))
                            self.assertEqual(len(plan['sources']), source_count)
                            self.assertEqual(len(plan['targets']), target_count)
                            self.assertEqual(len(plan['routes']), target_count)
                            self.assertEqual(sum(plan['target_extents'].values()), 8)
                            self.assertTrue(all(len(route['sources']) == source_count for route in plan['routes']))
                            self.assertTrue(all('slot' not in binding and 'pointer' not in binding for binding in plan['sources'].values()))
                    await inspect(client)
                    if metadata_mode == 'redis':
                        with base.fixture(redis_url=base.fixture_redis_url(config), metadata_mode='redis',
                                configure=lambda cfg: cfg.update(endpoint='mapping-receiver')) as (receiver, _):
                            await inspect(receiver)
                            # The current startup metadata contract rejects
                            # conflicting canonical content before publishing a
                            # second complete layout catalog. Resolver tests also
                            # enforce this independently of that component ledger.
                            narrow, tensor, _ = model(receiver, 0, seal=False)
                            with self.assertRaisesRegex(Exception, 'immutable canonical component digest mismatch'):
                                await invoke(narrow, 'seal', rank=0)
                            await invoke(tensor, 'close')
                            await invoke(narrow, 'close')
                            self.assertEqual(base.call(receiver, 'health')['global_private_reserved_pages'], 0)
                    with self.assertRaisesRegex(Exception, 'unknown field'):
                        await invoke(client, 'call_json', request=json.dumps(dict(method='describe_management_transfer',
                            source_layout_id=primary, target_layout_id=shared, target_endpoint='missing')))
                    self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)
                    for pools, tensor, _ in rows:
                        await invoke(tensor, 'close')
                        await invoke(pools, 'close')
                try:
                    asyncio.run(run())
                finally:
                    for peer in peers:
                        peer.close()

    def test_management_requires_seal_before_startup_vote(self):
        with base.fixture() as (client, _):
            pools, tensor, declaration = model(client, 0, seal=False)
            domains = [dict(master_endpoint=declaration['mm_endpoint'], members=[declaration])]
            async def run():
                with self.assertRaisesRegex(Exception, 'requires sealed live model'):
                    await invoke(pools, 'register_management', domains_json=json.dumps(domains))
                await invoke(pools, 'seal')
                receipt = await invoke(pools, 'register_management', domains_json=json.dumps(domains))
                self.assertTrue(receipt['local_complete'])
                await invoke(client, 'call_json', request=json.dumps(dict(
                    method='freeze_management_deployment', deployment_id=receipt['deployment_id'])))
                with self.assertRaisesRegex(Exception, 'sealed or retiring'):
                    await invoke(pools, 'add_component', config_json=json.dumps(dict(
                        layout=declaration['components'][0]['layout'],
                        canonical_layout=declaration['components'][0]['layout'],
                        page_count=4, device=None,
                        resource_group=dict(group_id='late', kind='token_pages', same_slots=True))))
                await invoke(tensor, 'close')
                await invoke(pools, 'close')
            asyncio.run(run())

    def test_sealed_tp_members_publish_all_rank_mappings(self):
        with base.fixture() as (client, config):
            peers = [base.native.Client(config['socket']) for _ in range(2)]
            rows = [model(peer, 0, rank=rank, width=2, seal=False)
                    for rank, peer in enumerate(peers)]
            declarations = [row[2] for row in rows]
            domains = [dict(master_endpoint=declarations[0]['mm_endpoint'], members=declarations)]
            async def run():
                for rank, row in enumerate(rows):
                    await invoke(row[0], 'seal', rank=rank, coverage_json=json.dumps(declarations))
                first = await invoke(rows[0][0], 'register_management', rank=0, domains_json=json.dumps(domains))
                with self.assertRaisesRegex(Exception, 'awaits local registrations'):
                    await invoke(client, 'call_json', request=json.dumps(dict(
                        method='freeze_management_deployment', deployment_id=first['deployment_id'])))
                second = await invoke(rows[1][0], 'register_management', rank=1, domains_json=json.dumps(domains))
                self.assertEqual(second['layouts'], first['layouts'])
                await invoke(client, 'call_json', request=json.dumps(dict(
                    method='freeze_management_deployment', deployment_id=first['deployment_id'])))
                descriptor = await invoke(client, 'call_json', request=json.dumps(dict(
                    method='describe_management_layout', layout_id=first['layouts'][0]['id'])))
                members = descriptor['machines'][0]['members']
                self.assertEqual([member['rank'] for member in members], [0, 1])
                self.assertEqual([member['components'] for member in members],
                                 [declaration['components'] for declaration in declarations])
                canonical = next(iter(descriptor['canonical_components'].values()))
                self.assertEqual(canonical['slice_axes'], [['0', '1']])
                for pools, tensor, _ in rows:
                    await invoke(tensor, 'close')
                    await invoke(pools, 'close')
            try:
                asyncio.run(run())
            finally:
                for peer in peers:
                    peer.close()

    def test_complete_local_collective_registers_and_freezes_original_owners(self):
        import threading
        from omni_flow.data_flow.client.model_resources import ModelPoolResources
        class Manager(ModelPoolResources):
            pass
        with base.fixture() as (client, config):
            peers = [base.native.Client(config['socket']) for _ in range(2)]
            rows = [model(peers[dp], dp) for dp in range(2)]
            coverage = [{'kv': row[2]} for row in rows]
            managers = []
            for row in rows:
                manager = Manager()
                manager._model_lock = threading.RLock()
                manager._models = {'kv': row[0]}
                managers.append(manager)
            # Startup ranks run concurrently, just as real compute workers do.
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=2) as workers:
                futures = [workers.submit(manager.register_local_global_params_management,
                    coverage=coverage) for manager in managers]
                receipts = [future.result(timeout=15)['kv'] for future in futures]
            self.assertEqual(receipts[0]['deployment_id'], receipts[1]['deployment_id'])
            state = json.loads(client.call_json(json.dumps(dict(method='describe_management_deployment',
                deployment_id=receipts[0]['deployment_id']))))
            self.assertEqual(state['phase'], 'active')
            self.assertEqual(state['dp_groups'][0]['dp_ids'], [0, 1])
            self.assertEqual(state['dp_groups'][0]['group_id'], receipts[0]['group_id'])
            self.assertEqual(receipts[0]['group_id'], receipts[1]['group_id'])
            self.assertEqual(len(state['dp_groups'][0]['machines'][0]['members']), 2)
            layouts = state['dp_groups'][0]['layouts']
            self.assertEqual(layouts, receipts[0]['layouts'])
            self.assertEqual([layout['data_parallel_rank'] for layout in layouts], [0, 1])
            async def describe_layouts():
                for layout in layouts:
                    descriptor = await invoke(client, 'call_json', request=json.dumps(dict(
                        method='describe_management_layout', layout_id=layout['id'])))
                    self.assertEqual(descriptor['layout_id'], layout['id'])
                    self.assertEqual(descriptor['group_id'], receipts[0]['group_id'])
                    self.assertEqual(descriptor['data_parallel_rank'], layout['data_parallel_rank'])
                    self.assertEqual(len(descriptor['canonical_components']), 1)
                    members = descriptor['machines'][0]['members']
                    self.assertEqual(len(members), 1)
                    expected = rows[layout['data_parallel_rank']][2]['components'][0]['pool']
                    self.assertEqual(members[0]['components'][0]['pool'], expected)
                with self.assertRaisesRegex(Exception, 'complete management layout'):
                    await invoke(client, 'call_json', request=json.dumps(dict(
                        method='describe_management_layout', layout_id=layouts[0]['id'] + '-alias')))
            asyncio.run(describe_layouts())
            for peer in peers:
                peer.close()


    def test_shared_machine_members_vote_with_original_registration_and_release_invalidates(self):
        with base.fixture() as (client, config):
            peers = [base.native.Client(config['socket']) for _ in range(2)]
            models = [model(peers[dp], dp) for dp in range(2)]
            declarations = [row[2] for row in models]
            domains = [dict(master_endpoint=declarations[0]['mm_endpoint'], members=[row]) for row in declarations]
            async def run():
                first = await invoke(models[0][0], 'register_management', domains_json=json.dumps(domains))
                self.assertFalse(first['local_complete'])
                self.assertEqual(len(first['registered_members']), 1)
                self.assertEqual(first['registered_members'][0]['owner'], base.owner(peers[0]))
                second = await invoke(models[1][0], 'register_management', domains_json=json.dumps(domains[::-1]))
                self.assertTrue(second['local_complete'])
                self.assertEqual(first['group_id'], second['group_id'])
                self.assertEqual(first['deployment_id'], second['deployment_id'])
                self.assertEqual(second['master_epoch'], client.owner[0])
                self.assertEqual(second['data_parallel_ranks'], [0, 1])
                with self.assertRaisesRegex(Exception, 'management deployment is not registered'):
                    await invoke(client, 'call_json', request=json.dumps(dict(
                        method='describe_management_layout', layout_id=second['layouts'][0]['id'])))
                # A changed topology cannot steal a pool from a live placement.
                bad = copy.deepcopy(domains)
                bad[1]['members'][0]['mm_endpoint'] = 'foreign-mm'
                bad[1]['master_endpoint'] = 'foreign-mm'
                with self.assertRaisesRegex(Exception, 'immutable|entire deployment membership'):
                    await invoke(models[0][0], 'register_management', domains_json=json.dumps(bad))
                # A fresh request with a valid owner is still not the pool's registration owner.
                request = client.begin_request('outsider', 'outsider')
                with self.assertRaisesRegex(Exception, 'original model registration'):
                    await invoke(client, 'call_json', request=json.dumps(dict(method='register_management_member',
                        owner=base.owner(client), request=request, member=declarations[0], deployment=dict(domains=domains, expected_machines=1, master_endpoint=declarations[0]["mm_endpoint"]))))
                await invoke(client, 'end_request_named', name='outsider', session='outsider', cancel=True)
                for handles in models:
                    await invoke(handles[1], 'close')
                await invoke(models[0][0], 'close')
                state = await invoke(client, 'call_json', request=json.dumps(dict(method='describe_management_group', group_id=first['group_id'])))
                self.assertFalse(state['local_complete'])
                self.assertEqual(len(state['registered_members']), 1)
                self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)
                await invoke(models[1][0], 'close')
            try:
                asyncio.run(run())
            finally:
                for peer in peers:
                    peer.close()



    def test_startup_layout_catalog_is_shared_by_independent_sender_and_receiver(self):
        for metadata_mode in ('local', 'redis'):
            with self.subTest(metadata_mode=metadata_mode), base.fixture(metadata_mode=metadata_mode) as (client, config):
                pools, tensor, declaration = model(client, 0)
                domains = [dict(master_endpoint=declaration['mm_endpoint'], members=[declaration])]
                async def register():
                    receipt = await invoke(pools, 'register_management', domains_json=json.dumps(domains))
                    await invoke(client, 'call_json', request=json.dumps(dict(
                        method='freeze_management_deployment', deployment_id=receipt['deployment_id'])))
                    return receipt
                receipt = asyncio.run(register())
                layout_id = receipt['layouts'][0]['id']
                async def lookup(peer):
                    return await invoke(peer, 'call_json', request=json.dumps(dict(
                        method='describe_management_layout', layout_id=layout_id)))
                expected = asyncio.run(lookup(client))
                if metadata_mode == 'redis':
                    def other_mm(cfg):
                        cfg['endpoint'] = 'layout-receiver'
                    with base.fixture(redis_url=base.fixture_redis_url(config),
                                      configure=other_mm, metadata_mode='redis') as (receiver, _):
                        self.assertEqual(asyncio.run(lookup(receiver)), expected)
                        # The receiver has no source group/backing registration.
                        async def absent_source():
                            with self.assertRaisesRegex(Exception, 'management registration'):
                                await invoke(receiver, 'call_json', request=json.dumps(dict(
                                    method='describe_management_group', group_id=receipt['group_id'])))
                        asyncio.run(absent_source())
                async def retire():
                    await invoke(tensor, 'close')
                    await invoke(pools, 'retire')
                    await invoke(pools, 'close')
                asyncio.run(retire())
                # Immutable schema survives backing retirement; this is geometry,
                # never a Ready page proof or a valid physical read capability.
                self.assertEqual(asyncio.run(lookup(client)), expected)

    def test_actual_backing_retirement_removes_placement_metadata(self):
        with base.fixture() as (client, _):
            pools, tensor, declaration = model(client, 0)
            domains = [dict(master_endpoint=declaration['mm_endpoint'], members=[declaration])]
            async def run():
                receipt = await invoke(pools, 'register_management', domains_json=json.dumps(domains))
                await invoke(tensor, 'close')
                await invoke(pools, 'retire')
                with self.assertRaisesRegex(Exception, 'management registration'):
                    await invoke(client, 'call_json', request=json.dumps(dict(method='describe_management_group', group_id=receipt['group_id'])))
                # No startup freeze occurred, hence no catalog was published.
                with self.assertRaisesRegex(Exception, 'management deployment is not registered'):
                    await invoke(client, 'call_json', request=json.dumps(dict(
                        method='describe_management_layout', layout_id=receipt['layouts'][0]['id'])))
                await invoke(pools, 'close')
            asyncio.run(run())




    def test_private_workspace_cohorts_isolate_shared_backing_and_close_independently(self):
        for width in (1, 2):
            with self.subTest(width=width), base.fixture(metadata_mode='local') as (observer, cfg):
                clients = [base.native.Client(cfg['socket']) for _ in range(width * 2)]
                rows = [model(client, 0, rank=index % width, width=width, seal=False)
                        for index, client in enumerate(clients)]
                declarations = [row[2] for row in rows[:width]]
                for index, (pools, _, _) in enumerate(rows):
                    pools.seal(rank=index % width, coverage_json=json.dumps(declarations))
                domains = json.dumps([dict(master_endpoint=declarations[0]['mm_endpoint'],
                                          members=declarations)])
                cohorts = [[json.loads(row[0].workspace_scope_json()) for row in rows[start:start + width]]
                           for start in (0, width)]
                async def reserve(index, cohort):
                    pools, _, declaration = rows[index]
                    return await invoke(pools, 'reserve_padding',
                        counts_json=json.dumps({item['pool']: 1 for item in declaration['components']}),
                        cohort_json=json.dumps(cohort))
                async def run():
                    receipts = await asyncio.gather(*(invoke(row[0], 'register_management',
                        domains_json=domains, rank=index % width) for index, row in enumerate(rows)))
                    await invoke(observer, 'call_json', request=json.dumps(dict(
                        method='freeze_management_deployment', deployment_id=receipts[0]['deployment_id'])))
                    # Missing a peer or claiming a different original owner must
                    # fail before workspace allocation and remain retryable.
                    wrong = copy.deepcopy(cohorts[0]);wrong[0]['request'] += 1
                    with self.assertRaisesRegex(Exception, 'cohort.*coverage'):
                        await reserve(0, wrong)
                    if width > 1:
                        with self.assertRaisesRegex(Exception, 'cohort.*coverage'):
                            await reserve(0, cohorts[0][:-1])
                    first = await asyncio.gather(*(reserve(index, cohorts[0]) for index in range(width)))
                    second = await asyncio.gather(*(reserve(index, list(reversed(cohorts[1])))
                        for index in range(width, width * 2)))
                    for left, right in zip(first, second):
                        self.assertEqual([r['pool'] for r in left['components']],
                                         [r['pool'] for r in right['components']])
                        self.assertNotEqual([r['slots'] for r in left['components']],
                                            [r['slots'] for r in right['components']])
                    original = cohorts[0][0]
                    wire = await invoke(observer, 'call_json', request=json.dumps(dict(
                        method='model_workspace', owner=original['owner'], request=original['request'],
                        counts={pool: 1 for pool in original['pools']}, wait_ms=0, cohort=cohorts[0])))
                    stranger = cohorts[1][0]
                    with self.assertRaisesRegex(Exception, 'release.*registration'):
                        await invoke(observer, 'call_json', request=json.dumps(dict(
                            method='release_model_workspace', owner=stranger['owner'],
                            request=stranger['request'], pools=stranger['pools'], wait_ms=0,
                            workspace_id=wire['workspace_id'])))
                    self.assertEqual(await reserve(width, cohorts[1]), second[0])
                    async def close(index):
                        await invoke(rows[index][1], 'close')
                        await invoke(rows[index][0], 'close')
                    await asyncio.gather(*(close(index) for index in range(width)))
                    # The other cohort still owns its independent native grants.
                    self.assertEqual(await reserve(width, cohorts[1]), second[0])
                    await asyncio.gather(*(close(index) for index in range(width, width * 2)))
                try:
                    asyncio.run(asyncio.wait_for(run(), timeout=15))
                finally:
                    for client in clients:
                        client.close()

    def test_shared_backing_retains_each_original_registration_until_last_owner(self):
        with base.fixture() as (client, cfg):
            first, first_tensor, declaration = model(client, 0)
            peer = base.native.Client(cfg['socket'])
            second, second_tensor, current = model(peer, 0)
            self.assertEqual(current, declaration)
            domains = json.dumps([dict(master_endpoint=declaration['mm_endpoint'], members=[declaration])])
            async def run():
                receipt = await invoke(first, 'register_management', domains_json=domains)
                other = await invoke(second, 'register_management', domains_json=domains)
                self.assertEqual(other['deployment_id'], receipt['deployment_id'])
                state = await invoke(client, 'call_json', request=json.dumps(dict(
                    method='freeze_management_deployment', deployment_id=receipt['deployment_id'])))
                self.assertEqual(state['phase'], 'active')
                # A second original registration cannot alter frozen placement.
                changed = copy.deepcopy(json.loads(domains))
                changed[0]['members'][0]['components'][0]['slots'] += 1
                with self.assertRaises(Exception):
                    await invoke(second, 'register_management', domains_json=json.dumps(changed))
                # Closing either original user must preserve the surviving claim.
                await invoke(first_tensor, 'close')
                await invoke(first, 'close')
                state = await invoke(client, 'call_json', request=json.dumps(dict(
                    method='describe_management_group', group_id=receipt['group_id'])))
                self.assertTrue(state['local_complete'])
                self.assertNotEqual(state['registered_members'][0]['owner'],
                                    receipt['registered_members'][0]['owner'])
                await invoke(second_tensor, 'close')
                await invoke(second, 'close')
                state = await invoke(client, 'call_json', request=json.dumps(dict(
                    method='describe_management_group', group_id=receipt['group_id'])))
                self.assertFalse(state['local_complete'])
            try:
                asyncio.run(run())
            finally:
                peer.close()

    def test_compute_registration_reattaches_to_live_mm_after_owner_release(self):
        with base.fixture() as (client, _):
            pools, tensor, declaration = model(client, 0)
            domains = [dict(master_endpoint=declaration['mm_endpoint'], members=[declaration])]
            async def run():
                first = await invoke(pools, 'register_management', domains_json=json.dumps(domains))
                state = await invoke(client, 'call_json', request=json.dumps(dict(
                    method='freeze_management_deployment', deployment_id=first['deployment_id'])))
                self.assertEqual(state['phase'], 'active')
                await invoke(tensor, 'close')
                await invoke(pools, 'close')
                restarted, handle, current = model(client, 0)
                self.assertEqual(current, declaration)
                second = await invoke(restarted, 'register_management', domains_json=json.dumps(domains))
                self.assertEqual(second['deployment_id'], first['deployment_id'])
                self.assertEqual(second['deployment_phase'], 'active')
                self.assertNotEqual(second['registered_members'][0]['request'], first['registered_members'][0]['request'])
                await invoke(handle, 'close')
                await invoke(restarted, 'close')
            asyncio.run(run())

    def test_unregistered_remote_dp_cannot_activate_or_replace_local_backing(self):
        with base.fixture() as (client, _):
            pools, tensor, declaration = model(client, 0)
            remote = copy.deepcopy(declaration)
            remote['mm_endpoint'] = 'foreign-mm'
            remote['data_parallel_rank'] = 1
            domains = [dict(master_endpoint=row['mm_endpoint'], members=[row])
                       for row in (declaration, remote)]
            async def run():
                receipt = await invoke(pools, 'register_management', domains_json=json.dumps(domains))
                state = await invoke(client, 'call_json', request=json.dumps(dict(
                    method='freeze_management_deployment', deployment_id=receipt['deployment_id'])))
                self.assertNotEqual(state['phase'], 'active')
                request = client.begin_request('admission', 'admission')
                with self.assertRaisesRegex(Exception, 'incomplete'):
                    await invoke(client, 'call_json', request=json.dumps(dict(method='bind_request_deployment',
                        owner=base.owner(client), request=request, deployment_id=receipt['deployment_id'])))
                await invoke(client, 'end_request_named', name='admission', session='admission', cancel=True)
                local = [dict(master_endpoint=declaration['mm_endpoint'], members=[declaration])]
                with self.assertRaisesRegex(Exception, 'immutable|entire deployment membership'):
                    await invoke(pools, 'register_management', domains_json=json.dumps(local))
                self.assertEqual(base.call(client, 'health')['global_private_reserved_pages'], 0)
                await invoke(tensor, 'close')
                await invoke(pools, 'close')
            asyncio.run(run())
