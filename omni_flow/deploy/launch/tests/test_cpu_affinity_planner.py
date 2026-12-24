from types import SimpleNamespace

import pytest

from omni_flow.deploy.launch.config import _compute_group_layout
from omni_flow.deploy.launch.config import ResourceGroupConfig
from omni_flow.deploy.launch.worker import NodeBundle, PlacementGroupInfo
from omni_flow.utils.cpu_affinity import parse_cpu_list

from ._loader import load_launch_module


launch = load_launch_module()


def _group(name, gpu_roles, *, reserve=0):
    roles = [
        {'name': role, 'resource': {
            'replicas': 1, 'accelerator': 1, 'nodes': 1, 'layer': layer, 'cpu': 0,
        }} for role, layer in gpu_roles
    ]
    group = {
        'name': name,
        'roles': roles,
        'cpu_affinity': {
            'enabled': True, 'reserve_percent': reserve, 'reuse_factor': 1,
            'percentages': {role: 100 / len(roles) for role, _ in gpu_roles},
            'set_omp_num_threads': True,
        },
        '_cpu_affinity_plan': {},
    }
    group['_layout'] = _compute_group_layout(group)
    return group


def _pg(*bundles):
    return PlacementGroupInfo(
        pg=object(),
        bundles=[NodeBundle(i, 'node-a', [gpu], [gpu], 1, i)
                 for i, gpu in enumerate(bundles)],
        num_nodes=len(bundles), accelerators_per_node=1,
    )


def _mock_topology(monkeypatch, count):
    topology = ([(0, i, 0, (i,)) for i in range(count)], {0: 0, 1: 0})
    monkeypatch.setattr(launch, '_probe_cpu_topology', lambda gpu_ids: topology)


def test_colocated_roles_and_groups_share_one_disjoint_node_plan(monkeypatch):
    _mock_topology(monkeypatch, 8)
    first = _group('first', [('decode', 0), ('prefill', 0), ('shared', 1)])
    second = _group('second', [('encoder', 0)])
    launch._plan_all_cpu_affinities([(first, _pg(0, 1), 0), (second, _pg(0), 0)])

    plans = [
        first['_cpu_affinity_plan'][0]['role:decode:0:0'],
        first['_cpu_affinity_plan'][1]['role:prefill:0:1'],
        first['_cpu_affinity_plan'][0]['role:shared:0:0'],
        second['_cpu_affinity_plan'][0]['role:encoder:0:0'],
    ]
    masks = [parse_cpu_list(plan['affinity']) for plan in plans]
    assert all(masks)
    assert len(set.union(*masks)) == sum(map(len, masks)) == 8
    assert first['_layout']['_cpu_affinity_plan'] is first['_cpu_affinity_plan']


def test_insufficient_cores_shares_only_as_needed(monkeypatch):
    _mock_topology(monkeypatch, 2)
    group = _group('limited', [('a', 0), ('b', 0), ('c', 1)])
    launch._plan_all_cpu_affinities([(group, _pg(0, 1), 0)])
    plans = group['_cpu_affinity_plan']
    masks = [parse_cpu_list(plans[b][f'role:{name}:0:{b}']['affinity'])
             for name, b in [('a', 0), ('b', 1), ('c', 0)]]
    assert all(masks)
    assert len(set.union(*masks)) == 2
    assert sum(map(len, masks)) == 3


def test_default_policy_and_weights_cover_gpu_cpu_and_mm(monkeypatch):
    _mock_topology(monkeypatch, 8)
    model = ResourceGroupConfig(
        name='default',
        memory_manager={'global_params_model_path': '/tmp/model'},
        roles=[
            {'name': 'gpu', 'resource': {'accelerator': 1}},
            {'name': 'entry', 'resource': {'cpu': 2}},
        ],
    )
    group = model.model_dump()
    group['_layout'] = _compute_group_layout(group)
    group['_cpu_affinity_plan'] = {}
    launch._plan_all_cpu_affinities([(group, _pg(0), 0)])
    masks = [parse_cpu_list(plan['affinity'])
             for plan in group['_cpu_affinity_plan'][0].values()]
    assert len(masks) == 3
    assert len(set.union(*masks)) == 6
    assert max(sum(cpu in mask for mask in masks)
               for cpu in set.union(*masks)) <= 2


def test_reuse_factor_expands_masks_without_using_reserved_cores(monkeypatch):
    _mock_topology(monkeypatch, 8)
    group = _group('shared', [('a', 0), ('b', 1)], reserve=25)
    group['cpu_affinity']['reuse_factor'] = 2
    launch._plan_all_cpu_affinities([(group, _pg(0), 0)])
    masks = [parse_cpu_list(plan['affinity'])
             for plan in group['_cpu_affinity_plan'][0].values()]
    assert len(set.union(*masks)) == 6
    assert sum(map(len, masks)) == 12
    assert max(sum(cpu in mask for mask in masks) for cpu in range(8)) == 2


def test_two_instances_of_one_group_do_not_share_cores(monkeypatch):
    _mock_topology(monkeypatch, 8)
    first = _group('replicated', [('gpu', 0)])
    second = _group('replicated', [('gpu', 0)])
    launch._plan_all_cpu_affinities([(first, _pg(0), 0), (second, _pg(1), 1)])
    a = parse_cpu_list(first['_cpu_affinity_plan'][0]['role:gpu:0:0']['affinity'])
    b = parse_cpu_list(second['_cpu_affinity_plan'][0]['role:gpu:0:0']['affinity'])
    assert a and b and not a.intersection(b)


def test_cpu_only_group_receives_affinity(monkeypatch):
    _mock_topology(monkeypatch, 4)
    model = ResourceGroupConfig(
        name='cpu', roles=[{'name': 'entry', 'resource': {'cpu': 2}}],
    )
    group = model.model_dump()
    group['_layout'] = _compute_group_layout(group)
    group['_cpu_affinity_plan'] = {}
    pg = PlacementGroupInfo(
        pg=object(),
        bundles=[NodeBundle(0, 'node-a', [], [], 0, 0)],
        num_nodes=1, accelerators_per_node=0,
    )
    launch._plan_all_cpu_affinities([(group, pg, 0)])
    assert parse_cpu_list(group['_cpu_affinity_plan'][0]['role:entry:0:0']['affinity'])


def test_automatic_plan_uses_cpuset_when_gpu_local_numa_is_excluded(monkeypatch, caplog):
    topology = ([(1, i, 1, (60 + i, 172 + i)) for i in range(8)], {0: 0})
    monkeypatch.setattr(launch, '_probe_cpu_topology', lambda gpu_ids: topology)
    group = ResourceGroupConfig(
        name='restricted', memory_manager={'global_params_model_path': '/tmp/model'},
        roles=[{'name': 'worker', 'resource': {'accelerator': 1}}],
    ).model_dump()
    group['_layout'] = _compute_group_layout(group)
    group['_cpu_affinity_plan'] = {}
    launch._plan_all_cpu_affinities([(group, _pg(0), 0)])
    allowed = {cpu for core in topology[0] for cpu in core[3]}
    plans = group['_cpu_affinity_plan'][0]
    assert len(plans) == 2
    assert 'best-effort locality' in caplog.text
    for plan in plans.values():
        selected = parse_cpu_list(plan['affinity'])
        assert selected and selected <= allowed
        assert all((cpu + 112 in selected) for cpu in selected if cpu < 112)
        assert plan['physical_cores'] == len(selected) // 2


@pytest.mark.parametrize('physical_cores', [1, 21])
def test_automatic_remote_retry_preserves_two_gpu_physical_budget(monkeypatch, physical_cores):
    topology = ([(0, i, 0, (i, i + 112)) for i in range(14, 14 + physical_cores)],
                {0: 0, 1: 1})
    monkeypatch.setattr(launch, '_probe_cpu_topology', lambda gpu_ids: topology)
    group = ResourceGroupConfig(
        name='restricted', memory_manager={'global_params_model_path': '/unused/model'},
        roles=[{'name': 'worker', 'resource': {'accelerator': 2}},
               {'name': 'entry', 'resource': {'cpu': 1}}],
    ).model_dump()
    group['_layout'] = _compute_group_layout(group)
    group['_cpu_affinity_plan'] = {}
    pg = PlacementGroupInfo(pg=object(),
        bundles=[NodeBundle(0, 'node-a', [0, 1], [0, 1], 2, 0)],
        num_nodes=1, accelerators_per_node=2)
    original = launch.plan_cpu_affinities
    attempts = []
    def record(*args, **kwargs):
        attempts.append(kwargs.get('allow_remote_gpu_cores', False))
        return original(*args, **kwargs)
    monkeypatch.setattr(launch, 'plan_cpu_affinities', record)
    if physical_cores == 1:
        with pytest.raises(RuntimeError, match='distinct physical CPU cores') as exc:
            launch._plan_all_cpu_affinities([(group, pg, 0)])
        assert not isinstance(exc.value.__cause__, launch.GpuLocalityError)
        assert group['_cpu_affinity_plan'] == {}
    else:
        launch._plan_all_cpu_affinities([(group, pg, 0)])
        plans = group['_cpu_affinity_plan'][0]
        assert plans['mm:0']['physical_cores'] >= 2
        assert plans['role:worker:0:0']['physical_cores'] >= 2
        allowed = {cpu for core in topology[0] for cpu in core[3]}
        masks = [parse_cpu_list(plan['affinity']) for plan in plans.values()]
        assert all(mask <= allowed for mask in masks)
        assert len(set.union(*masks)) == 34  # default reserve keeps 17 physical cores
    assert attempts == [False, True]


def test_colocated_gpu_and_small_cpu_group_scale_by_resource_weight(monkeypatch):
    topology = ([(0, i, 0, (i,)) for i in range(18)], {i: 0 for i in range(4)})
    monkeypatch.setattr(launch, '_probe_cpu_topology', lambda gpu_ids: topology)
    gpu_group = {
        'name': 'gpu_grp',
        'roles': [{'name': 'llm', 'resource': {'replicas': 1, 'accelerator': 4, 'nodes': 1, 'layer': 0, 'cpu': 0}}],
        'cpu_affinity': {'enabled': True, 'reserve_percent': 0, 'reuse_factor': 1, 'percentages': {'llm': 100.0}, 'set_omp_num_threads': True},
        '_cpu_affinity_plan': {},
    }
    gpu_group['_layout'] = _compute_group_layout(gpu_group)
    cpu_group = {
        'name': 'cpu_grp',
        'roles': [{'name': 'entry', 'resource': {'replicas': 1, 'accelerator': 0, 'nodes': 1, 'layer': 0, 'cpu': 2}}],
        'cpu_affinity': {'enabled': True, 'reserve_percent': 0, 'reuse_factor': 1, 'percentages': {'entry': 100.0}, 'set_omp_num_threads': True},
        '_cpu_affinity_plan': {},
    }
    cpu_group['_layout'] = _compute_group_layout(cpu_group)
    gpu_pg = PlacementGroupInfo(
        pg=object(),
        bundles=[NodeBundle(0, 'node-a', [0, 1, 2, 3], [0, 1, 2, 3], 4, 0)],
        num_nodes=1, accelerators_per_node=4,
    )
    cpu_pg = PlacementGroupInfo(
        pg=object(),
        bundles=[NodeBundle(0, 'node-a', [], [], 0, 0)],
        num_nodes=1, accelerators_per_node=0,
    )
    launch._plan_all_cpu_affinities([(gpu_group, gpu_pg, 0), (cpu_group, cpu_pg, 0)])
    gpu_cores = gpu_group['_cpu_affinity_plan'][0]['role:llm:0:0']['physical_cores']
    cpu_cores = cpu_group['_cpu_affinity_plan'][0]['role:entry:0:0']['physical_cores']
    assert gpu_cores == 16
    assert cpu_cores == 2


def test_whitespace_explicit_affinity_does_not_conflict_with_auto_plan(monkeypatch):
    _mock_topology(monkeypatch, 4)
    group = ResourceGroupConfig(
        name='ws',
        memory_manager={'global_params_model_path': '/tmp/model', 'cpu_affinity': '   '},
        roles=[{
            'name': 'gpu',
            'resource': {'accelerator': 1},
            'ray_actor_options': {'env_vars': {'OMNI_FLOW_CPU_AFFINITY': '  '}},
        }],
    ).model_dump()
    group['_layout'] = _compute_group_layout(group)
    group['_cpu_affinity_plan'] = {}
    launch._plan_all_cpu_affinities([(group, _pg(0), 0)])
    assert 'role:gpu:0:0' in group['_cpu_affinity_plan'][0]
    assert 'mm:0' in group['_cpu_affinity_plan'][0]


def test_strict_pack_and_label_selector_precheck_and_failure_threshold_one():
    group = {
        'name': 'pack_grp',
        'accelerator_kind': 'GPU',
        'label_selector': {'pool': 'gpu-a'},
        '_layout': {'num_nodes': 2, 'acc_per_node': 2, 'cpu_per_bundle': [1.0, 1.0]},
    }
    two_small_nodes = [
        {'Alive': True, 'Labels': {'pool': 'gpu-a'}, 'Resources': {'GPU': 2, 'CPU': 8}},
        {'Alive': True, 'Labels': {'pool': 'gpu-a'}, 'Resources': {'GPU': 2, 'CPU': 8}},
    ]
    with pytest.raises(RuntimeError, match='STRICT_PACK'):
        launch._precheck_cluster_capacity(
            group, 'STRICT_PACK', ray_nodes=two_small_nodes, available_resources={'GPU': 4, 'CPU': 16}
        )
    mismatched_label_nodes = [
        {'Alive': True, 'Labels': {'pool': 'gpu-b'}, 'Resources': {'GPU': 8, 'CPU': 32}},
    ]
    with pytest.raises(RuntimeError, match='容量不足'):
        launch._precheck_cluster_capacity(
            group, 'PACK', ray_nodes=mismatched_label_nodes, available_resources={'GPU': 8, 'CPU': 32}
        )
    monitor = launch.GroupRestartMonitor('g', [], [], None, None, failure_threshold=1, failure_window=10)
    assert monitor._failure_confirmed('member', False) is True
