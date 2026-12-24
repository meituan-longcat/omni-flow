"""Startup placement stays immutable and cannot rebind prepared native pools."""
import pytest

from omni_flow.data_flow.client.model_resources import ModelPoolResources


def adapter():
    result = ModelPoolResources()
    result.model, result.revision = 'model', 'r'
    result.config = {}
    result._models, result._equivalents = {}, {}
    return result


def test_pipeline_configuration_does_not_alias_callers():
    resources = adapter()
    placement = dict(stage=1, stages=[[8, 2], [9, 3]])
    resources.configure_model_layout(2, [['0', '1']],
        replica_participants=[8, 2, 9, 3], pipeline=placement)
    placement['stages'][0][0] = 77
    first = resources.model_pool_configuration('kv')
    assert first['pipeline'] == dict(stage=1, stages=[[8, 2], [9, 3]])
    first['pipeline']['stages'][1][0] = 88
    assert resources.model_pool_configuration('kv')['pipeline']['stages'][1] == [9, 3]
    assert first['tp_size'] == 2
    assert first['replica']['participants'] == [8, 2, 9, 3]


@pytest.mark.parametrize('placement,members', [
    (dict(stage=2, stages=[[8, 2], [9, 3]]), [8, 2, 9, 3]),
    (dict(stage=True, stages=[[8, 2], [9, 3]]), [8, 2, 9, 3]),
    (dict(stage=0, stages=[[8, 2], [9]]), [8, 2, 9]),
    (dict(stage=0, stages=[[8, 2], [9, 3]]), [8, 2, 3, 9]),
    (dict(stage=0, stages=[[8, 2], [9, 8]]), [8, 2, 9, 8]),
    (dict(stage=0, stages=[[8, 2], [9, 3]]), None),
])
def test_invalid_pipeline_cannot_replace_previous_declaration(placement, members):
    resources = adapter()
    resources.configure_model_layout(1, [['0']], replica_participants=[4])
    before = resources.model_pool_configuration('kv')
    with pytest.raises(ValueError):
        resources.configure_model_layout(2, [['0', '1']],
            replica_participants=members, pipeline=placement)
    assert resources.model_pool_configuration('kv') == before


def test_dp_identity_is_explicit_and_survives_model_export():
    resources = adapter()
    resources.configure_model_layout(2, [['0', '1']],
        replica_participants=[7, 3], data_parallel_rank=1)
    declaration = resources.model_pool_configuration('kv')
    assert declaration['data_parallel_rank'] == 1
    assert declaration['replica']['participants'] == [7, 3]
    for invalid in (-1, True, 2**32, '1'):
        with pytest.raises(ValueError, match='data parallel rank'):
            resources.configure_model_layout(2, [['0', '1']], data_parallel_rank=invalid)
        assert resources.model_pool_configuration('kv') == declaration
    resources._models['kv'] = object()
    with pytest.raises(RuntimeError, match='before model allocation'):
        resources.configure_model_layout(2, [['0', '1']], data_parallel_rank=0)


def test_restored_capacity_selects_declared_dp_on_same_device():
    resources = adapter()
    resources._mm_ordinals = {}
    resources._restored_model_manifests = {}
    resources.configure_model_layout(1, [['0']], data_parallel_rank=1)
    def manifest(dp, slots):
        return dict(rank=0, data_parallel_rank=dp, resource=dict(parameter='model:kv', revision='r',
            layout_coverage=dict(declarations=[dict(tp_size=1)])), components=[dict(device=None,
                slots=slots, resource_group=dict(group_id="full", kind="token_pages"),
                layout=dict(tensor=dict(page_size=1, dummy_prefix_rows=0)))])
    result = dict(models=[manifest(0, 7), manifest(1, 13)])
    assert resources._finalized_global_params_page_count(result, name='kv', page_size=1,
        device='cpu', rank=0, tp_size=1) == 13
    assert [item['data_parallel_rank'] for item in resources._restored_model_manifests[('kv', None)]] == [1]


def test_restored_capacity_ignores_disjoint_slot_domain_and_rejects_overlapping_mismatch():
    resources = adapter()
    resources._mm_ordinals = {}
    resources._restored_model_manifests = {}
    resources.configure_model_layout(
        1,
        [['0']],
        slot_domain=[{'node': 'worker25', 'device': 'cuda:1'}],
    )

    def _manifest(devices, tp_size=1, slots=512):
        return dict(
            rank=0,
            slot_domain=[{'node': 'worker25', 'device': d} for d in devices],
            resource=dict(
                parameter='model:kv',
                revision='r',
                layout_coverage=dict(declarations=[dict(tp_size=tp_size)]),
            ),
            components=[
                dict(
                    device=None,
                    slots=slots,
                    resource_group=dict(group_id='full', kind='token_pages'),
                    layout=dict(tensor=dict(page_size=1, dummy_prefix_rows=0)),
                )
            ],
        )

    disjoint_result = dict(models=[_manifest(['cuda:0'], tp_size=1, slots=512)])
    assert resources._finalized_global_params_page_count(
        disjoint_result, name='kv', page_size=1, device='cuda:0', rank=0, tp_size=1
    ) is None

    overlapping_mismatch = dict(models=[_manifest(['cuda:0', 'cuda:1'], tp_size=2, slots=512)])
    with pytest.raises(RuntimeError, match='does not cover the requested rank'):
        resources._finalized_global_params_page_count(
            overlapping_mismatch, name='kv', page_size=1, device='cuda:0', rank=0, tp_size=1
        )


def test_restored_capacity_uses_mm_endpoint_enforces_parallel_strategy_and_allows_live_colocated_pd():
    resources = adapter()
    resources._mm_ordinals = {}
    resources._restored_model_manifests = {}
    strategy_a = {
        'tp_size': 1, 'tp_rank': 0, 'attn_tp_size': 1, 'attn_tp_rank': 0,
        'attn_cp_size': 1, 'attn_cp_rank': 0, 'attn_dcp_size': 1, 'attn_dcp_rank': 0,
        'pp_size': 1, 'pp_rank': 0, 'dp_size': 1, 'dp_rank': 0,
        'component_domains': {
            'full_attention': {'pp_stage': 0, 'pp_size': 1, 'head_tp_rank': 0, 'head_tp_size': 1, 'token_shard': {'kind': 'full'}, 'publish_owner': True},
            'linear_state': {'pp_stage': 0, 'pp_size': 1, 'head_tp_rank': 0, 'head_tp_size': 1, 'token_shard': {'kind': 'full'}, 'publish_owner': True},
        },
    }
    resources.configure_model_layout(
        1,
        [['0']],
        slot_domain=[{'rank': 0, 'mm_endpoint': 'node-b:5000', 'mm_epoch': 1, 'device': 0}],
        parallel_strategy=strategy_a,
    )

    def _manifest(endpoint, device, strategy, pool_name='p0', tp_size=1, slots=512):
        return dict(
            rank=0,
            slot_domain=[{'rank': 0, 'mm_endpoint': endpoint, 'mm_epoch': 1, 'device': device}],
            parallel_strategy=strategy,
            resource=dict(
                parameter='model:kv',
                revision='r',
                layout_coverage=dict(declarations=[dict(tp_size=tp_size)]),
            ),
            components=[
                dict(
                    pool=pool_name,
                    device=device,
                    slots=slots,
                    resource_group=dict(group_id='full', kind='token_pages'),
                    layout=dict(tensor=dict(page_size=16, dummy_prefix_rows=0)),
                )
            ],
        )

    # 1. Different mm_endpoint with same GPU ordinal 0 MUST be disjoint (not collide!).
    other_node = dict(models=[_manifest('node-a:5000', 0, strategy_a)])
    assert resources._finalized_global_params_page_count(
        other_node, name='kv', page_size=16, device='cuda:0', rank=0, tp_size=1
    ) is None

    # 2. Same mm_endpoint + device + identical hybrid parallel_strategy -> reused.
    exact_same = dict(models=[_manifest('node-b:5000', 0, strategy_a, slots=256)])
    assert resources._finalized_global_params_page_count(
        exact_same, name='kv', page_size=16, device='cuda:0', rank=0, tp_size=1
    ) == 256

    # 3. Same device but linear_state parallel_strategy differs -> strict rejection!
    strategy_diff_linear = {
        **strategy_a,
        'component_domains': {
            **strategy_a['component_domains'],
            'linear_state': {**strategy_a['component_domains']['linear_state'], 'head_tp_size': 2},
        },
    }
    mismatched_linear = dict(models=[_manifest('node-b:5000', 0, strategy_diff_linear)])
    with pytest.raises(RuntimeError, match='does not cover the requested rank'):
        resources._finalized_global_params_page_count(
            mismatched_linear, name='kv', page_size=16, device='cuda:0', rank=0, tp_size=1
        )

    # 4. Active co-located PD role on the same GPU with a distinct slot_domain is skipped cleanly.
    colocated_tp2 = dict(
        rank=0,
        slot_domain=[
            {'rank': 0, 'mm_endpoint': 'node-b:5000', 'mm_epoch': 1, 'device': 0},
            {'rank': 1, 'mm_endpoint': 'node-b:5000', 'mm_epoch': 1, 'device': 1},
        ],
        parallel_strategy=strategy_a,
        resource=dict(parameter='model:kv', revision='r', layout_coverage=dict(declarations=[dict(tp_size=2)])),
        components=[dict(pool='p_live_pd', device=0, slots=128, resource_group=dict(group_id='full', kind='token_pages'), layout=dict(tensor=dict(page_size=16, dummy_prefix_rows=0)))],
    )
    assert resources._finalized_global_params_page_count(
        dict(models=[colocated_tp2]), name='kv', page_size=16, device='cuda:0', rank=0, tp_size=1,
        active_incompatible_pools=frozenset({'p_live_pd'}),
    ) is None


def test_build_reconcile_model_spec_covers_all_local_slot_domain_devices():
    resources = adapter()
    resources._mm_ordinals = {}
    resources.configure_model_layout(
        4,
        [['0', '1', '2', '3']],
        slot_domain=[
            {'rank': 0, 'mm_endpoint': 'node-a:5000', 'mm_epoch': 1, 'device': 0},
            {'rank': 1, 'mm_endpoint': 'node-a:5000', 'mm_epoch': 1, 'device': 1},
            {'rank': 2, 'mm_endpoint': 'node-b:5000', 'mm_epoch': 1, 'device': 2},
            {'rank': 3, 'mm_endpoint': 'node-b:5000', 'mm_epoch': 1, 'device': 3},
        ],
    )
    spec_a = resources._build_reconcile_model_spec(
        name='kv', page_size=64, device='cuda:0', rank=0, tp_size=4
    )
    assert spec_a is not None
    assert spec_a['devices'] == [0, 1]

    spec_b = resources._build_reconcile_model_spec(
        name='kv', page_size=64, device='cuda:2', rank=2, tp_size=4
    )
    assert spec_b is not None
    assert spec_b['devices'] == [2, 3]
