"""Candidate binding must never overwrite an active request-cache view."""
from types import SimpleNamespace

import pytest

from sglang.srt.integration.request_runtime import bind_runner_cache


def _parallel_args(**kwargs):
    values = dict(attn_cp_size=1, ep_join_mode=None)
    values.update(kwargs)
    return SimpleNamespace(**values)


def test_request_membership_keeps_context_parallel_participants():
    from omni_flow.compute_flow.llm.backends.sglang.engine import SglangEngineAdapter

    args = _parallel_args(dp_size=1, attn_dp_size=1, attn_cp_size=2,
                          tp_size=4, pp_size=1)
    adapter = SglangEngineAdapter(SimpleNamespace(server_args=args))
    assert adapter.request_parallel_size == 4


class Cache:
    def __init__(self):
        self.calls = []

    def init_buffer(self, config, model, runner):
        self.calls.append((config, model, runner))
        self.model_runner = runner


def test_attention_dp_kv_rank_uses_native_attention_axis(monkeypatch):
    from sglang.srt.runtime_context import ParallelContext
    from omni_flow.compute_flow.llm.backends.sglang.adapter import kv_data_parallel_rank

    parallel = ParallelContext()
    monkeypatch.setattr('sglang.srt.runtime_context.get_parallel', lambda: parallel)
    # Attention DP is inside one independent replica in .22. Its second
    # attention group must retain routing rank 1 rather than replica rank 0.
    with parallel.override(tp_size=2, attn_tp_size=1, attn_cp_size=1,
                           dp_size=1, attn_dp_size=2, num_dp_ranks=2,
                           attn_dp_enabled=True, dp_rank=0, attn_dp_rank=1,
                           pp_size=1):
        assert kv_data_parallel_rank() == 1


@pytest.mark.parametrize('dp_size,attn_dp_size,overrides', [
    (2, 1, []),
    (1, 2, []),
    (2, 1, [('deprecated_dp_attention', dict(dp_size=1, attn_dp_size=2))]),
])
def test_routing_width_consumes_resolved_independent_and_attention_dp(
        dp_size, attn_dp_size, overrides):
    from omni_flow.compute_flow.llm.backends.sglang.initialization import SglangStartup
    from omni_flow.compute_flow.llm.backends.sglang.engine import SglangEngineAdapter

    args = _parallel_args(dp_size=dp_size, attn_dp_size=attn_dp_size,
                          tp_size=2, pp_size=1, _resolved_overrides=overrides)
    adapter = SglangEngineAdapter(SimpleNamespace(server_args=args))
    assert SglangStartup.routing_parallel_size(args) == 2
    assert adapter.data_parallel_size == 2
    expected_attention_width = 2 if dp_size == 2 and not overrides else 1
    assert adapter.request_parallel_size == expected_attention_width


def test_explicit_candidate_cache_cannot_rebind_active_runner():
    active = SimpleNamespace(model_config=object(), model=object())
    candidate = SimpleNamespace(model_config=object(), model=object())
    cache = Cache()
    bind_runner_cache(active, cache)
    with pytest.raises(ValueError, match='already bound'):
        bind_runner_cache(candidate, cache)
    assert cache.calls == [(active.model_config, active.model, active)]
    assert active.request_cache is cache
    assert not hasattr(candidate, 'request_cache')
    candidate_cache = Cache()
    bind_runner_cache(candidate, candidate_cache)
    assert candidate.request_cache is candidate_cache
    assert cache.model_runner is active


def test_explicit_manager_injection_does_not_create_resource_owner(monkeypatch):
    from omni_flow.compute_flow.llm.shared_kv_and_weight import SharedKVAndWeightManager
    from omni_flow.compute_flow.llm.backends.sglang.adapter import configure_sglang_model_layout
    import omni_flow.data_flow.client as client

    def forbidden():
        raise AssertionError('candidate construction created a second MM owner')

    monkeypatch.setattr(client, 'manager_class', forbidden)
    supplied = object()
    wrapper = SharedKVAndWeightManager(model='model', revision='candidate', params_manager=supplied)
    assert wrapper.params_manager is supplied




def test_serving_ready_identity_requires_all_workers_and_one_bundle():
    from omni_flow.compute_flow.llm.backends.sglang.engine import SglangEngineAdapter

    def adapter(rows):
        return SglangEngineAdapter(SimpleNamespace(_scheduler_init_result=SimpleNamespace(
            scheduler_infos=rows)))

    first = dict(participant=0, owner=dict(epoch=3, id=11), bundle_keys=['engine'], world_rank=0, dp_rank=0)
    second = dict(participant=1, owner=dict(epoch=3, id=12), bundle_keys=['engine'], world_rank=1, dp_rank=0)
    serving = adapter([dict(serving_participants=[first]), dict(serving_participants=[second])])
    assert serving.serving_participants() == [dict(participant=0, owner=first['owner']), dict(participant=1, owner=second['owner'])]
    assert serving.serving_bundle_keys() == ['engine']
    exported = serving.serving_participants()
    exported[0]['owner']['id'] = 999
    assert first['owner']['id'] == 11
    with pytest.raises(RuntimeError, match='did not export'):
        adapter([dict(serving_participants=[first]), {}]).serving_participants()
    with pytest.raises(ValueError, match='unique u32'):
        adapter([dict(serving_participants=[first, first])]).serving_participants()
    second['bundle_keys'] = ['target', 'draft']
    with pytest.raises(ValueError, match='disagree'):
        serving.serving_bundle_keys()


def test_independent_dp_kv_selection_uses_registered_local_worlds():
    from omni_flow.compute_flow.llm.backends.sglang.engine import SglangEngineAdapter
    rows = [dict(participant=dp * 2 + rank, world_rank=rank, dp_rank=dp,
                 owner=dict(epoch=3, id=dp * 2 + rank), bundle_keys=['engine'])
            for dp in range(2) for rank in range(2)]
    engine = SimpleNamespace(server_args=_parallel_args(dp_size=2, tp_size=2,
        pp_size=1, attn_dp_size=1), _scheduler_init_result=SimpleNamespace(
            scheduler_infos=[dict(serving_participants=list(reversed(rows)))]))
    adapter = SglangEngineAdapter(engine)
    assert adapter.kv_replica_participants(0) == (0, 1)
    assert adapter.kv_replica_participants(1) == (2, 3)
    for bad in (None, True, -1, 2):
        with pytest.raises(ValueError, match='explicit valid'):
            adapter.kv_replica_participants(bad)
    rows[3]['world_rank'] = 0
    with pytest.raises(ValueError, match='coverage'):
        adapter.kv_replica_participants(1)




def test_attention_dp_selects_request_workers_inside_shared_world():
    from omni_flow.compute_flow.llm.backends.sglang.engine import SglangEngineAdapter
    rows = [dict(participant=rank, world_rank=rank, dp_rank=rank // 2,
                 owner=dict(epoch=1, id=rank), bundle_keys=['engine']) for rank in range(4)]
    engine = SimpleNamespace(server_args=_parallel_args(dp_size=1, tp_size=4,
        pp_size=1, attn_dp_size=2), _scheduler_init_result=SimpleNamespace(
            scheduler_infos=[dict(serving_participants=rows)]))
    adapter = SglangEngineAdapter(engine)
    assert adapter.request_parallel_size == 2
    assert adapter.kv_replica_participants(0) == (0, 1)
    assert adapter.kv_replica_participants(1) == (2, 3)
    rows[3]['dp_rank'] = 0
    with pytest.raises(ValueError, match='coverage'):
        adapter.kv_replica_participants(1)


def test_worker_kv_registration_uses_request_group(monkeypatch):
    from omni_flow.compute_flow.llm.backends.sglang.adapter import kv_replica_participants, kv_resource_group
    from omni_flow.compute_flow.llm.shared_kv_and_weight import SharedKVAndWeightManager
    from omni_flow.compute_flow.llm.backends.sglang.adapter import configure_sglang_model_layout
    slot_domain = [dict(rank=rank, mm_endpoint="mm", mm_epoch=1, device=rank) for rank in range(2)]
    group = SimpleNamespace(world_size=2, rank_in_group=1, all_gather_object=lambda _: slot_domain)
    def gather_placement(member, width):
        start = member["rank"] // width * width
        return [dict(member, rank=start + index, device=index) for index in range(width)]
    deployment_group = SimpleNamespace(world_size=4, rank_in_group=3,
        all_gather_object=lambda member: gather_placement(member, 4))
    parallel = SimpleNamespace(dp_size=1, tp_size=4, pp_size=1, dp_rank=0, tp_group=deployment_group,
        attn_dp_size=2, attn_dp_rank=1, num_dp_ranks=2,
        attn_dp_enabled=True, attn_tp_size=2, attn_cp_size=1, attn_tp_group=group)
    monkeypatch.setattr('sglang.srt.runtime_context.get_parallel', lambda: parallel)
    members = kv_replica_participants()
    assert members == (2, 3)
    assert kv_resource_group() is group
    declarations = []
    manager = SimpleNamespace(model_pool_slot_member=lambda device, *, rank: dict(rank=rank, mm_endpoint="mm", mm_epoch=1, device=rank),
        configure_model_layout=lambda *args, **kw: declarations.append((args, kw)))
    cache = SharedKVAndWeightManager(params_manager=manager)
    runner = SimpleNamespace(tp_group=object(), tp_size=4, tp_rank=3, use_mla_backend=True, device="cpu")
    configure_sglang_model_layout(cache, object(), runner, resource_group=group, replica_participants=members)
    assert (cache.tp_size, cache.tp_rank, cache.tp_group) == (2, 1, group)
    assert cache.request_rank == 1
    assert cache.registration_deployment_group is deployment_group
    engine_domain = gather_placement(dict(rank=3, mm_endpoint="mm", mm_epoch=1), 4)
    assert len(declarations) == 1
    decl_args, decl_kw = declarations[0]
    assert decl_args == (2, [['0']])
    assert decl_kw['replica_participants'] == (2, 3)
    assert decl_kw['slot_domain'] == slot_domain
    assert decl_kw['cold_slot_domain'] == engine_domain
    assert decl_kw['parallel_strategy']['tp_size'] == 2
    assert decl_kw['parallel_strategy']['attn_tp_size'] == 2
    parallel.pp_group = SimpleNamespace(world_size=2, rank_in_group=1,
        all_gather_object=lambda rows: [
            [dict(row, rank=index + stage * len(rows)) for index, row in enumerate(rows)]
            for stage in range(2)])
    configure_sglang_model_layout(cache, object(), runner, resource_group=group,
        replica_participants=(2, 3, 6, 7), pipeline=dict(stage=1, stages=[[2, 3], [6, 7]]))
    assert cache.request_rank == 3
    assert cache.tp_rank == 1  # Stage-local model coverage must remain unchanged.
    assert [member['rank'] for member in declarations[-1][1]['cold_slot_domain']] == list(range(8))
    parallel.attn_cp_size = 2
    parallel.tp_size = 8
    parallel.tp_rank = parallel.launch_world_rank = 7
    parallel.request_stage_group = SimpleNamespace(world_size=4, rank_in_group=3, ranks=[4, 5, 6, 7])
    assert kv_resource_group() is parallel.request_stage_group
    assert kv_replica_participants() == (4, 5, 6, 7)
    parallel.request_stage_group = SimpleNamespace(world_size=2, rank_in_group=1)
    with pytest.raises(ValueError, match='cover TP and CP'):
        kv_resource_group()
    parallel.dp_size = 1
    parallel.num_dp_ranks = 1
    parallel.attn_dp_enabled = False
    parallel.tp_size = 4
    parallel.attn_tp_size = 4
    parallel.attn_tp_rank = 3
    parallel.tp_group = SimpleNamespace(world_size=4, rank_in_group=3, all_gather_object=lambda _: [dict(rank=rank, mm_endpoint="mm", mm_epoch=1, device=rank) for rank in range(4)])
    assert kv_resource_group() is parallel.tp_group  # All CP ranks execute the same request.
    runner = SimpleNamespace(use_mla_backend=True, device="cpu")
    configure_sglang_model_layout(cache, object(), runner, resource_group=kv_resource_group())
    assert (cache.tp_size, cache.tp_rank) == (4, 3)


def test_sglang_serving_descriptor_uses_dp_local_tp_and_dp_coords(monkeypatch):
    from omni_flow.compute_flow.llm.backends.sglang import adapter
    from omni_flow.compute_flow.llm.backends.sglang import checkpoint_buffers

    parallel = SimpleNamespace(
        launch_world_rank=3,
        dp_size=2,
        dp_rank=1,
        attn_dp_size=2,
        attn_dp_rank=1,
        attn_dp_enabled=True,
        tp_size=4,
        tp_rank=3,
        attn_tp_size=2,
        attn_tp_rank=1,
        attn_cp_size=1,
        attn_cp_rank=0,
        attn_dcp_size=1,
        attn_dcp_rank=0,
        pp_size=1,
        pp_rank=0,
        enable_cp_tp_group_sharing=False,
    )
    monkeypatch.setattr('sglang.srt.runtime_context.get_parallel', lambda: parallel)
    monkeypatch.setattr('sglang.srt.runtime_context.get_spec', lambda: SimpleNamespace(speculative_algorithm=None))
    monkeypatch.setattr(adapter, 'kv_data_parallel_rank', lambda: 1)
    monkeypatch.setattr(checkpoint_buffers, 'schema', lambda cache: {})
    monkeypatch.setattr(checkpoint_buffers, 'partitions', lambda cache: {})
    monkeypatch.setattr(
        'omni_flow.compute_flow.llm.input_tokens.model_input_token_domain',
        lambda model, vocab: {'vocab_size': vocab},
    )
    cache = SimpleNamespace(
        enable_omni_kv_cache=True,
        page_size=64,
        tp_size=2,
        tp_rank=1,
        kv_page_stripe=None,
        params_manager=SimpleNamespace(_native_client=SimpleNamespace(owner=(1, 99))),
    )
    scheduler = SimpleNamespace(
        draft_worker=None,
        tp_worker=SimpleNamespace(
            model_runner=SimpleNamespace(
                model=object(),
                model_config=SimpleNamespace(vocab_size=1024),
                request_cache=cache,
                req_to_token_pool=SimpleNamespace(
                    mamba_pool=None,
                ),
            ),
        ),
    )
    descs = adapter.participant_info(scheduler)
    assert len(descs) == 1
    full_domain = descs[0]['component_parallel_domains']['full_attention']
    assert full_domain['head_tp_size'] == 2
    assert full_domain['head_tp_rank'] == 1
    assert descs[0]['dp_rank'] == 1


@pytest.mark.parametrize('attention_dp,dp_rank,base,expected', [
    (True, 1, 0, [[2, 3], [6, 7]]),
    (False, 1, 0, [[8, 9, 10, 11], [12, 13, 14, 15]]),
    (True, 1, 8, [[10, 11], [14, 15]]),
])
def test_pipeline_kv_membership_matches_actual_stage_groups(monkeypatch, attention_dp, dp_rank, base, expected):
    from omni_flow.compute_flow.llm.backends.sglang.adapter import kv_pipeline_membership, kv_replica_participants
    width = 2 if attention_dp else 4
    group = SimpleNamespace(world_size=width, rank_in_group=width - 1,
                            ranks=list(range(base + 8 - width, base + 8)))
    parallel = SimpleNamespace(dp_size=1 if attention_dp else 2, tp_size=4, pp_size=2,
        dp_rank=0 if attention_dp else dp_rank, attn_dp_rank=dp_rank if attention_dp else 0,
        attn_dp_enabled=attention_dp, attn_tp_size=width, attn_cp_size=1, num_dp_ranks=2,
        pp_rank=1, tp_rank=3, launch_world_rank=base + 7,
        tp_group=group, attn_tp_group=group)
    monkeypatch.setattr('sglang.srt.runtime_context.get_parallel', lambda: parallel)
    assert kv_pipeline_membership() == dict(stage=1, stages=expected)
    assert kv_replica_participants() == tuple(member for stage in expected for member in stage)
    group.ranks.reverse()
    with pytest.raises(ValueError, match='actual stage process group'):
        kv_pipeline_membership()


def test_pipeline_attention_dp_controller_requires_interleaved_stage_members():
    from omni_flow.compute_flow.llm.backends.sglang.engine import SglangEngineAdapter
    rows = [dict(participant=rank, world_rank=rank, dp_rank=(rank % 4) // 2,
                 owner=dict(epoch=1, id=rank), bundle_keys=['engine']) for rank in range(8)]
    engine = SimpleNamespace(server_args=_parallel_args(dp_size=1, tp_size=4,
        pp_size=2, attn_dp_size=2), _scheduler_init_result=SimpleNamespace(
            scheduler_infos=[dict(serving_participants=rows)]))
    adapter = SglangEngineAdapter(engine)
    assert adapter.kv_replica_participants(0) == (0, 1, 4, 5)
    assert adapter.kv_replica_participants(1) == (2, 3, 6, 7)
    rows[4]['dp_rank'], rows[2]['dp_rank'] = 1, 0
    with pytest.raises(ValueError, match='coverage'):
        adapter.kv_replica_participants(0)


@pytest.mark.parametrize('tp,pp,dp', [(4, 1, 2), (4, 2, 2)])
def test_local_dp_frontends_cover_single_machine(tp, pp, dp):
    from omni_flow.compute_flow.llm.backends.sglang.initialization import SglangStartup
    args = SimpleNamespace(nnodes=1, node_rank=0, tp_size=tp, pp_size=pp,
                           dp_size=1, attn_dp_size=dp)
    assert SglangStartup.local_dp_ranks(args) == tuple(range(dp))


@pytest.mark.parametrize('node,expected', [(0, (0,)), (1, (1,))])
def test_local_dp_frontends_cover_complete_domains_on_distinct_machines(node, expected):
    from omni_flow.compute_flow.llm.backends.sglang.initialization import SglangStartup
    args = SimpleNamespace(nnodes=2, node_rank=node, tp_size=2, pp_size=1,
                           dp_size=1, attn_dp_size=2)
    assert SglangStartup.local_dp_ranks(args) == expected
    args.attn_dp_size = 1
    with pytest.raises(ValueError, match='spans nodes'):
        SglangStartup.local_dp_ranks(args)


def test_model_pool_roster_is_physical_and_restart_selects_exact_domain():
    from omni_flow.data_flow.client.model_resources import ModelPoolResources
    manager = ModelPoolResources()
    manager.model, manager.revision = 'checkpoint', 'revision'
    manager.config, manager._equivalents = {}, {}
    manager._models, manager._mm_ordinals, manager._restored_model_manifests = {}, {}, {}
    domain = [dict(rank=rank, mm_endpoint='mm', mm_epoch=1, device=rank) for rank in range(2)]
    manager.configure_model_layout(2, [['0', '1']], slot_domain=domain)
    declared = manager.model_pool_configuration('kv')
    assert declared['slot_domain'] == domain
    manager._model_slot_domain = None
    legacy = manager.model_pool_configuration('kv')
    assert 'slot_domain' not in legacy
    assert {key: value for key, value in declared.items() if key != 'slot_domain'} == legacy
    manager._model_slot_domain = domain
    def manifest(physical, count):
        return dict(rank=0, slot_domain=physical,
            resource=dict(parameter='checkpoint:kv', revision='revision',
                layout_coverage=dict(declarations=[dict(tp_size=2)])),
            components=[dict(device=0, resource_group=dict(kind='token_pages'), slots=count + 1,
                layout=dict(tensor=dict(page_size=4, dummy_prefix_rows=4)))])
    foreign = [domain[0], dict(domain[1], device=2)]
    selected = manifest(domain, 4)
    assert manager._finalized_global_params_page_count(dict(models=[manifest(foreign, 9), selected]),
        name='kv', page_size=4, device='cuda:0', rank=0, tp_size=2) == 4
    assert manager._restored_model_manifests[('kv', 0)] == [selected]
