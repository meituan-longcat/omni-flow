"""The adapter seals target and auxiliary pools before installing padding."""
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from omni_flow.compute_flow.llm.backends.sglang.native_pool_lifecycle import finalize_model_pools


@pytest.fixture
def pool_bundle(monkeypatch):
    events = []
    pool = NS()
    runner = NS(req_to_token_pool=pool)
    view = NS(content_lookahead=1, model_runner=NS(req_to_token_pool=pool),
              _native_padding_views=[("full", object())])
    cache = NS(enable_omni_kv_cache=True, _native_draft_views=[view],
               _native_padding_views=[], seal_model_pools=Mock(side_effect=lambda: events.append("seal")))

    def padding(target):
        events.append("padding")
        target.external_padding_token = 42
        target.external_padding_groups = {"full": 42}

    install = Mock(side_effect=padding)
    monkeypatch.setitem(sys.modules, "omni_flow.compute_flow.llm.backends.sglang.padding",
                        NS(install_private_padding=install))
    return cache, runner, view, events, install


def test_seal_then_padding_is_idempotent(pool_bundle):
    cache, runner, view, events, install = pool_bundle
    finalize_model_pools(cache, runner)
    finalize_model_pools(cache, runner)
    assert events == ["seal", "padding"]
    assert cache._native_padding_views == view._native_padding_views
    assert view.model_runner.external_padding_token == 42
    assert view.model_runner.external_padding_groups is runner.external_padding_groups
    assert cache._native_bundle_sealed


@pytest.mark.parametrize("invalid", ["dependency", "slots", "group"])
def test_invalid_auxiliary_contract_is_rejected_before_sealing(pool_bundle, invalid):
    cache, runner, view, events, install = pool_bundle
    if invalid == "dependency":
        view.content_lookahead = None
    elif invalid == "slots":
        view.model_runner.req_to_token_pool = NS()
    else:
        view._native_padding_views = [("unadmitted", object())]
    with pytest.raises(ValueError):
        finalize_model_pools(cache, runner)
    assert events == []
    assert not getattr(cache, "_native_bundle_sealed", False)


def test_independent_state_is_materialized_before_sealing(pool_bundle):
    cache, runner, view, events, install = pool_bundle
    runner.req_to_token_pool.req_to_token = object()
    view.model_runner.req_to_token_pool = NS(
        req_to_token=runner.req_to_token_pool.req_to_token, mamba_pool=object())
    view.resource_group_id = lambda group, kind: "auxiliary." + group
    view._native_padding_views = [("auxiliary.linear_state", object())]

    def configure():
        events.append("materialize")
        view.accepted_state_materialization = True

    view.configure_accepted_state_materialization = configure
    finalize_model_pools(cache, runner)
    assert events == ["materialize", "seal", "padding"]


def test_failed_seal_does_not_install_padding_or_claim_completion(pool_bundle):
    cache, runner, view, events, install = pool_bundle
    cache.seal_model_pools.side_effect = RuntimeError("native seal failed")
    with pytest.raises(RuntimeError, match="native seal failed"):
        finalize_model_pools(cache, runner)
    install.assert_not_called()
    assert not getattr(cache, "_native_bundle_sealed", False)


@pytest.mark.parametrize("reuse_placement", [False, True])
def test_compute_collects_complete_dp_before_native_seal(reuse_placement):
    from omni_flow.compute_flow.llm.shared_kv_and_weight import SharedKVAndWeightManager
    events = []
    local = {"kv_cache": "stage0-rank0"}
    stage0 = [local, {"kv_cache": "stage0-rank1"}]
    stage1 = [{"kv_cache": "stage1-rank0"}, {"kv_cache": "stage1-rank1"}]
    def gather_stage(value):
        assert value is local
        events.append("tp-cp")
        return stage0
    def gather_pipeline(value):
        assert value is stage0
        events.append("pp")
        return [stage0, stage1]
    def seal(**kwargs):
        assert kwargs == dict(rank=0, coverage=stage0 + stage1, defer_activation=True)
        events.append("native-seal")
    cache = NS(tp_rank=0, tp_size=2, tp_group=NS(all_gather_object=gather_stage),
               registration_pipeline_group=NS(all_gather_object=gather_pipeline),
               params_manager=NS(global_params_declarations=lambda **kwargs: local,
                                 global_params_final_handle=seal))
    if reuse_placement:
        cache.registration_deployment_group = cache.tp_group
        def register(**kwargs):
            assert kwargs == dict(rank=0, coverage=stage0 + stage1)
            events.append("register")
        cache.params_manager.register_local_global_params_management = register
    SharedKVAndWeightManager.seal_model_pools(cache)
    assert events == ["tp-cp", "pp", "native-seal"] + (["register"] if reuse_placement else [])


def test_deployment_collective_includes_other_attention_dp_after_local_seal():
    from omni_flow.compute_flow.llm.shared_kv_and_weight import SharedKVAndWeightManager
    local = {"kv_cache": "dp0"}
    other = {"kv_cache": "dp1"}
    events = []
    def register(**kwargs):
        assert kwargs == dict(rank=0, coverage=[local, other])
        events.append("register")
    cache = NS(tp_rank=0, tp_size=1, tp_group=NS(world_size=1),
        registration_deployment_group=NS(world_size=2, all_gather_object=lambda value: [value, other]),
        params_manager=NS(global_params_declarations=lambda **kwargs: local,
            global_params_final_handle=lambda **kwargs: events.append("seal"),
            register_local_global_params_management=register))
    SharedKVAndWeightManager.seal_model_pools(cache)
    assert events == ["seal", "register"]


def test_explicit_management_registers_all_resources_before_any_freeze(monkeypatch):
    import json
    import threading
    from omni_flow.data_flow.client.model_resources import ModelPoolResources
    events = []
    def compile_deployment(members, masters, machines, master):
        assert json.loads(masters) == [[0, 'left'], [1, 'right']]
        assert machines == 2 and master == 'left'
        events.append('compile')
        return members
    monkeypatch.setitem(sys.modules, 'omni_flow_data_flow_v2_native',
                        NS(assemble_model_deployment=compile_deployment))
    def resource(name):
        return NS(register_management=lambda **kwargs: (
            events.append('register-' + name) or json.dumps({'deployment_id': name})),
            freeze_management=lambda **kwargs: events.append('freeze-' + name))
    manager = ModelPoolResources()
    manager._model_lock = threading.RLock()
    manager._models = {'target': resource('target'), 'auxiliary': resource('auxiliary')}
    receipts = manager.register_global_params_management(
        coverage=[{'target': {}, 'auxiliary': {}}], masters=[(0, 'left'), (1, 'right')],
        expected_machines=2, master_endpoint='left')
    assert set(receipts) == {'target', 'auxiliary'}
    assert events == ['compile', 'compile', 'register-target', 'register-auxiliary',
                      'freeze-target', 'freeze-auxiliary']
