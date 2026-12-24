"""Thin adapter contracts; physical lifecycle is tested by Rust daemon tests."""
from omni_flow.compute_flow.utils.kv_resource_projection import KvResourceProjection
import json
import pytest
from types import SimpleNamespace

from omni_flow.data_flow.client.protocol.sequence import PrepareRequest, PublishRequest
from omni_flow.data_flow.client.allocation import PageAllocationIntent
from omni_flow.data_flow.client.sequence import DataFlowV2Sequence


def test_missing_compute_projection_rejects_discovery_before_mm_io():
    calls = []
    manager = SimpleNamespace(discover_model=lambda *args: calls.append(args))
    provider = DataFlowV2Sequence(manager, {})
    with pytest.raises(ValueError, match='explicit compute resource projection'):
        next(provider._ensure_kv_steps())
    assert calls == []


def test_projection_rejects_partially_declared_replica_inventory():
    for declaration in (None, {}, {'participants': (0,)}, {'participants': [False]}):
        manifests = [dict(rank=0, replica={'participants': [0]}), dict(rank=0, replica=declaration)]
        with pytest.raises(ValueError, match='replica'):
            KvResourceProjection.replica_memberships(manifests)


def test_activation_checkpoint_declaration_requires_original_serving_identity():
    with pytest.raises(ValueError, match='serving request and epoch'):
        PrepareRequest(session_id='s', request_id='r', serving_checkpoint=True)
    with pytest.raises(TypeError, match='boolean'):
        PrepareRequest(session_id='s', request_id='r', serving_checkpoint=1)
    request = PrepareRequest(session_id='s', request_id='r', serving_request=1,
                             serving_epoch=2, serving_checkpoint=True)
    # A KV-only provider must reject before any allocation or other native IO.
    from dataclasses import replace
    provider = object.__new__(DataFlowV2Sequence)
    provider._resource_projection = KvResourceProjection
    with pytest.raises(NotImplementedError, match='history-backed'):
        next(provider._prepare_steps(replace(request, history=False, input_ids=(1,))))


# These doubles isolate Python schema/selection callbacks. They deliberately
# have no sync/finish operation. Native lifetime/fence tests are in
# sequence/provider_state.rs, sequence/cleanup.rs and native_python suites.
@pytest.fixture
def mapping_retention(monkeypatch):
    original = DataFlowV2Sequence.__init__
    class MappingRetention:
        def __init__(self):
            self.handles, self.futures, self.clips = {}, {}, {}
        def remember(self, key, handle): self.handles.setdefault(key, []).append(handle)
        def track(self, key, receipt): self.futures.setdefault(key, []).append(receipt)
        def owns(self, key, handle): return any(value is handle for value in self.handles.get(key, ()))
        def clip(self, key): return self.clips.get(key)
        def set_clip(self, key, value): self.clips[key] = value
        def handles_snapshot(self): return self.handles
        def futures_snapshot(self): return self.futures
        def clips_snapshot(self): return self.clips
    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self._state = MappingRetention()
    monkeypatch.setattr(DataFlowV2Sequence, "__init__", initialize)


class NativeClient(SimpleNamespace):
    def activate_session(self, request, session, service_id):
        if hasattr(self, "activations"):
            self.activations.append((request, session))
        return '{"primary":true}'



@pytest.mark.parametrize("separate_stages", [False, True])
def test_kv_sequence_groups_components_by_layer_coverage(separate_stages):
    def manifest(rank, layer):
        return dict(rank=rank, resource=dict(name="kv_cache", layout_coverage=dict(
            declarations=[dict(canonical_component_layouts={layer: "layout"})])),
            components=[dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), component="kv", pool=f"gpu{rank}", layout=dict(
                tensor=dict(page_size=64)))])
    manifests = [manifest(0, "layer0"), manifest(1, "layer1" if separate_stages else "layer0")]
    async def discover_model(name):
        return manifests
    manager = SimpleNamespace(parameter_name=lambda name: "resource:" + name, discover_model_async=discover_model)
    provider = DataFlowV2Sequence(manager, {}, resource_projection=KvResourceProjection)
    import asyncio
    from omni_flow.utils.native_runtime.calls import run_async
    asyncio.run(run_async(provider._ensure_kv_steps(), provider.native_bridge))
    kv = provider.config["kv"]
    assert "publication_groups" not in kv






@pytest.mark.asyncio
async def test_request_future_tracking_keeps_native_errors_until_observed():
    provider = DataFlowV2Sequence(None, {}, resource_projection=KvResourceProjection)
    failed = provider._native_publications.publish_kv("r", "s", None, (), (), (), False)
    key = ("r", "s")
    for _ in range(321):
        provider._track_future(key, failed)
    assert len(provider._futures[key]) == 321
    assert provider._session_errors == {}
    with pytest.raises(ExceptionGroup) as caught:
        await provider.sync_async("s")
    assert len(caught.value.exceptions) == 321
    assert all(isinstance(error, (TypeError, ValueError)) for error in caught.value.exceptions)


@pytest.mark.usefixtures("mapping_retention")



@pytest.mark.asyncio
async def test_closed_request_is_never_recreated_by_prepare_or_hold():
    def closed(*args):
        raise RuntimeError("request is closed")

    manager = SimpleNamespace(parameter_name=lambda name: "resource:" + name, _native_client=NativeClient(), resolve_request=closed,
                              begin_request=lambda *args: pytest.fail("implicit request resurrection"))
    provider = DataFlowV2Sequence(manager, dict(kv=dict(resource="kv", components=[]), kv_page_size=2), resource_projection=KvResourceProjection)
    for request in (
        PrepareRequest("session", "request", history=False, input_ids=(1,)),
        PrepareRequest("session", "request", purpose="diffusion", history=False,
                       extend_len=2, allocation_intent=PageAllocationIntent((), None, 1)),
    ):
        with pytest.raises(RuntimeError, match="request is closed"):
            await provider.prepare_async(request)
    # Native hold rejection is tested against the real named-request registry
    # in test_sequence_preload_hold, not this prepare adapter double.


# Prefix callback/allocation contracts use the real native MM fixture in
# native_python/test_native_prefix_prepare.py. Python fake leases no longer
# represent the native continuation ownership contract.


def test_host_service_uses_shared_graph_identity_and_explicit_pp_group():
    activations = []
    def manager(local_request):
        return SimpleNamespace(resolve_request=lambda *args: local_request,
                               _native_client=SimpleNamespace(
                                   hold_session=lambda **kwargs: None,
                                   activate_session=lambda *args: activations.append(args)))
    providers = [DataFlowV2Sequence(manager(7), {"host_service_group": "model-pp"}, resource_projection=KvResourceProjection),
                 DataFlowV2Sequence(manager(91), {"host_service_group": "model-pp"}, resource_projection=KvResourceProjection)]
    request = PrepareRequest(session_id="s", request_id="graph-1", purpose="generate", history=False, kv=False, input_ids=(1,))
    for provider, role, local_request in zip(providers, ["stage0", "stage1"], [7, 91]):
        provider._host_role = role  # Service identity test: registered startup role.
        provider.manager._native_client.activate_session(local_request, request.session_id, provider._service_id(request))
        assert "host_service_group" not in provider.config, "Python routing option must not leak into native sequence schema"
    assert activations[0][:2] == (7, "s")
    assert activations[1][:2] == (91, "s")
    assert activations[0][2] == activations[1][2]
    next_request = PrepareRequest(session_id="s", request_id="graph-2", purpose="generate", history=False, kv=False, input_ids=(1,))
    providers[1].manager._native_client.activate_session(92, next_request.session_id, providers[1]._service_id(next_request))
    assert activations[2][2] != activations[0][2], "a new graph run must create a new service instance"




    # Retrying retained native handles is covered in provider_state.rs.


# Publication cancellation and failed native fences are covered by
# sequence_provider_state Rust tests with typed native receipts.
@pytest.mark.parametrize("ranks", [(0, 1), (2, 7)])
@pytest.mark.parametrize("reverse", [False, True])
def test_kv_capabilities_preserve_declared_ranks_not_resource_hash_order(ranks, reverse):
    manifests = [dict(rank=rank, resource=dict(name=name, layout_coverage=dict(
        declarations=[dict(canonical_component_layouts={"layer": "layout"})])),
        components=[dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), component="kv", pool=f"gpu-for-rank-{rank}",
                         layout=dict(tensor=dict(page_size=64)))])
        for rank, name in zip(ranks, ("model-resource-zzz", "model-resource-aaa"))]
    if reverse:
        manifests.reverse()
    config, page_size, participants = KvResourceProjection.kv_config_from_manifests(manifests)
    assert page_size == 64
    assert participants == [dict(rank=rank, component=0) for rank in ranks]
    assert [(c["rank"]["rank"], c["pool"]) for c in config["components"]] == [
        (rank, f"gpu-for-rank-{rank}") for rank in ranks]
    with pytest.raises(ValueError, match="unambiguous worker binding"):
        KvResourceProjection.kv_config_from_manifests([manifests[0], manifests[0]])






def test_explicit_replica_selection_never_allocates_other_replica_pools():
    manifests = [dict(rank=rank, replica=dict(participants=members),
        resource=dict(name="shared", layout_coverage=dict(declarations=[dict(canonical_component_layouts={"k": "layout"})])),
        components=[dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), component="k", pool=f"group-{group}-rank-{rank}", layout=dict(tensor=dict(page_size=4)))])
        for group,members in enumerate(([2,0], [3,1])) for rank in (1,0)]
    selected = KvResourceProjection.select_replica_manifests(manifests, [3,1])
    config, _, _ = KvResourceProjection.kv_config_from_manifests(selected)
    assert [component["pool"] for component in config["components"]] == ["group-1-rank-0", "group-1-rank-1"]
    for members in ([1,3], [7], [3,3], []):
        with pytest.raises(ValueError):
            KvResourceProjection.select_replica_manifests(manifests, members)
    with pytest.raises(ValueError, match="ambiguous"):
        KvResourceProjection.select_replica_manifests(manifests + [selected[0]], [3,1])


def test_request_replica_config_isolated_and_geometry_strict():
    manifests = [dict(rank=rank, replica=dict(participants=members),
        resource=dict(name="shared", layout_coverage=dict(declarations=[dict(canonical_component_layouts={"k": "layout"})])),
        components=[dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), component="k", pool=f"group-{group}-rank-{rank}", layout=dict(tensor=dict(page_size=4)))])
        for group, members in enumerate(([2, 0], [3, 1])) for rank in (1, 0)]
    provider = object.__new__(DataFlowV2Sequence)
    provider._resource_projection = KvResourceProjection
    provider._kv_replica_manifests = tuple(manifests)
    base, _, ranks = KvResourceProjection.kv_config_from_manifests(KvResourceProjection.select_replica_manifests(manifests, [2, 0]))
    provider.config = dict(kv=base, kv_page_size=4, participants=ranks, mode="autoregressive")
    left = provider._request_kv_config((2, 0))
    right = provider._request_kv_config((3, 1))
    assert [item["pool"] for item in left["kv"]["components"]] == ["group-0-rank-0", "group-0-rank-1"]
    assert [item["pool"] for item in right["kv"]["components"]] == ["group-1-rank-0", "group-1-rank-1"]
    assert provider.config["kv"] is base
    assert left["kv"] is not right["kv"]
    assert 'same_slots' not in base
    with pytest.raises(TypeError):
        provider._request_kv_config((3, 1), same_slots=True)
    assert provider.config["kv"] is base
    with pytest.raises(ValueError, match="explicit request selection"):
        provider._request_kv_config(None)
    manifests[0]["components"][0]["layout"]["tensor"]["page_size"] = 8
    manifests[1]["components"][0]["layout"]["tensor"]["page_size"] = 8
    with pytest.raises(ValueError, match="canonical token page"):
        provider._request_kv_config((2, 0))


@pytest.mark.parametrize('rank', [True, False, '0', 0.0, -1, 2**32, None])
def test_kv_manifest_rejects_coerced_or_out_of_range_worker_identity(rank):
    manifest = dict(rank=rank,
        resource=dict(name='kv', layout_coverage=dict(declarations=[
            dict(canonical_component_layouts={'k': 'layout'})])),
        components=[dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), component='k', pool='pool', layout=dict(tensor=dict(page_size=4)))])
    with pytest.raises(ValueError, match='worker rank'):
        KvResourceProjection.kv_config_from_manifests([manifest])


def test_kv_manifest_requires_nonempty_worker_set():
    with pytest.raises(ValueError, match='nonempty'):
        KvResourceProjection.kv_config_from_manifests([])


def test_prepare_replica_membership_is_explicit_immutable_u32_tuple():
    from omni_flow.data_flow.client.protocol.sequence import PrepareRequest
    assert PrepareRequest("s", "r", kv_replica_participants=(4, 2)).kv_replica_participants == (4, 2)
    for members in ([], (), (1, 1), (True,), (-1,), (2**32,), [1, 2]):
        with pytest.raises(ValueError, match="ordered tuple"):
            PrepareRequest("s", "r", kv_replica_participants=members)
    with pytest.raises(ValueError, match="requires KV"):
        PrepareRequest("s", "r", kv=False, kv_replica_participants=(1,))


def test_request_cannot_override_registered_slot_ownership():
    for value in (False, True, None):
        with pytest.raises(TypeError):
            PrepareRequest('s', 'r', kv_same_slots=value)


def _pipeline_manifests():
    stages = [[8, 2], [9, 3]]
    manifests = []
    for stage, members in enumerate(stages):
        key = f"layer-{stage}"
        declarations = [dict(rank=rank, component_layouts={key: f"shard-{rank}"},
                             canonical_component_layouts={key: "full"}) for rank in range(2)]
        for local_rank in range(2):
            manifests.append(dict(rank=stage*2+local_rank, replica=dict(participants=[8,2,9,3]),
                pipeline=dict(stage=stage, stages=stages),
                resource=dict(name=f"stage-{stage}", component_layouts=declarations[local_rank]["component_layouts"],
                              layout_coverage=dict(declarations=declarations)),
                components=[dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), component=key, pool=f"stage-{stage}-rank-{local_rank}",
                                 layout=dict(tensor=dict(page_size=4)))]))
    return manifests


def test_pipeline_replica_requires_all_stages_and_preserves_global_rank():
    manifests = _pipeline_manifests()
    selected = KvResourceProjection.select_replica_manifests(list(reversed(manifests)), [8,2,9,3])
    config, size, ranks = KvResourceProjection.kv_config_from_manifests(selected)
    assert size == 4
    assert [rank['rank'] for rank in ranks] == [0,1,2,3]
    assert "publication_groups" not in config
    with pytest.raises(ValueError, match='incomplete'):
        KvResourceProjection.kv_config_from_manifests(manifests[:2])


@pytest.mark.parametrize('corruption', ['stage', 'members', 'coverage', 'duplicate', 'overlap'])
def test_pipeline_replica_rejects_contradictory_stage_declarations(corruption):
    import copy
    manifests = copy.deepcopy(_pipeline_manifests())
    row = manifests[-1]
    if corruption == 'stage':
        row['pipeline']['stage'] = 0
    elif corruption == 'members':
        row['pipeline']['stages'][1][1] = 8
    elif corruption == 'coverage':
        row['resource']['layout_coverage']['declarations'].pop()
    elif corruption == 'duplicate':
        row['rank'] = 0
    else:
        for declaration in row['resource']['layout_coverage']['declarations']:
            declaration['canonical_component_layouts'] = {'layer-0': 'full'}
    with pytest.raises(ValueError):
        KvResourceProjection.kv_config_from_manifests(manifests)


@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("other_dp", [1, None, -1, True, "0", 2**32])
def test_selected_replica_rejects_mixed_or_invalid_dp_ownership(pipeline, other_dp):
    manifests = _pipeline_manifests()
    members = [8, 2, 9, 3]
    if not pipeline:
        manifests = manifests[:2]
        members = [8, 2]
        for manifest in manifests:
            manifest.pop("pipeline")
            manifest["replica"] = dict(participants=members)
    for manifest in manifests:
        manifest["data_parallel_rank"] = 0
    selected = KvResourceProjection.select_replica_manifests(manifests, members)
    KvResourceProjection.kv_config_from_manifests(selected)
    manifests[-1]["data_parallel_rank"] = other_dp
    # Both public projections must reject before producing allocation/writer
    # components, even with a complete and otherwise consistent rank roster.
    with pytest.raises(ValueError, match="data parallel"):
        KvResourceProjection.select_replica_manifests(manifests, members)
    with pytest.raises(ValueError, match="data parallel"):
        KvResourceProjection.kv_config_from_manifests(manifests)



def test_native_prepare_io_binding_rejects_removed_history_request():
    provider = DataFlowV2Sequence(SimpleNamespace(), {'kv_page_size': 1})
    request = PrepareRequest('s', 'r', purpose='cursor', kv=False, history_binding='secondary')
    assert provider.native_prepare_io_binding(request) is None


@pytest.mark.parametrize("device", [0, 1])
def test_publication_roster_matches_owner_physical_visibility(device):
    from omni_flow.data_flow.client.model_resources import ModelPoolResources

    manifests = [dict(rank=0, resource=dict(name=f"resource-{ordinal}"),
        components=[dict(device=ordinal, component="kv", pool=f"pool-{ordinal}",
            resource_group=dict(group_id="full", kind="token_pages", same_slots=False),
            layout=dict(tensor=dict(page_size=64)))]) for ordinal in (0, 1)]

    class Manager(ModelPoolResources):
        _mm_ordinals = {0: device}
        model_manifests = {}

        def discover_model(self, name, *, visible_only=True):
            return self._discovered_model(name, {"models": manifests}, visible_only=visible_only)

    provider = object.__new__(DataFlowV2Sequence)
    provider.manager = Manager()
    provider._resource_projection = KvResourceProjection
    configs = provider._publication_kv_configs(("kv_cache",))
    assert len(configs) == 1
    assert [(item["pool"], item["rank"]) for item in configs[0]["components"]] == [
        (f"pool-{device}", {"rank": 0, "component": 0})]
    # The physical scope does not weaken duplicate-rank validation.
    with pytest.raises(ValueError, match="unambiguous worker binding"):
        KvResourceProjection.kv_config_from_manifests(manifests)
