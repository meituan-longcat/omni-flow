"""Framework mapping shape; native model tests verify actual pool bytes."""
from omni_flow.compute_flow.utils.kv_resource_projection import KvResourceProjection
import json
from threading import RLock
from types import SimpleNamespace

import torch
import pytest

from omni_flow.data_flow.client import manager as module


@pytest.mark.parametrize("binding", ["subclass", "inherited", "instance"])
def test_native_cancel_service_preserves_async_business_override(binding):
    class Custom(module.NativeDataFlowManager):
        async def cancel_resource_waiters_async(self, req_id=None, session_id=None, **kwargs):
            return "business cancellation"

    class Inherited(Custom):
        pass

    cls = {"subclass": Custom, "inherited": Inherited,
           "instance": module.NativeDataFlowManager}[binding]
    manager = cls.__new__(cls)
    manager._native_client = SimpleNamespace(export_native_service=lambda: "native service")
    if binding == "instance":
        manager.cancel_resource_waiters_async = Custom.cancel_resource_waiters_async.__get__(manager)
    assert manager.native_control_service() is None


def test_default_cancel_service_retains_native_owner():
    manager = module.NativeDataFlowManager.__new__(module.NativeDataFlowManager)
    manager._native_client = SimpleNamespace(export_native_service=lambda: "native service")
    assert manager.native_control_service() == "native service"


def test_cpu_role_never_maps_inherited_cuda_visibility(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_NODE_NUM_ACCELERATORS", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert module._role_visible_cuda_devices([0]) == []


def test_gpu_role_uses_its_actual_cuda_visibility(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_NODE_NUM_ACCELERATORS", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert module._role_visible_cuda_devices([0, 1]) == [1]


def test_npu_role_uses_ascend_visibility_and_maps_npu_pools(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_NODE_NUM_ACCELERATORS", "1")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "5")
    assert module._role_visible_accelerator_devices([3, 5], "NPU") == [5]
    config = {
        "accelerator_kind": "NPU",
        "visible_devices": [3, 5],
        "devices": {
            "cpu": {"tmp": "cpu-tmp", "weight": "cpu-weight"},
            "npu:0": {"tmp": "npu-3-tmp", "weight": "npu-3-weight"},
            "npu:1": {"tmp": "npu-5-tmp", "weight": "npu-5-weight"},
        },
    }
    pools, ordinals = module._role_resource_pools(config)
    assert set(pools.keys()) == {"cpu", "npu:0"}
    assert pools["npu:0"]["weight"] == "npu-5-weight"
    assert ordinals == {0: 1}


def test_device_helper_accepts_cpu_cuda_and_npu_specs():
    from omni_flow.data_flow.client.resources import _device, _device_kind_and_ordinal

    assert _device("cpu") == "cpu"
    assert _device("cuda:2") == "cuda:2"
    assert _device("npu:3") == "npu:3"
    assert _device_kind_and_ordinal("npu:4") == ("npu", 4)
    with pytest.raises(ValueError, match="NPU"):
        _device("npu:bad")


@pytest.fixture
def native_cleanup_manager():
    import os
    from pathlib import Path
    import omni_flow_data_flow_v2_native as native
    from omni_flow.data_flow.tests.native_python import test_native_client as harness
    from omni_flow.data_flow.client.resources import DataFlowV2Resources
    daemon = os.environ.get("OMNI_FLOW_V2_TEST_DAEMON")
    assert daemon and Path(daemon).is_file(), "real native cleanup requires the frozen daemon"
    harness.native, harness.daemon_binary = native, Path(daemon)
    def configure(config):
        config["pools"].append(dict(name="cleanup-tmp", slots=16, page_bytes=32,
                                    storage=dict(medium="host")))
        config.setdefault("pool_domains", {})["cleanup-tmp"] = "tmp"
    with harness.fixture(configure=configure) as (client, _):
        resources = DataFlowV2Resources(client, {"cpu": {"weight": "cpu", "tmp": "cleanup-tmp"}},
                                       model="cleanup", revision="v1")
        manager = module.NativeDataFlowManager.__new__(module.NativeDataFlowManager)
        manager.__dict__.update(vars(resources))
        manager._native_client = client
        manager._resource_request_resolver = manager.resolve_request
        manager._sequence_cleanup = native.NativeSequenceCleanup()
        manager._request_cleanup = native.NativeRequestCleanup(resources._resources, manager._sequence_cleanup)
        manager._fixture_client_closed = False
        yield manager
        if not manager._fixture_client_closed:
            resources.close_resources()


def test_idle_release_joins_all_native_providers_and_keeps_request(native_cleanup_manager):
    from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
    manager = native_cleanup_manager
    request = manager.begin_request("request", "session")
    providers = [DataFlowV2Sequence(manager, {}) for _ in range(2)]
    for provider in providers:
        manager._sequence_cleanup.register(provider._state, provider._native_publications)
        manager._sequence_cleanup.register(provider._state, provider._native_publications)
    manager.prepare_request_release("request", "session")
    assert manager.resolve_request("request", "session") == request
    assert manager.finish_request("request", "session")["released"]


def test_idle_release_attempts_other_native_providers_after_failure(native_cleanup_manager):
    from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
    manager = native_cleanup_manager
    manager.begin_request("request", "session")
    providers = [DataFlowV2Sequence(manager, {}) for _ in range(2)]
    for provider in providers:
        future = provider._native_publications.publish_kv("request", "session", None, (), (), (), False)
        provider._track_future(("request", "session"), future)
        manager._sequence_cleanup.register(provider._state, provider._native_publications)
    with pytest.raises(ExceptionGroup) as caught:
        manager.prepare_request_release("request", "session")
    assert len(caught.value.exceptions) == 2
    assert all(isinstance(error, (TypeError, ValueError)) for error in caught.value.exceptions)
    assert all(not provider._futures for provider in providers)
    assert manager.finish_request("request", "session", cancel=True)["released"]


def test_explicit_model_retirement_retries_without_losing_handles_and_stop_is_not_unload():
    calls = []
    results = iter([False, True])
    manager = module.NativeDataFlowManager.__new__(module.NativeDataFlowManager)
    manager._model_lock = RLock()
    manager._history_cursor_providers = {}
    manager._sequence_resource_projection = KvResourceProjection
    manager._model_lock = RLock()
    handle = SimpleNamespace(retire=lambda: calls.append("mapping-retire"))
    model = SimpleNamespace(retire=lambda: next(results), close=lambda: calls.append("scope-close"))
    manager._model_tensors = {"kv": [handle]}
    manager._models = {"kv": model}
    manager.model_manifests = {"kv": []}
    manager._restored_model_manifests = {("kv", None): []}
    assert not manager.free_global_params("kv", ())
    assert manager._models["kv"] is model and calls == ["mapping-retire"]
    assert manager.free_global_params("kv", ())
    assert not manager._models and not manager._restored_model_manifests
    assert calls == ["mapping-retire", "mapping-retire", "scope-close"]
    # Composite manager shutdown is exercised with real native owners in
    # native_python/test_native_manager_close.py; fake mapping callbacks cannot
    # establish a physical close receipt.


def test_stage_snapshot_preserves_original_live_request_and_grant(native_cleanup_manager):
    import asyncio
    import gc
    manager = native_cleanup_manager
    request = manager.begin_request("diagnostic", "session")
    tensor = asyncio.run(manager.create_output_async("held", "diagnostic", (8,), torch.int32,
                                                    "cpu", session_id="session"))
    tensor.fill_(23)
    try:
        for _ in range(2):
            snapshot = manager.native_stage_diagnostics()
            assert snapshot is None or snapshot["enabled"] is True
            assert manager._native_client.cleanup_request_id("diagnostic", "session") == request
            assert tensor.tolist() == [23] * 8
            with pytest.raises(RuntimeError, match="live views"):
                asyncio.run(manager.finish_request_async("diagnostic", "session"))
    finally:
        del tensor
        gc.collect()
        asyncio.run(manager.finish_request_async("diagnostic", "session", cancel=True))


@pytest.mark.parametrize("failure", ["prepare", "tmp", None])
def test_request_cleanup_preserves_native_receipts_until_local_cleanup_succeeds(failure, native_cleanup_manager):
    import asyncio
    import gc
    from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
    manager = native_cleanup_manager
    request = manager.begin_request("req", "session")
    tensor = asyncio.run(manager.create_output_async("held", "req", (8,), torch.int32,
                                                    "cpu", session_id="session"))
    tensor.fill_(17)
    if failure == "prepare":
        provider = DataFlowV2Sequence(manager, {})
        future = provider._native_publications.publish_kv("req", "session", None, (), (), (), False)
        provider._track_future(("req", "session"), future)
        manager._sequence_cleanup.register(provider._state, provider._native_publications)
    if failure is None:
        del tensor
        gc.collect()
        assert asyncio.run(manager.finish_request_async("req", "session"))["released"]
    else:
        # An actual live native view blocks Tmp cleanup, independently of any
        # failed publication; replacing Python hooks would bypass this fence.
        with pytest.raises(Exception) as caught:
            asyncio.run(manager.finish_request_async("req", "session"))
        assert "live views" in str(caught.value)
        assert manager._native_client.cleanup_request_id("req", "session") == request
        del tensor
        gc.collect()
        assert asyncio.run(manager.finish_request_async("req", "session", cancel=True))["released"]
    assert manager._native_client.cleanup_request_id("req", "session") is None


def test_request_cleanup_preserves_publication_and_tmp_errors(native_cleanup_manager):
    import asyncio
    import gc
    from omni_flow.data_flow.client.errors import RequestCleanupError
    from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
    manager = native_cleanup_manager
    request = manager.begin_request("req", "session")
    provider = DataFlowV2Sequence(manager, {})
    future = provider._native_publications.publish_kv("req", "session", None, (), (), (), False)
    provider._track_future(("req", "session"), future)
    manager._sequence_cleanup.register(provider._state, provider._native_publications)
    tensor = asyncio.run(manager.create_output_async("held", "req", (8,), torch.int32,
                                                    "cpu", session_id="session"))
    with pytest.raises(RequestCleanupError) as caught:
        asyncio.run(manager.finish_request_async("req", "session"))
    assert len(caught.value.errors) == 2
    assert isinstance(caught.value.errors[0], (TypeError, ValueError))
    assert "lease" in str(caught.value.errors[0])
    assert "live views" in str(caught.value.errors[1])
    assert manager._native_client.cleanup_request_id("req", "session") == request
    del tensor
    gc.collect()
    assert asyncio.run(manager.finish_request_async("req", "session", cancel=True))["released"]
    assert manager._native_client.cleanup_request_id("req", "session") is None


@pytest.mark.parametrize("hook", ["prepare_request_release", "prepare_request_release_async",
                                 "release_tmp_cache", "release_tmp_cache_async",
                                 "finish_request", "finish_request_async"])
def test_python_cleanup_override_is_rejected_before_original_request_retirement(hook, native_cleanup_manager):
    import asyncio
    manager = native_cleanup_manager
    request = manager.begin_request("req", "session")
    called = []
    manager.__dict__[hook] = lambda *a, **kw: called.append(hook)
    try:
        with pytest.raises(TypeError, match="native Rust lifecycle binding"):
            asyncio.run(module.NativeDataFlowManager.finish_request_async(manager, "req", "session"))
        assert called == []
        assert manager._native_client.cleanup_request_id("req", "session") == request
    finally:
        del manager.__dict__[hook]
    assert asyncio.run(manager.finish_request_async("req", "session", cancel=True))["released"]


def test_pd_device_replicas_vote_and_retire_one_logical_capacity_group():
    calls = []
    manager = module.NativeDataFlowManager.__new__(module.NativeDataFlowManager)
    manager._model_lock = RLock()
    manager._history_cursor_providers = {}
    manager._sequence_resource_projection = KvResourceProjection
    manager.model = "deepseek"
    manager.revision = "revision"
    manager.config = {"global_resources": {}, "tiers": []}
    manager._capacity_request = 11
    manager._mm_ordinals = {0: 0, 1: 1}
    manager._equivalents = {}
    manager._tp_size = 1
    manager._model_lock = RLock()
    manager._models = {}
    manager._native_client = SimpleNamespace(
        negotiate_capacity=lambda *args: calls.append(("vote", args)) or '{"finalized":true}',
        model_pools=lambda description: calls.append(("register", json.loads(description))) or object(),
    )

    for device, member in (("cuda:0", "prefill"), ("cuda:1", "decode")):
        assert manager.sync_global_params_page_count(
            name="kv_cache", page_size=64, device=device,
            proposed_page_count=100, expected_member_count=2, member_id=member,
        ) == {"finalized": True}
    manager._model_pools("kv_cache")

    group = json.dumps(["deepseek", "revision", "kv_cache"], separators=(",", ":"))
    assert [entry[1][1] for entry in calls if entry[0] == "vote"] == [group, group]
    assert [entry[1]["capacity_groups"] for entry in calls if entry[0] == "register"] == [[group]]


def test_model_owned_kv_resources_do_not_share_capacity_quorum():
    manager = module.NativeDataFlowManager.__new__(module.NativeDataFlowManager)
    manager._model_lock = RLock()
    manager._history_cursor_providers = {}
    manager._sequence_resource_projection = KvResourceProjection
    manager.model = "qwen3_omni"
    manager.revision = "revision"
    manager._equivalents = {"kv_cache": "thinker_kv_cache"}
    thinker = manager._capacity_group("kv_cache")
    manager._equivalents = {"kv_cache": "talker_kv_cache"}
    assert thinker != manager._capacity_group("kv_cache")


def test_named_model_views_use_one_native_batch_without_fake_reshape(monkeypatch):
    calls = []
    tensors = [torch.empty((12, 1, 2, 3)) for _ in range(4)]
    handles = [SimpleNamespace(component=json.dumps([kind, layer]), page_count=5, tensor=tensor)
               for (kind, layer), tensor in zip(
                   [("k", "0"), ("k", "1"), ("v", "0"), ("v", "1")], tensors)]

    class Pools:
        def add_named_components(self, config_json):
            calls.append(json.loads(config_json))
            return handles

        def add_component(self, config_json):
            raise AssertionError("multi-component registration must be a native batch")

    manager = module.NativeDataFlowManager.__new__(module.NativeDataFlowManager)
    manager._model_lock = RLock()
    manager._history_cursor_providers = {}
    manager._sequence_resource_projection = KvResourceProjection
    manager._model_lock = RLock()
    manager._model_tensors = {}
    manager._restored_model_manifests = {}
    manager._mm_ordinals = {}
    manager._canonical_slice_names_list = [["0", "1"]]
    manager._model_pools = lambda name: Pools()
    monkeypatch.setattr(__import__("omni_flow.data_flow.client.model_resources", fromlist=["_tensor"]), "_tensor", lambda handle: handle.tensor)
    views, pages = manager.alloc_global_param_views("kv_cache",
        sub_names_list=[["k", "v"], [0, 1]], page_count=5, page_size=2,
        mid_shape=(1,), slice_names_list=[[0, 1]], post_shape=(3,),
        dtype=torch.float32, device="cpu", first_n_token_for_dummy_output=2,
        resource_group=dict(group_id="full", kind="token_pages", same_slots=True))
    assert pages == 5
    assert list(views) == [("k", "0"), ("k", "1"), ("v", "0"), ("v", "1")]
    assert all(actual is expected for actual, expected in zip(views.values(), tensors))
    assert manager._model_tensors["kv_cache"] == handles
    assert len(calls) == 1
    assert calls[0]["layout"]["sub_axes"] == [["k", "v"], ["0", "1"]]
    assert calls[0]["canonical_layout"]["slice_axes"] == [["0", "1"]]


def test_named_parameter_tiers_override_alias_and_preserve_disabled_policy():
    manager = object.__new__(module.NativeDataFlowManager)
    manager.model = "fixture"
    manager._equivalents = {"history_info": "conversation", "kv_cache": "attention"}
    host = [{"storage": {"medium": "host"}, "ratio": 2}]
    file = [{"storage": {"medium": "file", "directory": "/tmp/tier", "volume": "test", "durability": "sync_data"}, "ratio": 8}]
    manager.config = {"global_param_tiers": {"history_info": file, "attention": []}}
    assert manager._parameter_tiers("fixture:conversation", host) == file
    assert manager._parameter_tiers("fixture:attention", host) == []
    assert manager._parameter_tiers("fixture:other", host) == host
    manager.config["global_param_tiers"]["conversation"] = []
    assert manager._parameter_tiers("fixture:conversation", host) == []


def test_request_cleanup_waits_for_real_native_release(monkeypatch, native_cleanup_manager):
    import time
    manager = native_cleanup_manager
    manager.begin_request("request", "session")
    with monkeypatch.context() as patch:
        patch.setattr(time, "sleep", lambda _: pytest.fail("Python release polling"))
        assert manager.finish_request("request", "session")["released"]
    assert manager._native_client.cleanup_request_id("request", "session") is None


def test_cancel_transport_failure_is_not_acknowledged(native_cleanup_manager):
    manager = native_cleanup_manager
    manager.begin_request("request", "session")
    manager.close_resources()
    manager._native_client.close()
    manager._fixture_client_closed = True  # resources were explicitly closed above
    with pytest.raises(RuntimeError):
        manager.finish_request("request", "session", cancel=True)


@pytest.mark.parametrize("reserved", [0, 1, 3])
def test_model_capacity_distinguishes_usable_pages_from_physical_indices(reserved):
    manager = module.NativeDataFlowManager.__new__(module.NativeDataFlowManager)
    result = dict(models=[dict(components=[dict(slots=5 + reserved,
        resource_group=dict(group_id="full", kind="token_pages"),
        layout=dict(tensor=dict(page_size=64, dummy_prefix_rows=reserved * 64)))])])
    manager._native_client = SimpleNamespace(call_json=lambda payload: json.dumps(result))
    manager.parameter_name = lambda name: "model:" + name
    manager.revision = "r"
    manager._discovered_model = lambda name, result, visible_only: result["models"]
    assert manager.get_page_count("kv_cache") == 5
    assert manager.get_page_count("kv_cache", include_reserved=True) == 5 + reserved


def test_component_checkpoints_join_deployment_resource_capacity(monkeypatch):
    """Different weight locations must still negotiate the declared shared pool."""
    import os
    from pathlib import Path
    from concurrent.futures import ThreadPoolExecutor
    import omni_flow_data_flow_v2_native as native
    from omni_flow.data_flow.tests.native_python import test_native_client as harness

    harness.native = native
    harness.daemon_binary = Path(os.environ["OMNI_FLOW_V2_TEST_DAEMON"])
    with harness.fixture() as (_, service):
        config = dict(socket=service["socket"], model="shared-resource", revision="deployment-v1",
                      devices={"cpu": {"weight": "cpu", "tmp": "cpu"}})
        monkeypatch.setenv("OMNI_FLOW_V2_CLIENT_CONFIG_JSON", json.dumps(config))
        managers = [module.NativeDataFlowManager(model=path, revision=revision)
                    for path, revision in (("/weights/component-a", "weights-a"),
                                           ("/weights/component-b", "weights-b"))]
        try:
            assert all(manager.model == "shared-resource" and manager.revision == "deployment-v1"
                       for manager in managers)
            with ThreadPoolExecutor(max_workers=2) as executor:
                votes = [executor.submit(manager.sync_global_params_page_count,
                             name="kv_cache", page_size=32, device="cpu",
                             proposed_page_count=pages, expected_member_count=2,
                             member_id=str(index))
                         for index, (manager, pages) in enumerate(zip(managers, (12, 8)))]
                results = [vote.result(timeout=10) for vote in votes]
            assert all(result["finalized"] for result in results)
            assert results[0] == results[1]
        finally:
            for manager in managers:
                manager.stop()


@pytest.mark.parametrize("setter,field,original,changed", [
    ("set_global_parameter_equivalents", "_equivalents", {"history": "shared"}, {"history": "other"}),
])
def test_secondary_cursor_freezes_graph_configuration(setter, field, original, changed):
    manager = module.NativeDataFlowManager.__new__(module.NativeDataFlowManager)
    manager._models = {}
    manager._sequence_provider = None
    manager._model_lock = RLock()
    manager._sequence_initializing = object()
    manager._sequence_resource_projection = KvResourceProjection
    setattr(manager, field, original.copy())
    publications = []
    manager._publish_child_configuration = lambda: publications.append(getattr(manager, field).copy())
    with pytest.raises(RuntimeError, match="cannot change a live model"):
        getattr(manager, setter)(changed)
    assert getattr(manager, field) == original
    assert publications == []
    before = getattr(manager, field)
    getattr(manager, setter)(original)
    assert getattr(manager, field) is before
    assert publications == [original]


def test_role_rank_zero_maps_reordered_physical_devices_and_pool_capabilities(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_NODE_NUM_ACCELERATORS", "2")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7,4")
    config = {"visible_devices": [4, 1, 7], "devices": {
        "cpu": {"tmp": "host", "weight": "host-weight"},
        "cuda:0": {"tmp": "physical4-tmp", "weight": "physical4-weight"},
        "cuda:1": {"tmp": "physical1-tmp", "weight": "physical1-weight"},
        "cuda:2": {"weight": "physical7-weight"},
    }}
    pools, ordinals = module._role_resource_pools(config)
    assert ordinals == {0: 2, 1: 0}
    assert pools["cuda:0"] == {"weight": "physical7-weight"}
    assert pools["cuda:1"]["tmp"] == "physical4-tmp"
    manager = module.NativeDataFlowManager.__new__(module.NativeDataFlowManager)
    manager._resource_pools = pools
    assert not manager.has_local_tmp_pool("cuda:0")
    assert manager.has_local_tmp_pool("cuda:1")
    assert manager.has_local_tmp_pool("cpu")
    monkeypatch.setenv("OMNI_FLOW_NODE_NUM_ACCELERATORS", "0")
    config.pop("visible_devices")
    assert module._role_resource_pools(config) == ({"cpu": pools["cpu"]}, {})


def test_npu_role_uses_host_pools_and_has_local_tmp_pool_handles_npu_strings(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_NODE_NUM_ACCELERATORS", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    config = {
        "accelerator_kind": "NPU",
        "visible_devices": [],
        "devices": {"cpu": {"tmp": "cpu-tmp", "weight": "cpu-weight"}},
    }
    pools, ordinals = module._role_resource_pools(config)
    assert pools == {"cpu": {"tmp": "cpu-tmp", "weight": "cpu-weight"}}
    assert ordinals == {}
    manager = module.NativeDataFlowManager.__new__(module.NativeDataFlowManager)
    manager._resource_pools = pools
    assert manager.has_local_tmp_pool("cpu")
    assert not manager.has_local_tmp_pool("npu:0")
    assert not manager.has_local_tmp_pool("npu")


@pytest.mark.parametrize('name', ['prepare_request_release', 'release_tmp_cache'])
@pytest.mark.parametrize('binding', ['subclass', 'inherited', 'instance'])
def test_async_cleanup_rejects_sync_only_override_before_submission(name, binding):
    import asyncio
    calls = []
    def synchronous(*args, **kwargs):
        calls.append('sync cleanup ran')
    custom = type('CustomCleanup', (module.NativeDataFlowManager,), {name: synchronous})
    inherited = type('InheritedCleanup', (custom,), {})
    cls = {'subclass': custom, 'inherited': inherited,
           'instance': module.NativeDataFlowManager}[binding]
    manager = cls.__new__(cls)
    if binding == 'instance':
        setattr(manager, name, synchronous)
    # No native owner is installed: rejection must precede dispatcher setup,
    # MM mutation and invocation of either cleanup callback.
    with pytest.raises(TypeError, match=name):
        asyncio.run(manager.finish_request_async('request', 'session'))
    assert not calls


@pytest.mark.parametrize('name', ['prepare_request_release', 'release_tmp_cache', 'finish_request'])
@pytest.mark.parametrize('binding', ['subclass', 'inherited', 'instance'])
def test_native_cleanup_rejects_async_override_before_submission(name, binding):
    import asyncio
    calls = []
    async def callback(*args, **kwargs):
        calls.append('cleanup ran')
    method = name + '_async'
    custom = type('CustomCleanup', (module.NativeDataFlowManager,), {method: callback})
    inherited = type('InheritedCleanup', (custom,), {})
    cls = {'subclass': custom, 'inherited': inherited,
           'instance': module.NativeDataFlowManager}[binding]
    manager = cls.__new__(cls)
    if binding == 'instance':
        setattr(manager, method, callback)
    with pytest.raises(TypeError, match=method):
        manager.native_cleanup_service()
    # Call the base SDK entry explicitly even when finish itself is overridden.
    # Rejection must precede native-owner access and any callback side effects.
    with pytest.raises(TypeError, match=method):
        asyncio.run(module.NativeDataFlowManager.finish_request_async(manager, 'request', 'session'))
    assert not calls


def test_default_async_cleanup_keeps_original_native_retirement(native_cleanup_manager):
    import asyncio
    manager = native_cleanup_manager
    manager._resource_request_resolver = manager.resolve_request
    async def scenario():
        await manager.begin_request_async('async-cleanup', 'session')
        assert (await manager.finish_request_async('async-cleanup', 'session'))['released']
        assert manager._native_client.cleanup_request_id('async-cleanup', 'session') is None
    asyncio.run(scenario())


@pytest.mark.parametrize('name', ['prepare_request_release', 'release_tmp_cache'])
def test_async_cleanup_rejects_sync_body_under_async_name(name):
    import asyncio
    manager = module.NativeDataFlowManager.__new__(module.NativeDataFlowManager)
    calls = []
    def blocking(*args, **kwargs):
        calls.append('blocking cleanup')
    setattr(manager, name + '_async', blocking)
    with pytest.raises(TypeError, match=name):
        asyncio.run(manager.finish_request_async('request', 'session'))
    assert not calls
