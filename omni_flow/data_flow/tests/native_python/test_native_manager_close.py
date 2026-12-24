"""Original native manager close, including live-view failure and retry."""
import asyncio
import gc
import json

import pytest
import torch

import test_native_client as harness
from test_native_resources import adapter, configure
from omni_flow.data_flow.client.manager import NativeDataFlowManager


def manager_for(resources, client):
    manager = NativeDataFlowManager.__new__(NativeDataFlowManager)
    manager.__dict__.update(vars(resources))
    manager._models = {}
    manager._model_tensors = {}
    manager._capacity_request = client.next_request_id()
    return manager


def test_native_manager_close_retains_live_view_then_retries_and_is_idempotent():
    with harness.fixture(configure=configure) as (client, config):
        resources = adapter(client, model='manager-close')
        manager = manager_for(resources, client)
        resources.acquire_device_load_lock('cpu', 'loader')
        tensor, load = resources.alloc_shared_weight('weight', (4,), torch.float32, 'cpu')
        assert load
        tensor.copy_(torch.arange(4, dtype=torch.float32))
        resources.mark_shared_weight_loaded('weight', 'cpu')
        resources.release_device_load_lock('cpu', 'loader')
        with pytest.raises(Exception, match='live views'):
            asyncio.run(manager.stop_async())
        # Failed close must retain the real backing and keep the client usable.
        assert tensor.tolist() == [0., 1., 2., 3.]
        client.next_request_id()
        del tensor
        gc.collect()
        async def close_twice():
            await asyncio.gather(manager.stop_async(), manager.stop_async())
            await manager.stop_async()
        asyncio.run(close_twice())
        # Scope close is not global unload: another owner still sees ready data.
        follower = harness.native.Client(config['socket'])
        other = adapter(follower, model='manager-close')
        other.acquire_device_load_lock('cpu', 'reader')
        received, load = other.alloc_shared_weight('weight', (4,), torch.float32, 'cpu')
        assert not load and received.tolist() == [0., 1., 2., 3.]
        other.release_device_load_lock('cpu', 'reader')
        del received
        gc.collect()
        asyncio.run(other.close_resources_async())
        follower.close()


def test_native_manager_shutdown_rejects_python_override_before_closing():
    with harness.fixture(configure=configure) as (client, _):
        resources = adapter(client)
        manager = manager_for(resources, client)
        manager.close_resources = lambda: None
        with pytest.raises(TypeError, match='native resource shutdown'):
            asyncio.run(manager.stop_async())
        client.next_request_id()
        del manager.close_resources
        asyncio.run(manager.stop_async())


def test_native_manager_shutdown_joins_original_model_mappings_without_unload():
    with harness.fixture(configure=configure) as (client, config):
        resources = adapter(client)
        manager = manager_for(resources, client)
        resource = dict(name='manager-model-close', parameter='kv', revision='r1',
                        schema='u8', layout='same', components=[])
        layout = dict(version=2, sub_axes=[['k']], slice_axes=[['0']],
                      tensor=dict(page_size=1, mid_shape=[], post_shape=[2], dtype='u8',
                                  dummy_prefix_rows=1, sliding_window=None), codec=dict(kind='l1_block'))
        component = dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False),
                         layout=layout, canonical_layout=layout, page_count=4, device=None)
        model = client.model_pools(json.dumps(dict(resource=resource)))
        mapping = model.add_component(json.dumps(component))
        harness.seal_model(model)
        pool = mapping.pool
        tensor = torch.utils.dlpack.from_dlpack(mapping.dlpack())
        tensor.fill_(17)
        del tensor
        gc.collect()
        manager._models['kv'] = model
        manager._model_tensors['kv'] = [mapping]
        asyncio.run(manager.stop_async())
        follower = harness.native.Client(config['socket'])
        replacement = follower.model_pools(json.dumps(dict(resource=resource)))
        next_mapping = replacement.add_component(json.dumps(component))
        harness.seal_model(replacement)
        assert next_mapping.pool == pool
        next_mapping.retire()
        replacement.close()
        next_mapping.close()
        follower.close()


def test_role_native_shutdown_service_retains_original_mm_and_blocks_live_views():
    from omni_flow.control_flow import native
    from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, wrap_future
    with harness.fixture(configure=configure) as (client, config):
        resources = adapter(client, model='role-native-close')
        manager = manager_for(resources, client)
        resources.acquire_device_load_lock('cpu', 'loader')
        tensor, load = resources.alloc_shared_weight('weight', (4,), torch.float32, 'cpu')
        tensor.copy_(torch.arange(4, dtype=torch.float32))
        resources.mark_shared_weight_loaded('weight', 'cpu')
        resources.release_device_load_lock('cpu', 'loader')
        async def close():
            nonlocal tensor
            module = native()
            dispatcher = CallbackDispatcher(asyncio.get_running_loop(), module.NativeDispatchPort, module.NativeCompletionPort)
            shutdown, admission = module.RoleShutdown(), module.RoleAdmission()
            admission.open()
            async def backend(): pass
            finished = []
            plan = module.RoleClosePlan(shutdown, admission, module.RequestResourceCoordinator(), backend,
                dispatcher, lambda: finished.append(True), memory_service=manager.native_shutdown_service())
            # Exporting a deferred native service must not close the client.
            client.next_request_id()
            with pytest.raises(RuntimeError, match='live views'):
                await wrap_future(shutdown.run(plan))
            assert not finished and tensor.tolist() == [0., 1., 2., 3.]
            client.next_request_id()
            tensor = None
            gc.collect()
            await wrap_future(shutdown.run(plan))
            assert finished == [True] and shutdown.status == 'stopped'
        asyncio.run(close())
