"""Worker model teardown releases real shared-weight views before native close."""
import asyncio
from types import SimpleNamespace


class NS(SimpleNamespace):
    """Weak-referenceable projection matching the production bridge."""
    pass

import torch
import pytest
import gc

import test_native_client as h
from test_native_resources import adapter, configure
from omni_flow.compute_flow.llm.backends.sglang.worker_shutdown import prepare_worker_shutdown
from test_native_manager_close import manager_for
from omni_flow.utils.native_runtime.asyncio import call_native
from omni_flow.compute_flow.llm.shared_kv_and_weight import SharedKVAndWeightManager


def test_worker_shutdown_preserves_ready_shared_weight_for_next_owner(monkeypatch):
    monkeypatch.setattr(SharedKVAndWeightManager, 'has_instance', lambda: False)
    with h.fixture(configure=configure) as (client, config):
        resources = adapter(client, model='worker-shutdown')
        resources.acquire_device_load_lock('cpu', 'loader')
        tensor, load = resources.alloc_shared_weight('weight', (4,), torch.float32, 'cpu')
        assert load
        tensor.copy_(torch.arange(4, dtype=torch.float32))
        resources.mark_shared_weight_loaded('weight', 'cpu')
        resources.release_device_load_lock('cpu', 'loader')
        model = torch.nn.Module()
        model.weight = torch.nn.Parameter(tensor, requires_grad=False)
        model.alias = tensor[:]
        # Derived compute views outlive model detach unless backend owners close.
        backend = NS(cached_views=(tensor[:], tensor.view(2, 2)))
        del tensor
        runner = NS(device='cpu', model=model, attn_backend=backend,
                    decode_attn_backend=backend, decode_attn_backend_group=[backend])
        del backend
        rpc = NS(completions=h.native.NativeRpcCompletions([0], 0),
                 embedding=h.native.NativeEmbeddingControl())
        manager = manager_for(resources, client)
        bridge = NS(rpc=rpc, preparation=None, cache=NS(params_manager=manager),
                    scheduler=NS(tp_worker=NS(model_runner=runner)))
        endpoint = rpc.embedding.bind_request_endpoint(client, participant=0, writer=True)
        prepare, close = h.native.bind_worker_shutdown(
            bridge, prepare_worker_shutdown, [manager], 'stage-local')
        async def wait(receipt):
            return await call_native(receipt.wait_async, h.native.NativeCompletionPort)
        with pytest.raises(Exception, match='unconfirmed'):
            asyncio.run(wait(close()))
        escaped = model.weight[:]
        asyncio.run(wait(prepare()))
        assert prepare.started
        from types import SimpleNamespace
        with pytest.raises(Exception, match="embedding control is closed"):
            endpoint(SimpleNamespace(aux_info={"native_action": "describe_embedding_outputs"}))
        assert not rpc.embedding.pending
        with pytest.raises(Exception, match="unconfirmed"):
            asyncio.run(wait(close()))
        assert escaped.tolist() == [0., 1., 2., 3.]
        del escaped
        gc.collect()
        asyncio.run(wait(close()))
        asyncio.run(wait(close()))
        rpc.completions.close()
        rpc.embedding.close()
        # New native owner receives the same immutable ready weight.
        follower = h.native.Client(config['socket'])
        other = adapter(follower, model='worker-shutdown')
        other.acquire_device_load_lock('cpu', 'follower')
        received, load = other.alloc_shared_weight('weight', (4,), torch.float32, 'cpu')
        assert not load and received.tolist() == [0., 1., 2., 3.]
        other.release_device_load_lock('cpu', 'follower')
        del received
        asyncio.run(other.close_resources_async())
        follower.close()
