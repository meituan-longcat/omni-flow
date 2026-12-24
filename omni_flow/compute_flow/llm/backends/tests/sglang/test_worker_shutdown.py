"""Numerical teardown and native admission gates.

Real MM close/failure/retry is covered by native_python/test_native_worker_shutdown.py
and test_native_manager_close.py. Mock CUDA synchronization here checks ordering
only and is never used as evidence of a device completion receipt.
"""
import asyncio
from types import SimpleNamespace


class NS(SimpleNamespace):
    """Weak-referenceable projection matching the production bridge."""
    pass
import weakref

import pytest
import torch

from omni_flow.compute_flow.llm.backends.sglang.worker_shutdown import prepare_worker_shutdown
from omni_flow.utils.native_runtime.asyncio import call_native


def endpoints(bridge):
    import omni_flow_data_flow_v2_native as native
    bridge.rpc = NS(pending=[], completions=native.NativeRpcCompletions([0], 0),
                    embedding=native.NativeEmbeddingControl())
    return native.bind_worker_shutdown(bridge, prepare_worker_shutdown, [], 'stage-local')


def wait(receipt):
    import omni_flow_data_flow_v2_native as native
    async def join():
        return await call_native(receipt.wait_async, native.NativeCompletionPort)
    return asyncio.run(join())


def test_terminal_model_views_are_dropped_before_native_close():
    model = torch.nn.Linear(3, 2)
    model.weight_alias = model.weight.detach()
    runner = NS(device='cpu', model=model, decode_cuda_graph_runner=NS(retained=model.weight))
    bridge = NS(scheduler=NS(tp_worker=NS(model_runner=runner), waiting_queue=[], running_batch=NS(reqs=[])))
    prepare, close = endpoints(bridge)
    with pytest.raises(Exception, match='unconfirmed'):
        wait(close())
    wait(prepare())
    assert runner.model is None and runner.decode_cuda_graph_runner is None
    assert list(model.parameters()) == [] and model.weight_alias is None
    assert prepare.started
    wait(prepare())
    wait(close())
    bridge.rpc.completions.close()
    bridge.rpc.embedding.close()


def test_active_generation_cannot_drop_model_views():
    model = torch.nn.Linear(2, 2)
    runner = NS(device='cpu', model=model)
    bridge = NS(scheduler=NS(tp_worker=NS(model_runner=runner), running_batch=NS(reqs=[NS(finished=lambda: False)])))
    prepare, _ = endpoints(bridge)
    with pytest.raises(Exception, match='unconfirmed') as failure:
        wait(prepare())
    assert 'completed numerical requests' in str(failure.value.__cause__)
    assert runner.model is model and len(list(model.parameters())) == 2
    assert not prepare.started
    bridge.rpc.completions.close()
    bridge.rpc.embedding.close()


@pytest.mark.parametrize('methods', [['prepare_native_shutdown'], ['external_forward'],
                                    ['prepare_native_shutdown', 'prepare_native_shutdown']])
def test_typed_shutdown_excludes_every_existing_rpc(methods):
    model = torch.nn.Linear(2, 2)
    runner = NS(device='cpu', model=model)
    bridge = NS(scheduler=NS(tp_worker=NS(model_runner=runner)))
    prepare, _ = endpoints(bridge)
    # Retain actual native receipts in the original RPC owner. A Python list
    # named pending is no longer a lifecycle authority.
    import time
    other = NS(scheduler=NS())
    ready, _ = endpoints(other)
    for index, method in enumerate(methods):
        bridge.rpc.completions.submit(NS(rid=str(index), http_worker_ipc=None,
            method=method, parameters={}, rpc_correlation=None, rpc_stage_local=True), ready())
    with pytest.raises(Exception, match='unconfirmed'):
        wait(prepare())
    assert runner.model is model
    deadline = time.monotonic() + 5
    while bridge.rpc.completions.pending:
        for order, *_ in bridge.rpc.completions.ready():
            bridge.rpc.completions.delivered(order)
        assert time.monotonic() < deadline, 'original RPC receipts did not settle'
        time.sleep(.001)
    wait(prepare())
    bridge.rpc.completions.close()
    bridge.rpc.embedding.close()
    other.rpc.completions.close()
    other.rpc.embedding.close()


def test_terminal_attention_backends_release_derived_pool_views(monkeypatch):
    tensor = torch.ones(2, 3)
    observed = weakref.ref(tensor)
    backend = NS(derived_views=(tensor, tensor.view(3, 2)))
    target = NS(device='cuda:0', model=None, attn_backend=backend,
                decode_attn_backend=backend, decode_attn_backend_group=[backend])
    draft = NS(device='cuda:0', model=None, attn_backend=backend,
               decode_attn_backend=backend, decode_attn_backend_group=[backend])
    del tensor, backend
    events = []
    def synchronize(device):
        assert observed() is not None
        events.append('fence')
    monkeypatch.setattr(torch.cuda, 'synchronize', synchronize)
    bridge = NS(scheduler=NS(tp_worker=NS(model_runner=target, draft_worker=NS(model_runner=draft))))
    prepare, close = endpoints(bridge)
    wait(prepare())
    assert observed() is None
    wait(prepare())
    wait(close())
    assert events == ['fence']
    bridge.rpc.completions.close()
    bridge.rpc.embedding.close()
