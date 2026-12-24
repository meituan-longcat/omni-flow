"""Migration payload owners survive an unconfirmed numerical cleanup."""
import asyncio

import pytest
import torch
from omni_flow_data_flow_v2_native import NativeRpcUnconfirmed
from omni_flow.compute_flow.utils.resource_program import resource_program
from ..artifacts import ArtifactKind
from ..identity import RequestGeneration, RequestKey
from ..runtime.migration_adapter import StageFreeMigrationAdapter, MigrationAdapterError
from ..runtime.tensor_store import RuntimeTensorStore, RuntimeTensorStoreError
from ..synthetic.runtime import _build_bound_program, _build_domains
from ..synthetic.runtime import make_synthetic_request
from ..program.interpreter import OperationResult


def _local_adapter(numerics):
    adapter = StageFreeMigrationAdapter(
        bound_program=_build_bound_program(_build_domains(1)), numerics=numerics,
        tensor_store=RuntimeTensorStore(producer='local-async-test'))
    request = make_synthetic_request(RequestGeneration(RequestKey('s', 'r'), 0))
    adapter.register_graph_values(request.request_generation, {})
    return adapter, request


def test_local_numerics_requires_async_without_sync_fallback():
    class Numerics:
        def execute_local(self, *_args):
            pytest.fail('sync local hook must never execute')

    adapter, request = _local_adapter(Numerics())
    with pytest.raises(MigrationAdapterError, match='execute_local_async'):
        asyncio.run(adapter.execute_local_async(request, None, None))


def test_explicit_async_local_override_is_used_without_a_sync_pair():
    class Base:
        @resource_program
        def execute_local(self, *_args):
            pytest.fail('inherited compute body must not execute')
            yield from ()
        execute_local_async = execute_local.asynchronous

    expected = OperationResult(())

    class Derived(Base):
        async def execute_local_async(self, *_args):
            await asyncio.sleep(0)
            return expected

    adapter, request = _local_adapter(Derived())
    assert asyncio.run(adapter.execute_local_async(request, None, None)) is expected


def test_stale_inherited_async_pair_rejects_sync_only_override():
    class Base:
        @resource_program
        def execute_local(self, *_args):
            pytest.fail('stale inherited body must not execute')
            yield from ()
        execute_local_async = execute_local.asynchronous

    class Derived(Base):
        def execute_local(self, *_args):
            pytest.fail('unmigrated sync override must not execute')

    adapter, request = _local_adapter(Derived())
    with pytest.raises(MigrationAdapterError, match='explicit execute_local_async override'):
        asyncio.run(adapter.execute_local_async(request, None, None))


def test_generated_async_local_compute_runs_off_owner_loop():
    import threading
    owner = threading.get_ident()
    expected = OperationResult(())

    class Numerics:
        @resource_program
        def execute_local(self, *_args):
            assert threading.get_ident() != owner
            return expected
            yield from ()
        execute_local_async = execute_local.asynchronous

    adapter, request = _local_adapter(Numerics())
    assert asyncio.run(adapter.execute_local_async(request, None, None)) is expected


def test_cleanup_failure_retains_graph_and_tensor_payloads():
    failure = NativeRpcUnconfirmed('physical completion unknown')

    class Numerics:
        @resource_program
        def release_request(self, generation):
            if failure is not None:
                raise failure
            yield from ()
        release_request_async = release_request.asynchronous

    store = RuntimeTensorStore(producer='adapter-test')
    adapter = StageFreeMigrationAdapter(
        bound_program=_build_bound_program(_build_domains(1)),
        numerics=Numerics(), tensor_store=store)
    generation = RequestGeneration(RequestKey('session', 'request'), 0)
    value = torch.ones(2)
    adapter.register_graph_values(generation, {'input': value})
    handle = store.put(generation, name='output', kind=ArtifactKind.TENSOR, value=value)
    with pytest.raises(MigrationAdapterError, match='already registered'):
        adapter.register_graph_values(generation, {'input': None})
    with pytest.raises(NativeRpcUnconfirmed) as caught:
        asyncio.run(adapter.release_request_async(generation))
    assert caught.value is failure
    assert adapter.graph_values(generation)['input'] is value
    assert store.resolve(handle) is value
    # Only a subsequently confirmed original business cleanup permits removal.
    failure = None
    asyncio.run(adapter.release_request_async(generation))
    with pytest.raises(MigrationAdapterError, match='not registered'):
        adapter.graph_values(generation)
    with pytest.raises(RuntimeTensorStoreError, match='not live'):
        store.resolve(handle)


def test_async_only_numerical_release_is_called_before_payload_removal():
    called = []
    class Numerics:
        async def release_request_async(self, generation):
            assert adapter.graph_values(generation) == {}
            called.append(generation)
    adapter, request = _local_adapter(Numerics())
    asyncio.run(adapter.release_request_async(request.request_generation))
    assert called == [request.request_generation]
    with pytest.raises(MigrationAdapterError, match='not registered'):
        adapter.graph_values(request.request_generation)


def test_sync_only_numerical_release_is_rejected_without_dropping_payload():
    class Numerics:
        def release_request(self, generation):
            pytest.fail('sync cleanup must not execute')
    adapter, request = _local_adapter(Numerics())
    with pytest.raises(TypeError, match='release_request_async'):
        asyncio.run(adapter.release_request_async(request.request_generation))
    assert adapter.graph_values(request.request_generation) == {}
