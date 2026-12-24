"""RPC admission must agree before execution and must not ACK pending IO."""
from types import SimpleNamespace

from sglang.srt.integration.rpc import dispatch_rpc
from sglang.srt.managers.io_struct import RpcReqInput


class LocalGroup:
    world_size = 1


class RecordingGroup:
    world_size = 2

    def __init__(self, peer_binding):
        self.peer_binding = peer_binding
        self.calls = []

    def all_gather_object(self, value):
        self.calls.append(value)
        return [value, self.peer_binding] if len(self.calls) == 1 else [value, None]


def test_sync_failure_and_success_are_explicit():
    calls = []
    scheduler = SimpleNamespace(world_group=LocalGroup(), run=lambda value: calls.append(value))
    result = dispatch_rpc(scheduler, RpcReqInput(method='run', parameters={'value': 4}), pp_size=1)
    assert result.success and calls == [4]
    result = dispatch_rpc(scheduler, RpcReqInput(method='run', parameters={'bad': 4}), pp_size=1)
    assert not result.success and 'TypeError' in result.message


def test_async_endpoint_requires_bridge_without_invocation():
    async def run():
        raise AssertionError('must not invoke during dispatch')
    scheduler = SimpleNamespace(world_group=LocalGroup(), run=run)
    result = dispatch_rpc(scheduler, RpcReqInput(method='run'), pp_size=1)
    assert not result.success and 'request bridge' in result.message


def test_async_actual_inherited_binding_delegates_without_early_ack():
    class Base:
        async def run(self):
            raise AssertionError('only the bridge may execute this')

    class Scheduler(Base):
        world_group = LocalGroup()

    submitted = []
    scheduler = Scheduler()
    scheduler.request_bridge = SimpleNamespace(submit_rpc=lambda req, cb: submitted.append((req, cb)))
    request = RpcReqInput(method='run')
    assert dispatch_rpc(scheduler, request, pp_size=1) is None
    assert submitted == [(request, scheduler.run)]


def test_peer_binding_error_prevents_local_side_effects():
    calls = []
    group = RecordingGroup((False, 'missing peer endpoint'))
    scheduler = SimpleNamespace(world_group=group, run=lambda: calls.append(1))
    result = dispatch_rpc(scheduler, RpcReqInput(method='run'), pp_size=1)
    assert not result.success and 'missing peer endpoint' in result.message
    assert calls == [] and len(group.calls) == 1


def test_peer_async_kind_mismatch_prevents_local_side_effects():
    calls = []
    group = RecordingGroup((True, None))
    scheduler = SimpleNamespace(world_group=group, run=lambda: calls.append(1))
    result = dispatch_rpc(scheduler, RpcReqInput(method='run'), pp_size=1)
    assert not result.success and 'kind differs' in result.message
    assert calls == []


def test_pipeline_rejected_before_binding_and_collectives():
    result = dispatch_rpc(object(), RpcReqInput(method='run'), pp_size=2)
    assert not result.success and 'pp_size' in result.message


def _distributed_worker(rank, init_file):
    from datetime import timedelta

    import torch.distributed as dist

    dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank,
                            world_size=2, timeout=timedelta(seconds=30))
    try:
        class Group:
            world_size = 2

            def all_gather_object(self, value):
                values = [None, None]
                dist.all_gather_object(values, value)
                return values

        calls = []
        scheduler = SimpleNamespace(world_group=Group())
        if rank == 0:
            scheduler.run = lambda: calls.append(1)
        result = dispatch_rpc(scheduler, RpcReqInput(method='run'), pp_size=1)
        assert not result.success and 'AttributeError' in result.message
        assert calls == []  # The valid peer must not execute alone.

        def run():
            calls.append(1)
            if rank == 1:
                raise ValueError('peer failure after execution')

        scheduler.run = run
        result = dispatch_rpc(scheduler, RpcReqInput(method='run'), pp_size=1)
        assert not result.success and 'peer failure after execution' in result.message
        assert calls == [1]

        scheduler.run = lambda: calls.append(2)
        result = dispatch_rpc(scheduler, RpcReqInput(method='run'), pp_size=1)
        assert result.success and calls == [1, 2]
    finally:
        dist.destroy_process_group()


def test_real_two_rank_binding_and_completion_agreement(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_distributed_worker, args=(str(tmp_path / 'gloo-init'),), nprocs=2, join=True)


def test_async_callable_and_instance_override_delegate_actual_binding():
    class Endpoint:
        async def __call__(self):
            raise AssertionError('bridge owns execution')
    async def override():
        raise AssertionError('bridge owns execution')
    submitted = []
    scheduler = SimpleNamespace(world_group=LocalGroup(),
        request_bridge=SimpleNamespace(submit_rpc=lambda req, cb: submitted.append(cb)))
    for callback in (Endpoint(), override):
        scheduler.run = callback
        assert dispatch_rpc(scheduler, RpcReqInput(method='run'), pp_size=1) is None
        assert submitted[-1] is callback
