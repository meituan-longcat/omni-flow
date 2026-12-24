"""Original native FIFO/endpoint/Host-MM tests, with a real TP2 Gloo provider.

These sources are opt-in matched-native gates, not executed by source capture.
Poison cases are process-isolated and intentionally never ACK their original
Entry; process exit is isolation, not a successful owner drain.
"""
import asyncio
import datetime
import gc
import hashlib
import json
import multiprocessing
from pathlib import Path
import time
from types import SimpleNamespace

import pytest
import torch

import test_native_client as harness
from test_native_resources import adapter, configure
from test_native_manager_close import manager_for
from omni_flow.compute_flow.llm.backends.sglang.worker_shutdown import prepare_worker_shutdown
from omni_flow.utils.native_runtime.asyncio import call_native
from sglang.srt.integration.rpc import RpcExecutionScope


class Bridge(SimpleNamespace):
    pass


def request(method, parameters=None):
    return SimpleNamespace(method=method, parameters=parameters,
        rpc_correlation=b"dispatch", rpc_stage_local=True,
        rid="typed-control", http_worker_ipc=None)


def _observe(queue, *, success):
    deadline = time.monotonic() + 15
    while True:
        rows = queue.ready()
        if rows:
            assert len(rows) == 1 and rows[0][2] is success
            return rows[0][0]
        assert time.monotonic() < deadline, "original RPC physical receipt did not complete"
        time.sleep(.001)


def _tp_worker(rank, socket_path, rendezvous, mode, directory):
    import torch.distributed as dist
    native = harness.native
    assert native is not None
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank,
        world_size=2, timeout=datetime.timedelta(seconds=45))
    client = native.Client(socket_path)
    resources = adapter(client, model=f"native-rpc-worker-{rank}")
    resources.acquire_device_load_lock("cpu", "loader")
    tensor, load = resources.alloc_shared_weight("weight", (4,), torch.float32, "cpu")
    assert load
    tensor.fill_(rank + 1)
    resources.mark_shared_weight_loaded("weight", "cpu")
    resources.release_device_load_lock("cpu", "loader")
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(tensor, requires_grad=False)
    del tensor
    manager = manager_for(resources, client)
    service = native.NativeCollectiveGroup(dist.group.WORLD, [0, 1], rank).export_service()
    queue = native.NativeRpcCompletions([0, 1], rank, service)
    rpc = SimpleNamespace(pending=[], completions=queue, embedding=native.NativeEmbeddingControl())
    runner = SimpleNamespace(device="cpu", model=model)
    scheduler = SimpleNamespace(tp_worker=SimpleNamespace(model_runner=runner), waiting_queue=[])
    bridge = Bridge(scheduler=scheduler, rpc=rpc, preparation=None,
        cache=SimpleNamespace(params_manager=manager))
    calls = []
    reentrant = []

    def numerical_cleanup(actual_bridge):
        assert actual_bridge is bridge
        if mode == "reentrant":
            try:
                queue.dispatch_native(scheduler, request("prepare"))
            except native.NativeRpcUnconfirmed as error:
                reentrant.append(str(error))
            else:
                raise AssertionError("same original dispatch reentry was accepted")
            assert runner.model is model
            raise native.NativeRpcUnconfirmed("reentrant numerical boundary refused before clearing model")
        calls.append("cleanup")
        prepare_worker_shutdown(actual_bridge)

    prepare, close = native.bind_worker_shutdown(bridge, numerical_cleanup, [manager], RpcExecutionScope.STAGE_LOCAL)
    scheduler.prepare, scheduler.close = prepare, close
    scheduler.drain = native.bind_session_management(client, rank, RpcExecutionScope.STAGE_LOCAL)[0]
    queue.declare_native_endpoint("drain", "session.drain")
    queue.declare_native_endpoint("prepare", "worker.prepare_shutdown")
    queue.declare_native_endpoint("close", "worker.close_resources")
    if mode == "startup_missing" and rank == 1:
        del scheduler.prepare
    if mode == "startup_override" and rank == 1:
        scheduler.prepare = lambda: pytest.fail("Python resource override was called")
    if mode == "startup_heterogeneous" and rank == 1:
        scheduler.prepare = close
    native_path = Path(native.__file__).resolve(strict=True)
    record = {"rank": rank, "mode": mode, "native_path": str(native_path),
        "native_sha256": hashlib.sha256(native_path.read_bytes()).hexdigest()}
    try:
        if mode.startswith("startup_"):
            with pytest.raises(native.NativeRpcUnconfirmed):
                queue.bind_native_endpoints(scheduler, RpcExecutionScope.STAGE_LOCAL)
            assert calls == [] and runner.model is model
            record.update(no_effects=True, rejected=True)
            # No invocation/claim occurred. Drop only the fixture's actual
            # model view, then await its original native manager close.
            model._parameters.clear()
            runner.model = None
            gc.collect()
            asyncio.run(manager.stop_async())
        else:
            queue.bind_native_endpoints(scheduler, RpcExecutionScope.STAGE_LOCAL)
            if mode == "runtime_replace" and rank == 1:
                scheduler.prepare = lambda: pytest.fail("replaced callback was called")
            if mode == "invoke_acceptance_failure":
                # After startup and pure parameter validation, this local
                # original Client can refuse held-worker lookup at invocation.
                # Its peer still submits and retains the real native receipt.
                if rank == 1:
                    client.close()
                with pytest.raises(native.NativeRpcUnconfirmed):
                    queue.dispatch_native(scheduler, request("drain", {"ticket": "no-held-worker"}))
                with pytest.raises(native.NativeRpcUnconfirmed):
                    queue.close()
                assert calls == [] and runner.model is model
                assert queue.retained_admission_counts() == (1, int(rank == 0))
                record.update(no_ack=True, accepted_peer_receipt_retained=True,
                    owner_retained_until_process_exit=True)
                Path(directory, f"rank-{rank}.json").write_text(json.dumps(record))
                return
            if mode == "prior_pending":
                # A real settled native validation receipt already on this
                # exact FIFO is still a prior owner until delivered.
                external = native.bind_external_release_endpoints(client, rank, RpcExecutionScope.STAGE_LOCAL)[1]
                queue.submit(request("prior-rejected", {}), external(capabilities=[]))
            parameters = {"unexpected": 1} if mode == "invalid_parameters" else None
            if mode == "request_mismatch" and rank == 1:
                parameters = {"unexpected": 1}
            if mode == "request_mismatch":
                with pytest.raises(native.NativeRpcUnconfirmed):
                    queue.dispatch_native(scheduler, request("prepare", parameters))
                assert calls == [] and runner.model is model
                model._parameters.clear()
                runner.model = None
                gc.collect()
                asyncio.run(manager.stop_async())
                record.update(no_effects=True, rejected=True)
            else:
                assert queue.dispatch_native(scheduler, request("prepare", parameters)) is True
                assert queue.pending
                if mode in ("invalid_parameters", "runtime_replace"):
                    order = _observe(queue, success=False)
                    assert calls == [] and runner.model is model
                    queue.delivered(order)
                    assert not queue.pending
                    model._parameters.clear()
                    runner.model = None
                    gc.collect()
                    asyncio.run(manager.stop_async())
                    queue.close()
                    record.update(no_effects=True, settled_rejection=True)
                elif mode in ("reentrant", "prior_pending"):
                    deadline = time.monotonic() + 15
                    while True:
                        try:
                            queue.ready()
                        except native.NativeRpcUnconfirmed:
                            break
                        assert time.monotonic() < deadline
                        time.sleep(.001)
                    assert queue.retained_admission_counts() == ((1, 1) if mode == "reentrant" else (2, 2))
                    assert (reentrant if mode == "reentrant" else not reentrant)
                    assert calls == [] and runner.model is model
                    with pytest.raises(native.NativeRpcUnconfirmed):
                        queue.close()
                    record.update(no_ack=True, model_preserved=True,
                        owner_retained_until_process_exit=True)
                else:
                    order = _observe(queue, success=True)
                    assert calls == ["cleanup"] and runner.model is None
                    queue.delivered(order)
                    assert not queue.pending
                    assert queue.dispatch_native(scheduler, request("close")) is True
                    order = _observe(queue, success=True)
                    queue.delivered(order)
                    assert not queue.pending
                    # Actual quiescence, not a Python flag, rejects a new
                    # embedding transaction from the original startup owner.
                    with pytest.raises(RuntimeError, match="closed"):
                        rpc.embedding.submit_request(client, SimpleNamespace(aux_info={
                            "native_action": "describe_embedding_outputs"}), 0, False)
                    queue.close()
                    record.update(prepare_and_close=True, physical_host_close=True,
                        one_cleanup=True, no_pending=True)
            if mode not in ("reentrant", "prior_pending"):
                rpc.embedding.close()
        Path(directory, f"rank-{rank}.json").write_text(json.dumps(record))
    finally:
        # Never ACK poisoned pending admissions in finally. The parent owns
        # process isolation and the original disposable MM process teardown.
        dist.destroy_process_group()
        client.close()


@pytest.mark.parametrize("mode", ["success", "startup_missing", "startup_override",
    "startup_heterogeneous", "invalid_parameters", "runtime_replace",
    "request_mismatch", "reentrant", "prior_pending", "invoke_acceptance_failure"])
def test_native_dispatch_real_host_owner_and_original_tp2_group(tmp_path, mode):
    # Missing torch-collective capability is an explicit failure of this gate,
    # never a mock ProcessGroup success or silently skipped physical test.
    assert harness.native is not None and harness.daemon_binary is not None
    assert hasattr(harness.native, "NativeCollectiveGroup")
    with harness.fixture(configure=configure) as (client, config):
        context = multiprocessing.get_context("spawn")
        workers = [context.Process(target=_tp_worker, args=(rank, config["socket"],
            str(tmp_path / "original-group"), mode, str(tmp_path))) for rank in range(2)]
        for worker in workers:
            worker.start()
        try:
            deadline = time.monotonic() + 90
            for worker in workers:
                worker.join(max(0, deadline - time.monotonic()))
                assert worker.exitcode == 0, (mode, worker.pid, worker.exitcode)
            records = [json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in range(2)]
            assert [record["rank"] for record in records] == [0, 1]
            if mode == "success":
                assert all(record["physical_host_close"] and record["no_pending"] for record in records)
            elif mode in ("reentrant", "prior_pending", "invoke_acceptance_failure"):
                assert all(record["no_ack"] and record["owner_retained_until_process_exit"] for record in records)
            else:
                assert all(record["no_effects"] for record in records)
        finally:
            for worker in workers:
                if worker.is_alive():
                    worker.kill()
                worker.join(5)
                assert not worker.is_alive()


@pytest.mark.parametrize("kind", ["session", "external"])
def test_closed_original_client_cannot_be_rebound_as_fresh_native_endpoint(kind):
    with harness.fixture(configure=configure) as (client, config):
        original = harness.native.Client(config["socket"])
        original.close()
        bind = (harness.native.bind_session_management if kind == "session"
                else harness.native.bind_external_release_endpoints)
        with pytest.raises(RuntimeError, match="[Ss]topping"):
            bind(original, 0, RpcExecutionScope.STAGE_LOCAL)
        assert harness.call(client, "health")["tmp_used_bytes"] == 0


def test_undeclared_numerical_callback_keeps_non_json_tensor_parameters():
    # This checks only the kind boundary. No native resource action or physical
    # completion is inferred from returning to the ordinary numerical ABI.
    native = harness.native
    assert native is not None
    queue = native.NativeRpcCompletions([0], 0)
    scheduler = SimpleNamespace(numerical=lambda **kwargs: None)
    queue.bind_native_endpoints(scheduler, RpcExecutionScope.STAGE_LOCAL)
    value = torch.tensor([1, 2], dtype=torch.int64)
    assert queue.dispatch_native(scheduler, request("numerical", {"tensor": value})) is False
    assert queue.retained_admission_counts() == (0, 0)
    queue.close()
