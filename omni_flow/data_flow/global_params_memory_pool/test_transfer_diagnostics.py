import json
import logging
import time
from types import SimpleNamespace
from unittest import mock

import torch

from omni_flow.data_flow.global_params_memory_pool import memory_pool
from omni_flow.data_flow.global_params_memory_pool.memory_pool import (
    GlobalParamsPoolMixin,
)
from omni_flow.data_flow.global_params_memory_pool.paged_memory import (
    PAGE_MEMORY_DEFAULT_KEY,
)
from omni_flow.data_flow.global_params_memory_pool.remote_copy_admission import (
    RemoteCopyAdmission,
)
from omni_flow.data_flow.global_params_memory_pool.transfer_scheduler import (
    TRANSFER_DIAGNOSTICS_ENV,
    TRANSFER_DIAGNOSTICS_TASK_KEY,
    TransferBatchDiagnostics,
    TransferKey,
    TransferKind,
    TransferReason,
    TransferScheduler,
    TransferState,
    TransferTask,
)


def _diagnostic(**overrides):
    values = {
        "side": "provider",
        "param_name": "kv_cache",
        "peer": "10.0.0.2:18080",
        "pages": 2,
        "nbytes": 4096,
        "components": 8,
        "placement": "sender_permute",
        "batch_id": "batch-7",
        "started_ns": 1_000_000,
    }
    values.update(overrides)
    return TransferBatchDiagnostics(**values)


def test_diagnostics_default_off_has_no_clock_or_log(monkeypatch, caplog):
    monkeypatch.delenv(TRANSFER_DIAGNOSTICS_ENV, raising=False)
    perf_counter = mock.Mock(side_effect=AssertionError("diagnostic clock used"))
    monkeypatch.setattr(
        "omni_flow.data_flow.global_params_memory_pool.transfer_scheduler.time.perf_counter_ns",
        perf_counter,
    )

    with caplog.at_level(logging.INFO):
        assert TransferBatchDiagnostics.maybe_create(
            side="provider",
            param_name="kv_cache",
            peer="peer",
            pages=1,
            nbytes=1,
            components=1,
            placement="exact",
        ) is None
        scheduler = TransferScheduler()
        future = scheduler.submit(TransferTask(
            key=TransferKey(1, "l1", "remote", resource_lane="nic0"),
            kind=TransferKind.REMOTE_COPY_TO,
            reason=TransferReason.DEMAND,
            execute=lambda: 0,
        ))
        assert future.result(timeout=2) == 0
        scheduler.shutdown()

    perf_counter.assert_not_called()
    assert "[TRANSFER-DIAG]" not in caplog.text


def test_structured_record_is_parseable_bounded_and_emitted_once(monkeypatch):
    monkeypatch.setenv(TRANSFER_DIAGNOSTICS_ENV, "1")
    diagnostic = _diagnostic()
    diagnostic.set_duration_ms("planner", 1.25)
    diagnostic.begin_stage("admission_queue", now_ns=2_000_000)
    diagnostic.finish_stage("admission_queue", now_ns=5_000_000)
    diagnostic.begin_stage("rdma", now_ns=6_000_000)
    diagnostic.finish_stage("rdma", now_ns=13_000_000)
    diagnostic.set_status("success")

    log = mock.Mock()
    assert diagnostic.emit_once(log, now_ns=20_000_000) is True
    assert diagnostic.emit_once(log, now_ns=30_000_000) is False
    log.info.assert_called_once()
    format_string, prefix, encoded = log.info.call_args.args
    assert format_string == "%s %s"
    assert prefix == "[TRANSFER-DIAG]"
    record = json.loads(encoded)

    assert record["event"] == "omni_flow.transfer_batch"
    assert record["operation"] == "remote_copy_to"
    assert record["batch_id"] == "batch-7"
    assert record["pages"] == 2
    assert record["bytes"] == 4096
    assert record["components"] == 8
    assert record["placement"] == "sender_permute"
    assert record["planner_ms"] == 1.25
    assert record["admission_queue_ms"] == 3.0
    assert record["rdma_ms"] == 7.0
    assert record["total_ms"] == 19.0
    assert record["sender_permute_ms"] == 0.0
    assert record["receiver_permute_ms"] == 0.0
    assert record["rdma_scope"] == "sync_backend"


def test_requester_wire_metadata_is_correlated_and_sanitized(monkeypatch):
    monkeypatch.setenv(TRANSFER_DIAGNOSTICS_ENV, "true")
    requester = _diagnostic(side="requester", placement="receiver_permute")
    requester.set_duration_ms("planner", 4.5)

    provider = TransferBatchDiagnostics.from_wire(
        requester.to_wire(),
        side="provider",
        param_name="kv_cache",
        peer="10.0.0.1:18080",
        pages=3,
    )
    assert provider is not None
    assert provider.batch_id == requester.batch_id
    assert provider.pages == 3  # local descriptor count wins over wire input
    assert provider.nbytes == requester.nbytes
    assert provider.components == requester.components
    assert provider.placement == "receiver_permute"
    assert provider.duration_ms("planner") == 4.5

    unsafe = dict(requester.to_wire(), batch_id="bad id with spaces")
    sanitized = TransferBatchDiagnostics.from_wire(
        unsafe,
        side="provider",
        param_name="kv_cache",
        peer="peer",
        pages=1,
    )
    assert sanitized is not None
    assert sanitized.batch_id != unsafe["batch_id"]
    assert len(sanitized.batch_id) == 32


def test_scheduler_reports_submit_and_admit_once():
    observer = mock.Mock()
    scheduler = TransferScheduler()
    future = scheduler.submit(TransferTask(
        key=TransferKey(4, "l1", "remote", resource_lane="nic1"),
        kind=TransferKind.REMOTE_COPY_TO,
        reason=TransferReason.DEMAND,
        execute=lambda: 0,
        metadata={TRANSFER_DIAGNOSTICS_TASK_KEY: observer},
    ))
    assert future.result(timeout=2) == 0
    scheduler.shutdown()
    assert observer.scheduler_event.call_args_list == [
        mock.call("submitted"),
        mock.call("admitted"),
    ]


def test_offload_state_transitions_split_queue_planning_copy_fence_and_commit():
    diagnostic = _diagnostic(
        operation=TransferKind.OFFLOAD.value,
        side="local",
        placement="l1->l2",
    )
    diagnostic._now_ns = mock.Mock(side_effect=[
        1_000_000,   # submitted
        3_000_000,   # admitted
        4_000_000,   # planning starts
        9_000_000,   # planning closes
        10_000_000,  # copy starts
        17_000_000,  # copy closes
        18_000_000,  # fence starts
        21_000_000,  # fence closes
        22_000_000,  # commit starts
        28_000_000,  # commit closes at COMMITTED
    ])

    diagnostic.scheduler_event("submitted")
    diagnostic.scheduler_event("admitted")
    diagnostic.transfer_state(TransferState.PLANNING)
    diagnostic.transfer_state(TransferState.COPYING)
    diagnostic.transfer_state(TransferState.FENCING)
    diagnostic.transfer_state(TransferState.COMMITTING)
    diagnostic.transfer_state(TransferState.COMMITTED)
    diagnostic.begin_stage("strict_ack", now_ns=23_000_000)
    diagnostic.finish_stage("strict_ack", now_ns=25_000_000)
    diagnostic.begin_stage("topology_commit", now_ns=25_000_000)
    diagnostic.finish_stage("topology_commit", now_ns=27_000_000)
    record = diagnostic.snapshot(now_ns=30_000_000)

    assert record["operation"] == "offload"
    assert record["admission_queue_ms"] == 2.0
    assert record["planning_ms"] == 5.0
    assert record["copy_ms"] == 7.0
    assert record["fence_ms"] == 3.0
    assert record["commit_ms"] == 6.0
    assert record["strict_ack_ms"] == 2.0
    assert record["topology_commit_ms"] == 2.0
    assert record["rdma_scope"] == "not_applicable"


def test_exact_remote_executor_aggregates_one_batch_and_one_rdma_call(monkeypatch):
    tensor = torch.arange(4, dtype=torch.float32)
    provider_key = (("0",), (PAGE_MEMORY_DEFAULT_KEY,), 0)
    encoded_key = memory_pool._encode_data_ptr_key(provider_key)
    admission = RemoteCopyAdmission(
        name="kv_cache",
        requester="10.0.0.2:18080",
        search_info={7: {"data_keys": [provider_key]}},
        deadline=time.monotonic() + 5,
    )
    admission.source_tensor_map = {7: {provider_key: tensor}}
    descriptor = {
        "page_info_map": {
            7: {
                "data_ptr": {
                    encoded_key: {
                        "data_ptr": tensor.data_ptr(),
                        "nbytes": tensor.nbytes,
                    }
                }
            }
        },
        "te_session_id": "session",
        "is_self_copy": True,
    }
    diagnostic = _diagnostic(pages=0, nbytes=0, components=0, placement="unknown")
    diagnostic._now_ns = mock.Mock(side_effect=[
        1_000_000,
        3_000_000,
        4_000_000,
        9_000_000,
        10_000_000,
        11_000_000,
    ])
    context = SimpleNamespace(
        task=SimpleNamespace(metadata={
            TRANSFER_DIAGNOSTICS_TASK_KEY: diagnostic,
        }),
        transition=mock.Mock(),
    )
    copy = mock.Mock(return_value=0)
    monkeypatch.setattr(memory_pool, "batch_copy_local", copy)

    result = GlobalParamsPoolMixin._execute_admitted_batch_copy(
        SimpleNamespace(), admission, descriptor, context=context)

    assert result == 0
    copy.assert_called_once()
    record = diagnostic.snapshot(now_ns=12_000_000)
    assert record["pages"] == 1
    assert record["components"] == 1
    assert record["bytes"] == tensor.nbytes
    assert record["placement"] == "exact"
    assert record["prepare_ms"] == 2.0
    assert record["rdma_ms"] == 5.0
    assert record["fence_ms"] == 1.0
