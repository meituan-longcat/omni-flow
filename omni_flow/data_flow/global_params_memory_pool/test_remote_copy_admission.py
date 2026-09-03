"""CPU black-box contracts for two-phase REMOTE_COPY_TO admission.

Phase one queues only logical page/schema identity.  A provider worker resolves
and pins the source slot after its physical lane admits the task.  Phase two
consumes a one-shot token to attach requester addresses and start the copy.
"""

import inspect
from types import SimpleNamespace
import threading

import pytest
import torch

from omni_flow.data_flow.global_params_memory_pool.memory_pool import (
    GlobalParamsPoolMixin,
    _decode_data_ptr_key,
    _encode_data_ptr_key,
)
from omni_flow.data_flow.global_params_memory_pool.remote_copy_admission import (
    RemoteCopyAdmissionRegistry,
)
from omni_flow.data_flow.global_params_memory_pool.transfer_scheduler import (
    TransferKey,
    TransferKind,
    TransferReason,
    TransferScheduler,
    TransferTask,
)


_NAME = "remote-admission-test"
_PAGE_ID = 5
_REQUESTER_IP = "127.0.0.2"
_REQUESTER_PORT = 19091
_REQUESTER = f"{_REQUESTER_IP}:{_REQUESTER_PORT}"
_FULL = ("__OMNI_FLOW_FULL__",)
_ENCODED_KEY = _encode_data_ptr_key((("x",), _FULL, 0))
_TENSOR_KEY = _decode_data_ptr_key(_ENCODED_KEY)


class _FakeTransferEngine:
    def __init__(self, result=0, block=False):
        self.result = result
        self.block = block
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = []

    def batch_transfer_sync(self, **kwargs):
        self.calls.append(kwargs)
        self.started.set()
        if self.block:
            assert self.release.wait(timeout=2)
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


class _FakeSlotsManager:
    def __init__(self, scheduler: TransferScheduler):
        self._transfer_scheduler = scheduler
        self.source = torch.arange(16, dtype=torch.uint8)
        self.search_calls = []
        self.search_started = threading.Event()
        self.free_calls = []
        self.pinned_task_ids = set()
        self._task_index = 0

    def search_for_transfer(self, search_info):
        self.search_calls.append(search_info)
        self._task_index += 1
        task_id = f"source-lease-{self._task_index}"
        self.pinned_task_ids.add(task_id)
        self.search_started.set()
        return (
            {_PAGE_ID: {_TENSOR_KEY: self.source}},
            {"l1": [0]},
            task_id,
        )

    def free_for_transfer(self, level_slots, task_id=None):
        self.free_calls.append((level_slots, task_id))
        self.pinned_task_ids.remove(task_id)


def _make_harness(*, transfer_result=0, block_copy=False):
    lane = f"{_NAME}:remote"
    scheduler = TransferScheduler(worker_counts={lane: 1})
    slots = _FakeSlotsManager(scheduler)
    engine = _FakeTransferEngine(transfer_result, block=block_copy)
    manager = SimpleNamespace(
        ip="127.0.0.1",
        port=19090,
        local_paged_mem_pool_lock=threading.Lock(),
        local_paged_mem_pool_dict={_NAME: slots},
        _remote_copy_admissions=RemoteCopyAdmissionRegistry(),
        transfer_engine=engine,
    )
    return manager, slots, engine, scheduler, lane


def _search_info():
    return {
        str(_PAGE_ID): {
            "sub_names_tuple": (("x",),),
            "sub_slice_tuple": _FULL,
            "data_keys": [_ENCODED_KEY],
        },
    }


def _page_descriptor(source: torch.Tensor):
    return {
        str(_PAGE_ID): {
            "sub_names_tuple": (("x",),),
            "sub_slice_tuple": _FULL,
            "data_ptr": {
                _ENCODED_KEY: {
                    "data_ptr": 0xCAFE,
                    "nbytes": source.nbytes,
                },
            },
        },
    }


def _prepare(
    manager, *, timeout_s=1.0,
    transfer_reason=TransferReason.DEMAND,
):
    return GlobalParamsPoolMixin.prepare_batch_copy(
        manager,
        role_name="decode",
        instance_id="worker-0",
        name=_NAME,
        ip=_REQUESTER_IP,
        port=_REQUESTER_PORT,
        page_search_info=_search_info(),
        timeout_s=timeout_s,
        transfer_reason=transfer_reason,
    )


def _execute(manager, slots, token):
    return GlobalParamsPoolMixin.batch_copy(
        manager,
        role_name="decode",
        instance_id="worker-0",
        name=_NAME,
        ip=_REQUESTER_IP,
        port=_REQUESTER_PORT,
        te_session_id="transfer-session",
        page_info_map=_page_descriptor(slots.source),
        admission_token=token,
    )


def test_prepare_queue_is_logical_and_searches_only_after_lane_admission() -> None:
    """A queued prepare owns no source slot, tensor address or destination pointer."""

    manager, slots, engine, scheduler, lane = _make_harness()
    blocker_started = threading.Event()
    release_blocker = threading.Event()

    def block_lane():
        blocker_started.set()
        assert release_blocker.wait(timeout=2)

    blocker = scheduler.submit(TransferTask(
        key=TransferKey(
            page_id="lane-owner",
            src_tier="l1",
            dst_tier="remote",
            resource_lane=lane,
            namespace="global-params",
            name=_NAME,
        ),
        kind=TransferKind.REMOTE_COPY_TO,
        reason=TransferReason.DEMAND,
        execute=block_lane,
        deduplicate=False,
    ))
    assert blocker_started.wait(timeout=2)

    submitted = []
    submitted_event = threading.Event()
    original_submit = scheduler.submit

    def capture_submit(task):
        submitted.append(task)
        submitted_event.set()
        return original_submit(task)

    scheduler.submit = capture_submit
    outcome = {}

    def prepare_in_thread():
        try:
            outcome["result"] = _prepare(
                manager,
                timeout_s=1.0,
                transfer_reason=TransferReason.PRELOAD,
            )
        except BaseException as exc:
            outcome["error"] = exc

    prepare_thread = threading.Thread(target=prepare_in_thread)
    prepare_thread.start()
    token = None
    try:
        assert submitted_event.wait(timeout=2)
        assert len(submitted) == 1
        task = submitted[0]
        assert task.kind is TransferKind.REMOTE_COPY_TO
        assert task.reason is TransferReason.PRELOAD
        assert task.key.page_id == (_PAGE_ID,)
        assert task.metadata == {
            "page_ids": (_PAGE_ID,),
            "requester": _REQUESTER,
        }
        assert "data_ptr" not in repr((task.key, task.metadata))
        assert "slot" not in repr((task.key, task.metadata)).lower()

        closure = inspect.getclosurevars(task.execute).nonlocals
        logical_search = closure["search_info"]
        assert logical_search == {
            _PAGE_ID: {
                "sub_names_tuple": (("x",),),
                "sub_slice_tuple": _FULL,
                "data_keys": [_TENSOR_KEY],
            },
        }
        admission = closure["admission"]
        assert admission.descriptor is None
        assert slots.search_calls == []
        assert slots.pinned_task_ids == set()

        release_blocker.set()
        blocker.drain(timeout=2)
        prepare_thread.join(timeout=2)
        assert not prepare_thread.is_alive()
        assert "error" not in outcome
        token = outcome["result"]["admission_token"]
        assert slots.search_started.is_set()
        assert len(slots.search_calls) == 1
        assert len(slots.pinned_task_ids) == 1
        assert admission.descriptor is None

        assert _execute(manager, slots, token) == 0
        assert admission.descriptor["page_info_map"][str(_PAGE_ID)][
            "data_ptr"
        ][_ENCODED_KEY]["data_ptr"] == 0xCAFE
        assert engine.calls[0]["peer_buffer_addresses"] == [0xCAFE]
        assert slots.pinned_task_ids == set()
        assert len(slots.free_calls) == 1
    finally:
        release_blocker.set()
        prepare_thread.join(timeout=2)
        # If an assertion failed after admission, attach a descriptor so the
        # worker does not retain the source until its full test timeout.
        if token is not None and manager._remote_copy_admissions.snapshot()["total"]:
            try:
                _execute(manager, slots, token)
            except Exception:
                pass
        scheduler.shutdown(wait=True)


def test_prepare_submit_failure_discards_logical_admission_token() -> None:
    """Scheduler shutdown before admission leaves no logical or physical lease."""

    manager, slots, engine, scheduler, _lane = _make_harness()
    scheduler.shutdown(wait=True)

    with pytest.raises(RuntimeError, match="shutting down"):
        _prepare(manager, timeout_s=1.0)

    assert manager._remote_copy_admissions.snapshot()["total"] == 0
    assert slots.search_calls == []
    assert slots.pinned_task_ids == set()
    assert engine.calls == []


def test_phase_two_token_is_consumed_exactly_once() -> None:
    """Concurrent/replayed descriptors cannot launch a second physical copy."""

    manager, slots, engine, scheduler, _lane = _make_harness(block_copy=True)
    prepared = _prepare(manager, timeout_s=1.0)
    token = prepared["admission_token"]
    first_outcome = {}

    def first_execute():
        try:
            first_outcome["result"] = _execute(manager, slots, token)
        except BaseException as exc:
            first_outcome["error"] = exc

    first = threading.Thread(target=first_execute)
    first.start()
    try:
        assert engine.started.wait(timeout=2)
        with pytest.raises(RuntimeError, match="already consumed"):
            _execute(manager, slots, token)
        assert len(engine.calls) == 1

        engine.release.set()
        first.join(timeout=2)
        assert not first.is_alive()
        assert first_outcome == {"result": 0}
        assert len(slots.free_calls) == 1

        with pytest.raises(RuntimeError, match="unknown or expired"):
            _execute(manager, slots, token)
        assert len(engine.calls) == 1
    finally:
        engine.release.set()
        first.join(timeout=2)
        scheduler.shutdown(wait=True)


def test_descriptor_timeout_releases_a_known_safe_source_lease() -> None:
    """An admitted source is unpinned when phase two never supplies addresses."""

    manager, slots, engine, scheduler, _lane = _make_harness()
    prepared = _prepare(manager, timeout_s=0.15)
    token = prepared["admission_token"]
    admission = manager._remote_copy_admissions.get(
        token, name=_NAME, requester=_REQUESTER)
    try:
        assert len(slots.pinned_task_ids) == 1
        assert admission.future.drain(timeout=2) == {
            "retryable_missing_page_ids": [_PAGE_ID]
        }
        assert admission.finished.is_set()
        assert slots.pinned_task_ids == set()
        assert len(slots.free_calls) == 1
        assert engine.calls == []
        assert manager._remote_copy_admissions.snapshot()["total"] == 0
    finally:
        scheduler.shutdown(wait=True)


def test_unknown_copy_completion_retains_the_source_lease() -> None:
    """A launched copy with unknown completion cannot make its source evictable."""

    manager, slots, engine, scheduler, _lane = _make_harness(
        transfer_result=-5)
    prepared = _prepare(manager, timeout_s=1.0)
    token = prepared["admission_token"]
    admission = manager._remote_copy_admissions.get(
        token, name=_NAME, requester=_REQUESTER)
    try:
        assert _execute(manager, slots, token) == -5
        assert admission.finished.is_set()
        assert admission.source_completion_unknown
        assert len(engine.calls) == 1
        assert slots.free_calls == []
        assert len(slots.pinned_task_ids) == 1
        assert manager._remote_copy_admissions.snapshot()["total"] == 0
    finally:
        scheduler.shutdown(wait=True)
