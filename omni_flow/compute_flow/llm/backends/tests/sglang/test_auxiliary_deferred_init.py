"""Deferred scheduler initialization must preserve jointly restored state."""
from types import SimpleNamespace as NS
from unittest.mock import Mock
import pytest
import torch
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.speculative.multi_layer_eagle_worker_v2 import MultiLayerEagleDraftWorker


def setup_worker(native):
    target = Mock()
    state = Mock()
    request_pool = NS(mamba_pool=state, translate_mamba_indices=lambda ids: ids + 10)
    kv_pool = NS(layer_router=NS(part_view=lambda _part: state))
    runner_ids = NS(state_ids=lambda _sub: NS(ids=lambda idx: idx))
    request_pool.state_sub_pool = 'mamba'
    runner = NS(req_to_token_pool=request_pool,
                token_to_kv_pool=kv_pool,
                runner_ids=runner_ids,
                request_cache=NS(accepted_state_materialization=native, namespace='draft'))
    worker = object.__new__(MultiLayerEagleDraftWorker)
    worker.target_worker = NS(model_runner=NS(req_to_token_pool=NS(mamba_pool=target)))
    worker.draft_runner_list = [runner, runner]
    batch = NS(forward_mode=ForwardMode.EXTEND, mamba_clear_indices=torch.tensor([1]),
               mamba_cow_src_indices=torch.tensor([2]), mamba_cow_dst_indices=torch.tensor([3]),
               reqs=[NS(_native_auxiliary_state_initialized={'draft'})])
    return worker, state, batch


def test_native_restored_pool_is_not_cleared_again():
    worker, state, batch = setup_worker(True)
    worker._apply_deferred_mamba_init_to_draft_pools(batch)
    state.clear_slots.assert_not_called()
    state.copy_from.assert_not_called()
    assert batch.mamba_clear_indices is None


def test_native_missing_initialization_is_rejected():
    worker, state, batch = setup_worker(True)
    batch.reqs[0]._native_auxiliary_state_initialized = set()
    with pytest.raises(RuntimeError, match='not initialized'):
        worker._apply_deferred_mamba_init_to_draft_pools(batch)
    state.clear_slots.assert_not_called()


def test_independent_scheduler_pool_translates_once():
    worker, state, batch = setup_worker(False)
    worker._apply_deferred_mamba_init_to_draft_pools(batch)
    state.clear_slots.assert_called_once()
    assert state.clear_slots.call_args.args[0].tolist() == [11]
    state.copy_from.assert_called_once()
    assert [arg.tolist() for arg in state.copy_from.call_args.args] == [[12], [13]]
