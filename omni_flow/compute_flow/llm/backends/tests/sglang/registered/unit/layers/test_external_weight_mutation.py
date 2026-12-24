"""Published external weight storage must reject every update before writes."""
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from sglang.srt.model_executor.model_runner_components import weight_updater as updater
from omni_flow.compute_flow.utils.modeling.storage_policy import mark_shared_storage


def make_updater(model, events):
    def forbidden(*args, **kwargs):
        events.append('unexpected callback')
        raise AssertionError('mutation callback ran')
    return updater.WeightUpdater(tp_rank=0, device='cpu', gpu_id=0,
        model_config=None, custom_weight_loaders={}, get_model=lambda: model,
        update_model_fields=forbidden, recapture_cuda_graph=forbidden,
        get_model_runner=forbidden)


@pytest.mark.parametrize('operation,kwargs', [
    ('update_weights_from_disk', dict(model_path='/must-not-read', load_format='auto')),
    ('receive_weights_from_distributed', dict(names=[], dtypes=[], shapes=[], group_name='unused')),
    ('load_weights_from_distributed', dict(named_tensors=[])),
    ('update_weights_from_tensor', dict(named_tensors=[])),
    ('update_weights_from_tensor', dict(named_tensors=[], load_format='flattened_bucket')),
    ('update_weights_from_ipc', dict(recv_req=SimpleNamespace(zmq_handles=[]))),
    ('begin_weight_update', {}),
    ('end_weight_update', dict(run_post_load=True)),
    ('end_weight_update', dict(run_post_load=False)),
])
def test_published_weights_reject_update_before_callbacks_or_parameter_writes(operation, kwargs):
    child = mark_shared_storage(nn.Linear(2, 2))
    model = nn.Sequential(child)  # The outer wrapper need not carry the marker.
    before = [p.detach().clone() for p in model.parameters()]
    events = []
    worker = make_updater(model, events)
    with pytest.raises(ValueError, match='shared model storage'):
        getattr(worker, operation)(**kwargs)
    assert events == []
    for expected, actual in zip(before, model.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_private_weights_keep_restore_and_postprocess_sequence(monkeypatch):
    model = nn.Linear(2, 2)
    events = []
    worker = make_updater(model, events)
    monkeypatch.setattr(updater.DefaultModelLoader, 'restore_weights_before_loading',
        lambda *args: events.append('restore'))
    monkeypatch.setattr(updater, 'post_load_weights', lambda *args: events.append('post_load'))
    monkeypatch.setattr(updater.DefaultModelLoader, 'postprocess_weights',
        lambda *args: events.append('postprocess'))
    worker.begin_weight_update()
    worker.end_weight_update(run_post_load=True)
    assert events == ['restore', 'post_load', 'postprocess']


def make_manager(target, draft, events):
    from unittest.mock import patch
    from sglang.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager
    def worker(role, model):
        runner = SimpleNamespace(weight_updater=make_updater(model, events))
        return SimpleNamespace(weight_update_runners=lambda: [(role, runner)], model_runner=runner)
    # v0.5.22 takes its group from the published topology at construction.
    # None retains the default process group used by the two-rank test.
    with patch('sglang.srt.managers.scheduler_components.weight_updater.get_parallel',
               return_value=SimpleNamespace(tp_group=SimpleNamespace(cpu_group=None))):
        return SchedulerWeightUpdaterManager(tp_worker=worker('target', target),
            draft_worker=worker('draft', draft) if draft is not None else None,
            memory_saver_adapter=None,
            flush_cache=lambda **kw: events.append('flush'), is_fully_idle=lambda **kw: True)


@pytest.mark.parametrize('operation,session_open', [
    ('update_weights_from_disk', False), ('update_weights_from_ipc', False),
    ('begin_weight_update', False), ('end_weight_update', True),
    ('update_weights_from_distributed', True), ('update_weights_from_tensor', True),
])
def test_shared_draft_rejects_before_private_target_mutation(operation, session_open, monkeypatch):
    from sglang.srt.managers.scheduler_components.weight_updater import _WeightUpdateSession
    events = []
    manager = make_manager(nn.Linear(2, 2), mark_shared_storage(nn.Linear(2, 2)), events)
    if session_open:
        manager._session = _WeightUpdateSession(selector='all')
    monkeypatch.setattr(updater.DefaultModelLoader, 'restore_weights_before_loading',
        lambda *args: events.append('restore'))
    result = getattr(manager, operation)(SimpleNamespace(selector='all'))
    assert not result.success and 'shared model storage' in result.message
    assert events == []


def _rank_weight_preflight(rank, rendezvous, directory):
    import json
    from pathlib import Path
    torch.distributed.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2)
    events = []
    try:
        model = nn.Linear(2, 2)
        if rank == 1:
            mark_shared_storage(model)
        manager = make_manager(model, None, events)
        updater.DefaultModelLoader.restore_weights_before_loading = lambda *args: events.append('restore')
        result = manager.begin_weight_update(SimpleNamespace(selector='all'))
        Path(directory, f'{rank}.json').write_text(json.dumps(dict(
            success=result.success, message=result.message, events=events,
            session_open=manager._session is not None)))
    finally:
        torch.distributed.destroy_process_group()


def test_tp2_storage_policy_refusal_converges_before_any_rank_restores(tmp_path):
    import json
    import torch.multiprocessing as mp
    rendezvous = (tmp_path / 'gloo').as_uri()
    mp.spawn(_rank_weight_preflight, args=(rendezvous, str(tmp_path)), nprocs=2, join=True)
    for rank in range(2):
        row = json.loads((tmp_path / f'{rank}.json').read_text())
        assert not row['success'] and 'rank 1:' in row['message']
        assert row['events'] == [] and not row['session_open']
