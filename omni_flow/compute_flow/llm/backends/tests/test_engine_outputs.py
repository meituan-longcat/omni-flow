import pickle
import pytest
import torch
from omni_flow.compute_flow.llm.engine_outputs import append_output, resolve_outputs


def test_completed_window_borrows_only_contiguous_notified_rows():
    from omni_flow.compute_flow.llm.engine_outputs import completed_output_window
    target = torch.arange(20).reshape(10, 2)
    packets = [dict(field="hidden", start=0, end=3, shape=(3, 2)),
               dict(field="hidden", start=3, end=5, shape=(2, 2))]
    parts = resolve_outputs(packets, {"hidden": target}, "hidden")
    view = completed_output_window(parts, 1, 4)
    assert view.data_ptr() == target[1:].data_ptr()
    assert view.__data_flow_v2_completed_output__
    torch.testing.assert_close(view, target[1:5])
    with pytest.raises(ValueError, match="published rows"):
        completed_output_window(parts, 1, 5)
    other = resolve_outputs(packets[1:], {"hidden": target.clone()}, "hidden", start=3)
    with pytest.raises(ValueError, match="one owner"):
        completed_output_window([parts[0], *other], 0, 5)
    assert completed_output_window([target], 0, 1) is None


def test_recompute_keeps_published_rows_and_only_appends_new_tail():
    target = torch.full((8, 2), -1.)
    state = dict(rank=0, origins={'hidden_states': 3}, frontiers={}, output_tensors={'hidden_states': target})
    info = {'native_auxiliary_outputs': state}
    first = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    packet = append_output(info, 'hidden_states', first, source_start=3)
    published, = resolve_outputs([packet], state['output_tensors'], 'hidden_states')
    assert append_output(info, 'hidden_states', torch.zeros(6, 2), source_start=0) is None
    torch.testing.assert_close(published, first)
    second = append_output(info, 'hidden_states', torch.full((4, 2), 8.), source_start=4)
    assert (second['start'], second['end']) == (3, 5)
    values = resolve_outputs([packet, second], state['output_tensors'], 'hidden_states')
    torch.testing.assert_close(values[0], first)
    torch.testing.assert_close(values[1], torch.full((2, 2), 8.))
    assert len(pickle.dumps([packet, second])) < 250
    with pytest.raises(ValueError, match='unwritten gap'):
        append_output(info, 'hidden_states', torch.zeros(1, 2), source_start=9)
    assert state['frontiers']['hidden_states'] == 5


def test_custom_delta_and_scalar_outputs_use_the_same_bounds():
    target = torch.full((4,), -1, dtype=torch.int64)
    state = dict(rank=0, frontiers={}, output_tensors={'score': target})
    a = append_output({'native_auxiliary_outputs': state}, 'score', torch.tensor(7))
    b = append_output({'native_auxiliary_outputs': state}, 'score', torch.tensor(9))
    assert resolve_outputs([a], state['output_tensors'], 'score')[0].item() == 7
    assert resolve_outputs([b], state['output_tensors'], 'score', start=1)[0].item() == 9
    with pytest.raises(ValueError, match='field/range'):
        resolve_outputs([b], state['output_tensors'], 'score')
    with pytest.raises(ValueError, match='invalid shape'):
        resolve_outputs([dict(a, end=2)], state['output_tensors'], 'score')


def test_model_input_embeddings_caches_signature_and_respects_instance_override():
    from omni_flow.compute_flow.llm.engine_outputs import model_input_embeddings

    class _ZeroArgModel:
        def get_input_embeddings(self):
            return lambda ids: ids.to(torch.float32).unsqueeze(-1)

    class _OneArgModel:
        def get_input_embeddings(self, ids):
            return (ids + 10).to(torch.float32).unsqueeze(-1)

    ids = torch.tensor([1, 2, 3], dtype=torch.int64)
    m0 = _ZeroArgModel()
    torch.testing.assert_close(model_input_embeddings(m0, ids), torch.tensor([[1.], [2.], [3.]]))
    torch.testing.assert_close(model_input_embeddings(m0, ids), torch.tensor([[1.], [2.], [3.]]))

    m1 = _OneArgModel()
    torch.testing.assert_close(model_input_embeddings(m1, ids), torch.tensor([[11.], [12.], [13.]]))
    torch.testing.assert_close(model_input_embeddings(m1, ids), torch.tensor([[11.], [12.], [13.]]))

    m0.get_input_embeddings = lambda x: (x + 100).to(torch.float32).unsqueeze(-1)
    torch.testing.assert_close(model_input_embeddings(m0, ids), torch.tensor([[101.], [102.], [103.]]))
