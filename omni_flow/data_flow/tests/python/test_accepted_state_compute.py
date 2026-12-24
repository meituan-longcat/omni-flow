"""Execute a recurrent compute fixture through explicit accepted materialization."""
import importlib.util
from pathlib import Path
import sys

import pytest
import torch

path = Path(__file__).resolve().parents[3] / 'compute_flow/llm/backends/sglang/accepted_state_compute.py'
spec = importlib.util.spec_from_file_location('accepted_state_compute_under_test', path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


@pytest.mark.parametrize('accepted', [1, 2, 4])
def test_actual_recurrent_compute_accepted_truncation_and_source_reuse(accepted):
    resident = {'conv': torch.arange(6, dtype=torch.float32).reshape(2, 3),
                'temporal': torch.eye(2)}
    workspace = {key: torch.empty_like(value) for key, value in resident.items()}
    base = {key: value.clone() for key, value in resident.items()}
    module.save_accepted_state_base(resident, workspace)
    # Speculative computation has overwritten every source field with a branch
    # that the verifier did not accept. Its state must never be captured.
    for value in resident.values():
        value.fill_(12345)
    tokens = torch.tensor([3., 5., 7., 11., 999.])
    hidden = torch.tensor([[1., 2.], [2., 1.], [3., 2.], [1., 4.], [999., 999.]])
    seen, saved = [], {}
    def step(token, target_hidden):
        seen.append(float(token.item()))
        values = token[0] * target_hidden[0]
        resident['conv'].copy_(torch.cat((resident['conv'][:, 1:], values[:, None]), dim=1))
        resident['temporal'].mul_(0.5).add_(torch.outer(resident['conv'].sum(1), values))
        return resident['temporal'].sum(0).clone()
    def capture(end, sources):
        saved[end] = {name: tensor.clone() for name, tensor in sources.items()}
    output = module.materialize_accepted_state(module.AcceptedStateCompute(step),
        resident=resident, workspace=workspace, base_end=32, inputs=tokens,
        target_hidden_states=hidden, accepted_count=accepted, capture=capture)
    assert seen == tokens[:accepted].tolist()
    assert list(saved) == list(range(33, 33 + accepted))
    reference_conv, reference_state = base['conv'], base['temporal']
    for index in range(accepted):
        value = tokens[index] * hidden[index]
        reference_conv = torch.stack((reference_conv[:, 1], reference_conv[:, 2], value), dim=1)
        reference_state = 0.5 * reference_state + reference_conv.sum(1)[:, None] * value[None, :]
        assert torch.equal(saved[33 + index]['conv'], reference_conv)
        assert torch.equal(saved[33 + index]['temporal'], reference_state)
    assert torch.equal(output, reference_state.sum(0))
    for tensor in resident.values():
        tensor.zero_()
    assert torch.equal(saved[32 + accepted]['temporal'], reference_state)
    assert all(torch.equal(workspace[name], value) for name, value in base.items())


def test_aliasing_is_rejected_before_any_state_change():
    state = torch.tensor([1., 2., 3.])
    with pytest.raises(ValueError, match='must not alias'):
        module.save_accepted_state_base({'state': state[:2]}, {'state': state[1:]})
    assert state.tolist() == [1., 2., 3.]


def test_missing_accepted_inputs_do_not_restore_or_invoke_compute():
    resident, workspace = {'state': torch.ones(2)}, {'state': torch.zeros(2)}
    calls = []
    with pytest.raises(ValueError, match='cover the accepted path'):
        module.materialize_accepted_state(module.AcceptedStateCompute(lambda *a: calls.append(a)),
            resident=resident, workspace=workspace, base_end=0,
            inputs=torch.ones(1), target_hidden_states=torch.ones(1, 2),
            accepted_count=2, capture=lambda *a: None)
    assert calls == [] and torch.equal(resident['state'], torch.ones(2))


def test_capture_failure_stops_before_source_reuse():
    resident, workspace = {'state': torch.ones(2)}, {'state': torch.zeros(2)}
    calls = []
    def step(*args):
        calls.append('compute')
        resident['state'].add_(1)
    def capture(*args):
        raise RuntimeError('native physical copy failed')
    with pytest.raises(RuntimeError, match='physical copy failed'):
        module.materialize_accepted_state(module.AcceptedStateCompute(step),
            resident=resident, workspace=workspace, base_end=0,
            inputs=torch.ones(2), target_hidden_states=torch.ones(2, 2),
            accepted_count=2, capture=capture)
    assert calls == ['compute']
