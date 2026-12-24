"""Pure coverage declarations do not own or allocate native resources."""
import pytest
from torch import nn
from omni_flow.compute_flow.utils.modeling.backend import (
    PipelineStageBinding, validate_pipeline_weight_coverage,
)


class Stage(nn.Module):
    def __init__(self, stage):
        super().__init__()
        self.stage = stage
        self.layers = nn.ModuleDict({str(stage): nn.Linear(2, 2)})
        if stage == 0:
            self.embedding = nn.Embedding(3, 2)
        else:
            self.output = nn.Linear(2, 3)

    def pipeline_weight_coverage(self):
        return dict(layer_prefix='layers', layer_start=self.stage, layer_end=self.stage + 1,
                    num_layers=2, first_stage_prefixes=('embedding',), last_stage_prefixes=('output',))


def binding(stage):
    return PipelineStageBinding(stage, 2, stage, stage + 1, 2, (0, 1))


@pytest.mark.parametrize('stage', [0, 1])
def test_declared_stage_local_parameters(stage):
    model = Stage(stage)
    assert validate_pipeline_weight_coverage(model, binding(stage)) is model


@pytest.mark.parametrize('stage,kind', [(0, 'nonlocal'), (1, 'input'), (0, 'output'), (1, 'undeclared')])
def test_out_of_stage_and_uncovered_parameters_rejected(stage, kind):
    model = Stage(stage)
    if kind == 'nonlocal':
        model.layers['1'] = nn.Linear(2, 2)
    elif kind == 'input':
        model.embedding = nn.Embedding(3, 2)
    elif kind == 'output':
        model.output = nn.Linear(2, 3)
    else:
        model.extra = nn.Linear(2, 2)
    with pytest.raises(ValueError):
        validate_pipeline_weight_coverage(model, binding(stage))


def test_window_and_physical_membership_declarations_are_strict():
    with pytest.raises(ValueError, match='window differs'):
        validate_pipeline_weight_coverage(Stage(0), binding(1))
    with pytest.raises(ValueError, match='unique physical'):
        PipelineStageBinding(0, 2, 0, 1, 2, (0, 0))
    with pytest.raises(ValueError, match='nonempty'):
        PipelineStageBinding(0, 2, 0, 0, 2, (0, 1))
