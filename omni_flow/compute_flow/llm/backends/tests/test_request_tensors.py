"""The shared tensor contract works without either inference engine installed."""
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from omni_flow.compute_flow.llm.request_tensors import FeedbackTensorSpec, stage_cuda_graph_inputs


def test_padding_reinitialized_and_storage_kept_across_replays():
    spec = FeedbackTensorSpec('feedback', torch.float32, 2, -1)
    target = torch.full((4, 2), 99.0)
    pointer = target.data_ptr()
    for rows in (3, 1, 0):
        source = torch.arange(rows * 2, dtype=torch.float32).reshape(rows, 2)
        result = stage_cuda_graph_inputs({'feedback': target}, {'feedback': source},
            raw_rows=rows, capture_rows=4, specs=[spec])
        assert result['feedback'].data_ptr() == pointer
        assert torch.equal(target[:rows], source)
        assert torch.all(target[rows:] == -1)


def test_all_inputs_validated_before_first_destination_changes():
    specs = [FeedbackTensorSpec(k, torch.float32, 2) for k in ('a', 'b')]
    destinations = {k: torch.full((3, 2), 17.0) for k in ('a', 'b')}
    with pytest.raises(ValueError, match='dtype'):
        stage_cuda_graph_inputs(destinations,
            {'a': torch.zeros((2, 2)), 'b': torch.zeros((2, 2), dtype=torch.int64)},
            raw_rows=2, capture_rows=3, specs=specs)
    assert all(torch.all(t == 17) for t in destinations.values())


def test_can_execute_with_both_engine_imports_forbidden():
    root = Path(__file__).resolve().parents[5]
    code = '''
import importlib.abc
import sys
class NoEngines(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('sglang', 'tokenspeed'):
            raise AssertionError('unexpected engine import: ' + fullname)
sys.meta_path.insert(0, NoEngines())
import torch
from omni_flow.compute_flow.llm.request_tensors import FeedbackTensorSpec, stage_cuda_graph_inputs
spec = FeedbackTensorSpec('x', torch.float32, 1)
out = stage_cuda_graph_inputs({'x': torch.empty(2, 1)}, {'x': torch.ones(1, 1)}, raw_rows=1, capture_rows=2, specs=[spec])
assert out['x'].tolist() == [[1.0], [0.0]]
'''
    subprocess.run([sys.executable, '-c', code], check=True, cwd=root,
        env={**os.environ, 'PYTHONPATH': str(root)}, timeout=60)
