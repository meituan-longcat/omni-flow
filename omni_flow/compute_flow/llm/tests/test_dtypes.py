import pytest
import torch
from omni_flow.compute_flow.llm.dtypes import dtype_map


def test_declared_dtype_values_and_unknown_dtype_error():
    assert dtype_map('float32') is torch.float32
    assert dtype_map('int64') is torch.int64
    with pytest.raises(NotImplementedError, match='unsupported-fixture'):
        dtype_map('unsupported-fixture')
