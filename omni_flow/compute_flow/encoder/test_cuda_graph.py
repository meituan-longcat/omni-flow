import pytest
import torch

from omni_flow.compute_flow.encoder.cuda_graph import (
    EncoderCUDAGraphRunner,
    _compare_tensor_trees,
    _tensor_leaves,
)


def test_disabled_runner_uses_eager_forward() -> None:
    runner = EncoderCUDAGraphRunner(enabled=False)
    inputs = {"x": torch.tensor([1.0, 2.0])}

    output = runner.run("shape-key", inputs, lambda values: values["x"] + 1)

    assert torch.equal(output, torch.tensor([2.0, 3.0]))
    assert runner.captured_keys == ()


def test_compare_tensor_trees_accepts_nested_close_outputs() -> None:
    graph = {"main": torch.tensor([1.0]), "aux": [torch.tensor([2.0])]}
    eager = {"main": torch.tensor([1.001]), "aux": [torch.tensor([2.0])]}

    ok, detail = _compare_tensor_trees(graph, eager, atol=0.01, rtol=0.0)

    assert ok
    assert "max_abs_diff" in detail


def test_compare_tensor_trees_rejects_structure_and_values() -> None:
    ok, detail = _compare_tensor_trees(
        {"main": torch.tensor([1.0])},
        {"other": torch.tensor([1.0])},
        atol=0.0,
        rtol=0.0,
    )
    assert not ok
    assert detail == "output structures differ"

    ok, detail = _compare_tensor_trees(
        torch.tensor([1.0]),
        torch.tensor([2.0]),
        atol=0.0,
        rtol=0.0,
    )
    assert not ok
    assert "max_abs_diff=1" in detail


def test_tensor_tree_rejects_non_tensor_leaf() -> None:
    with pytest.raises(TypeError, match="must be a tensor"):
        list(_tensor_leaves({"bad": 1}))
