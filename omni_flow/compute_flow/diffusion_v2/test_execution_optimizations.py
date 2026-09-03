from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading

import pytest
import torch
from torch import nn

from .config import CompileConfig, OffloadConfig, QuantizationConfig
from .runtime.compile import CUDAGraphBucketRunner
from .runtime.offload import LayerOffloadController, ModuleOffloadController
from .runtime.packing import VariableBatchError, VariableBatchLayout
from .runtime.quantization import QuantizationRuntimeError, quantize_linear_modules
from .runtime.rendezvous import BoundedBatchRendezvous


class _TwoLinears(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.first = nn.Linear(32, 32)
        self.second = nn.Linear(32, 16)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.second(torch.relu(self.first(value)))


def test_int8_quantization_executes_real_linear_dispatch() -> None:
    torch.manual_seed(3)
    model = _TwoLinears().eval()
    value = torch.randn(4, 32)
    expected = model(value)
    report = quantize_linear_modules(
        model, QuantizationConfig(weight="int8_weight_only")
    )
    actual = model(value)
    assert report.profile == "int8_weight_only"
    assert report.module_names == ("first", "second")
    assert "AffineQuantizedTensor" in type(model.first.weight).__name__
    torch.testing.assert_close(actual, expected, atol=0.08, rtol=0.08)


def test_quantization_preserves_parallel_weight_topology() -> None:
    model = _TwoLinears().eval()
    model.first.weight._omni_flow_shard = "column"
    model.first.weight._omni_flow_tp_world_size = 2
    model.first.weight._omni_flow_tp_rank = 1
    model.first.weight.output_dim = 0

    quantize_linear_modules(
        model, QuantizationConfig(weight="int8_weight_only")
    )

    assert model.first.weight._omni_flow_shard == "column"
    assert model.first.weight._omni_flow_tp_world_size == 2
    assert model.first.weight._omni_flow_tp_rank == 1
    assert model.first.weight.output_dim == 0


def test_quantization_rejects_mismatched_activation_scheme() -> None:
    with pytest.raises(QuantizationRuntimeError, match="do not support"):
        quantize_linear_modules(
            _TwoLinears(),
            QuantizationConfig(weight="int8_weight_only", activation="fp8"),
        )


def test_cpu_module_and_layer_offload_lifecycle() -> None:
    model = _TwoLinears().eval()
    module = ModuleOffloadController(
        model,
        "cpu",
        OffloadConfig(mode="module", pinned_cpu_bytes=1_000_000),
    )
    module.begin_request()
    output = model(torch.randn(2, 32))
    module.end_request()
    assert output.shape == (2, 16)
    assert module.report.managed_modules == 1

    layers = (nn.Linear(8, 8), nn.Linear(8, 8))
    controller = LayerOffloadController(
        layers,
        ("block.0", "block.1"),
        "cpu",
        OffloadConfig(mode="layer", prefetch_depth=1),
    )
    value = torch.randn(2, 8)
    for index, layer in enumerate(layers):
        value = controller.execute(index, lambda layer=layer, value=value: layer(value))
    assert value.shape == (2, 8)
    assert controller.prefetch_count == 2
    assert controller.evict_count == 2


def test_layer_offload_cleans_current_and_speculative_layers_on_error() -> None:
    layers = (nn.Linear(8, 8), nn.Linear(8, 8))
    controller = LayerOffloadController(
        layers,
        ("block.0", "block.1"),
        "cpu",
        OffloadConfig(mode="layer", prefetch_depth=1),
    )
    with pytest.raises(ValueError, match="forward failed"):
        controller.execute(
            0,
            lambda: (_ for _ in ()).throw(ValueError("forward failed")),
        )
    assert controller.prefetched_modules == 0
    assert controller.evict_count == 2


def test_cuda_graph_runner_uses_eager_on_non_cuda_device() -> None:
    runner = CUDAGraphBucketRunner(
        CompileConfig(
            mode="cuda_graph",
            fallback_policy="eager",
            max_capture_buckets=2,
        )
    )
    result = runner.run("shape", {"x": torch.ones(2)}, lambda values: values["x"] + 1)
    torch.testing.assert_close(result, torch.full((2,), 2.0))
    assert runner.eager_count == 1
    assert not runner.captured_keys


def test_bounded_rendezvous_orders_rows_and_enforces_token_budget() -> None:
    calls: list[tuple[int, ...]] = []

    def execute(values: tuple[int, ...]):
        calls.append(values)
        return tuple(value * 2 for value in values)

    rendezvous = BoundedBatchRendezvous[int, int](
        execute,
        max_rows=2,
        max_total_tokens=8,
        wait_ms=100,
    )
    barrier = threading.Barrier(2)

    def submit(key: str, value: int):
        barrier.wait()
        return rendezvous.submit(
            row_key=key,
            compatibility="same",
            current_tokens=4,
            value=value,
        )

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(submit, "b", 2)
            second = pool.submit(submit, "a", 1)
            assert (first.result(), second.result()) == (4, 2)
    finally:
        rendezvous.close()
    assert calls == [(1, 2)]
    assert rendezvous.dispatched_rows == 2


def test_variable_layout_rejects_coerced_lengths() -> None:
    with pytest.raises(VariableBatchError, match="positive integers"):
        VariableBatchLayout.build((("request", "4"),))  # type: ignore[arg-type]
    with pytest.raises(VariableBatchError, match="positive integers"):
        VariableBatchLayout.build((("request", True),))
