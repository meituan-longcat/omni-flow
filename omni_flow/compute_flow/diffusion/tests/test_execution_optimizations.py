from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading

import pytest
import torch
from torch import nn

from ..config import CompileConfig, OffloadConfig, QuantizationConfig
from omni_flow.compute_flow.utils.compile import CUDAGraphBucketRunner
from ..runtime.offload import LayerOffloadController, ModuleOffloadController
from ..runtime.packing import VariableBatchError, VariableBatchLayout
from ..runtime.quantization import QuantizationRuntimeError, quantize_linear_modules
from ..runtime.rendezvous import BoundedBatchRendezvous, RendezvousError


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
    # Assert actual quantized storage, rather than torchao's renamed wrapper
    # class (AffineQuantizedTensor in older versions, Int8Tensor in newer ones).
    weight = model.first.weight
    quantized = getattr(weight, "qdata", None)
    if quantized is None:
        quantized, _, _ = weight.tensor_impl.get_plain()
    assert quantized.dtype is torch.int8
    assert quantized.shape == weight.shape
    assert quantized.element_size() < expected.element_size()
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


@pytest.mark.parametrize("outcome", ["success", "raise", "row_error", "wrong_count"])
def test_rendezvous_drops_completed_batch_references_before_idle(outcome):
    import gc
    import weakref

    class Payload:
        pass

    references = []
    barrier = threading.Barrier(2)

    def execute(values):
        if outcome == "raise":
            raise ValueError("compute failed")
        if outcome == "wrong_count":
            return ()
        if outcome == "row_error":
            return tuple(ValueError("row failed") for _ in values)
        outputs = tuple(Payload() for _ in values)
        references.extend(weakref.ref(value) for value in outputs)
        return outputs

    rendezvous = BoundedBatchRendezvous(
        execute, max_rows=2, max_total_tokens=2, wait_ms=50,
    )

    def submit(index):
        value = Payload()
        references.append(weakref.ref(value))
        barrier.wait()
        if outcome == "success":
            rendezvous.submit(row_key=str(index), compatibility="same", current_tokens=1, value=value)
        else:
            with pytest.raises((ValueError, RuntimeError)):
                rendezvous.submit(row_key=str(index), compatibility="same", current_tokens=1, value=value)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(submit, range(2)))
        gc.collect()
        # The service stays alive. Closing the worker must not be required to
        # release a completed batch's borrowed MM views or output storage.
        assert references and all(reference() is None for reference in references)
    finally:
        rendezvous.close()


def test_rendezvous_close_fails_queued_items_and_submit_honors_timeout_and_cancel() -> None:
    started = threading.Event()
    release = threading.Event()
    executed_batches: list[tuple[int, ...]] = []

    def blocking_executor(values: tuple[int, ...]):
        executed_batches.append(values)
        started.set()
        release.wait(timeout=5.0)
        return values

    rendezvous = BoundedBatchRendezvous[int, int](
        blocking_executor, max_rows=1, max_total_tokens=4, wait_ms=0,
    )
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            in_flight = pool.submit(
                rendezvous.submit,
                row_key="r0",
                compatibility="same",
                current_tokens=1,
                value=10,
            )
            assert started.wait(timeout=2.0)

            # Timeout on queued submission unblocks and removes item from queue.
            with pytest.raises(TimeoutError, match="timed out"):
                rendezvous.submit(
                    row_key="r_timeout",
                    compatibility="same",
                    current_tokens=1,
                    value=11,
                    timeout=0.05,
                )

            # Cancel event unblocks queued submission promptly.
            cancel_ev = threading.Event()
            cancel_fut = pool.submit(
                rendezvous.submit,
                row_key="r_cancel",
                compatibility="same",
                current_tokens=1,
                value=12,
                cancel_event=cancel_ev,
            )
            threading.Timer(0.05, cancel_ev.set).start()
            with pytest.raises(RendezvousError, match="cancelled"):
                cancel_fut.result(timeout=2.0)

            # Queued item when close() runs must fail immediately with RendezvousError.
            queued_fut = pool.submit(
                rendezvous.submit,
                row_key="r_queued",
                compatibility="same",
                current_tokens=1,
                value=13,
            )
            # Wait briefly so r_queued enters _queue before close().
            deadline = threading.Event()
            deadline.wait(0.05)
            release.set()
            rendezvous.close()
            assert in_flight.result(timeout=2.0) == 10
            with pytest.raises(RendezvousError, match="closed"):
                queued_fut.result(timeout=2.0)
            assert executed_batches == [(10,)]
    finally:
        release.set()
        rendezvous.close()


def test_rendezvous_sort_failure_wakes_all_batch_callers() -> None:
    class _UncomparableKey:
        def __bool__(self):
            return True

        def __lt__(self, _other):
            raise TypeError("broken key comparator")

    rendezvous = BoundedBatchRendezvous[int, int](
        lambda values: values, max_rows=2, max_total_tokens=4, wait_ms=50,
    )
    barrier = threading.Barrier(2)

    def submit(idx: int):
        barrier.wait()
        rendezvous.submit(
            row_key=_UncomparableKey(),  # type: ignore[arg-type]
            compatibility="same",
            current_tokens=1,
            value=idx,
        )

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(submit, i) for i in range(2)]
            for fut in futs:
                with pytest.raises(TypeError, match="broken key comparator"):
                    fut.result(timeout=2.0)
    finally:
        rendezvous.close()
