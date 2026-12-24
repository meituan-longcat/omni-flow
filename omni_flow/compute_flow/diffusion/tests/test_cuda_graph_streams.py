"""Real-device checks for shared graph buffers, shapes and ownership."""
import pytest
import torch
from ..config import CompileConfig
from omni_flow.compute_flow.utils.compile import CUDAGraphBucketRunner, CompileRuntimeError

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def runner(**kwargs):
    return CUDAGraphBucketRunner(CompileConfig(mode="cuda_graph", max_capture_buckets=4, **kwargs))


def test_exact_batch_buckets_keep_outputs_across_streams_and_strided_inputs():
    run = runner()
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    results = []
    for iteration in range(16):
        batch = 1 + iteration % 4
        with torch.cuda.stream(streams[iteration % 2]):
            x = torch.full((batch, 16), float(iteration), device="cuda")[:, ::2]
            result = run.run(batch, {"x": x}, lambda v: v["x"].square() + 3)
            results.append((result, iteration))
    run.clear()  # Must physically drain every bucket before dropping storage.
    for result, iteration in results:
        torch.testing.assert_close(result, torch.full_like(result, iteration ** 2 + 3))
    assert run.capture_count == 4
    assert run.replay_count == 16
    assert run.resident_bytes == 0


def test_bucket_budget_accounts_for_private_intermediates():
    run = runner(max_capture_bytes=1 << 20, fallback_policy="eager")
    x = torch.ones(32, device="cuda")
    result = run.run(1, {"x": x}, lambda v: (v["x"] + 2).square())
    torch.testing.assert_close(result, torch.full_like(x, 9))
    assert not run.captured_keys
    assert run.eager_count == 1


def test_keyboard_interrupt_is_not_replayed_as_eager():
    run = runner(fallback_policy="eager")
    calls = []
    def interrupted(values):
        calls.append(None)
        raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        run.run(1, {"x": torch.ones(1, device="cuda")}, interrupted)
    assert len(calls) == 1


def test_unsafe_shared_buffer_concurrency_rejected():
    with pytest.raises(CompileRuntimeError, match="single_flight"):
        runner(single_flight=False)
