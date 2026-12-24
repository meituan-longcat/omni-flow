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


@pytest.fixture
def fake_cuda(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    events = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: events.append("sync"))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty"))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return {"x": SimpleNamespace(device=torch.device("cuda:0"), shape=(1,), dtype=torch.float32)}, events


def test_full_cache_eager_oom_releases_live_graphs_before_retry(fake_cuda):
    import weakref
    from omni_flow.compute_flow.encoder.cuda_graph import _CapturedGraph

    inputs, events = fake_cuda
    runner = EncoderCUDAGraphRunner(enabled=True, max_entries=1)
    captured = _CapturedGraph(graph=object(), inputs=inputs, output=None)
    graph_ref = weakref.ref(captured)
    runner._graphs["old-shape"] = captured
    del captured
    attempts = []

    def forward(values):
        attempts.append(1)
        if graph_ref() is not None:
            raise torch.cuda.OutOfMemoryError("graph private pools occupy memory")
        assert events == ["sync", "empty"]
        return torch.tensor([3.0])

    result = runner.run("new-shape", inputs, forward)
    assert torch.equal(result, torch.tensor([3.0]))
    assert len(attempts) == 2
    assert runner.captured_keys == ()


def test_capture_oom_drops_failed_frame_before_eager_retry(fake_cuda, monkeypatch):
    import weakref

    inputs, events = fake_cuda
    runner = EncoderCUDAGraphRunner(enabled=True, min_hits_before_capture=1)
    refs = []

    class CaptureAllocation:
        pass

    def capture(values, forward):
        allocation = CaptureAllocation()
        refs.append(weakref.ref(allocation))
        raise torch.cuda.OutOfMemoryError("capture allocation failed")

    monkeypatch.setattr(runner, "_capture", capture)

    def forward(values):
        assert refs and refs[0]() is None
        assert events == ["sync", "empty"]
        return torch.tensor([4.0])

    assert torch.equal(runner.run("shape", inputs, forward), torch.tensor([4.0]))
    assert "shape" in runner._disabled_keys


def test_graph_pressure_retries_once_and_propagates_real_oom(fake_cuda):
    from omni_flow.compute_flow.encoder.cuda_graph import _CapturedGraph

    inputs, events = fake_cuda
    runner = EncoderCUDAGraphRunner(enabled=True, max_entries=1)
    runner._graphs["old"] = _CapturedGraph(graph=object(), inputs=inputs, output=None)
    attempts = []

    def forward(values):
        attempts.append(1)
        raise torch.cuda.OutOfMemoryError("eager itself does not fit")

    with pytest.raises(torch.cuda.OutOfMemoryError, match="eager itself"):
        runner.run("new", inputs, forward)
    assert len(attempts) == 2
    assert events == ["sync", "empty"]


def test_graph_runner_does_not_retry_non_memory_error(fake_cuda, monkeypatch):
    inputs, events = fake_cuda
    runner = EncoderCUDAGraphRunner(enabled=True, max_entries=0)

    def forward(values):
        raise ValueError("invalid model input")

    with pytest.raises(ValueError, match="invalid model input"):
        runner.run("shape", inputs, forward)
    assert events == []


def test_failed_capture_drops_frame_before_eager_fallback(fake_cuda, monkeypatch):
    import weakref
    inputs, _ = fake_cuda
    runner = EncoderCUDAGraphRunner(enabled=True, min_hits_before_capture=1)
    refs = []
    class Temporary:
        pass
    def capture(values, forward):
        temporary = Temporary()
        refs.append(weakref.ref(temporary))
        raise RuntimeError("capture unsupported")
    def forward(values):
        assert refs[0]() is None
        return torch.tensor([9.0])
    monkeypatch.setattr(runner, "_capture", capture)
    assert runner.run("key", inputs, forward).item() == 9
    assert runner.captured_keys == ()


def test_min_hits_before_capture_defers_one_shot_shapes(fake_cuda, monkeypatch):
    inputs, _ = fake_cuda
    runner = EncoderCUDAGraphRunner(enabled=True, min_hits_before_capture=2)
    captured_calls = []
    eager_calls = []

    def fake_capture(values, forward):
        captured_calls.append(1)
        return object()

    monkeypatch.setattr(runner, "_capture", fake_capture)
    monkeypatch.setattr(
        "omni_flow.compute_flow.encoder.cuda_graph.inputs_match",
        lambda captured, values: True,
    )
    monkeypatch.setattr(
        "omni_flow.compute_flow.encoder.cuda_graph.replay_tensor_graph",
        lambda captured, values: torch.tensor([7.0]),
    )

    def forward(values):
        eager_calls.append(1)
        return torch.tensor([5.0])

    assert runner.run("shape-a", inputs, forward).item() == 5.0
    assert runner.captured_keys == ()
    assert len(eager_calls) == 1 and len(captured_calls) == 0

    assert runner.run("shape-b", inputs, forward).item() == 5.0
    assert runner.captured_keys == ()
    assert len(eager_calls) == 2 and len(captured_calls) == 0

    assert runner.run("shape-a", inputs, forward).item() == 7.0
    assert runner.captured_keys == ("shape-a",)
    assert len(captured_calls) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_capture_allows_independent_background_cuda_allocation():
    import threading
    runner = EncoderCUDAGraphRunner(
        enabled=True, warmup_steps=1, min_hits_before_capture=1, verify_replay=True
    )
    inputs = {"x": torch.ones(8, device="cuda")}
    start, done = threading.Event(), threading.Event()
    errors = []
    device = inputs["x"].device
    stream = torch.cuda.Stream(device=device)
    def allocate():
        try:
            assert start.wait(20)
            with torch.cuda.device(device), torch.cuda.stream(stream):
                # Large enough to require fresh allocator storage in this test.
                other = torch.empty(1 << 24, device=device)
                other.fill_(3)
                stream.synchronize()
                del other
        except BaseException as error:
            errors.append(error)
        finally:
            done.set()
    worker = threading.Thread(target=allocate)
    worker.start()
    def forward(values):
        if torch.cuda.is_current_stream_capturing():
            start.set()
            assert done.wait(20)
        return values["x"] + 1
    try:
        result = runner.run("capture", inputs, forward)
        assert not errors, errors
        assert runner.captured_keys == ("capture",)
        torch.testing.assert_close(result, inputs["x"] + 1)
        inputs["x"].fill_(4)
        torch.testing.assert_close(runner.run("capture", inputs, forward), inputs["x"] + 1)
    finally:
        start.set()
        worker.join(25)
        assert not worker.is_alive()
