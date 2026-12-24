"""Every CUDA owner uses one static-buffer completion contract."""
import pytest
import torch
from omni_flow.compute_flow.utils.cuda_graph import BoundedKeys


def test_failed_shape_cache_is_bounded():
    keys = BoundedKeys(4)
    for i in range(10000):
        keys.add(('shape', i))
    assert len(keys) == 4 and list(keys) == [('shape', i) for i in range(9996, 10000)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA')
@pytest.mark.parametrize('owner', ['encoder', 'decoder', 'diffusion'])
def test_graph_owners_preserve_outputs_between_streams(owner):
    from omni_flow.compute_flow.encoder.cuda_graph import EncoderCUDAGraphRunner
    from omni_flow.compute_flow.decoder.graph import DecoderCUDAGraphRunner
    from omni_flow.compute_flow.utils.compile import CUDAGraphBucketRunner
    from omni_flow.compute_flow.utils.compile_config import CompileConfig
    runner = {'encoder': lambda: EncoderCUDAGraphRunner(enabled=True),
              'decoder': lambda: DecoderCUDAGraphRunner(enabled=True),
              'diffusion': lambda: CUDAGraphBucketRunner(CompileConfig(mode='cuda_graph', max_capture_buckets=4))}[owner]()
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    retained = []
    try:
        for index in range(12):
            batch = 1 + index % 3
            with torch.cuda.stream(streams[index % 2]):
                x = torch.full((batch, 12), float(index), device='cuda')[:, ::2]
                fn = lambda values: values['x'].square() + 3
                if owner == 'decoder':
                    assert runner.capture(batch, {'x': x}, fn)
                retained.append((runner.run(batch, {'x': x}, fn), index))
        runner.clear()
        for result, index in retained:
            torch.testing.assert_close(result, torch.full_like(result, index ** 2 + 3))
    finally:
        runner.clear()


@pytest.mark.parametrize('drain_fails', [False, True])
def test_failed_capture_restores_caller_stream_even_if_graph_exit_raises(monkeypatch, drain_fails):
    from contextlib import contextmanager, nullcontext
    from omni_flow.compute_flow.utils.cuda_graph import capture_tensor_graph

    class Stream:
        def wait_stream(self, other):
            pass

        def synchronize(self):
            if state['capturing'] and drain_fails:
                raise RuntimeError('drain failed')

    caller, capture = Stream(), Stream()
    state = {'stream': caller, 'capturing': False}

    @contextmanager
    def stream_context(stream):
        previous = state['stream']
        state['stream'] = stream
        try:
            yield
        finally:
            state['stream'] = previous

    class FailingGraphContext:
        def __enter__(self):
            state.update(stream=capture, capturing=True)

        def __exit__(self, *args):
            # Reproduce a framework graph context whose capture_end raises
            # before its nested stream context can restore the caller.
            raise RuntimeError('capture end failed')

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device', lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, 'Stream', lambda **kwargs: capture)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda device: state['stream'])
    monkeypatch.setattr(torch.cuda, 'stream', stream_context)
    monkeypatch.setattr(torch.cuda, 'set_stream', lambda stream: state.update(stream=stream))
    monkeypatch.setattr(torch.cuda, 'CUDAGraph', object)
    monkeypatch.setattr(torch.cuda, 'graph', lambda *args, **kwargs: FailingGraphContext())
    with pytest.raises(RuntimeError, match='drain failed' if drain_fails else 'capture end failed'):
        capture_tensor_graph({'x': torch.ones(2)}, lambda values: values['x'] + 1)
    assert state['stream'] is caller


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA')
def test_real_failed_capture_restores_stream_before_eager_work():
    from omni_flow.compute_flow.utils.cuda_graph import capture_tensor_graph

    caller = torch.cuda.Stream()
    with torch.cuda.stream(caller):
        values = {'x': torch.ones(2, device='cuda')}

        def forward(inputs):
            if torch.cuda.is_current_stream_capturing():
                torch.cuda.synchronize()  # Deliberately unsupported during capture.
            return inputs['x'] + 1

        with pytest.raises(RuntimeError):
            capture_tensor_graph(values, forward)
        assert torch.cuda.current_stream() == caller
        actual = values['x'] + 2
        caller.synchronize()
        torch.testing.assert_close(actual, torch.full_like(actual, 3))
