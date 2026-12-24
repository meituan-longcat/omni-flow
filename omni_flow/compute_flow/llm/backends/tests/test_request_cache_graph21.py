from types import SimpleNamespace as NS
import pytest
import torch
from omni_flow.compute_flow.llm.backends.sglang.request_cache import RequestCache
from omni_flow.compute_flow.llm.request_tensors import FeedbackTensorSpec
from sglang.srt.integration.request_runtime import capture_graph_inputs, replay_graph_inputs


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires actual CUDA graph replay')
def test_real_graph_replay_preserves_addresses_and_resets_padding():
    cache = RequestCache.__new__(RequestCache)
    cache.input_tensor_specs = (FeedbackTensorSpec('features', torch.float32, 2, -3),)
    cache.cuda_graph_input_buffers = {'features': torch.empty((4, 2), device='cuda')}
    cache.buffer_max_seq_len = 4
    cache.model = NS()
    runner = NS(request_cache=cache, server_args=NS(disable_overlap_schedule=False))
    cache.model_runner = runner
    graph_runner = NS(model_runner=runner, captured_req_width=1, bs=4, raw_bs=4)
    captured = NS(batch_size=4)
    capture_graph_inputs(graph_runner, captured)
    address = captured.request_cache_input['features'].data_ptr()
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for _ in range(3):
            output = captured.request_cache_input['features'] * 2
    stream.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        output = captured.request_cache_input['features'] * 2
    for rows, value in ((4, 5.), (1, 7.), (3, 9.)):
        graph_runner.raw_bs = rows
        current = NS(request_cache_input={'features': torch.full((rows, 2), value, device='cuda')},
                     seq_lens_cpu=torch.ones(rows, dtype=torch.long), reqs=[None] * rows)
        replay_graph_inputs(graph_runner, current)
        assert current.request_cache_input['features'].data_ptr() == address
        graph.replay()
        expected = torch.full((4, 2), -6.)
        expected[:rows] = value * 2
        torch.testing.assert_close(output.cpu(), expected)


def test_nonoverlap_replay_requires_bound_native_driver_inputs():
    """Non-overlap replay must reject batches missing prepared native driver inputs."""
    cache = RequestCache.__new__(RequestCache)
    cache.input_tensor_specs = (FeedbackTensorSpec('features', torch.float32, 1, -3),)
    cache.cuda_graph_input_buffers = {'features': torch.empty((4, 1))}
    runner = NS(request_cache=cache, server_args=NS(disable_overlap_schedule=True))
    graph_runner = NS(model_runner=runner, captured_req_width=1, bs=4, raw_bs=2)
    batch = NS(seq_lens_cpu=torch.tensor([1, 17]), reqs=[object(), object()])
    with pytest.raises(RuntimeError, match='bound native numerical driver'):
        replay_graph_inputs(graph_runner, batch)


@pytest.mark.parametrize('overlap', [False, True])
def test_replay_reuses_prepared_inputs_without_repeating_model_hooks(overlap):
    cache = RequestCache.__new__(RequestCache)
    cache.input_tensor_specs = (FeedbackTensorSpec('features', torch.float32, 1, -3),)
    cache.cuda_graph_input_buffers = {'features': torch.empty((4, 1))}

    def forbidden_read(*args):
        raise AssertionError('scheduler already resolved history and model input hooks')

    cache.read_from_request_cache = forbidden_read
    runner = NS(request_cache=cache, server_args=NS(disable_overlap_schedule=not overlap))
    graph_runner = NS(model_runner=runner, captured_req_width=1, bs=4, raw_bs=2)
    source = torch.tensor([[23.], [42.]])
    batch = NS(seq_lens_cpu=torch.tensor([5, 9]), reqs=[object(), object()],
               request_cache_input={'features': source, 'ready': True})
    replay_graph_inputs(graph_runner, batch)
    torch.testing.assert_close(batch.request_cache_input['features'],
                               torch.tensor([[23.], [42.], [-3.], [-3.]]))
    assert batch.request_cache_input['ready'] is True
    torch.testing.assert_close(source, torch.tensor([[23.], [42.]]))


@pytest.mark.parametrize('width', [1, 3, 5])
def test_native_token_graph_does_not_enter_external_tensor_bridge(width):
    def forbidden(*args, **kwargs):
        raise AssertionError('native token IDs are owned by the graph runner')
    cache = NS(input_tensor_specs=(), cuda_graph_capture_one_batch=forbidden,
               cuda_graph_replay=forbidden)
    graph_runner = NS(model_runner=NS(request_cache=cache), captured_req_width=width)
    # No typed-input reqs/seq_lens are required for native verify graph buffers.
    batch = NS()
    capture_graph_inputs(graph_runner, batch)
    replay_graph_inputs(graph_runner, batch)
    assert not hasattr(batch, 'request_cache_input')


def test_typed_multi_token_capture_still_rejects_unsupported_layout():
    cache = NS(input_tensor_specs=(object(),), cuda_graph_capture_one_batch=lambda *a: None)
    graph_runner = NS(model_runner=NS(request_cache=cache), captured_req_width=3)
    with pytest.raises(ValueError, match='one token per request'):
        capture_graph_inputs(graph_runner, NS())


def test_prefill_disabled_does_not_allocate_or_claim_capture_support():
    cache = RequestCache.__new__(RequestCache)
    cache.prefill_cuda_graph_enabled = False
    cache.prefill_cuda_graph_input_buffers = None
    cache.model = NS()
    assert cache.supports_prefill_cuda_graph() is False
    with pytest.raises(RuntimeError, match='disabled'):
        cache.cuda_graph_capture_prefill(NS(input_ids=torch.zeros(2)))
    assert cache.prefill_cuda_graph_input_buffers is None
    cache.prefill_cuda_graph_enabled = True
    with pytest.raises(ValueError, match='body-input adapter'):
        cache.supports_prefill_cuda_graph()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires actual prefill graph replay')
@pytest.mark.parametrize('width', [1, 3])
def test_prefill_graph_stages_variable_rows_and_recomputes_derived_positions(width):
    from sglang.srt.integration.request_runtime import capture_prefill_graph_inputs, replay_prefill_graph_inputs
    cache = RequestCache.__new__(RequestCache)
    cache.prefill_cuda_graph_enabled = True
    cache.prefill_cuda_graph_input_buffers = None
    cache.buffer_max_seq_len = 8
    cache.input_tensor_specs = (FeedbackTensorSpec('features', torch.float32, 4, -2),
                                FeedbackTensorSpec('axes', torch.int64, width, 0))
    allocations=[]
    def allocate(rows):
        allocations.append(rows)
        return {s.name:torch.empty((rows,s.dim),dtype=s.dtype,device='cuda') for s in cache.input_tensor_specs}
    cache._allocate_input_buffers=allocate
    cache.model=NS(prepare_prefill_graph_body_inputs=lambda ids, positions, batch:
        {'positions':batch.request_cache_input['axes'].transpose(0,1).contiguous()})
    runner=NS(model_runner=NS(request_cache=cache))
    static=NS(input_ids=torch.zeros(8,dtype=torch.int64,device='cuda'),positions=None)
    capture_prefill_graph_inputs(runner,static)
    addresses={k:v.data_ptr() for k,v in static.request_cache_input.items()}
    def forward():
        return static.request_cache_input['features'].sum(1)+cache.prefill_cuda_graph_body_inputs(static)['positions'].sum(0)
    stream=torch.cuda.Stream();graph=torch.cuda.CUDAGraph()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):forward()
    stream.synchronize()
    with torch.cuda.graph(graph,stream=stream):output=forward()
    for rows,value in [(8,2),(3,7),(7,11)]:
        current=NS(reqs=[object()],request_cache_input={
            'features':torch.full((rows,4),float(value),device='cuda'),
            'axes':torch.arange(rows*width,dtype=torch.int64,device='cuda').reshape(rows,width)+value})
        replay_prefill_graph_inputs(runner,current,static,rows,8)
        assert {k:v.data_ptr() for k,v in static.request_cache_input.items()}==addresses
        graph.replay()
        expected=torch.full((8,),-8.,device='cuda')
        expected[:rows]=current.request_cache_input['features'].sum(1)+current.request_cache_input['axes'].sum(1)
        torch.testing.assert_close(output,expected)
    assert allocations==[8]
