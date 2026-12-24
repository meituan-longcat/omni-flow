"""Run the native PD example graph with actual, already initialized backends.

The caller retains the original MM request setup and teardown. This helper only
binds compute callbacks to the production Rust graph and checks its deliveries;
it does not replace allocation, engine cancellation, or resource ownership.
"""
from pathlib import Path

from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.utils.native_runtime.callbacks import close_async_iterator
from omni_flow.control_flow import native


async def run_native_pd_graph(prefill, decoder, pmeta, dmeta, prompt, options, *, expect_failure=False):
    graph = (Path(__file__).resolve().parents[4] / 'examples' /
             'deepseek_v2_llm_only' / 'graph_pd_native.py')
    pframes, dframes = [], []
    calls = {'p': 0, 'd': 0}
    producer_closed = False

    async def parse(inputs):
        return dict(full_text_ids=prompt, max_new_tokens=3,
                    sampling_params=options, input_extra_infos='{}')

    async def run_prefill(inputs):
        nonlocal producer_closed
        calls['p'] += 1
        iterator = prefill.generate(pmeta, inputs)
        try:
            async for frame in iterator:
                pframes.append(frame)
                yield frame
        finally:
            await close_async_iterator(iterator, native=native())
            producer_closed = True

    async def run_decode(inputs):
        calls['d'] += 1
        assert not producer_closed, 'D must start before the P receiver ACK'
        assert inputs['input_ids'] == prompt
        assert 'native_pd_bootstrap' in inputs
        iterator = decoder.generate(dmeta, inputs)
        try:
            async for frame in iterator:
                dframes.append(frame)
                yield frame
        finally:
            await close_async_iterator(iterator, native=native())

    engine = ControlFlowEngine(GraphParser(str(graph)).compile(), {
        'entry.interface.parse_request': parse,
        'llm_prefill.interface.generate': run_prefill,
        'llm.interface.generate': run_decode})
    try:
        handle = engine.start_graph_call(
            RequestKey(pmeta.session_id, 'native-pd-graph'), 'send_request',
            {'input_request': 'native-pd-validation'})
        frames = await handle.drain()
        errors = [frame.error for frame in frames if frame.kind == 'error']
        if expect_failure:
            assert errors, (frames, dframes)
            assert calls == {'p': 1, 'd': 1}, calls
            assert producer_closed and engine.context_count == 0
            print('NATIVE_PD_GRAPH_LANDING_ERROR', errors, flush=True)
            return pframes, dframes
        assert not errors, errors
        assert calls == {'p': 1, 'd': 1}, calls
        assert producer_closed and pframes[-1]['finish'], pframes
        assert sum('native_pd_bootstrap' in frame for frame in pframes) == 1
        assert dframes[-1]['finish'], dframes
        expected = dframes[-1]['full_output_tokens']
        delivered = [token for frame in frames if frame.kind == 'wait'
                     for token in frame.data.get('output_tokens', [])]
        assert delivered == expected and len(expected) == 3, (delivered, expected)
        assert engine.context_count == 0
        return pframes, dframes
    finally:
        await engine.close()


async def validate_native_pd_receiver_failure(prefill, pmeta, prompt, options):
    """Real P cleanup when the graph receiver fails before MM admission.

    This deliberately reproduces the source-ACK wait from an absent receiver.
    It does not claim coverage of cancellation during an in-flight D transfer.
    The caller still ends its original MM request after this graph has drained.
    """
    graph = (Path(__file__).resolve().parents[4] / 'examples' /
             'deepseek_v2_llm_only' / 'graph_pd_native.py')
    emitted = 0
    closed = False

    async def parse(inputs):
        return dict(full_text_ids=prompt, max_new_tokens=3,
                    sampling_params=options, input_extra_infos='{}')

    async def producer(inputs):
        nonlocal emitted, closed
        iterator = prefill.generate(pmeta, inputs)
        try:
            async for frame in iterator:
                if 'native_pd_bootstrap' in frame:
                    emitted += 1
                yield frame
        finally:
            await close_async_iterator(iterator, native=native())
            closed = True

    async def receiver(inputs):
        assert emitted == 1 and not closed
        raise RuntimeError('native-pd-receiver-fault-before-admission')

    engine = ControlFlowEngine(GraphParser(str(graph)).compile(), {
        'entry.interface.parse_request': parse,
        'llm_prefill.interface.generate': producer,
        'llm.interface.generate': receiver})
    try:
        handle = engine.start_graph_call(
            RequestKey(pmeta.session_id, 'native-pd-receiver-fault'), 'send_request',
            {'input_request': 'native-pd-failure-validation'})
        frames = await handle.drain()
        assert [frame.kind for frame in frames] == ['error'], frames
        assert 'native-pd-receiver-fault-before-admission' in frames[0].error
        assert emitted == 1 and closed
        assert engine.context_count == 0
    finally:
        await engine.close()
