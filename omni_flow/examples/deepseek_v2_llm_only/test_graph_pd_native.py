"""Real Rust graph activation ordering; the callbacks simulate compute only."""
import asyncio
from pathlib import Path

from omni_flow.control_flow.sdk.graph import GraphParser, validate_static_plan
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.protocol import RequestKey

GRAPH = Path(__file__).with_name('graph_pd_native.py')


def test_native_pd_graph_has_no_prefill_terminal_dependency():
    parser = GraphParser(str(GRAPH))
    plan = parser.compile()
    assert validate_static_plan(plan) == []
    decode = parser.structured_graph.interface_nodes['llm.interface.generate']
    assert {dep.source_output for group in decode.inputs_or for dep in group} == {
        'full_text_ids', 'max_new_tokens', 'sampling_params', 'input_extra_infos',
        'native_pd_bootstrap'}
    assert plan.input_name_map('llm.interface.generate') == {'full_text_ids': 'input_ids'}


def test_native_graph_starts_decode_before_prefill_finishes_once():
    async def run():
        ack = asyncio.Event()
        prefill_done = False
        calls = []
        trace = []
        async def parse(inputs):
            trace.append("parse")
            return dict(full_text_ids=[1, 2, 3], max_new_tokens=2,
                        sampling_params={}, input_extra_infos={})
        async def prefill(inputs):
            nonlocal prefill_done
            trace.append(('prefill', inputs))
            assert inputs['input_ids'] == [1, 2, 3]
            yield {'native_pd_bootstrap': 'immutable-source-capability'}
            await ack.wait()
            prefill_done = True
            # P's ordinary final output must not activate D again.
            yield {'output_tokens': [4], 'step': 1}
        async def decode(inputs):
            trace.append(("decode", inputs))
            assert not prefill_done
            assert inputs['input_ids'] == [1, 2, 3]
            assert inputs['native_pd_bootstrap'] == 'immutable-source-capability'
            from omni_flow.compute_flow.llm.sampling import _control_value
            assert _control_value(inputs, 'sampling_params', None) == {}
            assert _control_value(inputs, 'input_extra_infos', None) == {}
            assert _control_value(inputs, 'max_new_tokens', None) == 2
            calls.append(inputs)
            ack.set()
            return dict(output_text='ok', output_tokens=[4, 5], step=2)
        engine = ControlFlowEngine(GraphParser(str(GRAPH)).compile(), {
            'entry.interface.parse_request': parse,
            'llm_prefill.interface.generate': prefill,
            'llm.interface.generate': decode})
        try:
            handle = engine.start_graph_call(RequestKey('native-pd', 'request'),
                'send_request', {'input_request': 'prompt'})
            try:
                frames = await asyncio.wait_for(handle.drain(), 5)
            except TimeoutError:
                raise AssertionError(f"native PD graph stalled: {trace}; {engine._native.snapshot()}") from None
            assert prefill_done and len(calls) == 1
            assert any(frame.data.get('output_tokens') == [4, 5] for frame in frames if frame.kind == 'wait')
            assert engine.context_count == 0
        finally:
            await engine.close()
    asyncio.run(asyncio.wait_for(run(), 10))


def test_native_graph_cancel_waits_for_both_compute_cleanup_fences():
    """The graph must retain both live PD activations through physical cleanup."""
    async def run():
        receiver_started = asyncio.Event()
        cleaning = {role: asyncio.Event() for role in ('p', 'd')}
        release = {role: asyncio.Event() for role in ('p', 'd')}
        retired = set()

        async def parse(inputs):
            return dict(full_text_ids=[1], max_new_tokens=2,
                        sampling_params={}, input_extra_infos={})

        async def prefill(inputs):
            try:
                yield {'native_pd_bootstrap': 'immutable-source-capability'}
                await asyncio.Event().wait()
            finally:
                cleaning['p'].set()
                await release['p'].wait()
                retired.add('p')

        async def decode(inputs):
            receiver_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleaning['d'].set()
                await release['d'].wait()
                retired.add('d')

        engine = ControlFlowEngine(GraphParser(str(GRAPH)).compile(), {
            'entry.interface.parse_request': parse,
            'llm_prefill.interface.generate': prefill,
            'llm.interface.generate': decode})
        try:
            handle = engine.start_graph_call(RequestKey('native-pd', 'cancel'),
                'send_request', {'input_request': 'prompt'})
            await asyncio.wait_for(receiver_started.wait(), 3)
            cancellation = asyncio.create_task(handle.cancel('cancel native PD'))
            await asyncio.wait_for(asyncio.gather(
                *(event.wait() for event in cleaning.values())), 3)
            assert not cancellation.done()
            assert engine.context_count == 1
            release['d'].set()
            await asyncio.sleep(0)
            assert not cancellation.done()
            release['p'].set()
            await asyncio.wait_for(cancellation, 3)
            assert retired == {'p', 'd'}
            assert engine.context_count == 0
        finally:
            for event in release.values():
                event.set()
            await engine.close()
    asyncio.run(asyncio.wait_for(run(), 10))


def test_decode_failure_cancels_and_drains_live_prefill():
    async def run():
        producer_drained = asyncio.Event()
        async def parse(inputs):
            return dict(full_text_ids=[1], max_new_tokens=1,
                        sampling_params={}, input_extra_infos={})
        async def prefill(inputs):
            try:
                yield {'native_pd_bootstrap': 'immutable-source-capability'}
                await asyncio.Event().wait()
            finally:
                producer_drained.set()
        async def decode(inputs):
            raise RuntimeError('receiver failed before transfer completion')
        engine = ControlFlowEngine(GraphParser(str(GRAPH)).compile(), {
            'entry.interface.parse_request': parse,
            'llm_prefill.interface.generate': prefill,
            'llm.interface.generate': decode})
        try:
            handle = engine.start_graph_call(RequestKey('native-pd', 'failure'),
                'send_request', {'input_request': 'prompt'})
            frames = await asyncio.wait_for(handle.drain(), 5)
            assert [frame.kind for frame in frames] == ['error']
            assert 'receiver failed' in frames[0].error
            assert producer_drained.is_set()
            assert engine.context_count == 0
        finally:
            await engine.close()
    asyncio.run(asyncio.wait_for(run(), 10))
