"""Terminal side inputs must join final text in one native graph occurrence."""
import asyncio
from pathlib import Path

import pytest

from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.protocol import RequestKey, ResultKind


@pytest.mark.parametrize('merged_finish', [False, True])
@pytest.mark.parametrize(
    'graph',
    [
        g
        for g in ('qwen3_asr/graph.py', 'llama_asr/graph.py', 'llama_moe_asr/graph.py')
        if (Path(__file__).resolve().parents[4] / 'examples' / g).is_file()
    ],
)
def test_terminal_side_inputs_reach_real_asr_graph(graph, merged_finish):
    async def scenario():
        qwen = graph.startswith('qwen3_asr/')
        parser = GraphParser(str(Path('omni_flow/examples') / graph))
        config = parser.structured_graph.interface_nodes['llm.interface.generate'].config
        side_name = 'alignment_audio' if qwen else 'ctc_encoder_out'
        auxiliary = 'owned-audio-feature-reference'
        async def parse(inputs):
            yield dict(audio='wave', hash_id='h', pad_token_id=0,
                       modality_offset=0, modality_source_length=1)
            yield dict(full_text_ids=[1], modality_count=1, request_step=0,
                       max_new_tokens=2, sampling_params={}, input_extra_infos={},
                       return_timestamps=True, alignment_language='English')
        async def encode(inputs):
            return dict(audio_emb=auxiliary, **{side_name: auxiliary})
        async def generate(inputs):
            # This test isolates the actual ASR graph wiring. Native export
            # selection/collision/failure are exercised in assembly_fields.rs
            # and HistorySequenceTest's native service exports case.
            exports = dict(return_timestamps=[True], alignment_language=['English'],
                **{side_name: [auxiliary]})
            terminal = dict(full_output_text='hello', **{target: exports[source]
                for source, target in config['terminal_output_fields'].items()})
            assert set(config['terminal_output_fields'].values()) <= terminal.keys()
            frame = dict(output_text='hello', output_tokens=[1], step=0)
            if merged_finish:
                frame.update(terminal)
            yield frame
            if not merged_finish:
                yield dict(terminal, finish=True)
        aligned = []
        async def align(inputs):
            aligned.append(inputs)
            return {'timestamps': 'aligned'}
        engine = ControlFlowEngine(parser.compile(), {
            'entry.interface.parse_request': parse, 'audio_encoder.interface.encode': encode,
            'llm.interface.generate': generate, 'audio_encoder.interface.align': align,
        })
        try:
            handle = await engine.start_graph_call(RequestKey('s', 'r'),
                'entry.graph_call.send_request', {'input_request': {}})
            results = await asyncio.wait_for(handle.drain(), 10)
            assert len(aligned) == 1, [(item.kind, item.data) for item in results]
            assert aligned[0]['full_output_text'] == 'hello'
            assert aligned[0]['return_timestamps'] == [True]
            assert aligned[0]['alignment_audio' if qwen else 'encoder_states'] == [auxiliary]
            assert [item.kind for item in results] == [ResultKind.WAIT,
                ResultKind.BUSINESS_FINISH, ResultKind.SYSTEM_FINISH]
            assert results[1].data == {'timestamps': 'aligned'}
            assert results[-1].success
        finally:
            await engine.close()
    asyncio.run(scenario())
