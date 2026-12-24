"""Actual native WebSocket/graph owner with the deployed original VAD backend.

Requires verified real PCM protocol fixtures and the native capability component.
No Python probability provider or synthetic native replacement is used.
"""
import asyncio
import base64
import json
import hashlib
import os
from pathlib import Path
from functools import lru_cache
import aiohttp
import pytest
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.role import RoleImpl, NullMemoryManager
from omni_flow.control_flow.sdk.graph import compile_graph, Dependency, StructuredGraph, GraphCallNode, InterfaceNode
from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.examples.minicpmo_4_5.entry import MiniCPMO45Entry
from omni_flow.compute_flow.entry.http_adapter import HttpServer


@lru_cache(maxsize=1)
def real_audio():
    source = os.environ.get('OMNI_FLOW_REALTIME_PROTOCOL_AUDIO')
    if not source:
        pytest.skip('OMNI_FLOW_REALTIME_PROTOCOL_AUDIO manifest not configured in static environment')
    with Path(source).open() as stream:
        manifest = json.load(stream)
    if manifest['version'] != 1 or manifest['provider'] != 'silero' or manifest['onnx'] is not True:
        raise ValueError('protocol fixtures must use the actual Silero ONNX contract')
    assets = os.environ.get('OMNI_FLOW_REALTIME_MEDIA_MANIFEST')
    if not assets or hashlib.sha256(Path(assets).read_bytes()).hexdigest() != manifest['native_assets_sha256']:
        raise ValueError('protocol audio and native asset evidence are not paired')
    result = {}
    for name in ('speech_begin', 'speech_end', 'utterance', 'retained_barge_suffix'):
        row = manifest[name]
        raw = Path(row['path']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['sha256'] or len(raw) % 2:
            raise ValueError(f'invalid real PCM fixture {name}')
        result[name] = raw
    return result


class Entry(EntryImpl):
    OUTPUT_PROTOCOLS = {}
    def __init__(self, model):
        self.model = model
        graph = 'chat' if model == 'qwen3_omni' else 'send_request'
        marker = 'Placeholder(name="input_request")'
        root = GraphCallNode(role='entry', call_name=graph, inputs_or=[[Dependency(source=marker, local_name=marker)]])
        frame = InterfaceNode(role='entry', interface_name='frame', inputs_or=[[
            Dependency(source=root.full_name, source_output='input_request', local_name='input_request')]])
        names = ['output_text', 'output_tokens', 'step', 'audio_parts', 'sample_rate', 'decoder_metadata', 'decoded_sequence_no']
        root.wait_outputs_or = [[Dependency(source=frame.full_name, source_output=name, local_name=name) for name in names]]
        plan = compile_graph(StructuredGraph(roles=['entry'], interface_nodes={frame.full_name: frame},
            graph_call_nodes={root.full_name: root}, all_nodes=[root, frame]))
        RoleImpl.__init__(self, 'entry', '', {'max_running_requests': 32}, _test_mode=True,
                          _compiled_plans={'speech': plan}, memory_manager=NullMemoryManager())
        self.outer_http_server = None
        self.requests = []
        self.GRAPH_HTTP_PLAYBACK = None if model == 'qwen3_omni' else MiniCPMO45Entry.GRAPH_HTTP_PLAYBACK
        registry = self._playback_registry()
        from omni_flow.deploy.realtime_media.assets import native_asset_configuration
        self.compute = native().RealtimeMediaComputeService(json.dumps(native_asset_configuration('silero')),
            playback=registry.native_service() if registry else None)
        real_audio()  # verified before request-time Python IO traps are installed

        self.options = {'model': model, 'transport': {'voice': 'Ethan'}, 'vad': {}, 'video': {},
            'vad_profiles': {profile: {'min_speech_ms': 0.25, 'min_silence_ms': 0.25, 'pre_roll_ms': 0.25}
                             for profile in ['standard', 'noise_resistant']},
            'sampling_params': {}, 'talker_sampling_params': {},
            'playback': {'codec_chunk_frames': 5, 'alignment_lag_tokens': 0},
            'playback_schema': self.GRAPH_HTTP_PLAYBACK}
        self.graph = graph

    def route(self):
        return self.bind_rust_implementation(self.model + '.realtime.v1', self.options,
            graph_names=(self.graph,), forward_service=self.compute.native_service())

    async def frame(self, meta, inputs):
        body = inputs['input_request']
        self.requests.append(body)
        if hasattr(self, 'body'):
            async for frame in self.body(meta, inputs):
                yield frame
            return
        if body['input_extra_infos']['realtime_prefill']:
            return
        yield {'output_text': 'hello', 'output_tokens': [10, 11], 'step': [20, 21],
               'audio_parts': [0.25, -0.25], 'sample_rate': 24000,
               'decoder_metadata': {'text_token_end': 2, 'thinker_step': 21, 'talker_step': 9},
               'decoded_sequence_no': 0}


async def through(ws, kind):
    frames = []
    while True:
        frame = await asyncio.wait_for(ws.receive_json(), 5)
        frames.append(frame)
        assert frame['type'] != 'error', frame
        if frame['type'] == kind:
            return frames


async def utterance(ws):
    await ws.send_json({'type': 'input_audio_buffer.append',
                       'audio': base64.b64encode(real_audio()['utterance']).decode()})


@pytest.mark.parametrize('model', ['qwen3_omni', 'minicpmo'])
def test_native_turn_ack_cancel_and_reset(model):
    async def scenario():
        entry = Entry(model)
        entry.start()
        entry._install_cancel_coordinator(asyncio.get_running_loop())
        route = entry.route()
        async def forbidden(*args, **kwargs):
            raise AssertionError('Python graph orchestration must not run')
        entry.graph_call_with_cancel = entry.start_graph_call = entry.cancel_graph_call = forbidden
        server = HttpServer('127.0.0.1', 0, loop=asyncio.get_running_loop())
        server.register_route('GET', '/realtime', route)
        server.start()
        try:
            async with aiohttp.ClientSession() as client:
                async with client.ws_connect(f'http://127.0.0.1:{server.get_actual_port()}/realtime?session_id=speech') as ws:
                    assert (await ws.receive_json())['type'] == 'session.created'
                    await ws.send_json({'type': 'invalid.event'})
                    error = await ws.receive_json()
                    assert error['type'] == 'error' and error['fatal'] is False
                    assert error['session_id'] == 'speech' and error['message']
                    await utterance(ws)
                    frames = await through(ws, 'response.done')
                    audio = next(f for f in frames if f['type'] == 'response.audio.delta')
                    assert base64.b64decode(audio['audio']) == b'\xff\x1f\x01\xe0'
                    assert next(f for f in frames if f['type'] == 'response.text.delta')['text'] == 'hello'
                    await ws.send_json({'type': 'input_audio_buffer.commit'})
                    committed = (await through(ws, 'input_audio_buffer.committed'))[-1]
                    assert committed['queued_turns'] == 0
                    await through(ws, 'input_audio_buffer.drained')
                    generation = audio['generation_id']
                    if model == 'qwen3_omni':
                        ack = {'audio_seq': audio['audio_seq'], 'played_samples': 1}
                    else:
                        ack = {'playback_step': audio['playback_step']}
                    await ws.send_json({'type': 'playback.ack', 'generation_id': generation, **ack})
                    await through(ws, 'playback.acknowledged')
                    if model == 'qwen3_omni':
                        await ws.send_json({'type': 'response.cancel', 'generation_id': generation})
                        cancelled = (await through(ws, 'response.cancelled'))[-1]
                        assert cancelled['rollback_step'] == 21
                    await ws.send_json({'type': 'session.reset'})
                    await through(ws, 'session.reset')
                    await utterance(ws)
                    await through(ws, 'response.done')
                    assert entry.requests[-1]['step'] == 0
                    if model == 'minicpmo':
                        assert entry.requests[-1]['talker_step'] == 0
                    await ws.send_json({'type': 'session.close'})
                    assert (await ws.receive()).type == aiohttp.WSMsgType.CLOSE
        finally:
            await server.aclose()
            await entry.stop_async()
        statistics = json.loads(entry.compute.statistics())
        assert statistics['active_instances'] == 0
        assert statistics['python_calls'] == 0
    asyncio.run(scenario())


@pytest.mark.parametrize('model,rollback', [('qwen3_omni', 16), ('minicpmo', 19)])
@pytest.mark.parametrize('completed,late_result', [(False, False), (True, False), (False, True), (False, 'failure')])
def test_native_barge_in_retains_speech_and_joins_physical_drain(model, rollback, completed, late_result):
    run_barge_in(model, rollback, completed, late_result)


def run_barge_in(model, rollback, completed, late_result):
    async def scenario():
        entry = Entry(model)
        closing, release = asyncio.Event(), asyncio.Event()
        async def body(meta, inputs):
            yield {'output_text': 'first', 'output_tokens': [10, 11], 'step': [20, 21],
                   'audio_parts': [0.1, 0.2], 'sample_rate': 24000,
                   'decoder_metadata': {'text_token_end': 2, 'thinker_step': 21, 'talker_step': 9},
                   'decoded_sequence_no': 0}
            if len(entry.requests) == 1 and not completed:
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    pass
                finally:
                    closing.set()
                    cleanup = asyncio.create_task(release.wait())
                    while not cleanup.done():
                        try:
                            await asyncio.shield(cleanup)
                        except asyncio.CancelledError:
                            pass
                if late_result == 'failure':
                    raise RuntimeError('decoder failed after cancellation')
                if late_result:
                    yield {'output_text': 'late text must be drained', 'audio_parts': [0.9]}
        entry.body = body
        entry.start()
        entry._install_cancel_coordinator(asyncio.get_running_loop())
        server = HttpServer('127.0.0.1', 0, loop=asyncio.get_running_loop())
        server.register_route('GET', '/realtime', entry.route())
        server.start()
        try:
            async with aiohttp.ClientSession() as client:
                async with client.ws_connect(f'http://127.0.0.1:{server.get_actual_port()}/realtime?session_id=barge') as ws:
                    await through(ws, 'session.created')
                    await utterance(ws)
                    frames = await through(ws, 'response.done' if completed else 'response.audio.delta')
                    generation = next(f for f in frames if f['type'] == 'response.audio.delta')['generation_id']
                    await ws.send_json({'type': 'input_audio_buffer.append', 'audio': base64.b64encode(real_audio()['speech_begin']).decode()})
                    speech = (await through(ws, 'input_audio_buffer.speech_started'))[-1]
                    assert speech['barge_in_candidate_generation_id'] == generation
                    await ws.send_json({'type': 'response.cancel', 'generation_id': generation})
                    if not completed:
                        await asyncio.wait_for(closing.wait(), 5)
                        with pytest.raises(asyncio.TimeoutError):
                            await ws.receive(timeout=0.05)
                        release.set()
                    cancelled = (await through(ws, 'response.cancelled'))[-1]
                    assert cancelled.get('rollback_step', cancelled.get('thinker_step')) == rollback
                    await ws.send_json({'type': 'input_audio_buffer.append', 'audio': base64.b64encode(real_audio()['speech_end']).decode()})
                    await through(ws, 'response.done')
                    assert len(entry.requests) == 2
                    assert entry.requests[-1]['step'] == rollback
                    if model == 'qwen3_omni':
                        assert entry.requests[-1]['input_extra_infos']['realtime_previous_token_id'] is None
                    content = entry.requests[-1]['messages'][-1]['content']
                    audio = next(p for p in content if p['type'] == 'audio_url')['audio_url']['url']
                    assert base64.b64decode(audio.split(',')[1]).endswith(real_audio()['retained_barge_suffix'])
        finally:
            release.set()
            await server.aclose()
            await entry.stop_async()
    asyncio.run(scenario())


@pytest.mark.parametrize('model', ['qwen3_omni', 'minicpmo'])
@pytest.mark.parametrize('fails', [False, True])
def test_prefill_commit_joins_owner_and_failure_does_not_poison_turn(model, fails):
    async def scenario():
        entry = Entry(model)
        entry.options['prefill'] = {'enabled': True, 'interval_ms': 1, 'min_audio_ms': 0,
            'min_audio_growth_ms': 0, 'min_video_frames': 0, 'min_video_growth_frames': 0,
            'max_prefills_per_turn': 2}
        entered, closing, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        async def body(meta, inputs):
            if inputs['input_request']['input_extra_infos']['realtime_prefill']:
                entered.set()
                if fails:
                    raise RuntimeError('prefill probe failure')
                try:
                    await asyncio.Future()
                finally:
                    closing.set()
                    cleanup = asyncio.create_task(release.wait())
                    while not cleanup.done():
                        try:
                            await asyncio.shield(cleanup)
                        except asyncio.CancelledError:
                            pass
            else:
                yield {'output_text': 'committed', 'output_tokens': [7], 'step': [8]}
        entry.body = body
        entry.start()
        entry._install_cancel_coordinator(asyncio.get_running_loop())
        server = HttpServer('127.0.0.1', 0, loop=asyncio.get_running_loop())
        server.register_route('GET', '/realtime', entry.route())
        server.start()
        try:
            async with aiohttp.ClientSession() as client:
                async with client.ws_connect(f'http://127.0.0.1:{server.get_actual_port()}/realtime?session_id=prefill') as ws:
                    await through(ws, 'session.created')
                    speech = {'type': 'input_audio_buffer.append', 'audio': base64.b64encode(real_audio()['speech_begin']).decode()}
                    await ws.send_json(speech)
                    await through(ws, 'input_audio_buffer.speech_started')
                    await asyncio.sleep(0.01)
                    await ws.send_json(speech)
                    await through(ws, 'input_audio_buffer.prefill_started')
                    await asyncio.wait_for(entered.wait(), 5)
                    assert entry.requests[0]['sampling_params']['max_new_tokens'] == 0
                    if fails:
                        failed = (await through(ws, 'input_audio_buffer.prefill_failed'))[-1]
                        assert 'prefill probe failure' in failed['message']
                    await ws.send_json({'type': 'input_audio_buffer.commit'})
                    if not fails:
                        await asyncio.wait_for(closing.wait(), 5)
                        assert len(entry.requests) == 1
                        with pytest.raises(asyncio.TimeoutError):
                            await ws.receive(timeout=0.05)
                        release.set()
                    frames = await through(ws, 'input_audio_buffer.drained')
                    assert any(f['type'] == 'response.done' for f in frames)
                    assert len(entry.requests) == 2
                    assert entry.requests[-1]['sampling_params']['max_new_tokens'] > 0
        finally:
            release.set()
            await server.aclose()
            await entry.stop_async()
    asyncio.run(scenario())


def test_native_official_reference_prompt_reads_file_without_python_io(tmp_path, monkeypatch):
    from pathlib import Path
    reference = tmp_path / 'voice.wav'
    reference.write_bytes(b'RIFF-native-reference')
    async def scenario():
        entry = Entry('minicpmo')
        entry.options['system_prompt'] = {'reference_audio': str(reference), 'prefix': 'prefix', 'suffix': 'suffix'}
        entry.start()
        entry._install_cancel_coordinator(asyncio.get_running_loop())
        server = HttpServer('127.0.0.1', 0, loop=asyncio.get_running_loop())
        server.register_route('GET', '/realtime', entry.route())
        server.start()
        def forbidden(*args, **kwargs):
            raise AssertionError('Python media IO must not run')
        monkeypatch.setattr(Path, 'read_bytes', forbidden)
        try:
            async with aiohttp.ClientSession() as client:
                async with client.ws_connect(f'http://127.0.0.1:{server.get_actual_port()}/realtime?session_id=voice') as ws:
                    await through(ws, 'session.created')
                    await utterance(ws)
                    frames = await through(ws, 'response.done')
                    audio = next(f for f in frames if f['type'] == 'response.audio.delta')
                    await ws.send_json({'type': 'playback.ack', 'playback_step': audio['playback_step']})
                    await through(ws, 'playback.acknowledged')
                    await utterance(ws)
                    await through(ws, 'response.done')
                    first, second = entry.requests
                    prompt = first['messages'][0]
                    assert prompt['role'] == 'system'
                    assert prompt['content'][0]['text'] == 'prefix'
                    assert base64.b64decode(prompt['content'][1]['audio_url']['url'].split(',')[1]) == b'RIFF-native-reference'
                    assert prompt['content'][2]['text'] == 'suffix'
                    assert [m['role'] for m in second['messages']] == ['user']
                    assert second['step'] == 21
                    assert second['talker_step'] == 0
        finally:
            await server.aclose()
            await entry.stop_async()
    asyncio.run(scenario())
