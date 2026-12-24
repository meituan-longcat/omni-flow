"""Checkpoint launch configuration and dataset-to-NDJSON client regressions."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from email.parser import BytesParser
from email.policy import default
import wave
from pathlib import Path

import pytest

from omni_flow.examples.qwen3_asr import benchmark_asr_seedtts as client
from omni_flow.examples.qwen3_asr import prepare_start


def make_audio(tmp_path):
    path = tmp_path / 'sample.wav'
    with wave.open(str(path), 'wb') as audio:
        audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        audio.writeframes(b'\x00\x00' * 1600)
    return path


@pytest.mark.parametrize('benchmark,language', [('seedtts', 'en'), ('seedtts', 'zh'), ('librispeech', 'en')])
def test_dataset_request_contract(tmp_path, benchmark, language):
    audio = make_audio(tmp_path)
    (tmp_path / 'manifest.jsonl').write_text(json.dumps({
        'sample_id': 'sample', 'audio_path': str(audio), 'text': 'hello',
    }) + '\n')
    # Export layout mirrors the existing seedtts/librispeech directories.
    directory = tmp_path / 'audio'
    directory.mkdir()
    audio.rename(directory / audio.name)
    sample, = client.load_audio_directory(str(directory), 1)
    args = client.parse_args(['--port', '8181', '--benchmark', benchmark, '--lang', language,
                              '--audio-dir', str(directory)])
    request = client._build_payload(args, sample)['input_params']['input_request']
    assert request['language'] == language
    assert request['return_timestamps'] is True
    assert request['sampling_params']['temperature'] == 0.01
    assert 'stop_token_ids' not in request['sampling_params']
    assert request['messages'][0]['content'][0]['audio_url']['url'] == (directory / audio.name).as_uri()


@pytest.mark.parametrize('requested,present,success', [(True, True, True), (True, False, False), (False, False, True)])
def test_terminal_alignment_response(tmp_path, requested, present, success):
    audio=make_audio(tmp_path)
    args=client.parse_args(['--port','8181','--audio-transport','file-url','--native-output-dir',str(tmp_path/'native')]+
        ([] if requested else ['--no-return-timestamps']))
    timestamps=[{'content':'hello','start_time':0,'end_time':80}]
    observed=[]
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*args):pass
        def do_POST(self):
            body=self.rfile.read(int(self.headers['Content-Length']))
            message=BytesParser(policy=default).parsebytes(('Content-Type: '+self.headers['Content-Type']+'\r\nMIME-Version: 1.0\r\n\r\n').encode()+body)
            fields={part.get_param('name',header='content-disposition'):part.get_payload(decode=True) for part in message.iter_parts()}
            observed.append(fields)
            reply={'text':'hello',**({'timestamps':timestamps} if present else {})}
            payload=json.dumps(reply).encode();self.send_response(200);self.send_header('Content-Length',str(len(payload)));self.end_headers()
            self.wfile.write(payload)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever);thread.start()
    args.host='127.0.0.1';args.port=server.server_port
    try:
        rows,wall=client.run_asr_transcription([client.SampleInput('sample','hello',str(audio),'')],args=args,concurrency=1)
    finally:server.shutdown();server.server_close();thread.join(3)
    result,=rows
    assert len(observed)==1 and wall>0
    fields=observed[0]
    assert json.loads(fields['return_timestamps']) is requested
    assert int(fields['max_new_tokens'])==args.max_new_tokens
    assert fields['file']==audio.read_bytes()
    assert result.is_success is success,result.error
    assert result.timestamps==(timestamps if present else None)
    assert Path(result.native_evidence['raw_events_file']).is_file()
    if success:assert result.text=='hello'
    else:assert 'timestamps missing' in result.error


def test_prepare_uses_real_boolean_and_keeps_base_config(tmp_path, monkeypatch):
    for name, model_type in [('asr', 'qwen3_asr'), ('aligner', 'qwen3_forced_aligner')]:
        root = tmp_path / name
        root.mkdir()
        for filename in ['preprocessor_config.json', 'tokenizer_config.json', 'tokenizer.json', 'model.safetensors']:
            (root / filename).write_text('{}')
        (root / 'config.json').write_text(json.dumps({'thinker_config': {'model_type': model_type}}))
    monkeypatch.setenv('OMNI_FLOW_MODEL_ROOT', str(tmp_path / 'asr'))
    monkeypatch.setenv('OMNI_FLOW_FORCED_ALIGNER_MODEL_ROOT', str(tmp_path / 'aligner'))
    monkeypatch.setenv('OMNI_FLOW_FORCED_ALIGNER_ENABLED', '1')
    base = Path(prepare_start.__file__).with_name('config.yaml')
    original = base.read_text()
    config = prepare_start.prepare(base)
    assert config['audio_encoder']['backend_params']['forced_aligner']['enabled'] is True
    assert base.read_text() == original
    # Disabled alignment must not require any aligner files.
    monkeypatch.setenv('OMNI_FLOW_FORCED_ALIGNER_ENABLED', '0')
    monkeypatch.setenv('OMNI_FLOW_FORCED_ALIGNER_MODEL_ROOT', str(tmp_path / 'missing'))
    assert prepare_start.prepare(base)['audio_encoder']['backend_params']['forced_aligner']['enabled'] is False
    (tmp_path / 'asr' / 'model.safetensors').unlink()
    with pytest.raises(ValueError, match='weights'):
        prepare_start.prepare(base)


def test_evaluation_retains_timestamps(monkeypatch):
    timestamps = [{'content': 'hello', 'start_time': 0, 'end_time': 80}]
    sample = client.SampleInput('sample', 'hello', '/data/sample.wav', '')
    result = client.RequestResult('sample', text='hello', is_success=True,
                                  audio_duration_s=1, latency_s=0.1,
                                  timestamps=timestamps, timestamp_unit='ms')
    monkeypatch.setattr(client, '_score', lambda *args: client.ScoredOutput(
        'sample', 'hello', hypothesis='hello', ref_norm='hello', hyp_norm='hello',
        hits=1, audio_duration_s=1, latency_s=0.1, is_success=True,
    ))
    report = client.build_asr_eval_results([sample], [result], 0.1, 'en',
        model_path='qwen3-asr', concurrency=1, include_stream_metrics=True)
    record, = report['per_sample']
    assert record['timestamps'] == timestamps
    assert record['timestamp_unit'] == 'ms'
    assert record['hyp_text'] == 'hello'
