"""ASR direct entry uses the same Rust batch owner and arrival boundaries."""
import json
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import pytest
from omni_flow.examples.tools import asr_request_concurrent as client


@pytest.mark.parametrize("stream,wire,passed", [
    (False, b'{"text":"hello world"}', True),
    (True, b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
           b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
           b'data: {"choices":[],"usage":{"completion_tokens":4}}\n\n'
           b'data: [DONE]\n\n', True),
    (True, b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n\n', False),
    (True, b'data: {"choices":[]}\n\n', False),
    (True, b'data: [DONE]\n\n', False),
    (True, b'data: {"error":"failed"}\n\n', False),
])
def test_direct_asr_uses_native_batch_and_validates_stream(tmp_path, stream, wire, passed):
    observed = []
    class Endpoint(BaseHTTPRequestHandler):
        def log_message(self, *_): pass
        def do_GET(self):
            assert self.path == '/v1/models'
            data = b'{"data":[{"id":"declared-asr"}]}'
            self.send_response(200)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        def do_POST(self):
            data = self.rfile.read(int(self.headers['Content-Length']))
            observed.append((self.path, data))
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream' if stream else 'application/json')
            self.send_header('Content-Length', str(len(wire)))
            self.end_headers()
            self.wfile.write(wire)
    server = ThreadingHTTPServer(('127.0.0.1',0), Endpoint)
    thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01})
    thread.start()
    audio = tmp_path / 'audio.wav'
    with wave.open(str(audio), 'wb') as output:
        output.setparams((1,2,16000,0,'NONE','not compressed'))
        output.writeframes(b'\0\0'*32000)
    args = ['--url', f'http://127.0.0.1:{server.server_port}/v1/audio/transcriptions',
            '--audio', str(audio), '--requests', '2', '--concurrency', '2', '--language', 'zh',
            '--output', str(tmp_path/'summary.json')]
    if stream: args.append('--stream')
    try:
        report = client.run(client.parse_args(args))
        assert report['passed'] is passed
        assert report['success_count'] == (2 if passed else 0)
        assert len(observed) == 2
        assert report['timing_identity'] == 'rust-client-send-to-drain-v1'
        raw = json.loads(open(report['native_events_file']).read())
        assert len(raw['requests']) == 2
        for result, row in zip(report['results'], raw['requests'], strict=True):
            assert result['e2e_ms'] == (row['drained_ns']-row['start_ns'])/1e6
            # Terminal-only usage cannot establish first-batch token alignment.
            assert result['tpot_ms'] is None
        if stream:
            assert all(path == '/v1/chat/completions' for path,_ in observed)
            for _, body in observed:
                assert json.loads(body)['language'] == 'zh'
                assert json.loads(body)['stream_options'] == {'include_usage':True}
            if passed:
                assert all(r['transcript'] == 'hello' and r['output_tokens'] == 4 for r in report['results'])
                assert all(r['ttft_ms'] >= 0 for r in report['results'])
        else:
            assert all(path == '/v1/audio/transcriptions' and b'declared-asr' in body for path,body in observed)
            assert all(r['ttft_ms'] is None for r in report['results'])
            assert all(r['audio_duration_s'] == 2 for r in report['results'])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(3)
