"""The shared CLI renders each native SSE frame before the server continues."""
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


@pytest.mark.parametrize('input_file', [False, True])
def test_cli_consumes_first_chunk_before_later_chunks_are_released(tmp_path, input_file):
    release = threading.Event()
    state = dict(requests=[], released_by_consumer=False)
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        def log_message(self, *_): pass
        def do_POST(self):
            state['requests'].append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            first = (b': heartbeat\r\nid: first-id\r\nevent: chunk\r\n'
                     b'data: {"choices":[\r\ndata: {"delta":{"content":"first"}}]}\r\n\r\n')
            later = b'data: {"choices":[{"delta":{"content":"later"}}]}\n\ndata: [DONE]\n\n'
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Content-Length', str(len(first)+len(later)))
            self.end_headers()
            try:
                self.wfile.write(first)
                self.wfile.flush()
                state['released_by_consumer'] = release.wait(5)
                self.wfile.write(later)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError): pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01})
    thread.start()
    source = tmp_path/'input.json'
    source.write_text(json.dumps(dict(name='send_request', meta=dict(session_id='cli-session'),
        input_params=dict(input_request=dict(model='fixture', messages=[dict(role='user', content='hello')])))))
    command = [sys.executable, '-m', 'omni_flow.examples.tools.openai_chat_client',
               '--url', f'http://127.0.0.1:{server.server_port}/v1/chat/completions', '--timeout', '3']
    if input_file: command += ['--input-file', str(source)]
    process = None
    try:
        with source.open('rb') as stdin:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL if input_file else stdin,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env={key:value for key,value in os.environ.items() if key not in ('OMNI_FLOW_EXPORT_REQUEST','OMNI_FLOW_EXPORT_MODEL')})
            first = b''
            deadline = time.monotonic()+2
            while not first.endswith(b'\r\n\r\n') and time.monotonic() < deadline:
                if select.select([process.stdout], [], [], .1)[0]:
                    chunk = process.stdout.read1(65536)
                    if not chunk:
                        break
                    first += chunk
            assert first == (b': heartbeat\r\nid: first-id\r\nevent: chunk\r\n'
                             b'data: {"choices":[\r\ndata: {"delta":{"content":"first"}}]}\r\n\r\n'), 'CLI buffered or rewrote the first SSE chunk'
            assert process.poll() is None
            assert not release.is_set() and not state['released_by_consumer']
            release.set()
            later, error = process.communicate(timeout=5)
            assert process.returncode == 0, error.decode()
            assert b'later' in later and b'[DONE]' in later
        assert state['released_by_consumer']
        assert state['requests'][0]['metadata'] == {'session_id':'cli-session'}
        assert state['requests'][0]['messages'] == [{'role':'user','content':'hello'}]
    finally:
        release.set()
        if process is not None and process.poll() is None:
            process.kill();process.wait()
        server.shutdown();server.server_close();thread.join(5)


def test_export_contract_remains_offline_with_bound_model(tmp_path):
    exported = tmp_path/'export.json'
    envelope = dict(name='send_request', meta=dict(session_id='export-session'),
        input_params=dict(input_request=dict(messages=[dict(role='user', content='hello')])) )
    result = subprocess.run([sys.executable, '-m', 'omni_flow.examples.tools.openai_chat_client',
        '--url', 'http://127.0.0.1:1/v1/chat/completions', '--export-plan', str(exported)],
        input=json.dumps(envelope), text=True, capture_output=True, timeout=5,
        env=dict(os.environ, OMNI_FLOW_EXPORT_MODEL='fixture', OMNI_FLOW_BENCHMARK_CLIENT='/missing/native-client'))
    assert result.returncode == 0, result.stderr
    value = json.loads(exported.read_text())
    assert value['export_contract'] == 'wire-request-v1' and value['framing'] == 'sse'
    assert value['payload']['model'] == 'fixture'
    assert value['payload']['metadata'] == {'session_id':'export-session'}
    assert result.stdout == ''
