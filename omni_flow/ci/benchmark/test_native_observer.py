"""Live presentation remains outside network clocks and shares cancellation."""
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from omni_flow.utils.client import batch as native_client


@pytest.fixture
def observer_endpoint():
    sent = threading.Event()
    requests = []
    body = (b'data: '+json.dumps({'choices': [{'delta': {'content': 'x'*65536}}]}).encode()+b'\n\n')*32
    body += b'data: [DONE]\n\n'
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        def log_message(self, *_): pass
        def do_POST(self):
            requests.append(self.rfile.read(int(self.headers['Content-Length'])))
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
                self.wfile.flush()
                sent.set()
            except (BrokenPipeError, ConnectionResetError):
                pass  # An intentionally detached renderer can cancel transport.
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01})
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}/generate', sent, requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


@contextmanager
def launch_observer(url, directory):
    spec = native_client.http_spec(url, {'stream': True})
    plan = native_client.prepare_batch_plan([spec], [], concurrency=1, warmup_concurrency=1,
                                          timeout_s=3, directory=directory)
    plan_file, output = directory/'plan.json', directory/'events.json'
    plan_file.write_text(json.dumps(plan)+'\n')
    with (directory/'native.log').open('wb') as log:
        process = subprocess.Popen([native_client.executable(), '--plan', str(plan_file),
            '--output', str(output), '--events-stdout'], stdout=subprocess.PIPE, stderr=log,
            env=dict(os.environ, OMNI_BENCHMARK_PARENT_PID=str(os.getpid())))
        try:
            hello = json.loads(process.stdout.readline())
            assert hello['kind'] == 'headers' and hello['status'] == 200
            yield process, output
        finally:
            # A failed assertion must never leave the native owner or an
            # unread presentation pipe attached to this test process.
            process.stdout.close()
            if process.poll() is None:
                process.kill()
            process.wait()


def frozen_network_report(output):
    deadline = time.monotonic()+3
    while not output.is_file() and time.monotonic() < deadline:
        time.sleep(.005)
    assert output.is_file(), 'drained network report must persist before presentation finishes'
    raw = json.loads(output.read_text())
    assert len(raw['requests']) == 1
    row = raw['requests'][0]
    assert row['start_ns'] <= row['terminal_ns'] <= row['drained_ns'] <= raw['measured_drained_ns']
    return raw


def network_clock_snapshot(raw):
    row = raw['requests'][0]
    return dict(start_ns=row['start_ns'], terminal_ns=row['terminal_ns'], drained_ns=row['drained_ns'],
                measured_started_ns=raw['measured_started_ns'], measured_drained_ns=raw['measured_drained_ns'])


def test_backpressured_observer_sigterm_exits_with_reader_open_and_retains_network_report(tmp_path, observer_endpoint):
    url, sent, requests = observer_endpoint
    with launch_observer(url, tmp_path/'native') as (process, output):
        assert sent.wait(3)
        before = frozen_network_report(output)
        assert process.poll() is None  # The unread 2 MB feed backpressures stdout.
        process.terminate()
        process.wait(timeout=3)
        assert not process.stdout.closed  # EOF follows native cancellation, not reader closure.
        after = json.loads(output.read_text())
        assert not after['passed'] and after['interrupted'] and process.returncode != 0
        assert network_clock_snapshot(after) == network_clock_snapshot(before)
    assert len(requests) == 1


def test_slow_observer_success_does_not_extend_frozen_network_clocks(tmp_path, observer_endpoint):
    url, sent, requests = observer_endpoint
    with launch_observer(url, tmp_path/'native') as (process, output):
        assert sent.wait(3)
        before = frozen_network_report(output)
        assert process.poll() is None
        # Explicit presentation delay is outside the already frozen IO window.
        time.sleep(.05)
        notices = [json.loads(line) for line in process.stdout]
        process.wait(timeout=3)
        after = json.loads(output.read_text())
        assert after['passed'] and not after['interrupted'] and process.returncode == 0
        assert network_clock_snapshot(after) == network_clock_snapshot(before)
        assert sum(notice['kind'] == 'frame' for notice in notices) == 33
        assert notices[-1]['kind'] == 'drained'
    assert len(requests) == 1


def test_observer_broken_pipe_remains_failed_and_joins_transport(tmp_path, observer_endpoint):
    url, _, requests = observer_endpoint
    with launch_observer(url, tmp_path/'native') as (process, output):
        process.stdout.close()
        process.wait(timeout=3)
        assert process.returncode != 0 and output.is_file()
        raw = json.loads(output.read_text())
        assert not raw['passed']
        assert any('presentation' in error.lower() or 'broken pipe' in error.lower() for error in raw['errors'])
        row = raw['requests'][0]
        assert row['drained_ns'] >= row['start_ns']
    assert len(requests) == 1


@pytest.mark.parametrize('sink_kind', ['regular-file', 'dev-null', 'dev-full'])
def test_observer_stdout_regular_and_character_files_keep_real_completion_fence(tmp_path, observer_endpoint, sink_kind):
    url, _, requests = observer_endpoint
    directory = tmp_path/'native'
    spec = native_client.http_spec(url, {'stream': True})
    plan = native_client.prepare_batch_plan([spec], [], concurrency=1, warmup_concurrency=1,
                                          timeout_s=3, directory=directory)
    plan_file, output = directory/'plan.json', directory/'events.json'
    plan_file.write_text(json.dumps(plan)+'\n')
    target = tmp_path/'presentation.jsonl' if sink_kind == 'regular-file' else Path('/dev/'+sink_kind.removeprefix('dev-'))
    with target.open('wb') as sink, (directory/'native.log').open('wb') as log:
        result = subprocess.run([native_client.executable(), '--plan', str(plan_file),
            '--output', str(output), '--events-stdout'], stdout=sink, stderr=log, timeout=5,
            env=dict(os.environ, OMNI_BENCHMARK_PARENT_PID=str(os.getpid())))
    assert output.is_file()
    raw = json.loads(output.read_text())
    assert raw['passed'] is (sink_kind != 'dev-full')
    assert (result.returncode == 0) is (sink_kind != 'dev-full')
    assert raw['requests'][0]['drained_ns'] >= raw['requests'][0]['start_ns']
    if sink_kind == 'regular-file':
        notices = [json.loads(line) for line in target.read_text().splitlines()]
        assert notices[0]['kind'] == 'headers' and notices[-1]['kind'] == 'drained'
    assert len(requests) == 1


def test_observer_does_not_change_parent_inherited_tty_file_status_flags(tmp_path):
    import fcntl
    import pty
    import select
    from .test_http_native import endpoint
    master, slave = pty.openpty()
    process = None
    release = threading.Event()
    try:
        flags = fcntl.fcntl(slave, fcntl.F_GETFL)
        body = b'data: {"choices":[{"delta":{"content":"small"}}]}\n\ndata: [DONE]\n\n'
        with endpoint(body, hold=release) as (url, _):
            directory = tmp_path/'native'
            plan = native_client.prepare_batch_plan([native_client.http_spec(url, {'stream': True})], [],
                concurrency=1, warmup_concurrency=1, timeout_s=3, directory=directory)
            plan_file, output = directory/'plan.json', directory/'events.json'
            plan_file.write_text(json.dumps(plan)+'\n')
            with (directory/'native.log').open('wb') as log:
                process = subprocess.Popen([native_client.executable(), '--plan', str(plan_file),
                    '--output', str(output), '--events-stdout'], stdout=slave, stderr=log,
                    env=dict(os.environ, OMNI_BENCHMARK_PARENT_PID=str(os.getpid())))
                line = b''
                deadline = time.monotonic()+2
                while b'\n' not in line and time.monotonic() < deadline:
                    if select.select([master], [], [], .1)[0]:
                        line += os.read(master, 4096)
                assert json.loads(line.splitlines()[0])['kind'] == 'headers'
                assert process.poll() is None and not release.is_set()
                assert fcntl.fcntl(slave, fcntl.F_GETFL) == flags  # During active presentation.
                release.set()
                process.wait(timeout=5)
                assert process.returncode == 0
        assert fcntl.fcntl(slave, fcntl.F_GETFL) == flags  # After the owned FD has closed.
    finally:
        release.set()
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        os.close(slave)
        os.close(master)
