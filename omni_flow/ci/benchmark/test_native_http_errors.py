"""Native HTTP failures preserve bounded wire diagnostics and physical drain."""
import base64
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from omni_flow.utils.client import batch as native_client


@pytest.mark.parametrize('framing,body', [('sse',b'upstream unavailable'),('ndjson',b'<html>bad gateway</html>'),('json',b'x'*10000),('json',b'')])
def test_error_body_is_not_success_protocol(tmp_path, framing, body):
    seen=[]
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*args): pass
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            self.send_response(502)
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            self.wfile.write(body);self.wfile.flush()
            seen.append(True)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever);thread.start()
    try:
        raw=native_client.run_batch([dict(url=f'http://127.0.0.1:{server.server_port}/generate',
            body=b'{}',framing=framing,terminal='[DONE]' if framing in {'sse','ndjson'} else None)],[],
            concurrency=1,warmup_concurrency=1,timeout_s=3,directory=tmp_path/'native')
        assert not raw['passed'] and seen
        row=raw['requests'][0]
        assert row['status']==502 and 'HTTP 502' in row['error']
        assert row['events']==[]
        metadata=row['protocol_metadata']
        assert base64.b64decode(metadata['http_error_body_base64'])==body[:8192]
        assert metadata['http_error_body_truncated']==str(len(body)>8192).lower()
        assert int(metadata['response_body_bytes'])==len(body)
        assert row['start_ns']<=row['headers_ns']<=row['drained_ns']<=raw['measured_drained_ns']
    finally:
        server.shutdown();server.server_close();thread.join(5)
