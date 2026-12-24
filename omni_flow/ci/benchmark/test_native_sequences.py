"""Causal native HTTP sequences over real sockets, with immutable input assets."""
import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from omni_flow.utils.client import batch as native_client


@pytest.fixture
def sequence_endpoint():
    calls=[]
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*args): pass
        def do_POST(self):
            value=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            calls.append((self.path,value,self.client_address))
            if value.get('delay_s'):
                import time
                time.sleep(value['delay_s'])
            if self.path=='/fail':
                code,reply=503,{'error':'injected failure'}
            elif self.path=='/source':
                code,reply=200,{'reply':'observed "reply"\nfrom socket','typed':{'ids':[1,2]}}
            else:
                code,reply=200,{'received':value,'headers':{key.lower():value for key,value in self.headers.items()}}
            payload=json.dumps(reply).encode()
            self.send_response(code);self.send_header('Content-Length',str(len(payload)));self.end_headers()
            try: self.wfile.write(payload);self.wfile.flush()
            except (BrokenPipeError,ConnectionResetError): pass
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    server.daemon_threads=True
    thread=threading.Thread(target=server.serve_forever);thread.start()
    try: yield f'http://127.0.0.1:{server.server_port}',calls
    finally: server.shutdown();server.server_close();thread.join(5)


def spec(url,path,body=None):
    return dict(url=url+path,body=json.dumps(body or {}).encode(),headers={'content-type':'application/json'},
        framing='json',terminal=None)


def response(row):
    assert not row['error']
    return json.loads(base64.b64decode(row['events'][0]['data_base64']))


def test_native_sequences_bind_actual_json_reply_and_drain_each_predecessor(tmp_path,sequence_endpoint):
    url,calls=sequence_endpoint
    chains=[]
    for index in range(2):
        source=spec(url,'/source',{'chain':index})
        successor=spec(url,'/echo',{'chain':index,'messages':[{'content':'placeholder'}],'typed':None})
        successor['response_bindings']=[dict(source_request=index*2,source_json_pointer='/reply',destination_json_pointer='/messages/0/content'),
            dict(source_request=index*2,source_json_pointer='/typed',destination_json_pointer='/typed')]
        chains.append([source,successor])
    raw=native_client.run_sequences(chains,[],concurrency=2,warmup_concurrency=1,timeout_s=2,directory=tmp_path/'native')
    assert raw['passed'],raw
    rows={row['id']:row for row in raw['requests']}
    for index in range(2):
        before,after=rows[f'requests-{index*2}'],rows[f'requests-{index*2+1}']
        assert before['drained_ns']<=after['start_ns']
        assert before['lane']==after['lane']
        received=response(after)['received']
        assert received['messages'][0]['content']==response(before)['reply']
        assert received['typed']=={'ids':[1,2]}
        # The offline asset remains immutable; only the native owner's copy binds.
        template=json.loads((tmp_path/'native'/f'requests-{index*2+1:06d}.body').read_bytes())
        assert template['messages'][0]['content']=='placeholder' and template['typed'] is None
    assert len(calls)==4


def test_failed_sequence_never_sends_dependent_and_independent_chain_runs(tmp_path,sequence_endpoint):
    url,calls=sequence_endpoint
    raw=native_client.run_sequences([[spec(url,'/fail'),spec(url,'/must-not-send')],[spec(url,'/source')]],[],
        concurrency=1,warmup_concurrency=1,timeout_s=2,directory=tmp_path/'native')
    assert not raw['passed']
    assert [path for path,_,_ in calls]==['/fail','/source']
    assert raw['not_started_request_count']==1
    failed=next(row for row in raw['requests'] if row['error'])
    assert failed['drained_ns']>=failed['start_ns']


def test_response_bindings_require_prior_request_in_same_chain(tmp_path,sequence_endpoint):
    url,calls=sequence_endpoint
    successor=spec(url,'/echo',{'value':None})
    successor['response_bindings']=[dict(source_request=0,source_json_pointer='/reply',destination_json_pointer='/value')]
    directory=tmp_path/'native'
    with pytest.raises(RuntimeError,match='without a report'):
        native_client.run_sequences([[spec(url,'/source')],[successor]],[],concurrency=1,warmup_concurrency=1,
            timeout_s=2,directory=directory)
    assert 'same explicit sequence' in (directory/'native.log').read_text()
    assert calls==[]


@pytest.fixture
def physical_endpoint():
    """A real peer records transport EOF instead of assuming process exit drained IO."""
    entered,closed=threading.Event(),threading.Event()
    calls=[]
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*args): pass
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            calls.append(self.path)
            self.send_response(200)
            self.send_header('Content-Length','1000000')
            self.end_headers()
            if self.path=='/stream':
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"effective"}}]}\n\n')
                self.wfile.flush()
            entered.set()
            self.connection.settimeout(5)
            try:
                if self.path=='/drop': return
                assert self.connection.recv(1)==b''
            except ConnectionResetError: pass
            finally:
                self.close_connection=True
                closed.set()
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    server.daemon_threads=True
    thread=threading.Thread(target=server.serve_forever);thread.start()
    try: yield f'http://127.0.0.1:{server.server_port}',entered,closed,calls
    finally: server.shutdown();server.server_close();thread.join(5)


def test_native_fail_fast_stops_queued_admission(tmp_path,sequence_endpoint):
    url,calls=sequence_endpoint
    directory=tmp_path/'native'
    plan=native_client.prepare_batch_plan([spec(url,'/fail'),spec(url,'/must-not-send')],[],
        concurrency=1,warmup_concurrency=1,timeout_s=2,directory=directory)
    plan.update(fail_fast=True,failure_drain_grace_s=0)
    raw=native_client.run_native_plan(plan,directory=directory)
    assert not raw['passed']
    assert [path for path,_,_ in calls]==['/fail']
    assert len(raw['requests'])==1
    assert raw['requests'][0]['error']
    assert any('request failure' in error for error in raw['errors'])


def test_native_disconnect_after_effective_output_closes_socket_and_joins(tmp_path,physical_endpoint):
    import time
    url,entered,closed,calls=physical_endpoint
    value=native_client.http_spec(url+'/stream',{})
    value['disconnect_after_output']=True
    started=time.monotonic()
    raw=native_client.run_batch([value],[],concurrency=1,warmup_concurrency=1,timeout_s=5,directory=tmp_path/'native')
    assert time.monotonic()-started<2
    assert raw['passed'],raw
    row=raw['requests'][0]
    assert row['protocol_metadata']['disconnect_after_output']=='true'
    assert row['drained_ns']>=row['terminal_ns']>=row['events'][0]['observed_ns']
    assert len(row['events'])==1 and closed.wait(1)
    assert calls==['/stream']


def test_unexpected_peer_eof_is_retained_as_failed_drained_request(tmp_path,physical_endpoint):
    url,_,closed,_=physical_endpoint
    raw=native_client.run_batch([spec(url,'/drop')],[],concurrency=1,warmup_concurrency=1,timeout_s=2,
        directory=tmp_path/'native')
    assert closed.wait(1)
    assert not raw['passed'] and raw['native_exit_code']==1
    row=raw['requests'][0]
    assert row['error'] and row['terminal_ns'] is None
    assert row['drained_ns']>=row['start_ns']


def test_async_native_cancellation_reaps_child_after_socket_eof(tmp_path,physical_endpoint,monkeypatch):
    import asyncio
    url,entered,closed,_=physical_endpoint
    async def scenario():
        children=[]
        original=asyncio.create_subprocess_exec
        async def capture(*args,**kwargs):
            child=await original(*args,**kwargs)
            children.append(child)
            return child
        monkeypatch.setattr(asyncio,'create_subprocess_exec',capture)
        directory=tmp_path/'native'
        task=asyncio.create_task(native_client.async_run_batch([spec(url,'/hold')],[],concurrency=1,
            warmup_concurrency=1,timeout_s=10,directory=directory))
        async with asyncio.timeout(5):
            while not entered.is_set(): await asyncio.sleep(.005)
        task.cancel()
        asyncio.get_running_loop().call_later(.001,task.cancel)
        with pytest.raises(asyncio.CancelledError): await task
        assert len(children)==1 and children[0].returncode is not None
        assert closed.wait(1)
        raw=json.loads((directory/'events.json').read_text())
        assert raw['interrupted'] and not raw['passed']
        row=raw['requests'][0]
        assert row['drained_ns']>=row['start_ns'] and row['error']
    asyncio.run(scenario())


@pytest.mark.parametrize('mutation',['append','truncate','rotate'])
def test_native_failure_log_detects_new_complete_lines_and_cancels_io(tmp_path,physical_endpoint,mutation):
    import time
    url,entered,closed,calls=physical_endpoint
    directory=tmp_path/'native'
    log=tmp_path/'server.log'
    log.write_text('ERROR bad old line must be skipped\n')
    offset=log.stat().st_size
    plan=native_client.prepare_batch_plan([spec(url,'/hold'),spec(url,'/must-not-send')],[],
        concurrency=1,warmup_concurrency=1,timeout_s=10,directory=directory)
    plan.update(failure_log=dict(path=str(log),offset=offset,poll_s=.005,clauses=[['ERROR','bad']]),
        failure_drain_grace_s=.03)
    writer_errors=[]
    def mutate_log():
        try:
            assert entered.wait(5)
            # Neither the skipped prefix nor an unterminated newly appended line may cancel.
            time.sleep(.03)
            if mutation=='rotate':
                log.rename(tmp_path/'server.log.1')
                log.write_text('')
            elif mutation=='truncate':
                log.write_text('')
                # Expose the shorter inode across several declared poll periods.
                # A truncate-and-regrow wholly between polls is not observable.
                time.sleep(.03)
            with log.open('a') as stream:
                stream.write('\x1b[31mERROR bad current line\x1b[0m');stream.flush()
                time.sleep(.04)
                assert not closed.is_set(),'unterminated line triggered cancellation'
                stream.write('\n');stream.flush()
        except BaseException as error: writer_errors.append(error)
    writer=threading.Thread(target=mutate_log);writer.start()
    started=time.monotonic()
    try: raw=native_client.run_native_plan(plan,directory=directory)
    finally: writer.join(5)
    assert not writer.is_alive() and not writer_errors,writer_errors
    assert time.monotonic()-started<2
    assert not raw['passed'] and closed.wait(1)
    assert calls==['/hold']
    reasons='\n'.join(raw['errors'])
    assert 'native failure log' in reasons and 'ERROR bad current line' in reasons
    assert '\x1b' not in reasons
    assert len(raw['requests'])==1 and raw['requests'][0]['error']



def test_native_stage_barrier_drains_all_preceding_sequences(tmp_path,sequence_endpoint):
    url,_=sequence_endpoint
    chains=[[spec(url,'/source',{'delay_s':.01}),spec(url,'/echo')],
        [spec(url,'/source',{'delay_s':.08})],[spec(url,'/echo')]]
    raw=native_client.run_sequences(chains,[],concurrency=2,warmup_concurrency=1,timeout_s=2,
        directory=tmp_path/'native',sequence_stages=[[0,1],[2]])
    assert raw['passed'],raw
    rows={row['id']:row for row in raw['requests']}
    assert len(rows)==4
    assert max(rows[f'requests-{index}']['drained_ns'] for index in (0,1,2))<=rows['requests-3']['start_ns']


@pytest.mark.parametrize('matches',[True,False])
def test_native_output_equals_contract_uses_complete_observed_string(tmp_path,sequence_endpoint,matches):
    url,_=sequence_endpoint
    value=spec(url,'/source')
    expected='observed"reply"fromsocket' if matches else 'observed"wrong"fromsocket'
    value['output_contract']=dict(json_pointer='/reply',remove_whitespace=True,equals=expected)
    raw=native_client.run_batch([value],[],concurrency=1,warmup_concurrency=1,timeout_s=2,directory=tmp_path/'native')
    assert raw['passed'] is matches
    row=raw['requests'][0]
    assert row['drained_ns']>=row['start_ns']
    if not matches: assert 'differs from required string' in row['error']



def test_native_send_time_json_slots_match_real_wire_and_preserve_headers_and_template(tmp_path,sequence_endpoint):
    import time
    url,calls=sequence_endpoint
    value=spec(url,'/echo',{'timestamp_ns':0,'nested':{'same_timestamp_ns':0}})
    value['send_time_unix_ns_json_pointers']=['/timestamp_ns','/nested/same_timestamp_ns']
    value['headers']['x-protocol-evidence']='preserved-wire-value'
    started=time.time_ns()
    raw=native_client.run_batch([value],[],concurrency=1,warmup_concurrency=1,timeout_s=2,directory=tmp_path/'native')
    finished=time.time_ns()
    assert raw['passed'],raw
    row=raw['requests'][0]
    stamp=int(row['protocol_metadata']['bound_send_time_unix_ns'])
    assert started<=stamp<=finished
    actual=response(row)
    assert actual['received']['timestamp_ns']==actual['received']['nested']['same_timestamp_ns']==stamp
    assert calls[0][1]['timestamp_ns']==stamp
    assert actual['headers']['x-protocol-evidence']=='preserved-wire-value'
    prepared=json.loads((tmp_path/'native'/'requests-000000.body').read_bytes())
    assert prepared['timestamp_ns']==prepared['nested']['same_timestamp_ns']==0


@pytest.mark.parametrize('body,pointers',[
    ({'clock':0},['/missing']),({'clock':0},['/clock','/clock']),({'clock':'0'},['/clock']),
])
def test_send_time_json_binding_rejects_invalid_schema_before_network(tmp_path,sequence_endpoint,body,pointers):
    url,calls=sequence_endpoint
    value=spec(url,'/echo',body)
    value['send_time_unix_ns_json_pointers']=pointers
    directory=tmp_path/'native'
    with pytest.raises(RuntimeError,match='without a report'):
        native_client.run_batch([value],[],concurrency=1,warmup_concurrency=1,timeout_s=2,directory=directory)
    assert calls==[]
    assert 'unique existing unsigned integer pointers' in (directory/'native.log').read_text()
