import json

import pytest

# examples/tools is a real package named `tools` under pytest's prepend
# collection mode. Load this standalone analysis tool by its exact file path.
from pathlib import Path
import importlib.util
_spec = importlib.util.spec_from_file_location("framework_benchmark_analysis", Path(__file__).with_name("analyze.py"))
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
analyze = _module.analyze


def startup(path, delay):
    path.mkdir(parents=True)
    files = {
        'run-result.json': dict(success=True, drain_complete=True, cleanup_complete=True),
        'environment.json': dict(runtime_sha256={'loaded_native_extension': 'native'},
                                 rust_client_sha256='client', stream_items=2, stream_start=1,
                                 decode_delay_ms=delay, ablation='none', client_language='rust',
                                 business_language='rust', args={'requests': 1}),
        'services-after.json': {'worker': dict(native_sha256='native', contexts=0, active_requests=0,
                                               active_handles=0, active_graph_calls=0, quarantined_resources=0,
                                               timeline=False, request_trace=False)},
        'batches.json': [dict(errors=0, elapsed_s=.1)],
    }
    for name, value in files.items():
        (path/name).write_text(json.dumps(value))
    events = [dict(observed_ns=100_000_000, frame=dict(kind='wait', data={'value': 1})),
              dict(observed_ns=112_000_000, frame=dict(kind='wait', data={'value': 2})),
              dict(observed_ns=113_000_000, frame=dict(kind='finish', data={}))]
    row = dict(session_id='request', warmup=False, value_ms=10, stream_ms=12, tail_ms=1,
               eof_ms=23, tpot_ms=12, events=events)
    (path/'requests.jsonl').write_text(json.dumps(row)+'\n')


def test_decode_wait_residual_keeps_raw_client_metrics(tmp_path):
    startup(tmp_path/'startup-0', 10)
    report = analyze(tmp_path)
    assert report['metrics']['value']['avg_ms'] == 10
    assert report['metrics']['tpot']['avg_ms'] == 12
    assert report['configured_wait_residual']['value']['avg_ms'] == 0
    assert report['configured_wait_residual']['tpot']['avg_ms'] == 2


def test_different_decode_waits_cannot_be_pooled(tmp_path):
    startup(tmp_path/'startup-0', 10)
    startup(tmp_path/'startup-1', 0)
    with pytest.raises(ValueError, match='mixed runtime or workload'):
        analyze(tmp_path)


@pytest.mark.parametrize('field,value', [
    ('history', True), ('history_prompt_rows', 4096), ('kv_tokens', 65536),
    ('kv_hit_tokens', 61440), ('concurrency', [128]), ('kv_skip_prepare', True),
])
def test_different_kv_history_workloads_cannot_be_pooled(tmp_path, field, value):
    startup(tmp_path/'startup-0', 10)
    startup(tmp_path/'startup-1', 10)
    path = tmp_path/'startup-1'/'environment.json'
    environment = json.loads(path.read_text())
    environment['args'][field] = value
    path.write_text(json.dumps(environment))
    with pytest.raises(ValueError, match='mixed runtime or workload'):
        analyze(tmp_path)


def test_history_readback_is_not_normal_performance_acceptance(tmp_path):
    startup(tmp_path/'startup-0', 10)
    path = tmp_path/'startup-0'/'environment.json'
    environment = json.loads(path.read_text())
    environment['args']['history_verify'] = True
    path.write_text(json.dumps(environment))
    with pytest.raises(ValueError, match='instrumented run'):
        analyze(tmp_path)


def test_different_client_clock_boundaries_cannot_be_pooled(tmp_path):
    for index, identity in enumerate(['old-client-clock', 'rust-client-send-to-drain-v1']):
        path=tmp_path/f'startup-{index}'
        startup(path,0)
        filename=path/'environment.json'
        environment=json.loads(filename.read_text())
        environment['client_timing_identity']=identity
        filename.write_text(json.dumps(environment))
        row=json.loads((path/'requests.jsonl').read_text())
        row['timing_identity']=identity
        (path/'requests.jsonl').write_text(json.dumps(row)+'\n')
    with pytest.raises(ValueError,match='mixed runtime or workload'):
        analyze(tmp_path)


def test_single_output_has_no_fabricated_tpot(tmp_path):
    tmp_path=tmp_path/"run"
    startup(tmp_path,0)
    path=tmp_path/'environment.json'
    environment=json.loads(path.read_text())
    environment.update(stream_items=0,stream_start=0)
    path.write_text(json.dumps(environment))
    row=json.loads((tmp_path/'requests.jsonl').read_text())
    row.update(stream_ms=0,eof_ms=11,tpot_ms=None)
    row['events']=[dict(observed_ns=100_000_000,frame=dict(kind='wait',data={'value':1})),
                   dict(observed_ns=101_000_000,frame=dict(kind='finish',data={}))]
    (tmp_path/'requests.jsonl').write_text(json.dumps(row)+'\n')
    report=analyze(tmp_path)
    assert report['requests']==1 and 'tpot' not in report['metrics']
