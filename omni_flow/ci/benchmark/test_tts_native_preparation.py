"""The native batch preparation preserves the speech CLI's input selection."""
import json

import pytest

from omni_flow.ci.benchmark.tts.native import prepare_cli


def test_sample_manifest_precedes_catalog_and_preserves_reference(tmp_path, monkeypatch):
    config = tmp_path / 'request.json'
    config.write_text(json.dumps({'payload_defaults': {'temperature': 0.9}}))
    manifest = tmp_path / 'samples.json'
    manifest.write_text(json.dumps({'samples': [
        {'sample_id': 'a', 'text': 'first\ud800', 'reference': 'original reference'},
        {'sample_id': 'b', 'text': 'second', 'reference': 'second reference'},
    ]}))
    monkeypatch.setenv('OMNI_FLOW_TTS_SAMPLE_MANIFEST', str(manifest))
    # The original CLI ignores the text catalog when a sample manifest is set.
    monkeypatch.setenv('OMNI_FLOW_TTS_TEXT_CATALOG', str(tmp_path / 'absent.txt'))
    monkeypatch.setenv('OMNI_FLOW_TTS_STREAM', '0')
    monkeypatch.setenv('OMNI_FLOW_TTS_SEED', '42')
    prepared = prepare_cli(dict(request_config=str(config), argv=[
        'bash', 'request.sh', 'selection-managed', '{request_dir}/audio.wav',
        '{request_dir}/metrics.json']), 3, 1, directory=tmp_path)
    bodies = [json.loads(row['body']) for row in prepared.requests]
    assert [body['input'] for body in bodies] == ['first\ufffd', 'second', 'first\ufffd']
    assert all(body['seed'] == 42 and body['response_format'] == 'wav' for body in bodies)
    assert json.loads(prepared.warmup[0]['body'])['input'] == 'first\ufffd'
    # Even failed transport evaluation must keep the exact selected reference,
    # rather than replacing it with the command placeholder or sanitized prompt.
    prepared.evaluate(dict(id='requests-0', events=[], error='test transport failure'), tmp_path / 'measured-000000')
    assert (tmp_path / 'measured-000000/reference.txt').read_text() == 'original reference\n'
    assert json.loads((tmp_path / 'measured-000000/metadata.json').read_text())['sample_id'] == 'a'


def test_empty_manifest_does_not_fall_back_to_literal_placeholder(tmp_path, monkeypatch):
    config = tmp_path / 'request.json'
    config.write_text('{"payload_defaults": {}}')
    manifest = tmp_path / 'samples.json'
    manifest.write_text('{"samples": []}')
    monkeypatch.setenv('OMNI_FLOW_TTS_SAMPLE_MANIFEST', str(manifest))
    with pytest.raises(ValueError, match='sample manifest is empty'):
        prepare_cli(dict(request_config=str(config), argv=[]), 1, 0, directory=tmp_path)


def test_literal_input_keeps_ci_sample_identity(tmp_path, monkeypatch):
    monkeypatch.delenv('OMNI_FLOW_TTS_SAMPLE_MANIFEST', raising=False)
    monkeypatch.delenv('OMNI_FLOW_TTS_TEXT_CATALOG', raising=False)
    config = tmp_path / 'request.json'
    config.write_text('{"payload_defaults": {}}')
    prepared = prepare_cli(dict(request_config=str(config), argv=[
        'bash', 'request.sh', 'same prompt', '{request_dir}/audio.wav',
        '{request_dir}/metrics.json']), 2, 1, directory=tmp_path)
    for identity, folder, expected in [('requests-1', 'measured-000001', 'request-000001'),
                                       ('warmup-0', 'warmup-000000', 'warmup-000000')]:
        prepared.evaluate(dict(id=identity, events=[], error='transport failure'), tmp_path / folder)
        metadata = json.loads((tmp_path / folder / 'metadata.json').read_text())
        assert metadata['sample_id'] == expected
