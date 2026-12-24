"""Startup wiring tests; only the separate native rejection test loads an ABI."""
import json
from types import SimpleNamespace

import pytest

from omni_flow.deploy.realtime_media.test_assets import manifest


def capture_service(monkeypatch):
    import omni_flow.control_flow as package
    calls = []

    class Service:
        def __init__(self, assets, *, playback=None):
            calls.append(json.loads(assets))
            assert playback is None

        def native_service(self):
            calls.append('exported-service-v2')
            return object()

        def statistics(self):
            return '{"active_instances":0,"python_calls":0}'

    monkeypatch.setattr(package, 'native', lambda: SimpleNamespace(RealtimeMediaComputeService=Service))
    return calls


@pytest.mark.parametrize('provider', ['silero', 'ten-vad', 'auto'])
def test_selected_config_inheritance_provider_and_explicit_manifest_override_environment(tmp_path, monkeypatch, provider):
    from omni_flow.deploy.realtime_media.startup import validate_config
    data = manifest(tmp_path)
    monkeypatch.setenv('OMNI_FLOW_REALTIME_MEDIA_MANIFEST', '/missing/environment-manifest.json')
    monkeypatch.setenv('STARTUP_PROVIDER', provider)
    path = tmp_path / 'selected.yaml'
    import yaml
    path.write_text(yaml.safe_dump(dict(base=dict(realtime=dict(vad=dict(
        provider='${STARTUP_PROVIDER}', native_assets=data))), entry={'__extends__': 'base'})))
    calls = capture_service(monkeypatch)
    result = validate_config(path, role='entry')
    assert calls[0]['provider'] == {'ten-vad': 'ten_vad'}.get(provider, provider)
    assert calls[0]['library'] == data['files']['library']['path']
    assert calls[1:] == ['exported-service-v2']
    assert result['statistics'] == dict(active_instances=0, python_calls=0)


def test_default_manifest_is_used_and_native_construction_failure_is_not_hidden(tmp_path, monkeypatch):
    from omni_flow.deploy.realtime_media.startup import validate_config
    data = manifest(tmp_path)
    asset_path = tmp_path / 'assets.json'
    asset_path.write_text(json.dumps(data))
    monkeypatch.setenv('OMNI_FLOW_REALTIME_MEDIA_MANIFEST', str(asset_path))
    path = tmp_path / 'selected.yaml'
    path.write_text('entry:\n  realtime:\n    vad:\n      provider: silero\n')
    calls = capture_service(monkeypatch)
    validate_config(path)
    assert calls[0]['silero_onnx'] == data['files']['silero_onnx']['path']
    import omni_flow.control_flow as package
    def reject(*args, **kwargs):
        raise ValueError('numerical ABI mismatch')
    monkeypatch.setattr(package, 'native', lambda: SimpleNamespace(RealtimeMediaComputeService=reject))
    with pytest.raises(ValueError, match='numerical ABI mismatch'):
        validate_config(path)


def test_missing_manifest_and_unknown_provider_do_not_fall_back_to_python(tmp_path, monkeypatch):
    from omni_flow.deploy.realtime_media.startup import validate_config
    monkeypatch.delenv('OMNI_FLOW_REALTIME_MEDIA_MANIFEST', raising=False)
    path = tmp_path / 'selected.yaml'
    path.write_text('entry: {realtime: {vad: {provider: auto}}}')
    with pytest.raises(RuntimeError, match='explicit deployed native asset manifest'):
        validate_config(path)
    path.write_text('entry: {realtime: {vad: {provider: unregistered}}}')
    with pytest.raises(TypeError, match='explicit native compute binding'):
        validate_config(path)


def test_correct_hash_does_not_make_a_nonabi_library_a_valid_native_provider(tmp_path):
    from omni_flow.control_flow.tests.test_python_roles import run_python
    data = manifest(tmp_path)
    path = tmp_path / 'selected.yaml'
    import yaml
    path.write_text(yaml.safe_dump(dict(entry=dict(realtime=dict(vad=dict(provider='silero', native_assets=data))))))
    run_python(f'''
from omni_flow.deploy.realtime_media.startup import validate_config
try:
    validate_config({str(path)!r})
except (ValueError, RuntimeError, TypeError) as error:
    assert 'library' in str(error).lower() or 'file too short' in str(error).lower(), str(error)
else:
    raise AssertionError('hash-valid bytes bypassed actual native provider construction')
''')
