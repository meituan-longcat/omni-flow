"""Startup schema tests only; fake files here do not establish native ABI validity."""
import hashlib
import json
from pathlib import Path
import pytest
from omni_flow.deploy.realtime_media.assets import native_asset_configuration, NativeVadProvider


def manifest(tmp_path):
    files = {}
    for name in ('library', 'onnxruntime_library', 'silero_onnx', 'silero_jit'):
        path = tmp_path / name
        path.write_bytes(name.encode())
        files[name] = {'path': str(path.resolve()), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    return {'version': 1, 'torch_threads': 1, 'files': files}


def test_native_manifest_is_explicit_hash_checked_startup_data(tmp_path):
    data = manifest(tmp_path)
    path = tmp_path / 'assets.json'
    path.write_text(json.dumps(data))
    config = NativeVadProvider('auto').configuration(path)
    assert config['provider'] == 'auto'
    assert config['ten_vad_library'] == ''
    assert config['silero_onnx'] == data['files']['silero_onnx']['path']
    Path(config['silero_onnx']).write_bytes(b'changed')
    with pytest.raises(ValueError, match='bytes differ'):
        native_asset_configuration('auto', path)


def test_native_manifest_never_falls_back_to_python(monkeypatch):
    monkeypatch.delenv('OMNI_FLOW_REALTIME_MEDIA_MANIFEST', raising=False)
    with pytest.raises(RuntimeError, match='not a fallback'):
        native_asset_configuration('silero')


@pytest.mark.parametrize('change', ['version', 'threads', 'boolean_version', 'boolean_threads', 'unknown', 'relative', 'hash'])
def test_native_manifest_rejects_wrong_contract(tmp_path, change):
    data = manifest(tmp_path)
    if change == 'version':
        data['version'] = 2
    elif change == 'threads':
        data['torch_threads'] = 2
    elif change == 'boolean_version':
        data['version'] = True
    elif change == 'boolean_threads':
        data['torch_threads'] = True
    elif change == 'unknown':
        data['callback'] = 'factory'
    elif change == 'relative':
        data['files']['library']['path'] = 'relative.so'
    else:
        data['files']['library']['sha256'] = 'x' * 64
    with pytest.raises(ValueError):
        native_asset_configuration('silero', data)


def test_python_runtime_factory_rejection_does_not_mutate_provider_registry():
    from omni_flow.compute_flow.entry.realtime.vad import register_vad_provider, _VAD_NATIVE_COMPUTE
    key = 'invalid-native-python-factory'
    with pytest.raises(TypeError, match='not a Python factory'):
        register_vad_provider(key, lambda options: None)
    assert key not in _VAD_NATIVE_COMPUTE


def test_reference_assets_resolve_installed_ort_and_reject_different_bytes(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from omni_flow.deploy.realtime_media.tools import make_parity_corpus as corpus

    names = {
        'silero_onnx': 'silero_vad/data/silero_vad.onnx',
        'silero_jit': 'silero_vad/data/silero_vad.jit',
        'onnxruntime_library': 'onnxruntime/capi/libonnxruntime.so.1.32.0',
    }
    config = {}
    for key, relative in names.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(key.encode())
        config[key] = str(path)
    ort_files = [Path(names['onnxruntime_library'])]
    packages = {
        name: SimpleNamespace(version='fixture', files=ort_files,
                              locate_file=lambda relative: tmp_path / relative)
        for name in ('silero-vad', 'onnxruntime')
    }
    monkeypatch.setattr(corpus.importlib.metadata, 'distribution', packages.__getitem__)
    evidence = corpus.verify_reference_assets(config, include_ten=False)
    assert evidence[-1]['original'] == config['onnxruntime_library']
    wrong = tmp_path / 'different-runtime.so'
    wrong.write_bytes(b'different numerical implementation')
    with pytest.raises(ValueError, match='different original bytes'):
        corpus.verify_reference_assets({**config, 'onnxruntime_library': str(wrong)}, include_ten=False)
    ort_files.append(Path('onnxruntime/capi/libonnxruntime.so.1.31.0'))
    with pytest.raises(ValueError, match='exactly one'):
        corpus.verify_reference_assets(config, include_ten=False)
