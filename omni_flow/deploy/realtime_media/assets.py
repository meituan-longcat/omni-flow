"""Startup-only resolution of deployed realtime numerical assets.

The manifest is configuration, never a runtime Python probability factory. The
native component owns all model instances and executions after registration.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Mapping

_FIELDS = ('library', 'onnxruntime_library', 'ten_vad_library', 'silero_onnx', 'silero_jit')


def native_asset_configuration(provider: str, manifest=None) -> dict:
    if manifest is None:
        manifest = os.environ.get('OMNI_FLOW_REALTIME_MEDIA_MANIFEST')
    if isinstance(manifest, (str, os.PathLike)):
        with Path(manifest).open(encoding='utf-8') as source:
            manifest = json.load(source)
    if not isinstance(manifest, Mapping):
        raise RuntimeError('realtime requires an explicit deployed native asset manifest; '
                           'the previous Python VAD/video provider is not a fallback')
    if (set(manifest) - {'version', 'torch_threads', 'files'}
            or type(manifest.get('version')) is not int or manifest['version'] != 1):
        raise ValueError('unsupported realtime native asset manifest')
    if type(manifest.get('torch_threads')) is not int or manifest['torch_threads'] != 1:
        raise ValueError('realtime Silero requires the explicit original torch_threads=1 startup policy')
    files = manifest.get('files')
    if not isinstance(files, Mapping) or set(files) - set(_FIELDS):
        raise ValueError('native realtime files must declare the versioned numerical assets')
    result = {'version': 1, 'provider': provider, 'torch_threads': 1}
    for name in _FIELDS:
        row = files.get(name)
        if row is None and name == 'ten_vad_library':
            # The original auto policy permits an absent TEN installation.
            # An explicit TEN selection still fails during native construction.
            result[name] = ''
            continue
        if not isinstance(row, Mapping) or set(row) != {'path', 'sha256'}:
            raise ValueError(f'native realtime {name} requires path and sha256')
        path = Path(row['path'])
        expected = row['sha256']
        if not path.is_absolute() or not path.is_file():
            raise ValueError(f'native realtime {name} must be an explicit existing absolute file')
        if not isinstance(expected, str) or len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
            raise ValueError(f'native realtime {name} requires a SHA256 identity')
        digest = hashlib.sha256()
        with path.open('rb') as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f'native realtime {name} bytes differ from the deployment manifest')
        result[name] = str(path)
    return result


@dataclass(frozen=True)
class NativeVadProvider:
    """Explicit built-in backend identity; it contains no runtime callable."""
    provider: str

    def configuration(self, manifest=None):
        return native_asset_configuration(self.provider, manifest)
