#!/usr/bin/env python3
"""Hash explicit deployment files without loading a native library or model.

This produces configuration, not ABI/parity acceptance. Run the independent
component build and actual inference gates before treating it as deployable.
"""
import argparse
import hashlib
import json
from pathlib import Path


def file_identity(path):
    path = path.resolve(strict=True)
    if not path.is_file():
        raise ValueError(f'not a deployment file: {path}')
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return {'path': str(path), 'sha256': digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('library', 'onnxruntime_library', 'silero_onnx', 'silero_jit'):
        parser.add_argument('--' + name.replace('_', '-'), type=Path, required=True)
    parser.add_argument('--ten-vad-library', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    files = {}
    for name in ('library', 'onnxruntime_library', 'silero_onnx', 'silero_jit', 'ten_vad_library'):
        value = getattr(args, name)
        if value is not None:
            files[name] = file_identity(value)
    with args.output.open('x', encoding='utf-8') as target:
        json.dump({'version': 1, 'torch_threads': 1, 'files': files}, target, indent=2)
        target.write('\n')


if __name__ == '__main__':
    main()
