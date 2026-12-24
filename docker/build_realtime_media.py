#!/usr/bin/env python3
"""Build the optional native media component against the installed numerical stack."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import subprocess
import tarfile
import urllib.request
import zipfile

SOURCES = (
    ('onnxruntime-cpp-1.32.0-h49c692b_0_cpu.conda',
     'https://conda.anaconda.org/conda-forge/linux-64/',
     'eee5128565fef980d6848614db182071f500faf8f2c22133a41d17c56780de7a'),
    ('ten_vad-1.0.6.10.tar.gz',
     'https://files.pythonhosted.org/packages/13/fb/9faecc8fcc9448ab21fdcfa70aecd486b3a74cc3a24a10986d0e4d159a38/',
     'bc2c05d1711f4ba530ab50d32f5b5784e29ca8fde285b6017c21c16c5e9f8d9a'),
)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', type=Path, required=True)
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    args = parser.parse_args()
    import torch
    import zstandard
    if metadata.version('onnxruntime') != '1.32.0':
        raise ValueError('ORT headers require the pinned runtime 1.32.0')
    include = args.build_dir.resolve() / 'include'
    include.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    receipts = []
    def headers(archive):
        for member in archive:
            name = Path(member.name).name
            if member.isfile() and (name.startswith('onnxruntime') and name.endswith('.h') or name == 'ten_vad.h'):
                (include / name).write_bytes(archive.extractfile(member).read())
    for name, base, expected in SOURCES:
        path = args.cache / name
        if not path.exists():
            with urllib.request.urlopen(base + name, timeout=120) as response:
                path.write_bytes(response.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Invalid source archive: {path}')
        if name.endswith('.conda'):
            with zipfile.ZipFile(path) as package:
                for item in package.namelist():
                    if item.startswith('pkg-'):
                        with package.open(item) as data, zstandard.ZstdDecompressor().stream_reader(data) as stream:
                            with tarfile.open(fileobj=stream, mode='r|') as archive:
                                headers(archive)
        else:
            with tarfile.open(path) as archive:
                headers(archive)
        receipts.append(dict(url=base + name, sha256=expected))
    torch_package = Path(torch.__file__).resolve().parent
    dependency_prefix = torch_package.parents[3]
    env = dict(os.environ,
        CMAKE_PREFIX_PATH=str(dependency_prefix) + ";" + os.environ.get("CMAKE_PREFIX_PATH", ""),
        OMNI_FLOW_REALTIME_MEDIA_BUILD_DIR=str(args.build_dir.resolve() / 'cmake'),
        OMNI_FLOW_REALTIME_MEDIA_INSTALL_DIR=str(args.prefix.resolve()),
        OMNI_FLOW_ONNXRUNTIME_INCLUDE_DIR=str(include),
        OMNI_FLOW_TEN_VAD_INCLUDE_DIR=str(include),
        OMNI_FLOW_TORCH_PREFIX=str(Path(torch.__file__).parent),
        OMNI_FLOW_CXX11_ABI=str(int(torch._C._GLIBCXX_USE_CXX11_ABI)))
    subprocess.run(['bash', 'omni_flow/deploy/realtime_media/numerics/build.sh'], env=env, check=True)
    args.prefix.mkdir(parents=True, exist_ok=True)
    (args.prefix / 'build-sources.json').write_text(json.dumps(receipts, indent=2) + '\n')
    def installed(distribution, suffix):
        dist = metadata.distribution(distribution)
        files = [Path(dist.locate_file(f)).resolve() for f in dist.files or []
                 if str(f).endswith(suffix)]
        if len(files) != 1:
            raise ValueError(f"Expected one {distribution}/{suffix}, found {files}")
        return files[0]
    files = dict(
        library=args.prefix.resolve() / 'lib/libomni_realtime_provider.so',
        onnxruntime_library=installed('onnxruntime', '/libonnxruntime.so.1.32.0'),
        silero_onnx=installed('silero-vad', '/silero_vad.onnx'),
        silero_jit=installed('silero-vad', '/silero_vad.jit'),
        ten_vad_library=installed('ten-vad', '/Linux/x64/libten_vad.so'))
    manifest = dict(version=1, torch_threads=1, files={
        name: dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        for name, path in files.items()})
    (args.prefix / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

if __name__ == '__main__':
    main()
