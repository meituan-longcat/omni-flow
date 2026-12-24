#!/usr/bin/env python3
"""Offline-only unchanged-Python oracle. Never imported by an Entry request.

Run only with the parent's inference/test token. Requires an actual speech WAV,
a deployed native asset manifest and the original reference packages. Output
contains full PCM bytes and probability values, not a heuristic.
"""
import argparse
import hashlib
import importlib.metadata
import json
import wave
from pathlib import Path
import numpy as np
from omni_flow.deploy.realtime_media.assets import native_asset_configuration
from omni_flow.deploy.realtime_media.tools.reference import VadCompute
from omni_flow.deploy.realtime_media.tools.reference import SileroVad, TenVad


def verify_reference_assets(config, *, include_ten=True):
    """The Python oracle must use the exact bytes declared to the native side."""
    paths = [('silero-vad', 'silero_vad/data/silero_vad.onnx', 'silero_onnx'),
             ('silero-vad', 'silero_vad/data/silero_vad.jit', 'silero_jit'),
             ('onnxruntime', None, 'onnxruntime_library')]
    if include_ten:
        paths.append(('ten-vad', 'ten_vad/lib/Linux/x64/libten_vad.so', 'ten_vad_library'))
    evidence = []
    for distribution, relative, key in paths:
        package = importlib.metadata.distribution(distribution)
        if relative is None:
            # Resolve the installed distribution's library, not a historical
            # version string; the byte-identity check below remains mandatory.
            candidates = [file for file in (package.files or ())
                          if str(file).startswith('onnxruntime/capi/libonnxruntime.so.')]
            if len(candidates) != 1:
                raise ValueError('onnxruntime oracle requires exactly one installed versioned runtime library')
            relative = candidates[0]
        original = Path(package.locate_file(relative))
        expected = hashlib.sha256(original.read_bytes()).hexdigest()
        declared = Path(config[key])
        if hashlib.sha256(declared.read_bytes()).hexdigest() != expected:
            raise ValueError(f'{key}: oracle and native deployment use different original bytes')
        evidence.append({'field': key, 'distribution': distribution, 'version': package.version,
                         'sha256': expected, 'original': str(original), 'native': str(declared)})
    return evidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--speech-wav', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with wave.open(str(args.speech_wav), 'rb') as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, 16000):
            raise ValueError('reference speech must be real 16kHz mono PCM16, not silently resampled')
        speech = stream.readframes(stream.getnframes())
    if not speech:
        raise ValueError('speech WAV is empty')
    config = native_asset_configuration('silero', args.manifest)
    reference_assets = verify_reference_assets(config)
    rng = np.random.default_rng(20261125)
    samples = [speech, bytes(16000 * 2), rng.integers(-32768, 32768, 4096, dtype=np.int16).astype('<i2').tobytes(),
               np.array([-32768, 32767] * 1024, dtype='<i2').tobytes()]
    cases = []
    # No auto fallback is used to manufacture a missing provider's golden data.
    # All three actual backends must be installed for the full corpus.
    for provider, model_type, onnx in [('silero', SileroVad, True), ('silero', SileroVad, False), ('ten_vad', TenVad, True)]:
        options = {'onnx': onnx, 'threshold': 0.5}
        reference = VadCompute(model_type, options)
        descriptor = json.loads(reference.describe())
        operations = []
        frame_bytes = descriptor['frame_samples'] * 2
        for source in samples:
            # Preserve complete frames and exact existing zero-padded flush.
            source += bytes((-len(source)) % frame_bytes)
            for offset in range(0, len(source), frame_bytes):
                frame = source[offset:offset + frame_bytes]
                value = json.loads(reference.compute('probability', frame))
                operations.append({'operation': 'probability', 'bytes': list(frame), 'value': value})
            operations.append({'operation': 'reset', 'bytes': [], 'value': json.loads(reference.compute('reset', b''))})
        cases.append({'provider': provider, 'options': options, 'descriptor': descriptor, 'operations': operations})
    # Evidence paths identify input bytes; runtime never reads this corpus.
    result = {'version': 1, 'numerical_abi': 2, 'configuration': config, 'cases': cases,
              'speech_sha256': hashlib.sha256(speech).hexdigest(),
              'reference_assets': reference_assets,
              'reference': 'unchanged installed Silero6.2.3/TEN1.0.6.9 provider code'}
    with args.output.open('x') as target:
        json.dump(result, target, allow_nan=False)
        target.write('\n')


if __name__ == '__main__':
    main()
