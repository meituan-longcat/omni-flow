#!/usr/bin/env python3
"""Offline selection comparison on actual browser-produced JPEG/features.

Uses the existing installed OpenCV reference and the same Rust sampler for all
three feature modes. No SDK is built or installed. This emits diagnostics and
exact selection identities; it does not turn numeric differences into a pass.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    from omni_flow.control_flow import native
    from omni_flow.deploy.realtime_media.tools.reference_video import VideoFrameSampler
    corpus = json.loads(args.corpus.read_text())
    if corpus.get('version') != 1 or corpus.get('feature') != 'canvas_rgba_luma_v1':
        raise ValueError('actual browser canvas_rgba_luma_v1 corpus required')
    options = corpus['sampler']
    samplers = {name: native().VideoFrameSampler(
        options['sample_fps'], options['max_buffered_frames'], options['max_frames_per_turn'],
        options['pre_roll_ms'], options['similarity_threshold'])
        for name in ('legacy_opencv', 'browser_canvas_v1', 'optional_none')}
    errors, frames = [], []
    previous = -1
    for row in corpus['frames']:
        timestamp = row['timestamp_ms']
        if type(timestamp) is not int or timestamp < previous:
            raise ValueError('frames require ordered integer capture timestamps')
        previous = timestamp
        jpeg = base64.b64decode(row['image'], validate=True)
        descriptor = row['signature']
        if (descriptor['version'], descriptor['width'], descriptor['height']) != ('canvas_rgba_luma_v1', 32, 18):
            raise ValueError('wrong browser feature contract')
        feature = np.asarray(descriptor['values'], dtype='<f4')
        if feature.shape != (576,) or not np.isfinite(feature).all() or feature.min() < 0 or feature.max() > 255:
            raise ValueError('browser features must contain 576 bounded values')
        legacy = VideoFrameSampler._signature(jpeg)
        if legacy is None:
            raise ValueError('installed original OpenCV could not produce the reference; comparison unavailable')
        legacy = np.asarray(legacy, dtype='<f4').reshape(-1)
        difference = np.abs(feature - legacy)
        errors.append({'mean_abs_luma': float(difference.mean()), 'max_abs_luma': float(difference.max())})
        identity = hashlib.sha256(jpeg).hexdigest()
        frames.append({'jpeg_sha256': identity, 'timestamp_ms': timestamp, **errors[-1]})
        for name, signature in [('legacy_opencv', legacy), ('browser_canvas_v1', feature), ('optional_none', None)]:
            samplers[name].push(jpeg, timestamp, None if signature is None else signature.tobytes())
    turns = []
    for turn in corpus['turns']:
        selected = {name: [hashlib.sha256(bytes(jpeg)).hexdigest() for jpeg in sampler.take_for_turn(
            turn['start_ms'], turn['stop_ms'])] for name, sampler in samplers.items()}
        turns.append({**turn, 'selected_jpeg_sha256': selected,
                      'canvas_matches_legacy': selected['legacy_opencv'] == selected['browser_canvas_v1']})
    report = {'version': 1, 'kind': 'diagnostic_only_not_acceptance',
              'corpus_sha256': hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
              'feature': corpus['feature'], 'sampler': options, 'frames': frames, 'turns': turns,
              'different_turns': sum(not turn['canvas_matches_legacy'] for turn in turns)}
    with args.output.open('x') as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write('\n')


if __name__ == '__main__':
    main()
