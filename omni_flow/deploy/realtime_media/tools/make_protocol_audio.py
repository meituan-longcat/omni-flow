#!/usr/bin/env python3
"""Validate real PCM clips with the original VAD and original Rust Segmenter.

Offline test preparation only: requires the parent's inference/test token. The
input clips must already be mono 16kHz PCM16 and whole Silero frames. No audio is
resampled, synthesized, replaced or tuned to a different detector. Incompatible
clips fail rather than weakening the websocket lifecycle assertions.
"""
import argparse
import hashlib
import json
import wave
from pathlib import Path


def pcm(path):
    with wave.open(str(path), 'rb') as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, 16000):
            raise ValueError('protocol audio must be real mono 16kHz PCM16')
        value = source.readframes(source.getnframes())
    if not value or len(value) % 1024:
        raise ValueError('protocol clips must contain complete nonempty 512-sample frames')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--speech-begin-wav', type=Path, required=True)
    parser.add_argument('--speech-end-wav', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    # Imports below can load numerical packages / the Segmenter extension;
    # they intentionally do not occur in the configuration-only hash tool.
    from omni_flow.deploy.realtime_media.assets import native_asset_configuration
    from omni_flow.deploy.realtime_media.tools.reference import VadCompute
    from omni_flow.deploy.realtime_media.tools.reference import SileroVad
    from omni_flow.control_flow import native
    from make_parity_corpus import verify_reference_assets
    reference_assets = verify_reference_assets(native_asset_configuration('silero', args.manifest), include_ten=False)
    begin, end = pcm(args.speech_begin_wav), pcm(args.speech_end_wav)
    utterance = begin + end
    evidence = []

    def scenario(name, chunks, expected):
        reference = VadCompute(SileroVad, {'onnx': True})
        reference.compute('reset', b'')
        segmenter = native().VadSegmenter(16000, 512, .5, .35, .25, .25, .25, 20000.)
        stops = []
        for index, (chunk, kinds) in enumerate(zip(chunks, expected, strict=True)):
            events, probabilities = [], []
            for offset in range(0, len(chunk), 1024):
                frame = chunk[offset:offset + 1024]
                probability = json.loads(reference.compute('probability', frame))
                probabilities.append(probability)
                events.extend(segmenter.feed(frame, probability))
            actual = [event[0] for event in events]
            if actual != kinds:
                raise ValueError(f'{name} chunk {index}: original provider emitted {actual}, expected {kinds}; '
                                 'supply compatible real clips without changing thresholds')
            stops.extend(bytes(event[2]) for event in events if event[0] == 'speech_stopped')
            evidence.append({'scenario': name, 'chunk': index, 'events': actual,
                             'probabilities': probabilities})
        return stops

    # Cold start + session reset use the same bytes. The repeated turn and
    # barge sequence also verify recurrent state persists between turns.
    scenario('utterance', [utterance], [['speech_started', 'speech_stopped']])
    scenario('repeat', [utterance, utterance],
             [['speech_started', 'speech_stopped'], ['speech_started', 'speech_stopped']])
    scenario('prefill', [begin, begin], [['speech_started'], []])
    stopped = scenario('barge', [utterance, begin, end],
                       [['speech_started', 'speech_stopped'], ['speech_started'], ['speech_stopped']])
    retained = stopped[-1]
    if begin not in retained or not retained:
        raise ValueError('original barge segment did not retain the actual supplied speech')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    result = {'version': 1, 'provider': 'silero', 'onnx': True,
              'native_assets_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              'reference_assets': reference_assets,
              'segmentation': {'threshold': .5, 'negative': .35, 'min_speech_ms': .25,
                               'min_silence_ms': .25, 'pre_roll_ms': .25, 'max_segment_ms': 20000.},
              'evidence': evidence}
    for name, value in (('speech_begin', begin), ('speech_end', end), ('utterance', utterance),
                        ('retained_barge_suffix', retained)):
        path = (args.output_dir / (name + '.pcm')).resolve()
        path.write_bytes(value)
        result[name] = {'path': str(path), 'sha256': hashlib.sha256(value).hexdigest()}
    (args.output_dir / 'protocol-audio.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
