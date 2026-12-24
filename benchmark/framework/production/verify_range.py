#!/usr/bin/env python3
"""Offline expected bytes/identity comparison, or prepare a fixed native read body.

No HTTP/MM operations run here. The existing Rust client sends the read request.
BLAKE3 is supplied by the optional Python package or an explicit stdin command.
"""
import argparse
import json
from pathlib import Path
import subprocess


def digest(data, command=None):
    if command:
        return subprocess.run(command, input=data, check=True, capture_output=True).stdout.decode().split()[0]
    import blake3
    return blake3.blake3(data).hexdigest()


def source_bytes(config, start, rows):
    import numpy as np
    count = rows * config['width']
    index = np.arange(start * config['width'], start * config['width'] + count, dtype=np.uint64)
    with np.errstate(over='ignore'):
        x = np.uint64(config['content_seed']) + index * np.uint64(0x9e3779b97f4a7c15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
        x ^= x >> np.uint64(31)
    dtype = config['dtype']
    if dtype == 'bf16': bits = (np.uint64(0x3e80) | (x & np.uint64(0x7f)) | ((x >> np.uint64(48)) & np.uint64(0x8000))).astype('<u2')
    elif dtype == 'f16': bits = (np.uint64(0x3400) | (x & np.uint64(0x3ff)) | ((x >> np.uint64(48)) & np.uint64(0x8000))).astype('<u2')
    elif dtype == 'f32': bits = (np.uint64(0x3e800000) | (x & np.uint64(0x7fffff)) | ((x >> np.uint64(32)) & np.uint64(0x80000000))).astype('<u4')
    elif dtype == 'f64': bits = (np.uint64(0x3fd0000000000000) | (x & np.uint64(0xfffffffffffff)) | (x & np.uint64(0x8000000000000000))).astype('<u8')
    else: raise ValueError('unsupported input dtype')
    return bits.tobytes()


def identities(ids):
    return b''.join(int(value).to_bytes(16, 'little', signed=True) for value in ids)


def observations(value):
    if isinstance(value, dict):
        if {'blake3', 'prefix_ids_blake3', 'input_ids_blake3', 'spec', 'start', 'end'} <= value.keys():
            yield value
        else:
            for item in value.values(): yield from observations(item)
    elif isinstance(value, list):
        for item in value: yield from observations(item)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--seed', type=Path, required=True)
    p.add_argument('--append', type=Path, required=True)
    p.add_argument('--session', required=True)
    p.add_argument('--field', required=True)
    p.add_argument('--write-request', type=Path)
    p.add_argument('--result', type=Path, help='Rust client requests.jsonl from the independent read')
    p.add_argument('--hash-command', nargs='+', help='explicit BLAKE3 stdin executable and arguments')
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    def payload(path):
        found = [row for line in path.read_text().splitlines() if (row := json.loads(line))['session_id'] == a.session]
        assert len(found) == 1
        return found[0]
    seed, append = payload(a.seed), payload(a.append)
    assert seed['step'] == 0 and append['step'] == len(seed['input_ids'])
    tokens, start = append['input_ids'], append['step']
    if a.write_request:
        body = dict(name='read_history_digest', meta={'session_id':a.session}, session_hold=True,
                    input_params={'read_request':dict(field=a.field,start=start,tokens=tokens)},timeout=600)
        a.write_request.write_text(json.dumps(body,separators=(',',':'))+'\n')
    if a.result:
        plan = json.loads(a.plan.read_text())
        config = plan['random_dense_input']
        values = [row for line in a.result.read_text().splitlines() if (row := json.loads(line))['session_id'] == a.session]
        assert len(values) == 1 and not values[0].get('error'), values
        reports = list(observations(values[0]))
        assert reports and all(report == reports[0] for report in reports), reports
        actual = reports[0]
        expected = source_bytes(config,start,len(tokens))
        assert actual['start'] == start and actual['end'] == start + len(tokens)
        assert actual['spec']['dtype'] == config['dtype']
        assert actual['spec']['shape'] == [len(tokens),config['width']]
        assert actual['blake3'] == digest(expected,a.hash_command), 'full absolute-position PRNG bytes differ'
        assert actual['nonzero_bytes'] == sum(byte != 0 for byte in expected)
        for key, ids in [('prefix_ids_blake3',seed['input_ids']),('prefix_hash_ids_blake3',seed['input_ids']),
                         ('input_ids_blake3',tokens),('hash_ids_blake3',tokens)]:
            assert actual[key] == digest(identities(ids),a.hash_command), key
        report = dict(status='passed',bytes=len(expected),start=start,end=start+len(tokens),
                      dtype=config['dtype'],width=config['width'],field=a.field,
                      expected_blake3=actual['blake3'],scope='independent full published range and original default input/hash identities')
        if a.output: a.output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report))
    if not a.result and not a.write_request: p.error('select --write-request or --result')


if __name__ == '__main__': main()
