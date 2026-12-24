#!/usr/bin/env python3
"""Offline first-output partition using identities verified by analyze_snapshots.

Requires same-host monotonic clocks. Nested scopes are context, never extra
terms in the additive client TTFT partition. No runtime code is imported.
"""
import argparse
import collections
import json
import math
from pathlib import Path
import statistics


def stats(values):
    values = sorted(values)
    return dict(n=len(values), mean_ms=statistics.mean(values),
                p95_ms=values[math.ceil(.95 * len(values)) - 1],
                p99_ms=values[math.ceil(.99 * len(values)) - 1], max_ms=values[-1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--joined-ingress', type=Path, required=True)
    p.add_argument('--llm-log', type=Path, action='append', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    clients = json.loads(a.joined_ingress.read_text())
    assert clients, 'no verified request identities'
    records, malformed, seen = collections.defaultdict(list), [], set()
    for path in a.llm_log:
        for number, line in enumerate(path.open(), 1):
            if '[detail.llm.generate] ' not in line:
                continue
            try:
                row = json.loads(line.split('[detail.llm.generate] ', 1)[1])
                stamp = row['monotonic_ns']
                assert type(stamp) is int
                key = (row['pid'], row['session'], row['request'])
                identity = json.dumps(row, sort_keys=True)
                if identity not in seen:
                    seen.add(identity)
                    records[key].append(row)
            except (ValueError, KeyError, AssertionError) as error:
                malformed.append(dict(path=str(path), line=number, error=str(error)))
    order = [('generate', 'submitted'), ('generate', 'run_begin'),
             ('generate', 'admitted'), ('generate', 'prepare_begin'),
             ('preparation', 'assembly_begin'), ('preparation', 'assembly_returned'),
             ('preparation', 'resource_prepare_begin'), ('preparation', 'resource_prepare_returned'),
             ('generate', 'prepare_returned'), ('generate', 'scheduler_submit'),
             ('generate', 'first_scheduler_response')]
    joined, failures = [], []
    for client in clients:
        try:
            key = (client['llm_pid'], client['session_id'], client['gc_id'])
            start = client['client_start_ns']
            first = start + round(client['client_ttft_ms'] * 1e6)
            rows = [r for r in records[key] if start <= r['monotonic_ns'] <= first]
            generate = [r for r in rows if r['scope'] == 'generate'
                        and r['call'] == client['generate_call']]
            required = {phase: [r for r in generate if r['phase'] == phase]
                        for scope, phase in order if scope == 'generate'}
            # A later activation may repeat prepare_*; take the original first
            # edge, with every retained edge constrained before first response.
            assert all(required.values()), 'missing generate first-output edge'
            selected = {phase: min(rs, key=lambda r: r['monotonic_ns'])
                        for phase, rs in required.items()}
            lower = selected['prepare_begin']['monotonic_ns']
            upper = selected['prepare_returned']['monotonic_ns']
            stamps, absent = [('client_start', start)], []
            for scope, phase in order:
                options = ([selected[phase]] if scope == 'generate' else
                           [r for r in rows if r['scope'] == scope and r['phase'] == phase
                            and lower <= r['monotonic_ns'] <= upper])
                assert len(options) <= 1, f'ambiguous {scope}.{phase}'
                if options:
                    stamps.append((f'{scope}.{phase}', options[0]['monotonic_ns']))
                else:
                    absent.append(f'{scope}.{phase}')
            stamps.append(('client_first', first))
            assert all(y >= x for (_, x), (_, y) in zip(stamps, stamps[1:])), 'noncausal outer partition'
            segments = {left + '→' + right: (y - x) / 1e6
                        for (left, x), (right, y) in zip(stamps, stamps[1:])}
            assert abs(sum(segments.values()) - client['client_ttft_ms']) < 1e-5
            scopes = collections.defaultdict(list)
            for row in rows:
                if row['scope'] != 'generate' and lower <= row['monotonic_ns'] <= upper:
                    scopes[(row['scope'], row['call'])].append(row)
            nested = []
            for (scope, call), events in scopes.items():
                events.sort(key=lambda r: r['monotonic_ns'])
                nested.append(dict(scope=scope, call=call, events=events,
                    intervals_ms=[dict(begin=x['phase'], end=y['phase'],
                                       ms=(y['monotonic_ns'] - x['monotonic_ns']) / 1e6)
                                  for x, y in zip(events, events[1:])]))
            joined.append(dict(session_id=key[1], gc_id=key[2], llm_pid=key[0],
                               client_ttft_ms=client['client_ttft_ms'], source=client['source'],
                               segments_ms=segments, absent_optional_marks=absent, nested=nested))
        except (AssertionError, KeyError, ValueError) as error:
            failures.append(dict(session_id=client.get('session_id'), gc_id=client.get('gc_id'), error=str(error)))
    totals = collections.defaultdict(list)
    for row in joined:
        for name, value in row['segments_ms'].items():
            totals[name].append(value)
    summary = dict(requested=len(clients), complete=len(joined), failures=failures,
                   malformed_logs=malformed, segments={name: stats(values) for name, values in totals.items()},
                   limitations=['Diagnostics ON; not normal-state performance acceptance.',
                                'Nested scopes overlap outer partition; never add them to TTFT.',
                                'Scheduler submit→response includes preparation/scheduling/forward/output; not pure GPU.',
                                'Client pre-generate partition is refined separately by analyze_snapshots.',
                                'Incomplete identities or malformed logs fail the analysis; no completed-subset claim.'])
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / 'joined.json').write_text(json.dumps(joined, indent=2) + '\n')
    (a.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    if failures or malformed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
