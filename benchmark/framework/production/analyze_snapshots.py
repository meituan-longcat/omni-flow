#!/usr/bin/env python3
"""Join existing same-host CF/HTTP buffers to client and LLM stage records.

No probes or runtime API calls. Exact graph request identity comes from the
bound HTTP trace; per-PID nested spans are reported separately from the additive
client-start -> generate.submitted partition.
"""
import argparse
import collections
import json
import math
from pathlib import Path
import statistics


def stamps(row):
    base = round(row['monotonic'] * 1e9)
    result = {'__start__': base}
    for name, elapsed_ms in row['marks']:
        assert name not in result, (row['kind'], name)
        assert math.isfinite(elapsed_ms) and elapsed_ms >= 0
        result[name] = base + round(elapsed_ms * 1e6)
    return result


def stats(values):
    values = sorted(values)
    if not values:
        return {'n': 0}
    return dict(n=len(values), mean_ms=statistics.mean(values),
                p95_ms=values[math.ceil(len(values) * .95) - 1],
                p99_ms=values[math.ceil(len(values) * .99) - 1], max_ms=values[-1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshots', type=Path, action='append', required=True)
    p.add_argument('--requests-jsonl', type=Path, action='append', required=True)
    p.add_argument('--llm-log', type=Path, action='append', required=True)
    p.add_argument('--parser-kind', default='parse_request', help='actual bound interface name, not a model selector')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    by_request = collections.defaultdict(list)
    dedup = set()
    raw_count = 0
    for directory in a.snapshots:
        for path in sorted(directory.glob('first-output-*.jsonl')):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                raw_count += 1
                request = row['request']
                assert isinstance(row['pid'], int) and row['pid'] > 0
                key = (row['pid'], json.dumps({k: row[k] for k in ('kind', 'request', 'monotonic', 'marks')}, sort_keys=True))
                if key in dedup:
                    continue
                dedup.add(key)
                row['stamps_ns'] = stamps(row)
                by_request[(request['session_id'], request['gc_id'])].append(row)
    generates = collections.defaultdict(list)
    malformed = []
    for path in a.llm_log:
        with path.open() as stream:
            for number, line in enumerate(stream, 1):
                if '[detail.llm.generate] ' not in line:
                    continue
                try:
                    row = json.loads(line.split('[detail.llm.generate] ', 1)[1])
                except json.JSONDecodeError:
                    malformed.append(dict(path=str(path), line=number))
                    continue
                generates[(row['session'], row['request'])].append(row)
    clients = []
    for path in a.requests_jsonl:
        for number, line in enumerate(path.read_text().splitlines(), 1):
            row = json.loads(line)
            assert not row.get('error'), (path, number, row.get('error'))
            row['source'] = str(path)
            clients.append(row)
    joined, failures = [], []
    tolerance_ns = 100_000  # f64 source clock + elapsed Instant bridge; never hide millisecond gaps
    for client in clients:
        identity = dict(session_id=client['session_id'], client_request_id=client.get('client_request_id'),
                        source=client['source'], client_start_ns=client['start_ns'])
        try:
            first = client['start_ns'] + round(client['value_ms'] * 1e6)
            http = [row for (session, _), rows in by_request.items() if session == client['session_id']
                    for row in rows if row['kind'] == 'http'
                    and client['start_ns'] - tolerance_ns <= row['stamps_ns'].get('http_headers_received', -1) <= first]
            assert len(http) == 1, f'expected one time-bounded HTTP trace, found {len(http)}'
            http = http[0]
            request = http['request']
            key = (request['session_id'], request['gc_id'])
            submitted = [row for row in generates[key] if row['scope'] == 'generate' and row['phase'] == 'submitted'
                         and client['start_ns'] - tolerance_ns <= row['monotonic_ns'] <= first]
            assert len(submitted) == 1, f'expected one same-gc generate submission, found {len(submitted)}'
            submitted = submitted[0]
            rows = by_request[key]
            # The partition ends before generate: all parser/transport spans
            # below are context, not extra terms added to this partition.
            names = ['client_start', 'http_headers_received', 'http_body_received', 'http_json_parsed',
                     'http_route_dispatch', 'http_prepare_begin', 'http_python_prepare_queued', 'http_python_prepare_dequeued',
                     'http_python_prepare_gil_request', 'http_python_prepare_gil_acquired',
                     'http_python_prepare_return', 'http_prepare_return', 'http_graph_call_entered', 'generate_submitted']
            times = {'client_start': client['start_ns'], **http['stamps_ns'],
                     'generate_submitted': submitted['monotonic_ns']}
            # Native converter / async converter legitimately omit synchronous
            # Python marks. Keep omitted boundary names explicit in the result.
            present = [name for name in names if name in times]
            intervals = {}
            rounding = []
            for left, right in zip(present, present[1:]):
                delta = times[right] - times[left]
                assert delta >= -tolerance_ns, f'noncausal ingress interval {left}->{right}: {delta}ns'
                if delta < 0:
                    rounding.append(dict(left=left, right=right, signed_ns=delta))
                intervals[left + '→' + right] = delta / 1e6
            total = (submitted['monotonic_ns'] - client['start_ns']) / 1e6
            assert abs(sum(intervals.values()) - total) < 1e-6
            nested = []
            for record in sorted(rows, key=lambda row: (row['pid'], row['monotonic'], row['kind'])):
                marks = record['stamps_ns']
                # Preserve every original stage in order and PID. A kind may
                # have multiple native initializations/activations; no averaging
                # or forced first-match association erases them.
                adjacent = []
                ordered = [('__start__', marks['__start__'])] + [(name, marks[name]) for name, _ in record['marks']]
                for (left, begin), (right, end) in zip(ordered, ordered[1:]):
                    assert end >= begin - tolerance_ns
                    adjacent.append(dict(left=left, right=right, duration_ms=(end - begin) / 1e6))
                nested.append(dict(pid=record['pid'], actor_name=record.get('actor_name'), kind=record['kind'],
                                   start_ns=marks['__start__'], stamps_ns=marks, adjacent_intervals=adjacent))
            parsers = [row for row in rows if row['pid'] == http['pid'] and row['kind'] == a.parser_kind
                       and row['stamps_ns']['__start__'] <= submitted['monotonic_ns']]
            # First parser activation only; later prepare_next/cleanup events
            # cannot replace the first causal business start.
            parser = min(parsers, key=lambda row: row['monotonic']) if parsers else None
            parse_windows = {}
            if parser:
                marks = parser['stamps_ns']
                for left, right in [('business_start', 'first_emit'), ('first_emit', 'first_emit_acked')]:
                    if left in marks and right in marks:
                        parse_windows[left + '→' + right] = (marks[right] - marks[left]) / 1e6
                if 'first_emit' in marks:
                    parse_windows['first_emit→generate_submitted'] = (submitted['monotonic_ns'] - marks['first_emit']) / 1e6
            refined = dict(intervals)
            if parser and all(name in parser['stamps_ns'] for name in ('business_start', 'first_emit')):
                parser_marks = parser['stamps_ns']
                refined.pop('http_graph_call_entered→generate_submitted')
                refined['http_graph_call_entered→parse.business_start'] = (parser_marks['business_start'] - times['http_graph_call_entered']) / 1e6
                refined['parse.business_start→parse.first_emit'] = (parser_marks['first_emit'] - parser_marks['business_start']) / 1e6
                refined['parse.first_emit→generate_submitted'] = (submitted['monotonic_ns'] - parser_marks['first_emit']) / 1e6
                assert all(value >= -tolerance_ns / 1e6 for value in refined.values())
                assert abs(sum(refined.values()) - total) < 1e-6
            joined.append(dict(**identity, gc_id=request['gc_id'], entry_pid=http['pid'],
                               llm_pid=submitted['pid'], generate_call=submitted['call'],
                               client_ttft_ms=client['value_ms'], pre_generate_ms=total,
                               ingress_partition_ms=intervals,
                               refined_pre_generate_partition_ms=refined,
                               absent_ingress_marks=[name for name in names if name not in times],
                               signed_clock_rounding=rounding,
                               parser_nested_windows_ms=parse_windows, spans=nested))
        except (AssertionError, KeyError, ValueError) as error:
            failures.append(dict(**identity, error=str(error)))
    stats_by_name = collections.defaultdict(list)
    parser_stats = collections.defaultdict(list)
    refined_stats = collections.defaultdict(list)
    for row in joined:
        for name, value in row['ingress_partition_ms'].items():
            stats_by_name[name].append(value)
        for name, value in row['parser_nested_windows_ms'].items():
            parser_stats[name].append(value)
        for name, value in row['refined_pre_generate_partition_ms'].items():
            refined_stats[name].append(value)
    report = dict(requested=len(clients), complete=len(joined), missing=failures,
                  raw_snapshot_records=raw_count, deduplicated_records=len(dedup), malformed_llm_logs=malformed,
                  pre_generate=stats([row['pre_generate_ms'] for row in joined]),
                  ingress_partition={name: stats(values) for name, values in stats_by_name.items()},
                  refined_pre_generate_partition={name: stats(values) for name, values in refined_stats.items()},
                  parser_nested_windows={name: stats(values) for name, values in parser_stats.items()},
                  limitations=[
                      'Requires all actors/client on one Linux CLOCK_MONOTONIC host; wall anchors do not establish cross-host synchronization.',
                      'ingress_partition and refined_pre_generate_partition are alternative partitions of client-start→generate.submitted; do not add the two.',
                      'parse.business_start→first_emit includes native CPU queue, request parsing, dense packing and real tmp publication; existing buffers do not isolate memcpy/IO alone.',
                      'Per-PID parser, origin, request_init, frame_prepare, data_send, rpc_ingress and data_ingress spans overlap and are not additive.',
                      'GIL request→acquired is wall waiting including OS scheduling; acquired→return includes value conversion/callback work and may release GIL internally.',
                      'Native http_prepare_begin→return includes CPU queue and conversion; absent Python submarks are legitimate and never synthesized.',
                      'Graph-entered→generate-submitted is still mixed; nested origin/context/parse/transport records expose which operation occupied it.',
                      'Missing or ambiguous identity records remain failures; no anonymous MM-number joins.'
                  ])
    (a.output / 'joined.json').write_text(json.dumps(joined, indent=2) + '\n')
    (a.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    raise SystemExit(bool(failures or malformed) or len(joined) != len(clients))


if __name__ == '__main__':
    main()
