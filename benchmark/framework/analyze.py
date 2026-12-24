"""Validate every independent startup and pool client samples, never percentiles."""
import argparse
import json
import math
import statistics
from pathlib import Path


def distribution(values):
    values = sorted(values)
    if not values:
        raise ValueError('no measured samples')
    return {'n': len(values), 'avg_ms': statistics.mean(values),
            **{f'p{p}_ms': values[math.ceil(len(values)*p/100)-1] for p in (50, 95, 99)},
            'max_ms': values[-1]}


def analyze(root):
    starts = sorted(p for p in root.glob('startup-*') if p.is_dir()) or [root]
    metrics = {key: [] for key in ('value', 'stream', 'tail', 'eof', 'tpot', 'gap', 'max_gap')}
    elapsed = 0
    rounds = []
    identity = None
    for start in starts:
        state = json.loads((start/'run-result.json').read_text())
        if not all(state.get(key) for key in ('success', 'drain_complete', 'cleanup_complete')):
            raise ValueError(f'incomplete startup: {start}: {state}')
        environment = json.loads((start/'environment.json').read_text())
        current = {key: environment[key] for key in ('runtime_sha256', 'rust_client_sha256', 'stream_items', 'stream_start', 'ablation', 'client_language', 'business_language')}
        current['timing_identity'] = environment.get('client_timing_identity')
        current['decode_delay_ms'] = environment.get('decode_delay_ms', 0)
        # KV/history geometry and correctness probes change the measured work.
        # Keep them in the aggregation identity even when the native build matches.
        args = environment.get('args', {})
        current['workload'] = {key: args.get(key) for key in (
            'concurrency', 'kv_model', 'kv_tokens', 'kv_hit_tokens', 'kv_page_size',
            'kv_slots', 'kv_device', 'kv_skip_prepare', 'kv_mask_input',
            'history', 'history_prompt_rows', 'history_verify', 'control_only',
            'plain_output', 'generation_probe', 'role_allocator_library')}
        if args.get('history_verify') or args.get('generation_probe'):
            raise ValueError('instrumented run is not an uninstrumented acceptance run')
        if identity is not None and current != identity:
            raise ValueError(f'mixed runtime or workload: {start}')
        identity = current
        snapshots = json.loads((start/'services-after.json').read_text())
        for role in snapshots.values():
            if role['native_sha256'] != current['runtime_sha256']['loaded_native_extension']:
                raise ValueError(f'mixed driver/role native extension: {start}')
            if any(role[key] for key in ('contexts', 'active_requests', 'active_handles', 'active_graph_calls', 'quarantined_resources')):
                raise ValueError(f'undrained role: {start}: {role}')
            if role['timeline'] or role['request_trace']:
                raise ValueError('instrumented run is not an uninstrumented acceptance run')
        count = 0
        for line in (start/'requests.jsonl').open():
            row = json.loads(line)
            if row.get('error'):
                raise ValueError(f'client failure: {start}: {row}')
            events = row['events']
            waits = [e for e in events if e['frame']['kind'] == 'wait']
            expected = list(range(environment['stream_start'], environment['stream_start'] + environment['stream_items'])) if environment['stream_items'] else [1]
            if ([e['frame']['data']['value'] for e in waits] != expected
                    or len(events) != len(expected) + 1
                    or events[-1]['frame']['kind'] != 'finish'):
                raise ValueError(f'invalid stream: {start}: {row["session_id"]}')
            if row['warmup']:
                continue
            count += 1
            if abs(row['value_ms'] + row['stream_ms'] + row['tail_ms'] - row['eof_ms']) > 1e-6:
                raise ValueError('client phase conservation failed')
            if current['timing_identity'] is not None and row.get('timing_identity') != current['timing_identity']:
                raise ValueError('client timing identity differs from run identity')
            for key in ('value', 'stream', 'tail', 'eof', 'tpot'):
                if row[key+'_ms'] is not None:
                    metrics[key].append(row[key+'_ms'])
            gaps = [(b['observed_ns'] - a['observed_ns']) / 1e6 for a, b in zip(waits, waits[1:])]
            metrics['gap'].extend(gaps)
            metrics['max_gap'].append(max(gaps, default=0))
        expected_count = environment['args']['requests'] * len(environment['args'].get('concurrency', [1])) * environment['args'].get('repeats', 1)
        if count != expected_count:
            raise ValueError(f'missing requests: {start}: {count}')
        batches = json.loads((start/'batches.json').read_text())
        if any(batch['errors'] for batch in batches):
            raise ValueError(f'failed batch: {start}')
        elapsed += sum(batch['elapsed_s'] for batch in batches)
        rounds.append({'startup': start.name, 'requests': count})
    report = {'startups': rounds, 'requests': len(metrics['value']), 'errors': 0,
              'throughput_rps': len(metrics['value']) / elapsed,
              'metrics': {key: distribution(values) for key, values in metrics.items() if values},
              'identity': identity}
    if identity['decode_delay_ms']:
        delay = identity['decode_delay_ms']
        report['configured_wait_residual'] = {
            'note': 'Configured wait subtracted; includes timer, scheduling, transport and backpressure. Not exclusive framework CPU time.',
            'value': distribution([value-delay for value in metrics['value']]),
            **({'tpot': distribution([value-delay for value in metrics['tpot']])} if metrics['tpot'] else {}),
        }
    (root/'pooled-report.json').write_text(json.dumps(report, indent=2)+'\n')
    for key in ('value', 'tpot', 'eof'):
        print(key, report['metrics'].get(key))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    analyze(parser.parse_args().input.resolve())
