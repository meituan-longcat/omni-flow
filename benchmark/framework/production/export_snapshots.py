#!/usr/bin/env python3
"""Read existing RoleImpl.native_snapshot after requests and before role drain.

Requires an already-running, explicitly identified local launch. This observer
never starts services, sends graph requests, or changes runtime configuration.
"""
import argparse
import json
from pathlib import Path
import re
import time

p = argparse.ArgumentParser()
p.add_argument('--launch-log', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--address', default='auto')
p.add_argument('--requests-jsonl', type=Path, action='append', required=True)
p.add_argument('--timeout', type=float, default=30.0)
p.add_argument('--settle-timeout', type=float, default=15.0)
p.add_argument('--poll-interval', type=float, default=0.1)
p.add_argument('--stable-seconds', type=float, default=0.5)
a = p.parse_args()
names = sorted(set(re.findall(r"Actor '([^']+)' bundle=", a.launch_log.read_text())))
if not names:
    raise SystemExit('no explicit role actor names found in owned launch log')
expected_sessions = set()
for path in a.requests_jsonl:
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row.get('error') or not row.get('session_id'):
            raise SystemExit(f'invalid request result in {path}')
        expected_sessions.add(row['session_id'])
if not expected_sessions:
    raise SystemExit('request result set is empty')
a.output.mkdir(parents=True, exist_ok=False)
import ray
from ray._private.state import actors as actor_state

ray.init(address=a.address, log_to_driver=False, ignore_reinit_error=True)
results = []
errors = []
try:
    named = ray.util.list_named_actors(all_namespaces=True)
    for name in names:
        try:
            matches = [r for r in named if r['name'] == name]
            if len(matches) != 1:
                raise RuntimeError(f'expected one namespace for explicit actor {name}; got {matches}')
            namespace = matches[0]['namespace']
            handle = ray.get_actor(name, namespace=namespace)
            actor_id = handle._actor_id.hex()
            state = actor_state(actor_id)
            pid = state['Pid']
            if type(pid) is not int or pid <= 0:
                raise RuntimeError(f'no live PID in GCS actor state: {state}')
            deadline = time.monotonic() + a.settle_timeout
            observations = []
            previous_records = None
            stable_since = None
            while True:
                started = time.monotonic_ns()
                snapshot = ray.get(handle.native_snapshot.remote(), timeout=a.timeout)
                ended = time.monotonic_ns()
                container = dict(actor_name=name, namespace=namespace, actor_id=actor_id,
                                 pid=pid, capture_begin_monotonic_ns=started,
                                 capture_end_monotonic_ns=ended, snapshot=snapshot)
                # The diagnostic registry is process-wide and repeated in each
                # engine. Wait for stable complete buffers after client EOF;
                # Inner::drop can publish a final trace slightly later.
                buffers = [engine['first_output_diagnostics']
                           for engine in snapshot['native_engines'].values()]
                if not buffers:
                    raise RuntimeError('role has no native engine snapshot')
                records = buffers[0]
                stable = all(buffer == records for buffer in buffers[1:])
                observed_sessions = {r.get('request', {}).get('session_id') for r in records}
                missing = sorted(expected_sessions - observed_sessions)
                at_cap = len(records) >= 32768
                idle = all(snapshot.get(key) == 0 for key in ('contexts', 'active_requests', 'active_graph_calls', 'admission_pending'))
                if stable and idle and records == previous_records:
                    if stable_since is None:
                        stable_since = time.monotonic()
                else:
                    stable_since = None
                previous_records = records
                settled = stable_since is not None and time.monotonic() - stable_since >= a.stable_seconds
                observation = dict(monotonic_ns=ended, records=len(records),
                                   missing_sessions=missing, engine_buffers_stable=stable,
                                   possibly_truncated=at_cap, role_idle=idle, unchanged_for_stable_interval=settled)
                observations.append(observation)
                container.update(first_output_record_count=len(records),
                                 possibly_truncated=at_cap, missing_requested_sessions=missing,
                                 settle_observations=observations)
                (a.output / f'actor-{pid}.json').write_text(json.dumps(container, indent=2) + '\n')
                (a.output / f'coverage-{pid}.json').write_text(json.dumps(observations, indent=2) + '\n')
                if stable and idle and settled and not missing and not at_cap:
                    break
                if at_cap or time.monotonic() >= deadline:
                    raise RuntimeError(f'first-output buffer incomplete after bounded settling: {observation}')
                time.sleep(min(a.poll_interval, max(0.0, deadline - time.monotonic())))
            with (a.output / f'first-output-{pid}.jsonl').open('w') as f:
                for record in records:
                    request = record.get('request', {})
                    f.write(json.dumps(dict(pid=pid, actor_id=actor_id, actor_name=name,
                                           session_id=request.get('session_id'),
                                           gc_id=request.get('gc_id'), **record)) + '\n')
            results.append({k: container[k] for k in ('actor_name', 'namespace', 'actor_id', 'pid',
                                                     'first_output_record_count', 'possibly_truncated')})
        except Exception as error:
            errors.append(dict(actor_name=name, error=repr(error)))
finally:
    # Disconnect only this observer; never ray stop/kill or role.stop.
    ray.shutdown()
summary = dict(expected_actors=names, expected_sessions=sorted(expected_sessions), actors=results, errors=errors,
               complete=not errors and len(results) == len(names),
               pid_source='installed Ray GCS debugging actor_state API; explicit owned actor only',
               lifecycle='snapshot before role drain; not a physical completion proof')
(a.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary))
raise SystemExit(not summary['complete'])
