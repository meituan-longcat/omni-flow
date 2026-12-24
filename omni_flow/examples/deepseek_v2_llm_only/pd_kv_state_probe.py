#!/usr/bin/env python3
"""Exercise an owned PD service and inspect its real Rust lifecycle counters.

This is a diagnostic client. It does not allocate MM resources, infer cache
ownership, or replace native publication/transfer receipts. Cancellation cases
require observing the requested compute phase before disconnecting the client.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
from pathlib import Path
import uuid

from omni_flow.examples.deepseek_v2_llm_only.pd_preflight import topology

from omni_flow.ci.pd.actors import (
    TOP_COUNTERS, CLEANUP_COUNTERS, Probe, PhasePlacement,
    lifecycle_issues, role_compute_active, select_actors, observe_placement,
    discover_native_actors, placement_issues as validate_placement,
)


def placement_issues(rows, layout):
    phases = [PhasePlacement(role=role,
        actor_count=getattr(layout, f'{phase}_replicas') * getattr(layout, f'{phase}_nodes'),
        host_count=2 if layout.shared_hosts else 1,
        devices_per_actor=getattr(layout, f'{phase}_tp') * getattr(layout, f'{phase}_pp') // getattr(layout, f'{phase}_nodes'))
        for phase, role in [('prefill', 'llm_prefill'), ('decode', 'llm')]]
    return validate_placement(rows, phases)


def _positive_float(value):
    result = float(value)
    if not 0 < result < float('inf'):
        raise argparse.ArgumentTypeError('must be finite and positive')
    return result


async def consume(url, payload, timeout_s, directory):
    from omni_flow.utils.client.batch import async_run_batch, http_spec, openai_result
    spec=http_spec(url,payload)
    # Use the exact token-work contract below instead of the generic client's
    # non-whitespace answer check. Rust still owns HTTP/SSE terminal and drain.
    spec["output_json_pointers"]=[]
    native = await async_run_batch([spec],[],concurrency=1,warmup_concurrency=1,
        timeout_s=timeout_s,directory=directory)
    if not native["requests"]: raise RuntimeError(f"native request not started: {native['errors']}")
    # This probe verifies fixed-length numerical work and resource ownership,
    # not answer quality. Whitespace tokens are real generated output; stripping
    # them can misclassify a complete execution as an absent response.
    row=native["requests"][0];value=openai_result(row,require_text=False)
    if not native["passed"] or not value["ok"]: raise RuntimeError(value["error"] or str(native["errors"]))
    expected=payload["max_tokens"]
    if (not value["completed"] or not value["text"] or value["output_events"] == 0
            or value["output_tokens"] != expected):
        raise RuntimeError(f"incomplete fixed-length generation: expected {expected} tokens, received {value['output_tokens']}")
    return dict(response_bytes=int(row["protocol_metadata"]["response_body_bytes"]),
        event_count=len(row["events"])-1,done=row["terminal_ns"] is not None,text=value["text"],
        output_tokens=value["output_tokens"],
        raw_events_file=native["raw_events_file"],timing_identity=native["timing_identity"])


def record_request(report, output, name, request):
    """Persist replay input before sending; retain it even if the client fails."""
    import copy
    report.setdefault('requests', []).append(dict(id=name, payload=copy.deepcopy(request)))
    path = output.with_suffix('.requests.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(report['requests'], indent=2) + '\n')
    temporary.replace(path)


async def exercise(args, actors, report):
    probe = Probe(actors, timeout_s=args.timeout_s, poll_s=args.poll_s)
    report['observations'] = probe.observations
    await probe.drained()
    report['prompt_key'] = args.prompt_key or uuid.uuid4().hex
    prefix = f"PD native KV state validation {report['prompt_key']}. "
    prompt = prefix + ('Shared cache transfers preserve canonical token positions and request ownership. ' * 128)
    session_id = f'pd-state-{uuid.uuid4().hex}'
    def payload(text, *, session=session_id, tokens=32):
        return dict(model=args.model, session_id=session, stream=True,
                    messages=[dict(role='user', content=text)], max_tokens=tokens,
                    temperature=0, extra_body=dict(sampling_params=dict(ignore_eos=True, top_k=1)))
    cases = report['cases']
    differences = report['text_differences'] = []

    async def consume_and_drain(request):
        try:
            return await consume(args.url,request,args.timeout_s,args.output.with_suffix(".native-"+uuid.uuid4().hex))
        finally:
            await probe.drained()

    # A fresh prefix is cold relative to this probe; the sealed MM/transfer
    # receipts must independently prove physical cold/warm placement.
    for name, request in (
        ('fresh_prefix', payload(prompt)),
        ('repeat_prefix', payload(prompt)),
        ('session_continuation', payload(prompt + ' Continue with the ownership invariant.')),
        ('isolated_session', payload(prompt, session=f'pd-state-{uuid.uuid4().hex}')),
    ):
        record_request(report, args.output, name, request)
        result = await consume_and_drain(request)
        cases.append(dict(id=name, response=result, drained=True))
    # Retain numerical observations alongside the responses and physical receipts.
    outputs = {case['id']: case['response']['text'] for case in cases}
    if len({outputs[name] for name in ('fresh_prefix', 'repeat_prefix', 'isolated_session')}) != 1:
        differences.extend(name for name in ('repeat_prefix', 'isolated_session')
                           if outputs[name] != outputs['fresh_prefix'])
    for name, role, repetitions, tokens in (
        ('prefill_disconnect', 'llm_prefill', 2048, 256),
        ('decode_disconnect', 'llm', 128, 1024),
    ):
        request = payload(f'{uuid.uuid4().hex} ' + prefix * repetitions,
                          session=f'pd-state-{uuid.uuid4().hex}', tokens=tokens)
        record_request(report, args.output, name, request)
        task = asyncio.create_task(consume(args.url,request,args.timeout_s,args.output.with_suffix(".native-"+uuid.uuid4().hex)))
        try:
            observed = await probe.phase_active(role, task,
                exclude_roles=('llm',) if role == 'llm_prefill' else ())
        finally:
            task.cancel()
            try:
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            finally:
                await probe.drained()
        cases.append(dict(id=name, observed_active_actors=[row['name'] for row in observed],
                          client_disconnected=True, drained=True))
        recovery = payload(prompt)
        record_request(report, args.output, name + '_recovery', recovery)
        result = await consume_and_drain(recovery)
        cases.append(dict(id=name + '_recovery', response=result, drained=True))
        if result['text'] != outputs['fresh_prefix']:
            differences.append(name + '_recovery')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--address', required=True)
    parser.add_argument('--prefill-group', required=True)
    parser.add_argument('--decode-group', required=True)
    parser.add_argument('--topology', required=True)
    parser.add_argument('--url', required=True)
    parser.add_argument('--model', default='deepseek-v2-llm-only-chat')
    parser.add_argument('--timeout-s', type=_positive_float, default=300)
    parser.add_argument('--poll-s', type=_positive_float, default=0.02)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prompt-key', help='literal prefix key from a captured request for reproduction')
    parser.add_argument('--redis-host', default=os.environ.get('RAY_HEAD_IP'))
    parser.add_argument('--redis-port', type=int, default=int(os.environ['REDIS_PORT']) if os.environ.get('REDIS_PORT') else None)
    parser.add_argument('--redis-password', default=os.environ.get('REDIS_PASSWORD'))
    args = parser.parse_args(argv)
    layout = topology(args.topology)
    report = dict(success=False, topology=args.topology, cases=[],
                  scope='client states and native role physical drain; does not certify KV hit rates, DP rank coverage, transfer receipts or storage layout')
    ray_initialized = False
    try:
        roles = dict(entry=1, llm_prefill=layout.prefill_replicas * layout.prefill_nodes,
                     llm=layout.decode_replicas * layout.decode_nodes)
        actors = None
        if args.redis_host and args.redis_port:
            actors = discover_native_actors(
                args.redis_host,
                args.redis_port,
                args.redis_password,
                (args.prefill_group, args.decode_group),
                roles,
                timeout_s=min(10.0, args.timeout_s),
            )
        if actors is None:
            import ray
            ray.init(address=args.address, ignore_reinit_error=True, logging_level='ERROR')
            ray_initialized = True
            actors = select_actors(ray.util.list_named_actors(all_namespaces=True),
                                  (args.prefill_group, args.decode_group), roles)
            for actor in actors:
                actor['handle'] = ray.get_actor(actor['name'], namespace=actor['namespace'])
        report['placement'] = observe_placement([actor for actor in actors if actor['role'] in ('llm_prefill', 'llm')])
        problems = placement_issues(report['placement'], layout)
        if problems:
            raise RuntimeError('; '.join(problems))
        asyncio.run(exercise(args, actors, report))
        report['success'] = True
    except (Exception, KeyboardInterrupt) as exc:
        report['error'] = repr(exc)
    finally:
        if ray_initialized:
            import ray
            ray.shutdown()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(success=report['success'], cases=len(report['cases']),
                          output=str(args.output), error=report.get('error'))))
    return 0 if report['success'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
