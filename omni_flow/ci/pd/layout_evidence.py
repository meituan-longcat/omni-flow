"""Read sealed native manifests and qualify exact-copy versus reshard evidence.

Validation tooling only: no allocation, cache ownership, or layout policy lives here.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import sys


def _canonical_layouts(resource, local, rank, members):
    """Read the sealed coverage declaration; resource layouts are rank-local."""
    declarations = resource['layout_coverage']['declarations']
    if len(declarations) != len(members):
        raise ValueError('incomplete native TP coverage declaration')
    canonical = declarations[0]['canonical_component_layouts']
    ranks = set()
    for declaration in declarations:
        declared_rank = declaration['rank']
        if (type(declared_rank) is not int or not 0 <= declared_rank < len(members)
                or declared_rank in ranks or declaration['tp_size'] != len(members)
                or any(declaration[key] != resource[key] for key in ('parameter', 'revision', 'schema'))
                or declaration['canonical_component_layouts'] != canonical
                or set(declaration['component_layouts']) != set(canonical)):
            raise ValueError('inconsistent native TP coverage declaration')
        ranks.add(declared_rank)
        if declared_rank == rank and declaration['component_layouts'] != local:
            raise ValueError('rank physical views differ from sealed coverage')
    if resource['component_layouts'] != local:
        raise ValueError('resource physical views differ from registered components')
    return canonical


def _inventory(rows, expected_ranks):
    resources = {}
    for row in rows:
        identity = (row['parameter'], row['revision'], row['schema'])
        models = row['response']['models']
        if not models:
            continue
        if identity in resources or len(models) != expected_ranks:
            raise ValueError('duplicate resource or incomplete registered rank coverage')
        if len({model.get('replica') is None for model in models}) != 1:
            raise ValueError('mixed explicit and legacy replica declarations')
        participants = set()
        physical_pools = set()
        legacy_coverage = {}
        pipeline_groups = {}
        full_canonicals = []
        fields = []
        for model in models:
            rank = model['rank']
            resource = model['resource']
            components = model['components']
            membership = model.get('replica')
            if membership is None:
                # describe_models may expose legacy manifests without logical
                # replica membership. The expected total counts physical
                # bindings across replicas, not the TP width of each binding.
                declarations = resource['layout_coverage']['declarations']
                replica = list(range(len(declarations)))
                pools = tuple(sorted(field['pool'] for field in components))
                if not pools or any(not isinstance(pool, str) or not pool for pool in pools):
                    raise ValueError('missing native physical pool identity')
                if len(set(pools)) != len(pools):
                    raise ValueError('repeated native physical pool binding')
                if physical_pools.intersection(pools):
                    raise ValueError('overlapping native physical pool bindings')
                physical_pools.update(pools)
                member = ('physical', pools)
                coverage = json.dumps(sorted(declarations, key=lambda item: item['rank']), sort_keys=True)
                counts = legacy_coverage.setdefault(coverage, [0] * len(replica))
            else:
                replica = membership['participants']
            if type(rank) is not int or not 0 <= rank < len(replica):
                raise ValueError('invalid native rank declaration')
            if membership is None:
                counts[rank] += 1
            else:
                member = ('participant', replica[rank])
            if member in participants:
                raise ValueError('duplicate native participant')
            participants.add(member)
            if (resource['parameter'], resource['revision'], resource['schema']) != identity:
                raise ValueError('manifest identity differs from queried resource')
            local = {field['component']: field['layout'] for field in components}
            pipeline = model.get('pipeline')
            if pipeline is None:
                canonical = _canonical_layouts(resource, local, rank, replica)
                full_canonicals.append(canonical)
            else:
                if membership is None:
                    raise ValueError('pipeline requires explicit replica membership')
                stage, stages = pipeline['stage'], pipeline['stages']
                if (type(stage) is not int or not isinstance(stages, list)
                        or not 2 <= len(stages) <= 64 or not 0 <= stage < len(stages)
                        or any(not isinstance(part, list) or not part for part in stages)):
                    raise ValueError('invalid pipeline stage declaration')
                members = [peer for part in stages for peer in part]
                if (members != replica or len(members) > 64
                        or any(type(peer) is not int or not 0 <= peer <= 0xffffffff for peer in members)
                        or len(set(members)) != len(members)
                        or any(len(part) != len(stages[0]) for part in stages)):
                    raise ValueError('incomplete or repeated pipeline participants')
                local_rank = rank - sum(len(part) for part in stages[:stage])
                if not 0 <= local_rank < len(stages[stage]):
                    raise ValueError('pipeline rank belongs to another stage')
                canonical = _canonical_layouts(resource, local, local_rank, stages[stage])
                group = pipeline_groups.setdefault(tuple(replica),
                    dict(stages=stages, ranks=set(), canonical={}))
                if group['stages'] != stages or rank in group['ranks']:
                    raise ValueError('inconsistent pipeline plan or repeated worker')
                group['ranks'].add(rank)
                if stage in group['canonical'] and group['canonical'][stage] != canonical:
                    raise ValueError('pipeline stage canonical coverage differs across TP ranks')
                group['canonical'][stage] = canonical
            if (not local or len(local) != len(components)
                    or set(local) != set(resource['components']) or set(local) != set(canonical)):
                raise ValueError('incomplete or repeated component coverage')
            if any(not isinstance(layout, dict) or not layout for layout in local.values()):
                raise ValueError('missing physical layout')
            fields.append((local, canonical))
        if any(not counts or min(counts) == 0 or len(set(counts)) != 1
               for counts in legacy_coverage.values()):
            raise ValueError('incomplete native physical TP rank coverage')
        for replica, group in pipeline_groups.items():
            if (group['ranks'] != set(range(len(replica)))
                    or set(group['canonical']) != set(range(len(group['stages'])))):
                raise ValueError('incomplete full-model pipeline stage inventory')
            canonical = {}
            for stage in range(len(group['stages'])):
                coverage = group['canonical'][stage]
                if canonical.keys() & coverage.keys():
                    raise ValueError('pipeline stages overlap canonical components')
                canonical.update(coverage)
            full_canonicals.append(canonical)
        if not full_canonicals or any(value != full_canonicals[0] for value in full_canonicals):
            raise ValueError('replicas disagree on complete canonical component coverage')
        # This is an inventory of sealed native component declarations, not a
        # byte-layout compiler. Actual IO completion still requires native
        # transfer/publication receipts in analyze_pd_logs.
        resources[identity] = [(local, full_canonicals[0]) for local, _ in fields]
    if not resources:
        raise ValueError('no sealed model manifests')
    return resources


def compare_layouts(source_path, target_path, source_ranks, target_ranks):
    """Exact-copy proof requires complete, identical registered component views.

    Other geometries still require actual native transformation receipts. This
    does not implement a second layout compiler or assert per-page IO completion.
    """
    result = {'valid': False, 'exact_copy_compatible': False}
    try:
        if source_ranks < 1 or target_ranks < 1:
            raise ValueError('positive expected participant counts required')
        source_path, target_path = Path(source_path), Path(target_path)
        source = _inventory(json.loads(source_path.read_text()), source_ranks)
        target = _inventory(json.loads(target_path.read_text()), target_ranks)
        if source.keys() != target.keys():
            raise ValueError('source/target resource coverage differs')
        exact = True
        for identity, views in source.items():
            canonical = views[0][1]
            if any(view[1] != canonical for view in views + target[identity]):
                raise ValueError('source/target canonical component layouts differ')
            for local, _ in target[identity]:
                if any(not any(source_local.get(component) == layout
                               for source_local, _ in views)
                       for component, layout in local.items()):
                    exact = False
        result.update(valid=True, exact_copy_compatible=exact,
                      source_ranks=source_ranks, target_ranks=target_ranks,
                      resource_count=len(source),
                      component_counts=[len(views[0][1]) for views in source.values()],
                      manifest_sha256={side: hashlib.sha256(path.read_bytes()).hexdigest()
                                       for side, path in [('source', source_path), ('target', target_path)]})
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        result['error'] = str(error)
    return result


async def snapshot_rows(socket, identities):
    import omni_flow_data_flow_v2_native as native
    from omni_flow.utils.native_runtime.asyncio import call_native
    client = native.Client(socket)
    rows = []
    for parameter, revision, schema in identities:
        value = json.loads(await call_native(client.call_json_async, native.NativeCompletionPort,
            request=json.dumps(dict(method='describe_models', parameter=parameter, revision=revision))))
        rows.append(dict(parameter=parameter, revision=revision, schema=schema, response=value))
    return rows


async def snapshot(socket, identities_path, output):
    identities = json.load(sys.stdin) if str(identities_path) == '-' else json.loads(Path(identities_path).read_text())
    rows = await snapshot_rows(socket, identities)
    payload = json.dumps(rows, indent=2) + '\n'
    if str(output) == '-':
        sys.stdout.write(payload)
    else:
        Path(output).write_text(payload)


def remote_snapshot_environment(python_overlay, project):
    # A separate SSH diagnostic does not inherit the Ray worker environment.
    # Use the same explicit native artifact and library paths as the service.
    paths = [python_overlay, os.environ.get('OMNI_FLOW_V2_NATIVE_PYTHONPATH', ''), str(project)]
    return ['env', '-u', 'PYTHONHOME', '-u', 'PYTHONEXECUTABLE', '-u', '__PYVENV_LAUNCHER__',
            'PYTHONNOUSERSITE=1', 'PYTHONDONTWRITEBYTECODE=1',
            'PYTHONPATH=' + ':'.join(dict.fromkeys(path for path in paths if path)),
            'LD_LIBRARY_PATH=' + os.environ.get('LD_LIBRARY_PATH', '')]


async def remote_snapshot(remote, command, identities):
    """Transport metadata itself; neither host needs the other's temp files."""
    process = await asyncio.create_subprocess_exec(
        'ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', remote,
        shlex.join(command), stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE)
    stdout, _ = await process.communicate(json.dumps(identities).encode())
    if process.returncode:
        raise RuntimeError(f'remote native manifest snapshot failed (exit {process.returncode})')
    rows = json.loads(stdout)
    if not isinstance(rows, list) or not rows:
        raise ValueError('remote native manifest snapshot must be a nonempty list')
    return rows


def mm_endpoints(text, actors, group, hosts):
    """Match every owned MM socket to fresh Ray placement, independent of phase."""
    prefix = 'data_flow_v2_' + group + '_'
    sockets = {}
    for name, path in re.findall(r"MM '([^']+)' info: port=\d+, ipc_path=(\S+)\. Checking", text):
        if name.startswith(prefix):
            sockets.setdefault(name, set()).add(path)
    selected = [row for row in actors if row['name'].startswith('mm_actor_' + group + '_')]
    if not selected or len({row['name'] for row in selected}) != len(selected):
        raise ValueError('missing or duplicate owned MM placement')
    result = []
    for row in selected:
        name = 'data_flow_v2_' + row['name'][len('mm_actor_'):]
        paths = sockets.get(name, set())
        if row['state'] != 'ALIVE' or row['address'] not in hosts or len(paths) != 1:
            raise ValueError('MM socket does not match a unique live owned placement')
        result.append(dict(name=name, host=row['address'], socket=next(iter(paths))))
    if len(result) != len(sockets):
        raise ValueError('MM socket inventory contains unobserved actors')
    return sorted(result, key=lambda row: row['name'])


def mm_endpoints_from_redis(text, mm_rows, live_node_hosts, group, hosts):
    """Match every owned MM socket to fresh Redis/ClusterScheduler placement."""
    prefix = 'data_flow_v2_' + group + '_'
    sockets = {}
    for name, path in re.findall(r"MM '([^']+)' info: port=\d+, ipc_path=(\S+)\. Checking", text):
        if name.startswith(prefix):
            sockets.setdefault(name, set()).add(path)
    selected = [row for row in mm_rows if str(row.get('mm_name', '')).startswith(prefix)]
    if not selected or len({row['mm_name'] for row in selected}) != len(selected):
        raise ValueError('missing or duplicate owned MM placement in Redis')
    result = []
    for row in selected:
        name = str(row['mm_name'])
        host = str(row.get('host') or '')
        sock = str(row.get('ipc_path') or '')
        paths = sockets.get(name, set())
        if (
            host not in hosts
            or (live_node_hosts and host not in live_node_hosts)
            or len(paths) != 1
            or sock != next(iter(paths))
        ):
            raise ValueError('MM socket does not match a unique live owned placement')
        result.append(dict(name=name, host=host, socket=sock))
    if len(result) != len(sockets):
        raise ValueError('MM socket inventory contains unobserved MM endpoints')
    return sorted(result, key=lambda row: row['name'])


def merge_snapshots(snapshots):
    """Combine inventory only; retain duplicate bindings for strict validation."""
    result = {}
    coverage = None
    for rows in snapshots:
        seen = set()
        for row in rows:
            identity = tuple(row[key] for key in ('parameter', 'revision', 'schema'))
            if identity in seen:
                raise ValueError('duplicate resource in one MM snapshot')
            seen.add(identity)
            output = result.setdefault(identity, dict(zip(('parameter', 'revision', 'schema'), identity),
                                                       response=dict(models=[])))
            output['response']['models'].extend(row['response']['models'])
        if not seen or coverage is not None and coverage != seen:
            raise ValueError('MM snapshots have incomplete queried resource coverage')
        coverage = seen
    if not result:
        raise ValueError('no MM snapshots collected')
    return [result[key] for key in sorted(result)]


async def collect(args):
    from omni_flow.utils.redis_management.tooling import admin_client
    from omni_flow.data_flow.client.metadata_testing import resource_identity
    root = args.run_dir.resolve()
    client = admin_client(asynchronous=True, host=args.redis_host, port=args.redis_port,
                         password=os.environ['REDIS_PASSWORD'], decode_responses=True)
    identities = set()
    mm_rows = []
    try:
        async for key in client.scan_iter(match='dfv2:*:config', count=100):
            namespace, identity = resource_identity(key)
            if namespace != args.namespace:
                continue
            if len(identity) != 3:
                raise ValueError('unsupported metadata identity')
            identities.add(tuple(identity))
        if args.cluster_namespace:
            seen_mm_keys = set()
            for pattern in ('omni:launch:mm_info:*', 'omni:v*:launch:mm_info:*'):
                async for key in client.scan_iter(match=pattern, count=100):
                    if key in seen_mm_keys:
                        continue
                    seen_mm_keys.add(key)
                    raw = await client.get(key)
                    if raw:
                        mm_rows.append(json.loads(raw))
    finally:
        await client.aclose()
    if not identities:
        raise ValueError('run has no registered metadata resources')
    identities_path = root / 'registered-resource-identities.json'
    identities_path.write_text(json.dumps(sorted(identities), indent=2) + '\n')
    text = (root / 'logs/service.log').read_text(errors='replace')
    live_node_hosts = set()
    actors = []
    if args.cluster_namespace:
        from omni_flow.control_flow import native as cf_native
        password = os.environ.get('REDIS_PASSWORD') or ''
        auth = f':{password}@' if password else ''
        redis_url = f'redis://{auth}{args.redis_host}:{int(args.redis_port)}/0'
        scheduler = cf_native().ClusterScheduler(redis_url, args.cluster_namespace)
        live_node_hosts = {str(node.get('host_ip') or '') for node in scheduler.live_nodes()}
    else:
        from omni_flow.ci.runtime_probe import isolated_json_probe
        actors = isolated_json_probe('omni_flow.ci.ray_probe:actor_states',
            dict(address=args.ray_address, groups=[args.prefill_group, args.decode_group]), timeout_s=5)
    project = Path(__file__).resolve().parents[3]
    provenance = {}
    for phase, group in [('prefill', args.prefill_group), ('decode', args.decode_group)]:
        if args.cluster_namespace:
            endpoints = mm_endpoints_from_redis(
                text, mm_rows, live_node_hosts, group, {args.redis_host, args.remote_node_ip}
            )
        else:
            endpoints = mm_endpoints(text, actors, group, {args.redis_host, args.remote_node_ip})
        snapshots = []
        for endpoint in endpoints:
            if endpoint['host'] == args.redis_host:
                rows = await snapshot_rows(endpoint['socket'], sorted(identities))
            else:
                command = remote_snapshot_environment(args.python_overlay, project) + [
                    args.remote_python, str(Path(__file__).resolve()), 'snapshot',
                    '--socket', endpoint['socket'], '--identities', '-', '--output', '-']
                rows = await remote_snapshot(args.remote, command, sorted(identities))
            snapshots.append(rows)
        (root / f'{phase}-model-layouts.json').write_text(json.dumps(merge_snapshots(snapshots), indent=2) + '\n')
        provenance[phase] = endpoints
    (root / 'layout-evidence-sources.json').write_text(json.dumps(provenance, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    child = commands.add_parser('snapshot')
    for key in ['socket', 'identities', 'output']:
        child.add_argument('--' + key, required=True)
    child = commands.add_parser('collect')
    child.add_argument('--run-dir', type=Path, required=True)
    child.add_argument('--redis-port', type=int, required=True)
    for key in ['redis-host', 'namespace', 'prefill-group', 'decode-group', 'remote', 'python-overlay', 'remote-python',
                'remote-node-ip']:
        child.add_argument('--' + key, required=True)
    child.add_argument('--ray-address')
    child.add_argument('--cluster-namespace')
    args = parser.parse_args()
    if args.command == 'snapshot':
        asyncio.run(snapshot(args.socket, args.identities, args.output))
    else:
        if not args.ray_address and not args.cluster_namespace:
            parser.error('collect requires --ray-address or --cluster-namespace')
        asyncio.run(collect(args))


if __name__ == '__main__':
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    main()
