"""Real-checkpoint linear-state + QSA + PLE CI using the shared native backend harness."""
import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys

EXAMPLE = Path(__file__).resolve().parents[2]
ROOT = EXAMPLE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from omni_flow.data_flow.client.metadata_testing import decode_identity, resource_identity

CHECKPOINT = (
    '/mnt/dolphinfs/ssd_pool/docker/user/hadoop-efficient-llm/hewenlong02/qwen4/'
    'huggingface.co/Qwen/Qwen4-35B-A3B'
)


def read_results(path):
    results = {}
    text = path.read_text()
    if 'PASS actual shared LlmBackend.generate/native MM sglang' not in text:
        raise AssertionError(f'{path}: missing backend completion evidence')
    if 'SHARED_BACKEND_SERVING_DRAIN_PASS' not in text:
        raise AssertionError(f'{path}: missing native serving drain evidence')
    for line in text.splitlines():
        if line.startswith('SHARED_BACKEND_RESULT '):
            _, index, value = line.split(' ', 2)
            frames = ast.literal_eval(value)
            tokens = frames[-1]['full_output_tokens']
            if not frames[-1].get('finish') or not tokens:
                raise AssertionError(f'{path}: incomplete generation {index}')
            if int(index) in results:
                raise AssertionError(f'{path}: duplicate generation {index}')
            results[int(index)] = tokens
    if len(results) < 2:
        raise AssertionError(f'{path}: missing repeated generations')
    return results


def read_offload_evidence(path, metadata_path):
    """Prove checkpoint File restore and full KV-prefix restore without Device replicas."""
    prefix = 'SHARED_BACKEND_PRESSURE_RESTORE_CONFIRMED '
    restores = [ast.literal_eval(line[len(prefix):]) for line in path.read_text().splitlines()
                if line.startswith(prefix)]
    assert len(restores) == 1 and restores[0]['checkpoint_end'] > 0, 'missing restore endpoint'
    restore = restores[0]
    metadata = json.loads(metadata_path.read_text())
    manifests, replicas = [], {}
    replica_catalogs = {}
    group_catalogs = {}
    group_index_catalogs = {}
    for key, value in metadata.items():
        if value.get('kind') != 'hash':
            continue
        if key.endswith(':replicas'):
            _, identity = resource_identity(key)
            replica_catalogs[identity] = dict(value['value'])
        elif key.endswith(':rgroups'):
            _, identity = resource_identity(key)
            parsed_groups = {}
            index_map = {}
            for gid, raw_spec in value['value'].items():
                if gid.startswith('g_'):
                    parsed_groups[gid] = json.loads(raw_spec)
                elif gid.startswith('ig:'):
                    index_map[int(gid[3:])] = str(raw_spec)
            group_catalogs[identity] = parsed_groups
            group_index_catalogs[identity] = index_map

    def _add_group_spec_media(identity, spec, page_id):
        if not spec or not isinstance(spec.get('m'), list):
            raise ValueError('missing or malformed group catalog entry')
        if spec.get('v') == 2:
            medium = json.loads(spec['s'])['medium']
            for member in spec['m']:
                replicas.setdefault((*identity, member[0], page_id), set()).add(medium)
        else:
            for member in spec['m']:
                component, canonical_id = member[0], member[1]
                location = decode_identity(canonical_id)['location']
                replicas.setdefault((*identity, component, page_id), set()).add(
                    location['storage']['medium']
                )

    def _decode_uvarints(raw_bytes):
        vals, pos, n = [], 0, len(raw_bytes)
        while pos < n:
            res, shift = 0, 0
            while pos < n:
                b = raw_bytes[pos]
                pos += 1
                res |= (b & 0x7F) << shift
                if (b & 0x80) == 0:
                    break
                shift += 7
            vals.append(res)
        return vals

    for key, value in metadata.items():
        if key.startswith('dfv2:') and ':checkpoint:' in key and value['kind'] == 'string':
            identity = decode_identity(key.split(':checkpoint:', 1)[1])
            if identity[1] == 'pressure-0':
                manifests.append(json.loads(value['value']))
        if value['kind'] != 'hash':
            continue
        if ':page:' in key:
            _, identity = resource_identity(key)
            component, page_id = decode_identity(key.split(':page:', 1)[1])
            catalog = replica_catalogs.get(identity, {})
            media = replicas.setdefault((*identity, component, int(page_id)), set())
            for field, record in value['value'].items():
                if field == '__ledger':
                    continue
                fields = json.loads(record)
                if not isinstance(fields, list) or any(not isinstance(v, str) for v in fields):
                    raise ValueError('snapshot descriptor layout')
                if len(fields) == 7:
                    state = fields[5]
                elif len(fields) == 3:
                    state = 'ready'
                elif len(fields) == 4:
                    state = fields[2]
                else:
                    raise ValueError('snapshot descriptor layout')
                if state == 'ready':
                    canonical_id = catalog.get(field, field) if field.startswith('r_') else field
                    location = decode_identity(canonical_id)['location']
                    media.add(location['storage']['medium'])
        elif ':gpage:' in key:
            _, identity = resource_identity(key)
            page_id = int(key.split(':gpage:', 1)[1])
            gcat = group_catalogs.get(identity, {})
            for gid, record in value['value'].items():
                if not gid.startswith('g_') or ',' not in str(record):
                    continue
                spec = gcat.get(gid)
                _add_group_spec_media(identity, spec, page_id)
        elif ':gb:' in key:
            _, identity = resource_identity(key)
            gcat = group_catalogs.get(identity, {})
            imap = group_index_catalogs.get(identity, {})
            for field, record in value['value'].items():
                raw_field = field.encode('latin1') if isinstance(field, str) else bytes(field)
                if len(raw_field) != 8:
                    continue
                page_id = int.from_bytes(raw_field, 'big')
                raw_rec = record.encode('latin1') if isinstance(record, str) else bytes(record)
                nums = _decode_uvarints(raw_rec)
                for idx in range(0, len(nums) - 2, 3):
                    gid = imap.get(nums[idx])
                    if gid and gid in gcat:
                        _add_group_spec_media(identity, gcat[gid], page_id)
    assert len(manifests) == 1, 'missing or ambiguous pressure session manifest'
    manifest_data = manifests[0]['data']
    records = [r for r in manifest_data['records'] if r['end'] == restore['checkpoint_end']]
    if len(records) == 1 and 'fields' in records[0]:
        record_fields = records[0]['fields']
    elif len(records) == 1 and 'field_indices' in records[0]:
        descriptors = manifest_data.get('descriptors')
        if not isinstance(descriptors, list):
            raise ValueError('compacted checkpoint manifest missing descriptors table')
        record_fields = [[descriptors[idx] for idx in group] for group in records[0]['field_indices']]
    else:
        record_fields = []
    assert len(records) == 1 and record_fields, 'restored anchor missing from pre-revisit snapshot'
    pages = 0
    for group in record_fields:
        assert group, 'checkpoint field has no storage'
        for item in group:
            page = item['page']
            key = tuple(page[name] for name in ('parameter', 'revision', 'schema', 'component', 'page_id'))
            assert replicas.get(key) == {'file'}, 'restored checkpoint is not proven File-only'
            pages += 1
    kv_ids = set(restore['kv_page_ids'])
    assert kv_ids, 'restored KV page identity is missing'
    kv_groups = {}
    expected_groups = {key[1:4] for key in replicas if key[0] == restore['kv_parameter']}
    for (parameter, revision, schema, component, page), media in replicas.items():
        if parameter == restore['kv_parameter'] and page in kv_ids:
            assert media and media <= {'host', 'file'}, 'restored KV is not proven off Device'
            kv_groups.setdefault((revision, schema, component), set()).add(page)
    assert kv_groups and kv_groups.keys() == expected_groups and all(ids == kv_ids for ids in kv_groups.values()), 'restored KV coverage is incomplete'
    return dict(checkpoint_end=restore['checkpoint_end'], field_groups=len(record_fields),
                file_only_pages=pages, kv_component_groups=len(kv_groups),
                kv_off_device_pages=sum(map(len, kv_groups.values())), snapshot='before-revisit')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=('restore', 'pressure', 'capture'), required=True)
    parser.add_argument('--mtp', action='store_true')
    parser.add_argument('--tp-size', type=int, choices=(1, 2), default=2)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--library', default=os.environ.get('OMNI_FLOW_NATIVE_LIBRARY'))
    parser.add_argument('--daemon', default=os.environ.get('OMNI_FLOW_V2_DAEMON'))
    args = parser.parse_args()
    if not args.library or not args.daemon:
        parser.error('set OMNI_FLOW_NATIVE_LIBRARY and OMNI_FLOW_V2_DAEMON (built candidate paths)')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / 'result.json').unlink(missing_ok=True)
    config = json.loads((EXAMPLE / 'ci/resources/native_capacity.json').read_text())
    if not args.mtp:
        engine = config['sglang_engine_kwargs']
        for key in tuple(engine):
            if key.startswith('speculative_'):
                del engine[key]
    config_path = output / 'capacity.json'
    config_path.write_text(json.dumps(config, indent=2) + '\n')
    env = dict(
        os.environ,
        OMNI_FLOW_VALIDATION_CHECKPOINT=os.environ.get('OMNI_FLOW_MODEL_ROOT', CHECKPOINT),
        OMNI_FLOW_VALIDATION_CONFIG=str(config_path),
    )
    common = [
        sys.executable,
        str(ROOT / 'omni_flow/compute_flow/llm/backends/tests/run_llm_backend_gpu.py'),
        '--library', str(Path(args.library).resolve()),
        '--daemon', str(Path(args.daemon).resolve()),
        '--engine', 'sglang',
        '--skip-embedding',
        '--tp-size', str(args.tp_size),
        '--model-fixture', 'omni_flow.compute_flow.llm.backends.tests.native_checkpoint_fixture',
        '--generation-tokens', '64',
        '--checkpoint-stride', '64',
        '--bounded-checkpoints',
        '--strict-history',
        '--serving-admission',
        '--enable-cuda-graph',
        '--checkpoint-pages', '2',
        '--checkpoint-file-tier',
    ]
    if args.case == 'restore':
        scenarios = {'held': ['--multi-turn', '--session-hold'], 'restored': ['--multi-turn']}
    elif args.case == 'capture':
        scenarios = {'capture': ['--verify-state-capture']}
    else:
        scenarios = {
            'pressure': [
                '--kv-capacity-tokens', '512',
                '--kv-file-tier',
                '--kv-pressure-requests', '12',
                '--kv-pressure-concurrency', '2',
                '--kv-pressure-sessions',
                '--require-pressure-restore',
                '--cuda-graph-batch-sizes', '1', '4',
            ]
        }
    results, offload = {}, None
    for name, flags in scenarios.items():
        log = output / f'{name}.log'
        diagnostics = output / name / 'native-diagnostics'
        env['OMNI_FLOW_TEST_DIAGNOSTICS_DIR'] = str(diagnostics)
        print(f'Running {name}; log: {log}', flush=True)
        with log.open('w') as stream:
            subprocess.run(common + flags, cwd=ROOT, env=env, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
        results[name] = read_results(log)
        if args.case == 'pressure':
            offload = read_offload_evidence(log, diagnostics / 'before-revisit/metadata.json')
    if args.case == 'restore' and results['held'] != results['restored']:
        raise AssertionError('resident and restored generations differ; inspect held.log/restored.log')
    (output / 'result.json').write_text(json.dumps(dict(
        case=args.case, mtp=args.mtp,
        checkpoint=env['OMNI_FLOW_VALIDATION_CHECKPOINT'],
        results=results, offload=offload, passed=True,
    ), indent=2) + '\n')
    print(f'PASS {args.case} mtp={args.mtp}', flush=True)


if __name__ == '__main__':
    main()
