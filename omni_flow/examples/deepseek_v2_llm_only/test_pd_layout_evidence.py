import asyncio
import copy
import json
import os
from pathlib import Path
import subprocess
import shlex
import sys
import sysconfig

import pytest

from omni_flow.examples.deepseek_v2_llm_only import analyze_pd_logs
from omni_flow.ci.pd import layout_evidence as pd_layout_evidence


@pytest.fixture
def isolated_ssh_transport(tmp_path, monkeypatch):
    remote = tmp_path / 'remote-only'
    remote.mkdir()
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    ssh = bin_dir / 'ssh'
    ssh.write_text(f'#!{sys.executable}\nimport os,sys\nos.chdir({str(remote)!r})\n'
                   'os.execv("/bin/bash", ["bash", "-c", sys.argv[-1]])\n')
    ssh.chmod(0o755)
    monkeypatch.setenv('PATH', str(bin_dir) + os.pathsep + os.environ['PATH'])
    return remote


def test_remote_snapshot_transports_payload_without_shared_files(isolated_ssh_transport):
    identities = [['parameter $(false)', 'revision with spaces', 'schema']]
    command = [sys.executable, '-c',
               'import json,os,sys; identities=json.load(sys.stdin); '
               'print(json.dumps([dict(identities=identities,cwd=os.getcwd(),files=os.listdir())]))']
    rows = asyncio.run(pd_layout_evidence.remote_snapshot('remote', command, identities))
    assert rows == [dict(identities=identities, cwd=str(isolated_ssh_transport), files=[])]


@pytest.mark.parametrize('payload', ['[]', '{}', 'null', 'invalid-json'])
def test_remote_snapshot_rejects_invalid_evidence(isolated_ssh_transport, payload):
    with pytest.raises(ValueError):
        asyncio.run(pd_layout_evidence.remote_snapshot(
            'remote', [sys.executable, '-c', f'print({payload!r})'], []))


def test_remote_snapshot_rejects_failed_command(isolated_ssh_transport):
    with pytest.raises(RuntimeError, match='exit 7'):
        asyncio.run(pd_layout_evidence.remote_snapshot(
            'remote', [sys.executable, '-c', 'import sys; sys.exit(7)'], []))


def test_remote_snapshot_loads_explicit_native_artifacts_with_literal_paths(tmp_path, monkeypatch):
    native = tmp_path / 'native artifacts $(false)'
    native.mkdir()
    (native / 'omni_flow_data_flow_v2_native.py').write_text('artifact = "selected-native"\n')
    # Keep the actual interpreter library discoverable while testing a
    # literal path containing shell syntax. The expected value stays exact.
    libraries = os.pathsep.join([str(tmp_path / 'libraries $(false)'), sysconfig.get_config_var('LIBDIR')])
    monkeypatch.setenv('OMNI_FLOW_V2_NATIVE_PYTHONPATH', str(native))
    monkeypatch.setenv('LD_LIBRARY_PATH', libraries)
    command = pd_layout_evidence.remote_snapshot_environment(str(tmp_path / 'overlay'), tmp_path)
    command += [sys.executable, '-c',
                'import json,os,omni_flow_data_flow_v2_native as native; '
                'print(json.dumps([native.artifact,os.environ["LD_LIBRARY_PATH"],'
                'os.environ["PYTHONNOUSERSITE"],os.environ.get("PYTHONHOME")]))']
    # Execute the quoted command with the same shell boundary used by SSH.
    result = subprocess.run(['bash', '-c', shlex.join(command)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=30, check=True)
    assert json.loads(result.stdout) == ['selected-native', libraries, '1', None]


def manifests(ranks):
    layout = dict(version=2, sub_axes=[['k']], slice_axes=[['h0', 'h1']],
                  tensor=dict(page_size=64, mid_shape=[], post_shape=[8], dtype='bf16',
                              dummy_prefix_rows=64, sliding_window=None), codec=dict(kind='l1_block'))
    declarations = [dict(rank=rank, tp_size=ranks, parameter='kv', revision='r', schema='s',
                         component_layouts={'k': copy.deepcopy(layout)},
                         canonical_component_layouts={'k': copy.deepcopy(layout)})
                    for rank in range(ranks)]
    models = [dict(rank=rank, replica=dict(participants=list(range(ranks))),
                   resource=dict(parameter='kv', revision='r', schema='s', components=['k'],
                                 component_layouts={'k': copy.deepcopy(layout)},
                                 layout_coverage=dict(declarations=copy.deepcopy(declarations))),
                   components=[dict(component='k', layout=copy.deepcopy(layout))])
              for rank in range(ranks)]
    return [dict(parameter='kv', revision='r', schema='s', response=dict(models=models))]


def test_mm_inventory_follows_each_live_actor_host():
    text = "\n".join([
        "MM 'data_flow_v2_group_0_node0' info: port=10, ipc_path=/tmp/remote.sock. Checking",
        "MM 'data_flow_v2_group_0_node1' info: port=11, ipc_path=/tmp/local.sock. Checking",
        "MM 'data_flow_v2_other_0_node0' info: port=12, ipc_path=/tmp/other.sock. Checking"])
    actors = [dict(name='mm_actor_group_0_node0', state='ALIVE', address='remote'),
              dict(name='mm_actor_group_0_node1', state='ALIVE', address='local')]
    rows = pd_layout_evidence.mm_endpoints(text, actors, 'group', {'local', 'remote'})
    assert [(row['host'], row['socket']) for row in rows] == [
        ('remote', '/tmp/remote.sock'), ('local', '/tmp/local.sock')]
    for bad in [actors[:1], actors + [actors[0]],
                [actors[0] | dict(state='DEAD'), actors[1]],
                [actors[0] | dict(address='unknown'), actors[1]]]:
        with pytest.raises(ValueError):
            pd_layout_evidence.mm_endpoints(text, bad, 'group', {'local', 'remote'})


def test_merge_separate_mm_snapshots_retains_full_rank_validation():
    full = manifests(2)
    snapshots = []
    for model in full[0]['response']['models']:
        row = copy.deepcopy(full)
        row[0]['response']['models'] = [copy.deepcopy(model)]
        snapshots.append(row)
    merged = pd_layout_evidence.merge_snapshots(snapshots)
    assert merged == full
    assert pd_layout_evidence._inventory(merged, 2)
    repeated = pd_layout_evidence.merge_snapshots([snapshots[0], snapshots[0]])
    with pytest.raises(ValueError, match='duplicate native participant'):
        pd_layout_evidence._inventory(repeated, 2)
    with pytest.raises(ValueError, match='incomplete queried resource coverage'):
        pd_layout_evidence.merge_snapshots([snapshots[0], []])
    with pytest.raises(ValueError, match='duplicate resource'):
        pd_layout_evidence.merge_snapshots([snapshots[0] * 2])


def write(root, source, target):
    for name, rows in [('prefill', source), ('decode', target)]:
        (root / f'{name}-model-layouts.json').write_text(json.dumps(rows))


def compare(root):
    return pd_layout_evidence.compare_layouts(root / 'prefill-model-layouts.json',
                                             root / 'decode-model-layouts.json', 1, 2)


def test_replicated_layout_is_independent_of_compute_tp_width(tmp_path):
    write(tmp_path, manifests(1), manifests(2))
    result = compare(tmp_path)
    assert result['valid'] and result['exact_copy_compatible']
    assert result['component_counts'] == [1]


def full_model_manifests(tp):
    rows = manifests(tp)
    for model in rows[0]['response']['models']:
        model['components'] = [dict(component=f'k-{stage}',
            layout=copy.deepcopy(model['components'][0]['layout'])) for stage in range(2)]
        resource = model['resource']
        resource['components'] = ['k-0', 'k-1']
        for key in ['component_layouts']:
            resource[key] = {f'k-{stage}': copy.deepcopy(resource[key]['k']) for stage in range(2)}
        for declaration in resource['layout_coverage']['declarations']:
            for key in ['component_layouts', 'canonical_component_layouts']:
                declaration[key] = {f'k-{stage}': copy.deepcopy(declaration[key]['k']) for stage in range(2)}
    return rows


def pipeline_manifests(tp=1):
    rows = full_model_manifests(tp)
    original = rows[0]['response']['models']
    models = []
    stages = [list(range(stage * tp, (stage + 1) * tp)) for stage in range(2)]
    for stage in range(2):
        key = f'k-{stage}'
        for source in original:
            model = copy.deepcopy(source)
            model['rank'] = stage * tp + source['rank']
            model['replica'] = dict(participants=list(range(2 * tp)))
            model['pipeline'] = dict(stage=stage, stages=copy.deepcopy(stages))
            model['components'] = [field for field in model['components'] if field['component'] == key]
            resource = model['resource']
            resource['components'] = [key]
            resource['component_layouts'] = {key: resource['component_layouts'][key]}
            for declaration in resource['layout_coverage']['declarations']:
                for name in ['component_layouts', 'canonical_component_layouts']:
                    declaration[name] = {key: declaration[name][key]}
            models.append(model)
    rows[0]['response']['models'] = models
    return rows


@pytest.mark.parametrize('source_pipeline,target_pipeline', [(True, False), (False, True), (True, True)])
def test_complete_pipeline_inventory_qualifies_components_across_stage_boundaries(
        tmp_path, source_pipeline, target_pipeline):
    source = pipeline_manifests() if source_pipeline else full_model_manifests(1)
    target = pipeline_manifests() if target_pipeline else full_model_manifests(1)
    write(tmp_path, source, target)
    result = pd_layout_evidence.compare_layouts(tmp_path / 'prefill-model-layouts.json',
        tmp_path / 'decode-model-layouts.json', 2 if source_pipeline else 1,
        2 if target_pipeline else 1)
    assert result['valid'] and result['exact_copy_compatible']
    assert result['component_counts'] == [2]


def test_pipeline_tp_fragments_still_require_native_transform_receipts(tmp_path):
    source = pipeline_manifests(2)
    for model in source[0]['response']['models']:
        key = model['components'][0]['component']
        axes = [[f'h{model["rank"] % 2}']]
        model['components'][0]['layout']['slice_axes'] = copy.deepcopy(axes)
        model['resource']['component_layouts'][key]['slice_axes'] = copy.deepcopy(axes)
        for declaration in model['resource']['layout_coverage']['declarations']:
            declaration['component_layouts'][key]['slice_axes'] = [[f'h{declaration["rank"]}']]
    write(tmp_path, source, full_model_manifests(1))
    result = pd_layout_evidence.compare_layouts(tmp_path / 'prefill-model-layouts.json',
        tmp_path / 'decode-model-layouts.json', 4, 1)
    assert result['valid']
    assert not result['exact_copy_compatible']


def test_full_pipeline_does_not_qualify_a_target_missing_a_component(tmp_path):
    source, target = pipeline_manifests(), full_model_manifests(1)
    model = target[0]['response']['models'][0]
    model['components'] = model['components'][:1]
    model['resource']['components'] = ['k-0']
    model['resource']['component_layouts'].pop('k-1')
    for declaration in model['resource']['layout_coverage']['declarations']:
        declaration['component_layouts'].pop('k-1')
        declaration['canonical_component_layouts'].pop('k-1')
    write(tmp_path, source, target)
    result = pd_layout_evidence.compare_layouts(tmp_path / 'prefill-model-layouts.json',
        tmp_path / 'decode-model-layouts.json', 2, 1)
    assert not result['valid']


@pytest.mark.parametrize('damage', ['wrong_stage', 'missing_replica', 'repeated_participant',
                                   'missing_stage', 'overlapping_components', 'canonical_shape'])
def test_pipeline_inventory_rejects_incomplete_or_forged_stage_coverage(tmp_path, damage):
    source = pipeline_manifests()
    model = source[0]['response']['models'][1]
    if damage == 'wrong_stage':
        model['pipeline']['stage'] = 0
    elif damage == 'missing_replica':
        model.pop('replica')
    elif damage == 'repeated_participant':
        model['pipeline']['stages'] = [[0], [0]]
    elif damage == 'missing_stage':
        source[0]['response']['models'].pop()
    elif damage == 'overlapping_components':
        source[0]['response']['models'][1] = copy.deepcopy(source[0]['response']['models'][0])
        model = source[0]['response']['models'][1]
        model['rank'] = 1
        model['pipeline']['stage'] = 1
    elif damage == 'canonical_shape':
        model['resource']['layout_coverage']['declarations'][0][
            'canonical_component_layouts']['k-1']['tensor']['page_size'] = 128
    write(tmp_path, source, full_model_manifests(1))
    result = pd_layout_evidence.compare_layouts(tmp_path / 'prefill-model-layouts.json',
        tmp_path / 'decode-model-layouts.json', 2, 1)
    assert not result['valid']


def legacy_manifests(tp, replicas):
    rows = manifests(tp)
    template = rows[0]['response']['models']
    models = []
    for replica in range(replicas):
        for original in template:
            model = copy.deepcopy(original)
            model.pop('replica')
            for field in model['components']:
                field['pool'] = f"replica-{replica}-rank-{model['rank']}-{field['component']}"
            models.append(model)
    rows[0]['response']['models'] = models
    return rows


@pytest.mark.parametrize('tp,replicas', [(1, 2), (2, 2)])
def test_legacy_physical_bindings_do_not_conflate_replica_count_and_tp(tmp_path, tp, replicas):
    write(tmp_path, legacy_manifests(1, 1), legacy_manifests(tp, replicas))
    result = pd_layout_evidence.compare_layouts(tmp_path / 'prefill-model-layouts.json',
        tmp_path / 'decode-model-layouts.json', 1, tp * replicas)
    assert result['valid'] and result['exact_copy_compatible']


@pytest.mark.parametrize('damage', ['duplicate_pool', 'missing_pool', 'missing_rank',
                                   'duplicate_rank', 'mixed_membership', 'layout'])
def test_legacy_replica_evidence_still_requires_unique_complete_physical_coverage(tmp_path, damage):
    target = legacy_manifests(2, 2)
    models = target[0]['response']['models']
    if damage == 'duplicate_pool':
        models[2]['components'][0]['pool'] = models[0]['components'][0]['pool']
    elif damage == 'missing_pool':
        models[0]['components'][0].pop('pool')
    elif damage == 'missing_rank':
        models.pop()
    elif damage == 'duplicate_rank':
        models[1]['rank'] = 0
    elif damage == 'mixed_membership':
        models[0]['replica'] = {'participants': [0, 1]}
    elif damage == 'layout':
        models[0]['components'][0]['layout']['tensor']['page_size'] = 128
    write(tmp_path, legacy_manifests(1, 1), target)
    result = pd_layout_evidence.compare_layouts(tmp_path / 'prefill-model-layouts.json',
        tmp_path / 'decode-model-layouts.json', 1, 4)
    assert not result['valid']


@pytest.mark.parametrize('damage', ['missing_rank', 'duplicate_rank', 'missing_component',
                                   'resource_identity', 'canonical', 'pipeline', 'missing_file',
                                   'missing_coverage', 'duplicate_coverage_rank', 'physical_mismatch'])
def test_layout_evidence_rejects_incomplete_or_inconsistent_manifests(tmp_path, damage):
    source, target = manifests(1), manifests(2)
    models = target[0]['response']['models']
    if damage == 'missing_rank':
        models.pop()
    elif damage == 'duplicate_rank':
        models[1]['rank'] = 0
    elif damage == 'missing_component':
        models[1]['components'].clear()
    elif damage == 'resource_identity':
        models[1]['resource']['revision'] = 'another'
    elif damage == 'canonical':
        for declaration in models[1]['resource']['layout_coverage']['declarations']:
            declaration['canonical_component_layouts']['k']['tensor']['page_size'] = 128
    elif damage == 'missing_coverage':
        models[1]['resource'].pop('layout_coverage')
    elif damage == 'duplicate_coverage_rank':
        models[1]['resource']['layout_coverage']['declarations'][1]['rank'] = 0
    elif damage == 'physical_mismatch':
        models[1]['components'][0]['layout']['slice_axes'] = [['h0']]
    elif damage == 'pipeline':
        models[1]['pipeline'] = dict(stage=1, stages=[[0], [1]])
    write(tmp_path, source, target)
    if damage == 'missing_file':
        (tmp_path / 'decode-model-layouts.json').unlink()
    assert not compare(tmp_path)['valid']


def analysis(root, **extra):
    resource = root / 'resource.yaml'
    resource.write_text('offload_metadata_strict: true\noffload_metadata_strict: true\n')
    return analyze_pd_logs.analyze_logs(root, resource_config=resource,
        require_remote_copy=True, require_layout_transfer=True, source_ranks=1, target_ranks=2, **extra)


def receipt(root, placement='exact'):
    (root / 'service.log').write_text('[TRANSFER-DIAG] ' + json.dumps(dict(
        event='omni_flow.transfer_batch', operation='remote_copy_to', status='success',
        placement=placement, pages=2, bytes=4096)) + '\n')


def test_layout_proof_does_not_replace_physical_io_or_explicit_permute_gate(tmp_path):
    write(tmp_path, manifests(1), manifests(2))
    assert not analysis(tmp_path)['ok']
    receipt(tmp_path)
    assert analysis(tmp_path)['ok']
    assert not analysis(tmp_path, require_permute=True)['ok']


def test_head_sharded_target_still_requires_completed_native_transformation(tmp_path):
    source, target = manifests(1), manifests(2)
    for rank, model in enumerate(target[0]['response']['models']):
        model['components'][0]['layout']['slice_axes'] = [[f'h{rank}']]
        model['resource']['component_layouts']['k']['slice_axes'] = [[f'h{rank}']]
        for declaration in model['resource']['layout_coverage']['declarations']:
            declaration['component_layouts']['k']['slice_axes'] = [[f"h{declaration['rank']}"]]
    write(tmp_path, source, target)
    result = compare(tmp_path)
    assert result['valid'] and not result['exact_copy_compatible']
    receipt(tmp_path)
    assert not analysis(tmp_path)['ok']
    receipt(tmp_path, 'receiver_permute')
    assert analysis(tmp_path)['ok']


def test_analyzer_cli_reads_layouts_without_repository_pythonpath(tmp_path):
    write(tmp_path, manifests(1), manifests(2))
    receipt(tmp_path)
    analysis(tmp_path)  # Write the same strict deployment config.
    command = [sys.executable, str(Path(analyze_pd_logs.__file__).resolve()), str(tmp_path),
               '--resource', str(tmp_path / 'resource.yaml'), '--require-remote-copy',
               '--require-layout-transfer', '--source-ranks', '1', '--target-ranks', '2']
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)['ok']
