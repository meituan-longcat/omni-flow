import pytest
from omni_flow.examples.qwen4.ci.tools.run_linear import read_results


def log_text():
    return ''.join(f"SHARED_BACKEND_RESULT {i} [{{'finish': True, 'full_output_tokens': [1, {i}]}}]\n"
                   for i in range(2)) + 'SHARED_BACKEND_SERVING_DRAIN_PASS {}\nPASS actual shared LlmBackend.generate/native MM sglang\n'


def test_complete_generations(tmp_path):
    path = tmp_path / 'run.log'
    path.write_text(log_text())
    assert read_results(path) == {0: [1, 0], 1: [1, 1]}


@pytest.mark.parametrize('text', [
    log_text().split('PASS')[0],
    log_text().replace('SHARED_BACKEND_SERVING_DRAIN_PASS', 'missing-drain'),
    log_text().replace("'finish': True", "'finish': False"),
    log_text().replace('RESULT 1', 'RESULT 0'),
    'PASS actual shared LlmBackend.generate/native MM sglang\n',
])
def test_missing_or_invalid_evidence_fails(tmp_path, text):
    path = tmp_path / 'run.log'
    path.write_text(text)
    with pytest.raises(AssertionError):
        read_results(path)


@pytest.mark.parametrize('media,state,valid', [
    (['file'], 'ready', True),
    (['file', 'device'], 'ready', False),
    (['device'], 'ready', False),
    (['file'], 'pending', False),
    ([], 'ready', False),
])
def test_restore_requires_file_only_ready_replicas(tmp_path, media, state, valid):
    import json
    import base64
    from omni_flow.examples.qwen4.ci.tools.run_linear import read_offload_evidence
    encode = lambda value: base64.urlsafe_b64encode(json.dumps(value, separators=(',', ':')).encode()).decode().rstrip('=')
    scope = 'dfv2:{d:dGVzdA:ZG9tYWlu}'
    row = lambda state: json.dumps(['local', '1', 'full', '1', '8', state, '0'])
    page = dict(parameter='state', revision='v1', schema='layout', component='layer', page_id=17)
    metadata = {
        scope + ':checkpoint:' + encode(['binding', 'pressure-0']): dict(kind='string',
            value=json.dumps(dict(data=dict(records=[dict(end=64, fields=[[dict(page=page)]])])))),
        scope + ':resource:' + encode(['state','v1','layout']) + ':page:' + encode(['layer',17]):
            dict(kind='hash', value={encode(dict(location=dict(storage=dict(medium=medium)))):
                row(state) for medium in media}),
    }
    metadata[scope + ':resource:' + encode(['kv','v1','layout']) + ':page:' + encode(['k',42])] = dict(
        kind='hash', value={encode(dict(location=dict(storage=dict(medium='host')))): row('ready')})
    path = tmp_path / 'run.log'
    path.write_text("SHARED_BACKEND_PRESSURE_RESTORE_CONFIRMED {'prefix': 64, 'checkpoint_end': 64, 'kv_parameter': 'kv', 'kv_page_ids': [42]}\n")
    snapshot = tmp_path / 'metadata.json'
    snapshot.write_text(json.dumps(metadata))
    if valid:
        assert read_offload_evidence(path, snapshot)['file_only_pages'] == 1
        kv_key = next(key for key in metadata if ':page:' in key and encode(['kv','v1','layout']) in key)
        good = metadata[kv_key]
        for bad in ({encode(dict(location=dict(storage=dict(medium='device')))): row('ready')}, {}):
            metadata[kv_key] = dict(kind='hash', value=bad)
            snapshot.write_text(json.dumps(metadata))
            with pytest.raises(AssertionError, match='off Device'):
                read_offload_evidence(path, snapshot)
        metadata[kv_key] = good
        metadata.pop(next(key for key in metadata if ':checkpoint:' in key))
        snapshot.write_text(json.dumps(metadata))
        with pytest.raises(AssertionError, match='manifest'):
            read_offload_evidence(path, snapshot)
    else:
        with pytest.raises(AssertionError, match='File-only'):
            read_offload_evidence(path, snapshot)


def test_restore_decodes_compact_catalog_and_aligned_gpage_keys(tmp_path):
    import json
    import base64
    from omni_flow.examples.qwen4.ci.tools.run_linear import read_offload_evidence

    encode = lambda value: base64.urlsafe_b64encode(
        json.dumps(value, separators=(',', ':')).encode()
    ).decode().rstrip('=')
    scope = 'dfv2:{d:dGVzdA:ZG9tYWlu}'
    state_res = scope + ':resource:' + encode(['state', 'v1', 'layout'])
    kv_res = scope + ':resource:' + encode(['kv', 'v1', 'layout'])
    state_canon = encode(dict(location=dict(storage=dict(medium='file'))))
    kv_k_canon = encode(dict(location=dict(storage=dict(medium='host'))))
    kv_v_canon = encode(dict(location=dict(storage=dict(medium='file'))))
    page = dict(parameter='state', revision='v1', schema='layout', component='layer', page_id=17)
    metadata = {
        scope + ':checkpoint:' + encode(['binding', 'pressure-0']): dict(
            kind='string',
            value=json.dumps(dict(data=dict(records=[dict(end=64, fields=[[dict(page=page)]])]))),
        ),
        state_res + ':replicas': dict(kind='hash', value={'r_0123456789abcdef': state_canon}),
        state_res + ':page:' + encode(['layer', 17]): dict(
            kind='hash',
            value={'__ledger': '0', 'r_0123456789abcdef': json.dumps(['1', '4096', '3'])},
        ),
        kv_res + ':rgroups': dict(
            kind='hash',
            value={
                'g_fedcba9876543210': json.dumps(
                    dict(
                        p='127.0.0.1:41000',
                        e='1',
                        l='ml-d-0',
                        m=[['layer.0.k', kv_k_canon, '8192'], ['layer.0.v', kv_v_canon, '8192']],
                    )
                )
            },
        ),
        kv_res + ':gpage:42': dict(kind='hash', value={'g_fedcba9876543210': '1,5'}),
    }
    path = tmp_path / 'run.log'
    path.write_text(
        "SHARED_BACKEND_PRESSURE_RESTORE_CONFIRMED "
        "{'prefix': 64, 'checkpoint_end': 64, 'kv_parameter': 'kv', 'kv_page_ids': [42]}\n"
    )
    snapshot = tmp_path / 'metadata.json'
    snapshot.write_text(json.dumps(metadata))
    evidence = read_offload_evidence(path, snapshot)
    assert evidence['file_only_pages'] == 1
    assert evidence['kv_component_groups'] == 2
    assert evidence['kv_off_device_pages'] == 2

    metadata[scope + ':checkpoint:' + encode(['binding', 'pressure-0'])] = dict(
        kind='string',
        value=json.dumps(
            dict(
                data=dict(
                    descriptors=[dict(page=page)],
                    records=[dict(end=64, field_indices=[[0]])],
                )
            )
        ),
    )
    snapshot.write_text(json.dumps(metadata))
    compact_evidence = read_offload_evidence(path, snapshot)
    assert compact_evidence == evidence
