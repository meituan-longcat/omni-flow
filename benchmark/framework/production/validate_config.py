#!/usr/bin/env python3
"""Fail before launch when a copied role/env selects a different mask contract."""
import argparse
import json
import os
from pathlib import Path
import yaml

p = argparse.ArgumentParser()
p.add_argument('--plan', type=Path, required=True)
p.add_argument('--source', type=Path, required=True)
p.add_argument('--plugin', type=Path, required=True)
p.add_argument('--verify-writes', choices=('true', 'false'), required=True)
p.add_argument('--trace-batches', choices=('true', 'false'), required=True)
p.add_argument('--diagnostics', choices=('true', 'false'), default='false')
a = p.parse_args()
d = a.plan.resolve()
plan = json.loads((d / 'plan.json').read_text())
contract_path = d / 'mask-contract.json'
contract = json.loads(contract_path.read_text())
assert Path(plan['source']).resolve() == a.source.resolve()
assert Path(plan['hook_contract']).resolve() == contract_path
for key, file in [('config','config.yaml'), ('resource','resource.yaml')]:
    assert Path(plan[key]).resolve() == d / file
    assert (d / file).is_file()
assert Path(plan['graph']).is_file()
for key in ('verify_writes', 'trace_batches'):
    expected = getattr(a, key) == 'true'
    assert type(contract[key]) is bool and contract[key] == expected, (key, contract[key], expected)
    assert plan[key] == expected, (key, plan[key], expected)
assert (contract['page_size'], contract['usable_pages'], contract['token_count'], contract['decode_delay_ms']) == (64,10000,256,10.0)
resource = yaml.safe_load((d / 'resource.yaml').read_text())
llm_roles = [role for group in resource['resources']['resource_groups'] for role in group['roles'] if role['name'] == 'llm']
assert llm_roles
assert plan['diagnostics'] == (a.diagnostics == 'true')
if a.diagnostics == 'false':
    switches = ('OMNI_FLOW_FIRST_OUTPUT_DIAGNOSTICS', 'OMNI_FLOW_HISTORY_STAGE_DIAGNOSTICS', 'OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS', 'OMNI_FLOW_MM_RPC_DIAGNOSTICS', 'OMNI_FLOW_RPC_STAGE_DIAGNOSTICS', 'OMNI_FLOW_NATIVE_IO_DIAGNOSTICS')
    assert all(name not in os.environ for name in switches), 'OFF diagnostic switches must be absent, not 0'
    for group in resource['resources']['resource_groups']:
        for role in group['roles']:
            env = role.get('ray_actor_options', {}).get('env_vars', {})
            assert all(name not in env for name in switches), 'OFF role diagnostic switches must be absent'
for role in llm_roles:
    env = role['ray_actor_options']['env_vars']
    assert Path(env['OMNI_PRODUCTION_MASK_CONFIG']).resolve() == contract_path
    assert env['PYTHONPATH'].split(os.pathsep)[0] == str(a.plugin.resolve())
    assert env['SGLANG_PLUGINS'] == 'omni_production_mask'
config = yaml.safe_load((d / 'config.yaml').read_text())
b = config['llm']['backend_params']
if plan['history']:
    assert config['llm']['input_embedding_lookup'] is False
    assert config['llm']['input_embedding_lookup_verify'] == plan['input_embedding_lookup_verify']
    assert type(b['history_info_page_count']) is int and b['history_info_page_count'] > 0
    assert b['history_info_page_count'] == plan['expected']['history_pages']
if plan.get('random_dense_input') is not None:
    dense = plan['random_dense_input']
    assert dense['dtype'] in ('bf16', 'f16', 'f32', 'f64')
    assert type(dense['width']) is int and dense['width'] > 0
    assert dense['max_rows'] == b['context_length']
    assert dense['max_bytes'] == dense['max_rows'] * dense['width'] * {'bf16':2,'f16':2,'f32':4,'f64':8}[dense['dtype']]
    text = Path(plan['graph']).read_text()
    assert '"random_dense_input": ' + repr(dense) in text
    assert '"strip_bos_on_append": False' in text
    assert 'ext_emb, modality_count, modality_offset, modality_source_length, pad_token_id, hash_id,' in text
    import hashlib
    assert hashlib.sha256(Path(plan['origin_graph']).read_bytes()).hexdigest() == plan['origin_graph_sha256']
    assert plan['input_generation_in_ttft'] is True
    verify = plan.get('verify_random_input', False)
    assert ('llm.read_history_digest(' in text) == verify
    entry_roles = [role for group in resource['resources']['resource_groups']
                   for role in group['roles'] if role['name'] == 'entry']
    assert entry_roles
    assert all((role['role_class'] == 'benchmark.framework.production.correctness_entry.Entry') == verify
               for role in entry_roles)
assert (b['page_size'], b['max_total_tokens'], b['max_running_requests'], b['context_length']) == (64,640000,128,66048)
assert a.source.joinpath('sglang/python/sglang/srt/integration/prefill_ranges.py').is_file()
print(json.dumps({'config_gate':'passed','contract':str(contract_path),'verify_writes':contract['verify_writes'],'trace_batches':contract['trace_batches'],'source':str(a.source.resolve()),'plugin':str(a.plugin.resolve())}))
