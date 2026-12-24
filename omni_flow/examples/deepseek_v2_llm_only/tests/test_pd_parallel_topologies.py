"""Physical allocation contracts for the PP / attention-DP / context-parallel PD matrix."""

from dataclasses import replace

import pytest

from omni_flow.examples.deepseek_v2_llm_only.pd_preflight import (
    PARALLEL_TOPOLOGIES, TopologyLayout, _valid_two_node_topology, configured_topology, topology,
)


def test_parallel_matrix_covers_all_new_two_gpu_role_pairs():
    roles = {"single", "tp2", "dpa2", "pp2", "cp2"}
    expected = {
        f"{source}_to_{target}" for source in roles for target in roles
        if source in {"pp2", "dpa2", "cp2"} or target in {"pp2", "dpa2", "cp2"}
    }
    assert set(PARALLEL_TOPOLOGIES) == expected
    assert len(expected) == 21


@pytest.mark.parametrize("name", PARALLEL_TOPOLOGIES)
def test_pp_and_attention_dp_count_real_physical_devices(name):
    layout = topology(name)
    assert _valid_two_node_topology(layout)
    assert layout.prefill_replicas == layout.decode_replicas == 1
    assert layout.prefill_gpus <= 2 and layout.decode_gpus <= 2
    assert layout.prefill_tp % layout.prefill_attention_dp == 0
    assert layout.decode_tp % layout.decode_attention_dp == 0


def test_requested_pp2_to_attention_dp2_is_four_devices():
    layout = topology("pp2_to_dpa2")
    assert (layout.prefill_pp, layout.prefill_tp, layout.prefill_attention_dp) == (2, 1, 1)
    assert (layout.decode_pp, layout.decode_tp, layout.decode_attention_dp) == (1, 2, 2)
    assert (layout.prefill_gpus, layout.decode_gpus) == (2, 2)
    assert not _valid_two_node_topology(replace(layout, decode_pp=2))


def test_cross_host_attention_dp_uses_one_prefill_and_one_decode_gpu_per_host():
    layout = topology('p2dpa2_x2')
    assert _valid_two_node_topology(layout)
    assert (layout.prefill_replicas, layout.prefill_tp, layout.prefill_nodes) == (2, 1, 1)
    assert (layout.decode_replicas, layout.decode_tp, layout.decode_attention_dp, layout.decode_nodes) == (1, 2, 2, 2)
    assert layout.shared_hosts
    assert not _valid_two_node_topology(replace(layout, decode_nodes=1))


def test_invalid_attention_partition_and_zero_pipeline_fail_preflight():
    assert not _valid_two_node_topology(TopologyLayout(1, 1, 1, 1, decode_attention_dp=2))
    assert not _valid_two_node_topology(TopologyLayout(1, 1, 1, 1, prefill_pp=0))


def test_cp_is_inside_launch_width_and_port_blocks_remain_stable():
    from omni_flow.examples.deepseek_v2_llm_only.pd_preflight import SUPPORTED_TOPOLOGIES
    layout = topology("cp2_to_cp2")
    assert (layout.prefill_cp, layout.decode_cp) == (2, 2)
    assert (layout.prefill_gpus, layout.decode_gpus) == (2, 2)
    assert SUPPORTED_TOPOLOGIES.index("pp2_to_dpa2") == 16
    assert SUPPORTED_TOPOLOGIES.index("cp2_to_cp2") == 26
    assert not _valid_two_node_topology(replace(layout, prefill_attention_dp=2))
    assert not _valid_two_node_topology(replace(layout, decode_attention_dp=2))
    assert not _valid_two_node_topology(replace(layout, prefill_cp=0))


@pytest.mark.parametrize("name", [*PARALLEL_TOPOLOGIES, 'p2dpa2_x2'])
def test_rendered_cp_configuration_matches_phase_and_physical_layout(name):
    """Check actual exported launcher values and YAML types, including inherited DCP reset."""
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys
    import yaml

    root = Path(__file__).resolve().parents[1]
    body = (root / 'run_pd.sh').read_text().split('set_topology() {', 1)[1].split('\n}\n', 1)[0]
    # Switching from a CP deployment must clear phase-specific flags for the next one.
    code = 'import json,os; print(json.dumps(dict(os.environ)))'
    result = subprocess.run(['bash', '-c', 'set_topology() {' + body +
        '\n}\nset_topology cp2_to_cp2\nset_topology "$1"\n"$PYTHON" -c "$2"',
        'test-cp-config', name, code], check=True, text=True, capture_output=True,
        env=dict(os.environ, PYTHON=sys.executable, PREFILL_MC_GID_INDEX="7",
                 DECODE_MC_GID_INDEX="7", OMNI_FLOW_WATERMARK_ENABLED="true",
                 OMNI_FLOW_WATERMARK_MAX_SLOTS_PER_TASK="8"))
    exported = json.loads(result.stdout)
    from string import Template
    config = yaml.safe_load(Template((root / 'config_pd.yaml').read_text()).safe_substitute(exported))
    producer = config['llm_prefill']['backend_params']
    consumer = config['llm']['backend_params']
    assert consumer['max_total_tokens'] == 131072
    assert config['llm_prefill']['__extends__'] == 'llm'
    assert 'max_total_tokens' not in producer
    layout = topology(name)
    assert consumer['dcp_size'] == layout.decode_cp
    assert consumer['attention_backend'] == ('flashinfer' if layout.decode_cp > 1 else 'triton')
    assert producer['dcp_size'] == 1  # Do not inherit the consumer's DCP setting.
    assert producer['attn_cp_size'] == layout.prefill_cp
    assert producer['enable_prefill_cp'] is (layout.prefill_cp > 1)
    assert producer['cp_strategy'] == ('zigzag' if layout.prefill_cp > 1 else None)
    assert producer['attention_backend'] == ('fa3' if layout.prefill_cp > 1 else 'triton')
    assert producer['max_running_requests'] == (1 if layout.prefill_cp > 1 else 64)
    assert int(exported['OMNI_FLOW_PREFILL_ACCELERATORS']) * layout.prefill_replicas == layout.prefill_gpus
    assert int(exported['OMNI_FLOW_DECODE_ACCELERATORS']) * layout.decode_replicas == layout.decode_gpus
    resources = yaml.safe_load(Template((root / 'resource_pd.yaml').read_text()).safe_substitute(exported))
    actual = configured_topology(layout, config, resources)
    assert all(row['actual'] == row['expected'] for row in actual.values())
    if layout.shared_hosts:
        from omni_flow.deploy.launch.config import parse_resource_config
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml') as target:
            target.write(yaml.safe_dump(resources)); target.flush()
            parsed = parse_resource_config(target.name)
        for group in parsed['resources']['resource_groups']:
            assert group['placement_strategy'] == 'STRICT_SPREAD'
            assert group['label_selector'] == {'omni_flow.role': 'in(prefill,decode)'}
            assert group['_layout']['acc_per_node'] == 1
            assert group['_layout']['num_nodes'] == 2
