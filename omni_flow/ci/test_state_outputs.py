from dataclasses import replace
import json

import pytest

from omni_flow.ci.context import RunContext
from omni_flow.ci.manifest import Manifest
from omni_flow.ci.planner import build_execution_plan
from omni_flow.ci.runner import SuiteRunner


def state_runner(tmp_path, *, shape=(2,), count=1, evidence=False):
    run = dict(id='state', command='produce-state', output_modalities=['state'],
               output_shapes={'state': list(shape)}, output_cardinality={'state': count},
               assertions={'protocol': False})
    if evidence:
        run['output_evidence_metrics'] = {'state': 'measured_samples'}
    manifest = Manifest.model_validate(dict(name='numeric-producer', deployments={
        'local': dict(managed_redis=False, nodes=[dict(id='service', start='true')])},
        suites=[dict(id='samples', trigger='pr', level='smoke', deployment='local', runs=[run])]))
    instance = build_execution_plan(manifest, 'smoke').suites[0].run_instances[0]
    runner = SuiteRunner(manifest, RunContext('state-run', tmp_path, manifest.name, 'local', 'smoke'))
    case = runner.store.run_root / 'sample'
    runner.store._ensure_case_layout(case)
    return runner, instance, case


def assert_state(runner, instance, case, value, *, text=''):
    return runner._assert_outputs(instance, case, text=text, finish_data=value,
                                  metadata={}, protocol_checked=False)


def test_single_state_validates_shape_and_retains_real_values(tmp_path):
    runner, instance, case = state_runner(tmp_path)
    assert_state(runner, instance, case, {'state_response': [0.25, 0.75]})
    assert json.loads((case/'outputs/state/state.json').read_text())['state_responses'] == [[0.25, 0.75]]


def test_command_json_state_is_supported(tmp_path):
    runner, instance, case = state_runner(tmp_path, shape=(2, 1))
    assert_state(runner, instance, case, None, text=json.dumps({'state_response': [[1], [2]]}))


@pytest.mark.parametrize('value', [None, {}, {'measured_chunks': 8}, {'state_response': [1]},
    {'state_response': [True, 0]}, {'state_response': [float('nan'), 0]},
    {'state_response': [float('inf'), 0]}, {'state_response': ['0.5', 0]},
    {'state_response': [[1], [2, 3]]}, {'state_responses': []},
    {'state_response': [0, 1], 'state_responses': [[0, 1]]}])
def test_invalid_or_summary_only_state_is_rejected(tmp_path, value):
    runner, instance, case = state_runner(tmp_path)
    with pytest.raises(ValueError, match='state'):
        assert_state(runner, instance, case, value)


def test_measured_states_match_declared_metric_and_per_request_cardinality(tmp_path):
    runner, instance, case = state_runner(tmp_path, evidence=True)
    assert instance.output_evidence_metrics == {'state': 'measured_samples'}
    runner.store.atomic_write_json(case/'metrics/performance.json', {'statistics': {'measured_samples': {'value': 3}}})
    assert_state(runner, instance, case, {'state_responses': [[0.1, 0.9]] * 3})
    with pytest.raises(ValueError, match='cardinality mismatch'):
        assert_state(runner, instance, case, {'state_responses': [[0.1, 0.9]] * 2})
    with pytest.raises(ValueError, match='shape mismatch'):
        assert_state(runner, instance, case, {'state_responses': [[0.1, 0.9], [0.1], [0.1, 0.9]]})


@pytest.mark.parametrize('count', [0, -1, True, 1.5, float('nan'), None, '3'])
def test_measured_state_count_metric_must_be_positive_integer(tmp_path, count):
    runner, instance, case = state_runner(tmp_path, evidence=True)
    runner.store.atomic_write_json(case/'metrics/performance.json', {'statistics': {'measured_samples': {'value': count}}})
    with pytest.raises(ValueError, match='positive measured response count'):
        assert_state(runner, instance, case, {'state_responses': [[0.1, 0.9]]})


def test_terminal_command_state_uses_existing_ndjson_protocol(tmp_path):
    from omni_flow.ci.executor import CommandResult
    runner, instance, case = state_runner(tmp_path)
    instance = replace(instance, assertions=instance.assertions.model_copy(update={
        'protocol': True, 'protocol_required': True}))
    command = CommandResult('produce-state', 'service', 0, 0.0, 1.0,
        json.dumps({'kind': 'finish', 'data': {'state_response': [0.2, 0.8]}})+'\n', '')
    text, checked, data = runner._write_command_artifacts(instance, case, command)
    assert checked is True
    runner._assert_outputs(instance, case, text=text, finish_data=data, metadata={}, protocol_checked=checked)
    assert json.loads((case/'response/protocol.json').read_text())['passed'] is True
