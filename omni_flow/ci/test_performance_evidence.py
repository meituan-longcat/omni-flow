"""Comparison failures preserve measured artifacts without authorizing baselines."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from omni_flow.ci.baseline import baseline_key
from omni_flow.ci.context import RunContext
from omni_flow.ci.executor import NodeBinding
from omni_flow.ci.manifest import Manifest
from omni_flow.ci.mixed_schedule import build_schedule
from omni_flow.ci.planner import build_execution_plan
from omni_flow.ci.runner import SuiteRunner
from omni_flow.ci.examples_report import (
    build_examples_report, render_examples_markdown, render_examples_terminal,
)
from omni_flow.ci.test_examples_report import _complete_run, _write_json


def _measured_runner(tmp_path, run_ids, mode):
    manifest = Manifest.model_validate({
        'name': 'comparison-evidence',
        'runtime': {'accelerator_cleanup': False, 'model_revision': 'fixture-r1'},
        'execution': {'batch_performance': {'missing_baseline': 'fail'}},
        'coverage': {'tasks': [{
            'id': run_id, 'support_status': 'supported',
            'input_signature': {'modalities': ['text'],
                'cardinality': {'text': {'minimum': 1, 'maximum': 1}}, 'transport': 'raw'},
            'output_modalities': ['text'], 'output_cardinality': {'text': 1},
            'tiers': {
                'accuracy': {'status': 'not_applicable', 'reason': 'fixture'},
                'functional': {'status': 'not_applicable', 'reason': 'fixture'},
                'performance': {'status': 'covered', 'runs': [f'measured/{run_id}'],
                    'evidence': 'synthetic_workload',
                    'data_sources': [f'reference:fixtures/{run_id}']}}}
            for run_id in run_ids]},
        'deployments': {'local': {'managed_redis': False,
            'nodes': [{'id': 'service', 'start': 'true'}]}},
        'suites': [{'id': 'measured', 'trigger': 'nightly', 'level': 'perf',
            'deployment': 'local', 'restart_policy': 'never', 'runs': [
                {'id': run_id, 'command': 'true', 'case_type': 'performance',
                 'input_modalities': ['text'], 'input_cardinality': {'text': 1},
                 'input_transport': 'raw', 'output_modalities': ['text'],
                 'output_cardinality': {'text': 1},
                 'output_evidence_metrics': {'text': 'request_duration_ms'},
                 'performance': {'blocking': True, 'timing_identity': 'fixture-send-to-drain-v2',
                    'missing_baseline': 'fail', 'warmup': {'minimum_successes': 1}, 'metrics': {
                        'request_duration_ms': {'direction': 'lower', 'statistic': 'p50'}}}}
                for run_id in run_ids]}],
    })
    runner = SuiteRunner(manifest, RunContext('evidence', tmp_path/'artifacts',
        manifest.name, 'local', 'perf'), baseline_root=tmp_path/'baselines',
        baseline_mode=mode, git_sha='d'*40,
        baseline_source_state={'dirty': False, 'git_sha': 'd'*40})
    suite = build_execution_plan(manifest, 'perf').suites[0]
    inventory = {'service': NodeBinding('service', 'localhost')}
    originals = {}
    for instance in suite.run_instances:
        runner.store.atomic_write_json(
            runner.store.case_dir('measured', instance.run_id, instance.iteration)/'metrics/performance.json',
            {'statistics': {'request_duration_ms': {'value': 10}}})
        dimensions = {**runner._baseline_dimensions(suite, inventory,
            workload_instances=(instance,)), 'kind': 'performance'}
        key = baseline_key(dimensions)
        if instance.run_id == 'broken':
            dimensions.pop('timing_identity')
        path = runner._baseline_path(None, key)
        _write_json(path, {'schema_version': '2.0',
            'kind': 'performance', 'baseline_key': key, 'dimensions': dimensions,
            'metrics': {'request_duration_ms': {'value': 10, 'p50': 10}}})
        originals[path] = path.read_bytes()
    return runner, suite, inventory, originals


@pytest.mark.parametrize('mode', ('compare', 'update'))
@pytest.mark.parametrize('run_ids', [('broken',), ('before', 'broken', 'after')])
def test_comparison_error_preserves_each_measured_run_and_blocks_promotion(tmp_path, mode, run_ids):
    runner, suite, inventory, originals = _measured_runner(tmp_path, run_ids, mode)
    cases = [{'run_id': run.run_id, 'run_instance_id': run.id, 'verdict': 'passed'}
             for run in suite.run_instances]
    result = runner._complete_suite(suite, inventory, cases, [], [])
    assert result['verdict'] == 'failed'
    assert 'baseline timing_identity differs' in result['failure']
    regression = result['performance_regression']
    assert regression is not None, 'comparison error discarded completed measurements'
    records = regression['runs'] if len(run_ids)>1 else [regression]
    assert [item['run_id'] for item in records] == list(run_ids)
    for item in records:
        aggregate = json.loads((runner.store.run_root/item['aggregate']).read_text())
        assert aggregate['metrics']['request_duration_ms']['p50'] == 10
    failed = records[list(run_ids).index('broken')]
    assert failed['status'] == 'error' and failed['comparison_failed']
    assert failed['measurement_available'] and failed['blocking_regressed']
    assert 'baseline timing_identity differs' in failed['error']
    assert failed['capture'] is None
    if mode == 'update':
        summary = {'verdict': 'failed', 'failure': result['failure'], 'suites': [result],
                   'cleanup': {'passed': True}, 'baseline_updates': []}
        runner._finalize_baseline_captures(summary)
    assert all(path.read_bytes() == original for path, original in originals.items())
    assert not list((tmp_path/'baselines').glob('candidates/**/*.json'))


@pytest.mark.parametrize('mode', ('compare', 'update'))
def test_mixed_comparison_error_keeps_aggregate_and_never_promotes(tmp_path, mode):
    runner, suite, inventory, _ = _measured_runner(tmp_path, ('broken',), mode)
    baseline = tmp_path/'historical-mixed.json'
    baseline.write_text(json.dumps({'dimensions': {}}))
    runner.manifest.execution.batch_performance.baseline = str(baseline)
    # Use the configured historical baseline directly; the ordinary per-run
    # test above separately exercises the authoritative keyed baseline store.
    runner.baseline_store = None
    schedule = build_schedule([suite], mode='mixed', modality_weights={'text': 1})
    result = runner._evaluate_mixed_batch_performance([suite], schedule=schedule,
        schedule_rows=[{'status': 'passed'}], inventory=inventory, duration_ms=100)
    assert result['status'] == 'error' and result['comparison_failed']
    assert result['measurement_available'] and result['blocking_regressed']
    assert 'baseline timing_identity differs' in result['error']
    aggregate = json.loads((runner.store.run_root/result['aggregate']).read_text())
    assert aggregate['metrics']['mixed_batch_duration_ms']['p50'] == 100
    assert aggregate['metrics']['success_rate']['value'] == 1
    assert aggregate['run_instances'] == [{'suite_id': 'measured', 'run_id': 'broken',
        'run_instance_id': suite.run_instances[0].id, 'iteration': 1, 'deployment': 'local'}]
    assert not runner._pending_baseline_captures
    assert json.loads(baseline.read_text()) == {'dimensions': {}}


def test_examples_report_displays_measured_values_and_comparison_errors_including_mixed(tmp_path):
    root, summary, _ = _complete_run(tmp_path)
    model = summary['models'][0]
    model_root = Path(model['artifact_root'])
    summary['verdict'] = model['summary']['verdict'] = 'failed'
    suite = model['summary']['suites'][0]
    suite['verdict'] = 'failed'
    error = 'baseline timing_identity differs from current measurement boundary'
    suite['performance_regression'].update(status='error', error=error,
        comparison_failed=True, measurement_available=True, blocking_regressed=True)
    suite['mixed_batch_performance'] = {
        'scope': 'mixed_batch', 'status': 'error', 'error': error,
        'comparison_failed': True, 'measurement_available': True,
        'blocking_regressed': True, 'regressed': False,
        'aggregate': 'aggregate/mixed_batch/local.json',
    }
    _write_json(model_root/'aggregate/mixed_batch/local.json', {
        'metrics': {'mixed_batch_duration_ms': {'p50': 100}},
        'run_instances': [{'suite_id': 'smoke', 'run_instance_id': 'load#000'}]})
    _write_json(model_root/'summary.json', model['summary'])
    report = build_examples_report(root, summary)
    assert report['valid'] and report['pipeline_verdict'] == 'failed'
    assert report['counts']['performance_metric_count'] == 2
    assert {item['run_id'] for item in report['performance_metrics']} == {'load', 'mixed_batch'}
    for item in report['performance_metrics']:
        assert item['comparison_status'] == 'error' and item['comparison_error'] == error
        assert item['blocking_regressed']
    assert error in render_examples_markdown(report)
    assert error in render_examples_terminal(report)


@pytest.mark.parametrize('mode', ('compare', 'update'))
def test_mixed_suite_stays_failed_after_successful_cases_and_comparison_error(tmp_path, monkeypatch, mode):
    runner, suite, inventory, originals = _measured_runner(tmp_path, ('before',), mode)
    dimensions = {**runner._baseline_dimensions(suite, inventory,
        workload_instances=tuple(suite.run_instances)), 'kind': 'performance',
        'suite': 'mixed_batch', 'run_ids': ['all_benchmarks']}
    dimensions['topology'] = dimensions['variant']
    path = runner._baseline_path(None, baseline_key(dimensions))
    _write_json(path, {'dimensions': {}})
    originals[path] = path.read_bytes()
    monkeypatch.setattr(runner, '_runtime_environment', lambda *args: {})
    monkeypatch.setattr(runner, '_append_deployment_log_report', lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, '_run_instance', lambda instance, *args, **kwargs: {
        'run_id': instance.run_id, 'run_instance_id': instance.id, 'verdict': 'passed'})
    result, = runner._run_mixed_benchmarks([suite], lifecycle=None, inventory=inventory,
                                         fail_fast=False)
    assert result['runs'][0]['verdict'] == 'passed'
    assert result['verdict'] == 'failed'
    assert 'mixed benchmark batch comparison failed: baseline timing_identity differs' in result['failure']
    mixed = result['mixed_batch_performance']
    assert mixed['measurement_available'] and mixed['status'] == 'error'
    assert (runner.store.run_root/mixed['aggregate']).is_file()
    if mode == 'update':
        summary = {'verdict': 'failed', 'failure': result['failure'], 'suites': [result],
                   'cleanup': {'passed': True}, 'baseline_updates': []}
        runner._finalize_baseline_captures(summary)
        assert all(item['status'] == 'skipped' for item in summary['baseline_updates'])
    assert all(path.read_bytes() == original for path, original in originals.items())


@pytest.mark.parametrize('mixed', (False, True))
def test_report_rejects_passed_summary_with_failed_comparison(tmp_path, mixed):
    root, summary, _ = _complete_run(tmp_path)
    model = summary['models'][0]
    suite = model['summary']['suites'][0]
    failed = dict(suite['performance_regression'], status='error', comparison_failed=True,
                  error='incompatible historical timing', blocking_regressed=True)
    if mixed:
        suite['mixed_batch_performance'] = dict(failed, scope='mixed_batch')
    else:
        suite['performance_regression'] = failed
    _write_json(Path(model['artifact_root'])/'summary.json', model['summary'])
    report = build_examples_report(root, summary)
    assert not report['valid']
    assert any('passed model' in error and 'comparison' in error for error in report['errors'])


def test_mixed_report_membership_never_includes_another_deployment_in_the_same_stage(tmp_path):
    from omni_flow.ci.examples_report import _collect_performance_metrics
    root = tmp_path.resolve()
    stage = {'stage_id': 'same-model-stage', 'suite': 'first'}
    executed = [
        {'stage_id': stage['stage_id'], 'suite': 'first', 'run_id': 'load',
         'run_instance_id': 'load#001', 'execution_order': 1},
        {'stage_id': stage['stage_id'], 'suite': 'second', 'run_id': 'load',
         'run_instance_id': 'load#001', 'execution_order': 2},
    ]
    suites = []
    for suite, deployment in [('first', 'local-a'), ('second', 'local-b')]:
        path = f'aggregate/mixed_batch/{deployment}.json'
        _write_json(root/path, {'metrics': {'mixed_batch_duration_ms': {'p50': 100}},
            'run_instances': [{'suite_id': suite, 'run_id': 'load',
                'run_instance_id': 'load#001', 'deployment': deployment}]})
        suites.append({'suite_id': suite, 'mixed_batch_performance': {
            'scope': 'mixed_batch', 'aggregate': path, 'regressed': False}})
    model = {'model': 'fixture', 'verdict': 'passed', 'suites': suites}
    plan = {'suites': [{'id': suite, 'runs': []} for suite in ('first', 'second')]}
    output, errors, warnings = [], [], []
    for suite in ('first', 'second'):
        _collect_performance_metrics(root=root, model_root=root, model_summary=model, plan=plan,
            stage=dict(stage, suite=suite), executed=executed, output=output, errors=errors, warnings=warnings)
    assert not errors and not warnings
    assert [item['benchmark_orders'] for item in output] == [[1], [2]]
    assert output[0]['artifact'] != output[1]['artifact']


@pytest.mark.parametrize("missing", [True, False])
def test_accuracy_failure_reports_missing_evidence_without_relaxing_gate(tmp_path, monkeypatch, missing):
    runner, suite, inventory, _ = _measured_runner(tmp_path, ("before",), "compare")
    monkeypatch.setattr(runner, "_evaluate_suite_accuracy", lambda *args: {
        "regressed": True, "missing_baseline": missing,
    })
    cases = [{"run_id": run.run_id, "run_instance_id": run.id, "verdict": "passed"}
             for run in suite.run_instances]
    result = runner._complete_suite(suite, inventory, cases, [], [])
    assert result["verdict"] == "failed"
    assert result["failure"] == ("accuracy comparison blocked: required baseline is missing"
        if missing else "accuracy regression exceeded blocking threshold")
