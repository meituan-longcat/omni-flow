"""All declared example performance workloads must use the native contract."""
from pathlib import Path
import pytest
import yaml


def test_every_performance_workload_declares_the_shared_native_clock_and_client():
    root=Path(__file__).resolve().parents[2]
    cases=[]
    for path in sorted((root/'omni_flow/examples').glob('*/ci/ci.yaml')):
        manifest=yaml.safe_load(path.read_text())
        for suite in manifest.get('suites',[]):
            for run in suite.get('runs',[]):
                if not run.get('performance'): continue
                name=f"{manifest['name']}/{suite['id']}/{run['id']}"
                assert run['performance'].get('timing_identity')=='rust-client-send-to-drain-v1',name
                command=run['command']
                assert '--request-script' not in command,name
                if 'command_stress.py' in command:
                    assert '--prepare ' in command,name
                assert 'resident_client ' not in command and 'resident_client.py ' not in command,name
                cases.append(name)
    assert cases


def test_user_skipped_exact_output_suite_remains_explicitly_skipped():
    from omni_flow.ci.discovery import discover_example_stages,select_discovered_stages
    root=Path(__file__).resolve().parents[2]
    lion_manifest=root/'omni_flow/examples/longcat_lion/ci/ci.yaml'
    if not lion_manifest.is_file():
        pytest.skip('optional longcat_lion example not present')
    config=yaml.safe_load((root/'omni_flow/ci/pipeline.yaml').read_text())
    stages=discover_example_stages(root,config['discovery'])
    selected,skipped,_=select_discovered_stages(stages,model_names=['longcat_lion'],workload_profile='release')
    assert not any(s['suite']=='openai_multimodal_exact' for s in selected)
    exact=[s for s in skipped if s['name']=='longcat_lion' and s['suite']=='openai_multimodal_exact']
    assert len(exact)==1
    assert exact[0]['verdict']=='skipped' and exact[0]['skip_source']=='config_override'
    assert 'User requested skip (2026-11-24)' in exact[0]['reason']
    manifest=yaml.safe_load((root/'omni_flow/examples/longcat_lion/ci/ci.yaml').read_text())
    suite=next(s for s in manifest['suites'] if s['id']=='openai_multimodal_exact')
    assert {r['id'] for r in suite['runs']}=={'image_exact_output','audio_exact_output'}
    assert all(r['assertions']['evaluators'][0]['tolerance']['absolute_floor']==1.0 for r in suite['runs'])
