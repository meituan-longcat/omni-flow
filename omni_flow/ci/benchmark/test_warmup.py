
import pytest

from omni_flow.ci.manifest import WarmupContractSpec
from omni_flow.ci.runner import _validate_warmup_result




@pytest.mark.parametrize('count,concurrency,passed', [(16, 8, True), (15, 8, False), (17, 8, False), (16, 1, False)])
def test_ci_requires_exact_warmup_count_and_concurrency(count, concurrency, passed):
    spec = WarmupContractSpec(minimum_successes=16, expected_successes=16, expected_concurrency=8)
    evidence = {'warmup_success_count': count, 'warmup_failure_count': 0,
                'warmup_concurrency': concurrency,
                'measurement_policy': {'warmup_excluded_from_samples': True}}
    assert _validate_warmup_result(evidence, spec)['passed'] is passed


def test_related_release_manifests_preserve_their_warmup_policy():
    from pathlib import Path
    from omni_flow.ci.manifest import load_manifest
    examples = Path(__file__).resolve().parents[2] / "examples"
    policies = []
    expected = []
    for model, suite_id, exp in [
        ('qwen3_tts', 'tts_perf', (2, None, None)),
        ('llama_moe_asr', 'gpu_asr_quality', (16, 16, 8)),
    ]:
        manifest_path = examples / model / 'ci/ci.yaml'
        if not manifest_path.is_file():
            continue
        manifest = load_manifest(manifest_path)
        assert manifest.execution.schedule == 'ordered'
        assert manifest.execution.max_parallel_runs == 1
        run = next(s for s in manifest.suites if s.id == suite_id).runs[0]
        spec = run.performance.warmup
        policies.append((spec.minimum_successes, spec.expected_successes, spec.expected_concurrency))
        expected.append(exp)
        if model == 'llama_moe_asr':
            assert '--warmup-concurrency 8' in run.command
        else:
            import shlex
            args = shlex.split(run.command)
            assert args[args.index('--warmup') + 1] == '2'
    assert policies == expected
