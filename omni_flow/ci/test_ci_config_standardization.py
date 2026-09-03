from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterator

import yaml

from omni_flow.ci.static import repository_regular_files


ROOT = Path(__file__).resolve().parents[2]
CI_ROOT = ROOT / "omni_flow/ci"
MANIFESTS = sorted((ROOT / "omni_flow/examples").glob("*/ci/ci.yaml"))
PIPELINES = (
    CI_ROOT / "pipeline.yaml",
)
TOP_LEVEL_ORDER = (
    "schema_version",
    "name",
    "profiles",
    "runtime",
    "endpoint",
    "accuracy_consistency",
    "datasets",
    "deployments",
    "platforms",
    "execution",
    "coverage",
    "suites",
)
ABSOLUTE_PATH = re.compile(r"/(?:mnt|home|root|data|opt|workspace|usr)/")
UNSTABLE_BASELINE_SUFFIX = re.compile(
    r"(?:h20|20\d{6}|fixed\d+|_c\d+|distinct_v\d+)", re.IGNORECASE
)


def _walk(value: Any, path: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], Any]]:
    yield path, value
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _walk(child, (*path, str(key)))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk(child, (*path, str(index)))


def _configured_path(value: str) -> str:
    match = re.fullmatch(r"\$\{[A-Za-z_][A-Za-z0-9_]*:-([^}]*)\}", value)
    return match.group(1) if match else value


def test_pipeline_configs_use_repo_relative_shared_resources() -> None:
    assert not list((ROOT / "omni_flow/examples").glob("*/ci/pipeline*.yaml"))
    for path in PIPELINES:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert config["dataset_root"] == "../benchmark"
        assert config["asset_manifest"] == "omni_flow/ci/assets/manifest.yaml"
        for field in ("asset_manifest", "resource_inventory"):
            configured = Path(config[field])
            assert not configured.is_absolute()
            assert (ROOT / configured).is_file()


def test_special_comparisons_live_in_one_shared_package() -> None:
    comparison_root = CI_ROOT / "comparisons"
    expected = {
        "__init__.py",
        "README.md",
        "action.py",
        "artifacts.py",
        "consistency.py",
        "pairwise.py",
        "prompts.yaml",
        "test_action.py",
        "test_artifacts.py",
        "test_consistency.py",
        "test_pairwise.py",
    }
    assert {
        path.name for path in comparison_root.iterdir() if path.name != "__pycache__"
    } == expected
    assert not {
        "action_ab.py",
        "accuracy_consistency.py",
        "pairwise_artifacts.py",
        "pairwise_judge.py",
        "pairwise_prompts.yaml",
    } & {path.name for path in CI_ROOT.iterdir()}


def test_example_ci_directories_follow_the_shared_layout() -> None:
    allowed_files = {"ci.yaml", "README.md"}
    allowed_directories = {"baselines", "cases", "resources", "tools"}
    for manifest_path in MANIFESTS:
        ci_root = manifest_path.parent
        for path in ci_root.iterdir():
            if path.name == "__pycache__":
                raise AssertionError(f"runtime cache must not live in CI sources: {path}")
            if path.is_file():
                assert path.name in allowed_files, path
            elif path.is_dir():
                assert path.name in allowed_directories, path


def test_example_manifests_follow_standard_top_level_envelope() -> None:
    model_parallel_runs = {
        "bagel_pipeline": 16,
        "cosmos3": 16,
        "hunyuan_image3_e2e": 16,
        "lance_pipeline": 16,
    }
    model_service_concurrency = {
        **{name: 4 for name in model_parallel_runs},
        "hunyuan_image3_e2e": 16,
    }
    allowed = set(TOP_LEVEL_ORDER)
    for path in MANIFESTS:
        manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
        keys = list(manifest)
        assert keys[:4] == ["schema_version", "name", "profiles", "runtime"], path
        assert keys[-4:] == ["platforms", "execution", "coverage", "suites"], path
        assert set(keys) <= allowed, path
        assert keys.index("deployments") < keys.index("platforms"), path
        baseline = (
            path.parent.relative_to(ROOT)
            / "baselines/promoted/performance/{baseline_key}.json"
        ).as_posix()
        assert manifest["execution"] == {
            "schedule": "mixed",
            "max_parallel_runs": model_parallel_runs.get(manifest["name"], 4),
            **(
                {"max_service_concurrency": model_service_concurrency[manifest["name"]]}
                if manifest["name"] in model_parallel_runs
                else {}
            ),
            "modality_weights": {
                "image": 4,
                "audio": 2,
                "text": 2,
                "video": 1,
                "action": 1,
            },
            "batch_performance": {
                "baseline": baseline,
                "blocking": True,
                "missing_baseline": "record",
                "max_duration_increase_ratio": 0.20,
                "max_throughput_drop_ratio": 0.20,
                "absolute_slack_ms": 5000,
            },
        }, path


def test_folded_manifest_commands_do_not_escape_option_separators() -> None:
    """A folded YAML newline is already a space; escaping it corrupts argv."""
    for manifest_path in MANIFESTS:
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        for suite in manifest["suites"]:
            for run in suite["runs"]:
                command = run.get("command", "")
                assert r"\ --" not in command, (
                    manifest_path,
                    suite["id"],
                    run["id"],
                    command,
                )


def test_configs_have_no_unmanaged_absolute_resource_paths() -> None:
    paths = [*PIPELINES, *MANIFESTS]
    for source in paths:
        payload = yaml.safe_load(source.read_text(encoding="utf-8"))
        for field, value in _walk(payload):
            if not isinstance(value, str) or not ABSOLUTE_PATH.search(value):
                continue
            # Only benchmark payloads and model/checkpoint weights may remain
            # external. Every other CI dependency must be repository-relative.
            lowered = value.casefold()
            allowed = (
                "benchmark" in lowered
                or "model" in lowered
                or "checkpoint" in lowered
                or "ckpt" in lowered
                or "weight" in lowered
                or "safetensors" in lowered
                or "vae.pth" in lowered
            )
            assert allowed, f"{source}:{'.'.join(field)}: {value}"


def test_manifest_baselines_use_stable_checked_in_paths() -> None:
    for manifest_path in MANIFESTS:
        payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        baseline_root = (
            f"omni_flow/examples/{manifest_path.parents[1].name}/ci/baselines/"
        )
        for field, value in _walk(payload):
            if not field or field[-1] not in {"baseline", "baseline_manifest"}:
                continue
            if not isinstance(value, str):
                continue
            configured = _configured_path(value)
            assert configured.startswith(baseline_root), (
                manifest_path,
                ".".join(field),
                configured,
            )
            relative = configured.removeprefix(baseline_root)
            assert not UNSTABLE_BASELINE_SUFFIX.search(relative), (
                manifest_path,
                relative,
            )


def test_baseline_layout_has_stable_current_and_pairwise_names() -> None:
    allowed_directories = {"current", "pairwise", "promoted", "reference"}
    for baseline_root in (ROOT / "omni_flow/examples").glob("*/ci/baselines"):
        assert (baseline_root / "index.json").is_file(), baseline_root
        for path in baseline_root.iterdir():
            if path.is_file():
                assert path.name == "index.json", path
            elif path.is_dir():
                assert path.name in allowed_directories, path
    for path in (ROOT / "omni_flow/examples").glob("*/ci/baselines/current/*.json"):
        assert path.name == "baseline.json", path


def test_profiles_share_one_directory_layout_and_pairwise_uses_benchmark_batches() -> None:
    forbidden_profile_directories = {"standard", "quick", "release"}
    for baseline_root in (ROOT / "omni_flow/examples").glob("*/ci/baselines"):
        for path in baseline_root.glob("**/*"):
            if path.is_dir() and path.name in forbidden_profile_directories:
                assert "current" in path.relative_to(baseline_root).parts, path

    for manifest_path in MANIFESTS:
        payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        for suite in payload["suites"]:
            for run in suite["runs"]:
                evaluators = run.get("assertions", {}).get("evaluators", [])
                pairwise = [
                    item
                    for item in evaluators
                    if item.get("kind")
                    in {"vision_pairwise_judge", "asr_pairwise_judge"}
                ]
                if not pairwise:
                    continue
                assert "omni_flow/examples/benchmark/command_stress.py" in run.get(
                    "command", ""
                ), (manifest_path, suite["id"], run["id"])
                for evaluator in pairwise:
                    if evaluator["kind"] == "asr_pairwise_judge":
                        maximum = 16
                    elif "video" in run.get("output_modalities", []):
                        maximum = 4
                    else:
                        maximum = 16
                    assert evaluator["pairwise_sample_count"] <= maximum
                    baseline_path = ROOT / _configured_path(
                        evaluator["baseline_manifest"]
                    )
                    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
                    assert len(baseline["samples"]) >= evaluator[
                        "pairwise_sample_count"
                    ], (manifest_path, suite["id"], run["id"], baseline_path)
    for path in (ROOT / "omni_flow/examples").glob(
        "*/ci/baselines/pairwise/**/artifacts.json"
    ):
        assert path.parent.name == "baseline", path
    for path in (ROOT / "omni_flow/examples").glob(
        "*/ci/baselines/reference/actions/**/*.json"
    ):
        assert path.name == "baseline.json", path


def test_asr_judges_share_the_configurable_omniflow_route() -> None:
    expected_endpoint = (
        "${OMNI_CI_ASR_JUDGE_ENDPOINT:-http://127.0.0.1:8181/request}"
    )
    expected_protocol = "${OMNI_CI_ASR_JUDGE_PROTOCOL:-omniflow}"
    for manifest_path in MANIFESTS:
        payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        for suite in payload["suites"]:
            for run in suite["runs"]:
                for evaluator in run.get("assertions", {}).get("evaluators", []):
                    if evaluator.get("kind") not in {
                        "asr_judge",
                        "asr_pairwise_judge",
                    }:
                        continue
                    assert evaluator.get("endpoint") == expected_endpoint, (
                        manifest_path,
                        suite["id"],
                        run["id"],
                        evaluator.get("endpoint"),
                    )
                    assert evaluator.get("protocol") == expected_protocol, (
                        manifest_path,
                        suite["id"],
                        run["id"],
                        evaluator.get("protocol"),
                    )


def test_shared_assets_live_under_ci() -> None:
    assert (CI_ROOT / "assets/manifest.yaml").is_file()
    assert not any(
        path.startswith("omni_flow/examples/asset/")
        for path in repository_regular_files(ROOT)
    )


def test_checked_in_baselines_exclude_runtime_and_code_hash_identity() -> None:
    forbidden = {
        "capture_revision",
        "configuration",
        "deployment_identity",
        "environment_identity",
        "manifest_sha256",
        "request_template_sha256",
        "run_sha256",
        "shared_contracts",
        "source_environment",
        "suite_sha256",
        "workload",
        "workload_fingerprint",
        "workload_sha256",
        "worktree_digest",
        "worktree_dirty",
    }
    for path in (ROOT / "omni_flow/examples").glob("*/ci/baselines/**/*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        observed = {
            field[-1]
            for field, _value in _walk(payload)
            if field and field[-1] in forbidden
        }
        assert not observed, (path, sorted(observed))
