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
        "test_pairwise_native.py",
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
    # Cache-sensitive latency suites drain quality/warmup before measurement.
    ordered_models = {
        "qwen3_tts", "fish_speech_s2_pro", "llama_moe_asr", "qwen3_omni"
    }
    model_parallel_runs = {
        "bagel_pipeline": 16,
        "cosmos3": 16,
        "hunyuan_image3_e2e": 8,
        "lance_pipeline": 16,
    }
    model_service_concurrency = {
        **{name: 4 for name in model_parallel_runs},
        "bagel_pipeline": 8,
        "deepseek_v2_llm_only": 8,
        "hunyuan_image3_e2e": 8,
        "qwen3_asr": 4,
    }
    allowed = set(TOP_LEVEL_ORDER)
    for path in MANIFESTS:
        manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
        keys = list(manifest)
        assert keys[:4] == ["schema_version", "name", "profiles", "runtime"], path
        assert keys[-2:] == ["coverage", "suites"], path
        assert set(keys) <= allowed, path
        if "platforms" in manifest:
            assert keys.index("deployments") < keys.index("platforms"), path
        trailer = [
            key for key in ("platforms", "execution", "coverage", "suites") if key in manifest
        ]
        assert keys[-len(trailer):] == trailer, path
        # Functional-only harnesses may use the schema's default execution
        # policy. Do not invent performance contracts for unscored workloads.
        if "batch_performance" not in manifest.get("execution", {}):
            runs = [run for suite in manifest["suites"] for run in suite["runs"]]
            assert runs, path
            if all(run.get("case_type") == "functional" for run in runs):
                assert all("performance" not in run for run in runs), path
            else:
                # Independent stateful benchmarks own their full measured
                # batch. Require explicit per-run gates and serial execution;
                # do not invent a mixed-workload baseline or change their load.
                execution=manifest.get("execution", {})
                assert execution.get("schedule")=="ordered", path
                assert execution.get("max_parallel_runs")==1, path
                for run in runs:
                    performance=run.get("performance", {})
                    if run.get("case_type") == "functional":
                        assert not performance, path
                        continue
                    assert run.get("case_type") in {"accuracy", "performance"}, path
                    assert run.get("profile_preserve_release_workload") is True, path
                    assert performance.get("timing_identity")=="rust-client-send-to-drain-v1", path
                    assert performance.get("result_path") and performance.get("baseline"), path
                    assert performance.get("blocking") is True and performance.get("metrics"), path
                    assert performance.get("warmup", {}).get("expected_successes",0)>0, path
                    assert performance.get("warmup", {}).get("expected_concurrency",0)>0, path
            continue
        # Nonstream ASR cannot compare against the former streaming baseline.
        nonstream_asr = manifest["name"] == "qwen3_asr"
        baseline_namespace = "promoted"
        baseline = (
            path.parent.relative_to(ROOT)
            / f"baselines/{baseline_namespace}/performance/{{baseline_key}}.json"
        ).as_posix()
        batch_regression_ratio = (
            0.50 if manifest["name"] in {"qwen3_tts", "fish_speech_s2_pro"}
            else 0.20
        )
        # Suite-scoped baselines are migrated independently per example.
        # Validate the optional schema field without freezing the rollout list.
        scoped_batch = manifest["execution"]["batch_performance"].get(
            "scope_by_suite_selection"
        )
        assert scoped_batch is None or isinstance(scoped_batch, bool), path
        assert manifest["execution"] == {
            "schedule": "ordered" if manifest["name"] in ordered_models else "mixed",
            "max_parallel_runs": (
                1 if manifest["name"] in ordered_models | {"deepseek_v2_llm_only"}
                else model_parallel_runs.get(manifest["name"], 4)
            ),
            **(
                {"max_service_concurrency": model_service_concurrency[manifest["name"]]}
                    if manifest["name"] in model_service_concurrency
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
                **(
                    {"scope_by_suite_selection": scoped_batch}
                    if scoped_batch is not None else {}
                ),
                "baseline": baseline,
                # These models gate dedicated runs, not the aggregate that
                # also includes setup and functional/accuracy workloads.
                "blocking": manifest["name"] not in {
                    "deepseek_v2_llm_only", "longcat_lion"
                },
                "missing_baseline": "fail" if nonstream_asr else "record",
                "max_duration_increase_ratio": batch_regression_ratio,
                "max_throughput_drop_ratio": batch_regression_ratio,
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


def test_public_examples_ci_and_webui_use_only_openai_inference_routes() -> None:
    roots = (
        ROOT / "omni_flow/examples",
        ROOT / "omni_flow/ci",
        ROOT / "omni_flow/deploy/webui",
    )
    source_suffixes = {".py", ".sh", ".yaml", ".yml", ".js", ".mjs"}
    forbidden = re.compile(
        r"https?://[^\s\"']+/request(?:[\s\"'?#]|$)|"
        r"--backend\s+(?:omniflow|longcat-lion-chunk)|"
        r"--protocol\s+omniflow|"
        r"\b(?:asr|graph|vla)_ndjson\b"
    )
    violations = []
    for root in roots:
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix not in source_suffixes:
                continue
            relative = path.relative_to(ROOT)
            if any(part in {"baselines", "runs", "__pycache__"} for part in relative.parts):
                continue
            if path.name.startswith("test") or "/tests/" in f"/{relative.as_posix()}/":
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if forbidden.search(text):
                violations.append(relative.as_posix())
    assert violations == []


def test_generic_benchmark_has_one_openai_backend_per_wire_protocol() -> None:
    from omni_flow.ci.benchmark.utils.backends import BACKENDS

    assert BACKENDS == ("openai", "openai-audio")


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
    forbidden_profile_directories = {"quick", "release"}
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
                # Commands may be wrappers. Manifest validation requires a
                # command; the runner validates the measured-report protocol
                # and rejects missing/incomplete reports before judging.
                assert run.get("command"), (manifest_path, suite["id"], run["id"])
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


def test_example_judges_do_not_duplicate_pipeline_service_config() -> None:
    pipeline_owned = {"endpoint", "protocol", "model", "model_revision"}
    for manifest_path in MANIFESTS:
        payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        for suite in payload["suites"]:
            for run in suite["runs"]:
                for evaluator in run.get("assertions", {}).get("evaluators", []):
                    if evaluator.get("kind") not in {
                        "vision_judge",
                        "vision_pairwise_judge",
                        "asr_judge",
                        "asr_pairwise_judge",
                    }:
                        continue
                    assert not pipeline_owned.intersection(evaluator), (
                        manifest_path,
                        suite["id"],
                        run["id"],
                        sorted(pipeline_owned.intersection(evaluator)),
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
            for field, value in _walk(payload)
            if field and field[-1] in forbidden
            # Capture metadata describes the measured workload without
            # participating in dimensions or the stable baseline key.
            and not (field == ("metadata", "workload") and isinstance(value, dict))
            # A provisional index entry may name the source benchmark when
            # a historical capture contains several aggregates. This label
            # does not participate in the promoted baseline's identity.
            and not (
                path.name == "index.json"
                and len(field) == 3
                and field[0] == "provisional"
                and field[1].isdigit()
                and field[2] == "workload"
                and isinstance(value, str)
                and re.fullmatch(r"[A-Za-z0-9_.-]+", value)
            )
        }
        assert not observed, (path, sorted(observed))


def test_manifest_resolved_max_service_concurrency_derives_and_overrides(monkeypatch) -> None:
    import pytest
    from omni_flow.ci.manifest import load_manifest

    monkeypatch.delenv("OMNI_CI_MAX_SERVICE_CONCURRENCY", raising=False)
    qwen_omni = load_manifest(ROOT / "omni_flow/examples/qwen3_omni/ci/ci.yaml")
    assert qwen_omni.execution.max_service_concurrency is None
    assert qwen_omni.resolved_max_service_concurrency("release") == qwen_omni.profiles.release.concurrency

    deepseek = load_manifest(ROOT / "omni_flow/examples/deepseek_v2_llm_only/ci/ci.yaml")
    assert deepseek.execution.max_service_concurrency == 8
    assert deepseek.resolved_max_service_concurrency("release") == 8

    monkeypatch.setenv("OMNI_CI_MAX_SERVICE_CONCURRENCY", "12")
    assert qwen_omni.resolved_max_service_concurrency("release") == 12
    assert deepseek.resolved_max_service_concurrency("release") == 12

    monkeypatch.setenv("OMNI_CI_MAX_SERVICE_CONCURRENCY", "0")
    with pytest.raises(ValueError, match="OMNI_CI_MAX_SERVICE_CONCURRENCY"):
        qwen_omni.resolved_max_service_concurrency("release")


def test_distributed_llm_only_and_qwen4_suites_use_valid_node_placeholders() -> None:
    from omni_flow.ci.manifest import load_manifest

    llm_only = load_manifest(ROOT / "omni_flow/examples/llm_only/ci/ci.yaml")
    expected_tiered = {
        "remote_pd_3tier_layerwise_pp2_to_tp2",
        "remote_pd_3tier_layerwise_dpa2_to_cp2",
        "remote_pd_3tier_layerwise_cp2_to_dpa2",
    }
    if (ROOT / "omni_flow/compute_flow/llm/backends/tokenspeed").is_dir():
        expected_tiered.add("remote_pd_3tier_layerwise_kvp2_tokenspeed")
    suite_by_id = {suite.id: suite for suite in llm_only.suites}
    assert expected_tiered <= set(suite_by_id)
    dep = llm_only.deployments["remote_pd_2node_3tier_layerwise"]
    assert dep.strategy == "distributed"
    assert {node.id for node in dep.nodes} == {"remote_decode", "orchestrator"}
    for suite_id in expected_tiered:
        suite = suite_by_id[suite_id]
        assert suite.deployment == "remote_pd_2node_3tier_layerwise"
        assert [run.node for run in suite.runs] == ["orchestrator"]

    qwen4_text = (ROOT / "omni_flow/examples/qwen4/ci/ci.yaml").read_text(encoding="utf-8")
    assert "OMNI_CI_NODE_DECODE" not in qwen4_text
    qwen4 = load_manifest(ROOT / "omni_flow/examples/qwen4/ci/ci.yaml")
    qwen4_suites = {suite.id: suite for suite in qwen4.suites}
    for suite_id, expected_node in (
        ("remote_pd_2node_smoke", "prefill_entry"),
        ("remote_pd_2node_dcp2_smoke", "prefill_entry"),
        ("remote_pd_2node_smoke_npu", "prefill_entry"),
        ("remote_epd_4node_cache_aware", "prefill_1"),
        ("remote_epd_4node_het_cache_aware", "prefill_long"),
    ):
        assert suite_id in qwen4_suites
        assert [run.node for run in qwen4_suites[suite_id].runs] == [expected_node]
        dep = qwen4.deployments[qwen4_suites[suite_id].deployment]
        for node in dep.nodes:
            assert "--redis-service" in (node.start or "")
            assert "--redis-master-ip" in (node.start or "")
            assert "--service-version" in (node.start or "")
            if "--redis-bootstrap" in (node.start or ""):
                assert not node.ready, f"{suite_id}/{node.id} bootstrap node must not block wave 1"
        run_node = next(n for n in dep.nodes if n.id == expected_node)
        assert "/ready" in (run_node.ready or "")
