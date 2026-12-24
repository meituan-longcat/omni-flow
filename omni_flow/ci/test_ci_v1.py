from __future__ import annotations

import json
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import yaml
import pytest

from omni_flow.ci.baseline import BaselineStore, baseline_key
from omni_flow.ci.context import RunContext
from omni_flow.ci.evaluators import EvaluationContext, _judge_json, evaluate
from omni_flow.ci.executor import LocalExecutor, NodeBinding
from omni_flow.ci.manifest import EvaluatorSpec, Manifest, ResourceRequirement
from omni_flow.ci.planner import build_execution_plan
from omni_flow.ci.runner import SuiteRunner, _xml_safe_text
from omni_flow.ci import runner as runner_module
from omni_flow.ci import static as static_module
from omni_flow.ci.static import (
    _collect_file,
    _run_file,
    _shm_parent,
    _snapshot_worktree,
    repository_regular_files,
    repository_submodule_files,
    repository_submodule_status,
    repository_source_files,
    tracked_test_files,
)


ROOT = Path(__file__).resolve().parents[2]


def _clean_test_git_environment() -> dict[str, str]:
    environment = os.environ.copy()
    for name in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_CEILING_DIRECTORIES",
        "GIT_DISCOVERY_ACROSS_FILESYSTEM",
    ):
        environment.pop(name, None)
    return environment


def _manifest() -> Manifest:
    return Manifest.model_validate(
        {
            "name": "model",
            "runtime": {"accelerator_cleanup": False, "model_revision": "fixture-r1"},
            "deployments": {
                "single": {"nodes": [{"id": "service", "start": "true"}]},
                "pd": {
                    "strategy": "distributed",
                    "nodes": [
                        {"id": "prefill", "start": "true"},
                        {"id": "decode", "depends_on": ["prefill"], "start": "true"},
                    ],
                },
            },
            "suites": [
                {
                    "id": "quality-single",
                    "trigger": "pr",
                    "level": "quality",
                    "deployment": "single",
                    "restart_policy": "never",
                    "runs": [
                        {
                            "id": "direct",
                            "command": "printf 'the expected answer'",
                            "case_type": "accuracy",
                            "input_modalities": ["text"],
                            "assertions": {
                                "text_nonempty": True,
                                "evaluators": [
                                    {
                                        "id": "score",
                                        "kind": "direct_score",
                                        "metric": "contains",
                                        "reference": "expected answer",
                                        "blocking": True,
                                        "tolerance": {"absolute_floor": 1.0},
                                    }
                                ],
                            },
                        }
                    ],
                },
                {
                    "id": "quality-pd",
                    "trigger": "pr",
                    "level": "quality",
                    "deployment": "pd",
                    "restart_policy": "never",
                    "runs": [{"id": "noop", "command": "true"}],
                },
            ],
        }
    )


def test_variant_and_suite_filters_are_effective():
    plan = build_execution_plan(
        _manifest(), "quality", variant="single", suite_ids=["quality-single"]
    )
    assert [suite.suite.id for suite in plan.suites] == ["quality-single"]


def test_junit_diagnostics_remove_xml_1_0_control_characters():
    diagnostic = "before\x1b[32mgreen\x00after\n"
    sanitized = _xml_safe_text(diagnostic)
    assert sanitized == "before\ufffd[32mgreen\ufffdafter\n"
    # This is the exact parse boundary used by the pipeline JUnit aggregator.
    import xml.etree.ElementTree as ET

    root = ET.Element("failure")
    root.text = sanitized
    ET.fromstring(ET.tostring(root, encoding="utf-8"))


def test_command_evaluator_and_performance_are_canonical(tmp_path):
    context = RunContext("run", tmp_path, "model", "single", "quality")
    summary = SuiteRunner(_manifest(), context).run(
        "quality", suite_ids=["quality-single"]
    )
    assert summary["verdict"] == "passed"
    case = next((tmp_path / "run/cases").glob("**/case.json")).parent
    assert json.loads((case / "metrics/evaluations.json").read_text())["passed"] is True
    metrics = json.loads((case / "metrics/performance.json").read_text())
    assert metrics["statistics"]["request_duration_ms"]["value"] >= 0
    assert (tmp_path / "run/summary.md").is_file()
    assert (tmp_path / "run/junit.xml").is_file()


def test_direct_score_reads_string_result_without_scoring_the_prompt(tmp_path):
    result_path = tmp_path / "quality.json"
    result_path.write_text(
        json.dumps({"text": "这是模型生成的故宫介绍", "token_count": 12}),
        encoding="utf-8",
    )
    spec = EvaluatorSpec.model_validate(
        {
            "id": "contains_answer",
            "kind": "direct_score",
            "metric": "contains",
            "reference": "故宫",
            "result_path": str(result_path),
            "score_field": "text",
            "blocking": True,
            "tolerance": {"absolute_floor": 1.0},
        }
    )
    verdict = evaluate(
        [spec],
        EvaluationContext(case_dir=tmp_path, text="输入提示不应参与评分"),
    )
    assert verdict["passed"] is True
    assert verdict["evaluations"][0]["actual"] == "这是模型生成的故宫介绍"


def test_direct_score_strict_exact_preserves_whitespace_and_case(tmp_path):
    result_path = tmp_path / "quality.json"
    result_path.write_text(json.dumps({"text": "Lion "}), encoding="utf-8")
    spec = EvaluatorSpec.model_validate(
        {
            "id": "strict_output",
            "kind": "direct_score",
            "metric": "strict_exact",
            "reference": "lion",
            "result_path": str(result_path),
            "score_field": "text",
            "blocking": True,
            "tolerance": {"absolute_floor": 1.0},
        }
    )

    verdict = evaluate([spec], EvaluationContext(case_dir=tmp_path))

    assert verdict["passed"] is False
    assert verdict["evaluations"][0]["score"] == 0.0


def test_numeric_evaluators_reject_bool_and_non_finite_scores(tmp_path):
    result_path = tmp_path / "score.json"
    spec = EvaluatorSpec.model_validate(
        {
            "id": "numeric",
            "kind": "direct_score",
            "metric": "numeric",
            "result_path": str(result_path),
            "score_field": "score",
            "blocking": True,
            "tolerance": {"absolute_floor": 0.5},
        }
    )
    for value in (True, False, float("nan"), float("inf"), float("-inf")):
        result_path.write_text(json.dumps({"score": value}), encoding="utf-8")
        verdict = evaluate([spec], EvaluationContext(case_dir=tmp_path))
        assert verdict["passed"] is False
        assert verdict["evaluations"][0]["score"] is None

    for payload in ('{"score":true}', '{"score":NaN}', '{"score":Infinity}'):
        with pytest.raises(ValueError):
            _judge_json(payload)


def test_affirmative_contains_rejects_negated_fixture_answers(tmp_path):
    spec = EvaluatorSpec.model_validate(
        {
            "id": "answer",
            "kind": "direct_score",
            "metric": "affirmative_contains",
            "reference": "beach",
            "blocking": True,
            "tolerance": {"absolute_floor": 1.0},
        }
    )
    assert (
        evaluate(
            [spec],
            EvaluationContext(case_dir=tmp_path, text="They are on the beach."),
        )["passed"]
        is True
    )
    for text in (
        "They are not on a beach.",
        "No beach is visible.",
        "beach is not visible",
    ):
        assert (
            evaluate(
                [spec],
                EvaluationContext(case_dir=tmp_path, text=text),
            )["passed"]
            is False
        )

    language = spec.model_copy(update={"reference": "Chinese"})
    assert (
        evaluate(
            [language],
            EvaluationContext(case_dir=tmp_path, text="Chinese and English"),
        )["passed"]
        is True
    )
    assert (
        evaluate(
            [language],
            EvaluationContext(
                case_dir=tmp_path, text="Only English; Chinese is not visible"
            ),
        )["passed"]
        is False
    )


def test_classification_requires_an_exact_configured_answer(tmp_path):
    spec = EvaluatorSpec.model_validate(
        {
            "id": "location",
            "kind": "direct_score",
            "metric": "classification",
            "reference": "beach",
            "acceptable_answers": ["on a beach", "seaside"],
            "blocking": True,
            "tolerance": {"absolute_floor": 1.0},
        }
    )
    for text in ("beach", "Beach.", "The answer is seaside"):
        assert (
            evaluate(
                [spec],
                EvaluationContext(case_dir=tmp_path, text=text),
            )["passed"]
            is True
        )
    for text in (
        "park rather than a beach",
        "cannot see a beach",
        "rural answer is wrong",
        "Anything except beach",
        "beach\nActually no, it is a park.",
        "Candidates:\nbeach\npark\nI cannot determine.",
    ):
        assert (
            evaluate(
                [spec],
                EvaluationContext(case_dir=tmp_path, text=text),
            )["passed"]
            is False
        )


def test_empty_pytest_file_is_reported_without_a_false_failure(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    test_file = root / "test_support.py"
    test_file.write_text("VALUE = 1\n", encoding="utf-8")
    artifact_root = tmp_path / "artifacts"
    environment = os.environ.copy()
    collected = _collect_file(
        root,
        test_file.name,
        os.environ.get("OMNI_CI_PYTHON", "/usr/local/bin/python3"),
        environment,
        artifact_root,
        30,
    )
    executed = _run_file(
        root,
        test_file.name,
        os.environ.get("OMNI_CI_PYTHON", "/usr/local/bin/python3"),
        environment,
        artifact_root,
        30,
    )
    assert collected["returncode"] == executed["returncode"] == 5
    assert collected["passed"] is executed["passed"] is True
    assert collected["empty_test_file"] is executed["empty_test_file"] is True
    assert (artifact_root / executed["junit"]).is_file()


def test_timed_out_pytest_writes_failure_junit_and_can_be_reported(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    test_file = root / "test_hangs.py"
    test_file.write_text(
        "import time\n\ndef test_hangs():\n    time.sleep(30)\n",
        encoding="utf-8",
    )
    artifact_root = tmp_path / "artifacts"
    executed = _run_file(
        root,
        test_file.name,
        os.environ.get("OMNI_CI_PYTHON", "/usr/local/bin/python3"),
        os.environ.copy(),
        artifact_root,
        0.1,
    )

    assert executed["returncode"] == 124
    assert executed["timed_out"] is True
    assert executed["passed"] is False
    assert executed["junit_synthesized"] is True
    assert executed["tests"] == executed["errors"] == 1
    assert (artifact_root / executed["junit"]).is_file()


def test_static_snapshot_keeps_outer_uncommitted_files_and_excludes_nested_repos(
    tmp_path,
):
    git_environment = os.environ.copy()
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
        git_environment.pop(name, None)
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, env=git_environment, check=True)
    (root / "tracked.py").write_text("TRACKED = True\n", encoding="utf-8")
    subprocess.run(
        ["git", "add", "tracked.py"], cwd=root, env=git_environment, check=True
    )

    uncommitted_ci = root / "omni_flow/ci/current_static_change.py"
    uncommitted_ci.parent.mkdir(parents=True)
    uncommitted_ci.write_text("UNCOMMITTED = True\n", encoding="utf-8")

    nested = root / "ci_branch"
    nested.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=nested, env=git_environment, check=True)
    (nested / "test_pollution.py").write_text(
        "raise AssertionError\n", encoding="utf-8"
    )

    runtime_artifact = root / "artifacts/run/test_pollution.py"
    runtime_artifact.parent.mkdir(parents=True)
    runtime_artifact.write_text("raise AssertionError\n", encoding="utf-8")
    runtime_run = root / "benchmarks/runs/local/logs/test_pollution.py"
    runtime_run.parent.mkdir(parents=True)
    runtime_run.write_text("raise AssertionError\n", encoding="utf-8")

    source_files = repository_regular_files(root)
    assert "tracked.py" in source_files
    assert "omni_flow/ci/current_static_change.py" in source_files
    assert all(not path.startswith("ci_branch/") for path in source_files)
    assert all(not path.startswith("artifacts/") for path in source_files)
    assert all("/runs/" not in f"/{path}/" for path in source_files)

    source_git_config = root / ".git/config"
    source_git_config_before = source_git_config.read_bytes()
    with _snapshot_worktree(root, "snapshot/unit", source_files) as snapshot:
        snapshot_path = snapshot
        assert (snapshot / "tracked.py").is_file()
        # Cloning with --no-checkout must not erase the source index: audits
        # use ls-files, while untracked candidate files remain untracked.
        assert subprocess.check_output(
            ["git", "ls-files", "-z"], cwd=snapshot, env=git_environment
        ) == b"tracked.py\0"
        assert subprocess.check_output(
            ["git", "show", ":tracked.py"], cwd=snapshot, env=git_environment
        ) == b"TRACKED = True\n"
        assert (snapshot / "omni_flow/ci/current_static_change.py").is_file()
        assert not (snapshot / "ci_branch").exists()
        assert not (snapshot / "artifacts").exists()
        assert not (snapshot / "benchmarks/runs").exists()

        # Reproduce the static child environment: repository discovery starts
        # from the disposable cwd, while a test may still initialize its own
        # independent temporary repository.  Neither operation may mutate the
        # source repository metadata.
        inherited_git_environment = _clean_test_git_environment()
        inherited_git_environment.update(
            {
                "GIT_CEILING_DIRECTORIES": str(snapshot.parent),
                "OMNI_CI_REPO_ROOT": str(snapshot),
            }
        )
        unrelated_cwd = tmp_path / "test-owned-repository"
        unrelated_cwd.mkdir()
        subprocess.run(
            ["git", "init", "-q"],
            cwd=unrelated_cwd,
            env=inherited_git_environment,
            check=True,
        )
        assert (unrelated_cwd / ".git/config").is_file()
        assert (snapshot / ".git/config").read_bytes() != b""
        assert source_git_config.read_bytes() == source_git_config_before
    assert not snapshot_path.exists()
    assert source_git_config.read_bytes() == source_git_config_before


def test_static_snapshot_copies_registered_submodule_but_not_its_tests(
    tmp_path,
):
    environment = _clean_test_git_environment()
    submodule_source = tmp_path / "submodule-source"
    submodule_source.mkdir()
    subprocess.run(
        ["git", "init", "-q"], cwd=submodule_source, env=environment, check=True
    )
    package = submodule_source / "python/sglang"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("PINNED = True\n", encoding="utf-8")
    (submodule_source / "test_vendor.py").write_text(
        "raise AssertionError('vendor tests are not project tests')\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["git", "add", "."], cwd=submodule_source, env=environment, check=True
    )
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=CI",
            "-c",
            "user.email=ci@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ],
        cwd=submodule_source,
        env=environment,
        check=True,
    )

    root = tmp_path / "repo-with-submodule"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, env=environment, check=True)
    (root / "test_project.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    subprocess.run(
        ["git", "add", "test_project.py"], cwd=root, env=environment, check=True
    )
    subprocess.run(
        [
            "git",
            "-c",
            "protocol.file.allow=always",
            "submodule",
            "add",
            "-q",
            str(submodule_source),
            "sglang",
        ],
        cwd=root,
        env=environment,
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=CI",
            "-c",
            "user.email=ci@example.invalid",
            "commit",
            "-qam",
            "outer fixture",
        ],
        cwd=root,
        env=environment,
        check=True,
    )
    uncommitted = root / "sglang/python/sglang/current_patch.py"
    uncommitted.write_text("PATCHED = True\n", encoding="utf-8")

    outer = repository_regular_files(root)
    registered = repository_submodule_files(root)
    submodule_status = repository_submodule_status(root)
    assert "test_project.py" in outer
    assert len(submodule_status) == 1
    assert submodule_status[0]["path"] == "sglang"
    assert submodule_status[0]["initialized"] is True
    assert submodule_status[0]["matches_gitlink"] is True
    assert submodule_status[0]["actual_sha"] == submodule_status[0]["expected_sha"]
    assert "sglang/python/sglang/__init__.py" in registered
    assert "sglang/python/sglang/current_patch.py" in registered
    assert "sglang/test_vendor.py" in registered
    assert "sglang/test_vendor.py" in repository_source_files(root)
    assert "sglang/test_vendor.py" not in tracked_test_files(root)

    with _snapshot_worktree(root, "submodule/unit", outer, registered) as snapshot:
        assert (snapshot / "sglang/python/sglang/__init__.py").is_file()
        assert (snapshot / "sglang/python/sglang/current_patch.py").is_file()
        assert not (snapshot / "sglang/.git").exists()

    # Neither an independently advanced checkout nor staging that new pointer
    # may redefine the reproducible gitlink committed by the outer HEAD.
    submodule_worktree = root / "sglang"
    (submodule_worktree / "next.py").write_text("NEXT = True\n", encoding="utf-8")
    subprocess.run(
        ["git", "add", "next.py"], cwd=submodule_worktree, env=environment, check=True
    )
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=CI",
            "-c",
            "user.email=ci@example.invalid",
            "commit",
            "-qm",
            "advance submodule",
        ],
        cwd=submodule_worktree,
        env=environment,
        check=True,
    )
    advanced = repository_submodule_status(root)[0]
    assert advanced["actual_matches_head"] is False
    assert advanced["matches_gitlink"] is False
    subprocess.run(["git", "add", "sglang"], cwd=root, env=environment, check=True)
    staged = repository_submodule_status(root)[0]
    assert staged["index_sha"] == staged["actual_sha"]
    assert staged["index_matches_head"] is False
    assert staged["matches_gitlink"] is False
    (root / ".gitmodules").unlink()
    without_worktree_manifest = repository_submodule_status(root)
    assert [item["path"] for item in without_worktree_manifest] == ["sglang"]
    assert without_worktree_manifest[0]["matches_gitlink"] is False


def test_static_uninitialized_submodule_failure_has_a_report(tmp_path, monkeypatch):
    environment = _clean_test_git_environment()
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, env=environment, check=True)
    (root / "test_ok.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    subprocess.run(["git", "add", "test_ok.py"], cwd=root, env=environment, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=CI",
            "-c",
            "user.email=ci@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ],
        cwd=root,
        env=environment,
        check=True,
    )
    monkeypatch.setattr(
        static_module,
        "repository_submodule_files",
        lambda root: (_ for _ in ()).throw(
            RuntimeError("registered submodule is not initialized: sglang")
        ),
    )
    artifact_root = tmp_path / "artifacts"
    assert (
        static_module.main(
            [
                "--root",
                str(root),
                "--artifact-root",
                str(artifact_root),
                "--run-id",
                "missing-submodule",
            ]
        )
        == 1
    )
    summary = json.loads((artifact_root / "missing-submodule/summary.json").read_text())
    assert summary["verdict"] == "failed"
    assert "registered submodule is not initialized" in summary["failure"]
    assert (artifact_root / "missing-submodule/junit.xml").is_file()


def test_static_shm_root_defaults_to_tmp_and_allows_configuration(
    tmp_path,
    monkeypatch,
):
    monkeypatch.delenv("OMNI_CI_SHM_ROOT", raising=False)
    assert _shm_parent(None) == Path(tempfile.gettempdir()).resolve()

    environment_root = tmp_path / "environment-shm"
    monkeypatch.setenv("OMNI_CI_SHM_ROOT", str(environment_root))
    assert _shm_parent(None) == environment_root.resolve()

    explicit_root = tmp_path / "explicit-shm"
    assert _shm_parent(str(explicit_root)) == explicit_root.resolve()


def test_required_ci_inventory_templates_are_snapshot_sources():
    expected = {
        "omni_flow/ci/inventory.example.json",
        "omni_flow/ci/resources.local.json",
        "omni_flow/examples/deepseek_v2_llm_only/ci/resources/remote_pd.json",
    }
    sources = set(repository_regular_files(ROOT))
    assert expected <= sources
    config = yaml.safe_load((ROOT / "omni_flow/ci/pipeline.yaml").read_text())
    assert config["resource_inventory"] in expected
    assert (ROOT / config["resource_inventory"]).is_file()


def test_distributed_missing_inventory_fails_with_reports(tmp_path):
    context = RunContext("run", tmp_path, "model", "pd", "quality")
    summary = SuiteRunner(_manifest(), context).run("quality", suite_ids=["quality-pd"])
    assert summary["verdict"] == "failed"
    assert "requires explicit inventory" in summary["suites"][0]["failure"]
    assert (tmp_path / "run/summary.json").is_file()
    assert (tmp_path / "run/junit.xml").is_file()


def test_local_executor_injects_allocated_device_ids(tmp_path):
    node = NodeBinding(
        "gpu",
        "127.0.0.1",
        str(tmp_path),
        {"accelerator_type": "gpu", "device_ids": "3,5", "machine_id": "host"},
        "local",
    )
    result = LocalExecutor().run(
        'printf \'%s|%s|%s\' "$CUDA_VISIBLE_DEVICES" "$OMNI_CI_DEVICE_IDS" '
        '"$OMNI_FLOW_SKIP_STALE_CLEANUP"',
        node=node,
    )
    assert result.succeeded
    assert result.stdout == "3,5|3,5|1"


def test_local_runtime_identity_is_added_to_baseline_binding(tmp_path, monkeypatch):
    manifest = _manifest()
    context = RunContext("identity", tmp_path, manifest.name, "single", "quality")
    runner = SuiteRunner(manifest, context)
    monkeypatch.setattr(
        runner_module,
        "_local_accelerator_runtime_identity",
        lambda: {
            "platform": "gpu",
            "accelerator_model": "H20",
            "driver_version": "550.127.08",
            "cuda_version": "12.4",
        },
    )
    suite = build_execution_plan(
        manifest, "quality", variant="single", suite_ids=["quality-single"]
    ).suites[0]
    suite.deployment.nodes[0].resources = ResourceRequirement(
        accelerator_type="gpu", accelerator_count=1
    )
    binding = runner._inventory_for(suite)["service"]
    assert binding.attributes["accelerator_model"] == "H20"
    assert binding.attributes["driver_version"] == "550.127.08"
    assert binding.attributes["cuda_version"] == "12.4"


def test_owned_background_process_is_terminated_and_logged(tmp_path):
    executor = LocalExecutor()
    node = NodeBinding("service", "127.0.0.1", str(tmp_path), transport="local")
    started = executor.run(
        "sleep 60",
        node=node,
        background=True,
        env={"OMNI_CI_RUN_ID": "owned-run", "OMNI_CI_ARTIFACT_DIR": str(tmp_path)},
    )
    ownership = json.loads(started.stdout)
    assert Path(ownership["log_path"]).is_file()
    stopped = executor.terminate_background(node=node, ownership=ownership)
    assert stopped.succeeded
    assert not Path(f"/proc/{ownership['pid']}").exists()


def test_background_start_cannot_pass_via_an_unrelated_ready_service(tmp_path):
    manifest = Manifest.model_validate(
        {
            "name": "ownership-model",
            "runtime": {"accelerator_cleanup": False},
            "deployments": {
                "local": {
                    "nodes": [
                        {
                            "id": "service",
                            "start": "exit 7",
                            "ready": "true",
                            "background": True,
                        }
                    ]
                }
            },
            "suites": [
                {
                    "id": "smoke",
                    "trigger": "pr",
                    "level": "smoke",
                    "deployment": "local",
                    "runs": [{"id": "request", "command": "true"}],
                }
            ],
        }
    )
    context = RunContext("ownership", tmp_path, manifest.name, "local", "smoke")
    summary = SuiteRunner(manifest, context).run("smoke")
    assert summary["verdict"] == "failed"
    assert "exited or lost run ownership" in summary["suites"][0]["failure"]


def test_deployment_stop_failure_is_blocking(tmp_path):
    manifest = Manifest.model_validate(
        {
            "name": "cleanup-model",
            "runtime": {"accelerator_cleanup": False},
            "deployments": {
                "local": {
                    "nodes": [
                        {
                            # Keep the owned fixture alive even on a heavily loaded shared
                            # runner; the lifecycle must terminate it after the intentional
                            # stop failure instead of letting it expire before readiness.
                            "id": "service",
                            "start": "sleep 300",
                            "ready": "true",
                            "stop": "false",
                            "background": True,
                        }
                    ]
                }
            },
            "suites": [
                {
                    "id": "smoke",
                    "trigger": "pr",
                    "level": "smoke",
                    "deployment": "local",
                    "runs": [{"id": "request", "command": "true"}],
                }
            ],
        }
    )
    context = RunContext("cleanup", tmp_path, manifest.name, "local", "smoke")
    summary = SuiteRunner(manifest, context).run("smoke")
    assert summary["verdict"] == "failed"
    assert "deployment cleanup failed" in summary["suites"][0]["failure"]


def test_baseline_capture_is_immutable_and_promotable(tmp_path):
    dimensions = {"model": "m", "platform": "gpu", "topology": "single"}
    key = baseline_key(dimensions)
    store = BaselineStore(tmp_path)
    capture = store.capture(
        kind="performance",
        key=key,
        git_sha="a" * 40,
        metrics={"ttft_ms": {"p50": 1}},
        dimensions=dimensions,
        metadata={"driver": "1"},
    )
    assert capture.is_file()
    promoted = store.promote(kind="performance", key=key, git_sha="a" * 40)
    assert json.loads(promoted.read_text())["baseline_key"] == key
    active = json.loads((tmp_path / "index.json").read_text())["active"]
    assert active == [
        {
            "git_sha": "a" * 40,
            "key": key,
            "kind": "performance",
            "path": f"promoted/performance/{key}.json",
            "sha256": hashlib.sha256(promoted.read_bytes()).hexdigest(),
        }
    ]


def test_capture_mode_does_not_require_an_existing_promoted_baseline(tmp_path):
    manifest = Manifest.model_validate(
        {
            "name": "capture-model",
            "runtime": {"accelerator_cleanup": False, "model_revision": "fixture-r1"},
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "service", "start": "true"}],
                }
            },
            "coverage": {
                "tasks": [
                    {
                        "id": "load_baseline",
                        "support_status": "supported",
                        "input_signature": {
                            "modalities": ["text"],
                            "cardinality": {"text": {"minimum": 1, "maximum": 1}},
                            "transport": "raw",
                        },
                        "output_modalities": ["text"],
                        "output_cardinality": {"text": 1},
                        "tiers": {
                            "accuracy": {
                                "status": "not_applicable",
                                "reason": "fixture",
                            },
                            "functional": {
                                "status": "not_applicable",
                                "reason": "fixture",
                            },
                            "performance": {
                                "status": "covered",
                                "runs": ["performance/load"],
                                "evidence": "synthetic_workload",
                                "data_sources": ["reference:fixtures/capture-load"],
                            },
                        },
                    }
                ]
            },
            "suites": [
                {
                    "id": "performance",
                    "trigger": "nightly",
                    "level": "perf",
                    "deployment": "local",
                    "restart_policy": "never",
                    "runs": [
                        {
                            "id": "load",
                            "command": (
                                'mkdir -p "$OMNI_CI_OUTPUT_DIR"; '
                                'printf \'%s\' \'{"ttft_ms":{"count":10,"p50":10,'
                                '"p95":20,"p99":30},"warmup_success_count":1,'
                                '"warmup_failure_count":0,"measurement_policy":{'
                                '"warmup_excluded_from_samples":true}}\' '
                                '> "$OMNI_CI_OUTPUT_DIR/performance.json"'
                            ),
                            "case_type": "performance",
                            "input_modalities": ["text"],
                            "input_cardinality": {"text": 1},
                            "input_transport": "raw",
                            "output_modalities": ["text"],
                            "output_cardinality": {"text": 1},
                            "output_evidence_metrics": {"text": "ttft_ms"},
                            "performance": {
                                "blocking": True,
                                "missing_baseline": "fail",
                                "warmup": {"minimum_successes": 1},
                                "result_path": "${OMNI_CI_OUTPUT_DIR}/performance.json",
                                "field_map": {"ttft_ms": "ttft_ms"},
                            },
                        }
                    ],
                }
            ],
        }
    )
    context = RunContext(
        "capture", tmp_path / "artifacts", "capture-model", "local", "perf"
    )
    summary = SuiteRunner(
        manifest,
        context,
        baseline_root=tmp_path / "baselines",
        record_baselines=True,
        git_sha="b" * 40,
    ).run("perf")
    assert summary["verdict"] == "passed"
    regression = summary["suites"][0]["performance_regression"]
    assert regression["status"] == "captured"
    assert Path(regression["capture"]).is_file()


def _performance_capture_manifest(
    *,
    command: str = "true",
    restart_policy: str = "never",
    stop: str = "true",
    runtime_cleanup: str | None = None,
) -> Manifest:
    performance_command = (
        'mkdir -p "$OMNI_CI_OUTPUT_DIR"; '
        'printf \'%s\' \'{"request_duration_ms":{"count":1,"p50":10,'
        '"p95":10,"p99":10},"warmup_success_count":1,'
        '"warmup_failure_count":0,"measurement_policy":{'
        '"warmup_excluded_from_samples":true}}\' '
        '> "$OMNI_CI_OUTPUT_DIR/performance.json"; '
        f"{command}"
    )
    return Manifest.model_validate(
        {
            "name": "capture-gate-model",
            "runtime": {
                "accelerator_cleanup": False,
                "model_revision": "fixture-r1",
                "cleanup": runtime_cleanup,
            },
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "service", "start": "true", "stop": stop}],
                }
            },
            "coverage": {
                "tasks": [
                    {
                        "id": "capture_gate_load",
                        "support_status": "supported",
                        "input_signature": {
                            "modalities": ["text"],
                            "cardinality": {"text": {"minimum": 1, "maximum": 1}},
                            "transport": "raw",
                        },
                        "output_modalities": ["text"],
                        "output_cardinality": {"text": 1},
                        "tiers": {
                            "accuracy": {
                                "status": "not_applicable",
                                "reason": "fixture",
                            },
                            "functional": {
                                "status": "not_applicable",
                                "reason": "fixture",
                            },
                            "performance": {
                                "status": "covered",
                                "runs": ["performance/load"],
                                "evidence": "synthetic_workload",
                                "data_sources": [
                                    "reference:fixtures/capture-gate-load"
                                ],
                            },
                        },
                    }
                ]
            },
            "suites": [
                {
                    "id": "performance",
                    "trigger": "nightly",
                    "level": "perf",
                    "deployment": "local",
                    "restart_policy": restart_policy,
                    "runs": [
                        {
                            "id": "load",
                            "command": performance_command,
                            "case_type": "performance",
                            "input_modalities": ["text"],
                            "input_cardinality": {"text": 1},
                            "input_transport": "raw",
                            "output_modalities": ["text"],
                            "output_cardinality": {"text": 1},
                            "output_evidence_metrics": {"text": "request_duration_ms"},
                            "performance": {
                                "blocking": True,
                                "missing_baseline": "record",
                                "warmup": {"minimum_successes": 1},
                                "field_map": {
                                    "request_duration_ms": "request_duration_ms",
                                },
                            },
                        }
                    ],
                }
            ],
        }
    )


def _run_capture(tmp_path, manifest: Manifest, run_id: str = "capture-gate") -> dict:
    return SuiteRunner(
        manifest,
        RunContext(run_id, tmp_path / "artifacts", manifest.name, "local", "perf"),
        baseline_root=tmp_path / "baselines",
        record_baselines=True,
        git_sha="c" * 40,
    ).run("perf")


def _captured_candidates(tmp_path) -> list[Path]:
    return list((tmp_path / "artifacts").glob("*/baseline-audit/captures/**/*.json"))


def test_failed_run_never_creates_a_baseline_capture(tmp_path):
    summary = _run_capture(
        tmp_path, _performance_capture_manifest(command="exit 7"), "failed-run"
    )
    assert summary["verdict"] == "failed"
    regression = summary["suites"][0]["performance_regression"]
    assert regression["status"] == "capture_skipped"
    assert regression["capture"] is None
    assert _captured_candidates(tmp_path) == []


def test_deployment_cleanup_failure_never_creates_a_baseline_capture(tmp_path):
    summary = _run_capture(
        tmp_path,
        _performance_capture_manifest(restart_policy="once", stop="false"),
        "failed-lifecycle-cleanup",
    )
    assert summary["verdict"] == "failed"
    assert "deployment cleanup failed" in summary["suites"][0]["failure"]
    assert summary["suites"][0]["performance_regression"]["status"] == (
        "capture_skipped"
    )
    assert _captured_candidates(tmp_path) == []


def test_runtime_cleanup_failure_never_creates_a_baseline_capture(tmp_path):
    summary = _run_capture(
        tmp_path,
        _performance_capture_manifest(restart_policy="once", runtime_cleanup="false"),
        "failed-runtime-cleanup",
    )
    assert summary["verdict"] == "failed"
    assert summary["cleanup"]["passed"] is False
    assert summary["suites"][0]["performance_regression"]["status"] == (
        "capture_skipped"
    )
    assert _captured_candidates(tmp_path) == []


def test_failed_accuracy_run_never_creates_a_baseline_capture(tmp_path):
    manifest = Manifest.model_validate(
        {
            "name": "accuracy-capture-gate",
            "runtime": {"accelerator_cleanup": False, "model_revision": "fixture-r1"},
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "service", "start": "true"}],
                }
            },
            "coverage": {
                "tasks": [
                    {
                        "id": "answer_accuracy",
                        "support_status": "supported",
                        "input_signature": {
                            "modalities": ["text"],
                            "cardinality": {"text": {"minimum": 1, "maximum": 1}},
                            "transport": "raw",
                        },
                        "output_modalities": ["text"],
                        "output_cardinality": {"text": 1},
                        "tiers": {
                            "accuracy": {
                                "status": "covered",
                                "runs": ["accuracy/wrong"],
                                "evidence": "reference_parity",
                                "data_sources": ["reference:fixtures/expected-answer"],
                            },
                            "functional": {
                                "status": "not_applicable",
                                "reason": "fixture",
                            },
                            "performance": {
                                "status": "not_applicable",
                                "reason": "fixture",
                            },
                        },
                    }
                ]
            },
            "suites": [
                {
                    "id": "accuracy",
                    "trigger": "merge",
                    "level": "perf",
                    "deployment": "local",
                    "restart_policy": "never",
                    "runs": [
                        {
                            "id": "wrong",
                            "command": "printf wrong",
                            "case_type": "accuracy",
                            "input_modalities": ["text"],
                            "input_cardinality": {"text": 1},
                            "input_transport": "raw",
                            "output_modalities": ["text"],
                            "output_cardinality": {"text": 1},
                            "assertions": {
                                "evaluators": [
                                    {
                                        "id": "answer",
                                        "kind": "direct_score",
                                        "metric": "contains",
                                        "reference": "expected",
                                        "blocking": True,
                                        "tolerance": {"absolute_floor": 1.0},
                                    }
                                ]
                            },
                        }
                    ],
                }
            ],
        }
    )
    summary = _run_capture(tmp_path, manifest, "failed-accuracy")
    assert summary["verdict"] == "failed"
    accuracy = summary["suites"][0]["accuracy_regression"]
    assert accuracy["status"] == "capture_skipped"
    assert accuracy["capture"] is None
    assert _captured_candidates(tmp_path) == []


def test_no_performance_spec_never_captures_performance(tmp_path):
    manifest = Manifest.model_validate(
        {
            "name": "accuracy-only-capture",
            "runtime": {"accelerator_cleanup": False, "model_revision": "fixture-r1"},
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "service", "start": "true"}],
                }
            },
            "coverage": {
                "tasks": [
                    {
                        "id": "answer_accuracy",
                        "support_status": "supported",
                        "input_signature": {
                            "modalities": ["text"],
                            "cardinality": {"text": {"minimum": 1, "maximum": 1}},
                            "transport": "raw",
                        },
                        "output_modalities": ["text"],
                        "output_cardinality": {"text": 1},
                        "tiers": {
                            "accuracy": {
                                "status": "covered",
                                "runs": ["accuracy/right"],
                                "evidence": "reference_parity",
                                "data_sources": ["reference:fixtures/expected-answer"],
                            },
                            "functional": {
                                "status": "not_applicable",
                                "reason": "fixture",
                            },
                            "performance": {
                                "status": "not_applicable",
                                "reason": "fixture",
                            },
                        },
                    }
                ]
            },
            "suites": [
                {
                    "id": "accuracy",
                    "trigger": "merge",
                    "level": "perf",
                    "deployment": "local",
                    "restart_policy": "never",
                    "runs": [
                        {
                            "id": "right",
                            "command": "printf expected",
                            "case_type": "accuracy",
                            "input_modalities": ["text"],
                            "input_cardinality": {"text": 1},
                            "input_transport": "raw",
                            "output_modalities": ["text"],
                            "output_cardinality": {"text": 1},
                            "assertions": {
                                "evaluators": [
                                    {
                                        "id": "answer",
                                        "kind": "direct_score",
                                        "metric": "contains",
                                        "reference": "expected",
                                        "blocking": True,
                                        "tolerance": {"absolute_floor": 1.0},
                                    }
                                ]
                            },
                        }
                    ],
                }
            ],
        }
    )
    summary = _run_capture(tmp_path, manifest, "accuracy-only")
    suite = summary["suites"][0]
    assert summary["verdict"] == "passed"
    assert suite["performance_regression"] is None
    assert suite["accuracy_regression"]["status"] == "captured"
    captures = _captured_candidates(tmp_path)
    assert not any("/performance/" in path.as_posix() for path in captures)
    assert len([path for path in captures if "/accuracy/" in path.as_posix()]) == 1


@pytest.mark.parametrize("strategy", ["local", "distributed"])
def test_redis_reset_stops_owned_local_workers_before_flush(tmp_path, monkeypatch, strategy):
    from types import SimpleNamespace

    manifest = _manifest()
    manifest.runtime.accelerator_cleanup = True
    context = RunContext("reset-owned", tmp_path, manifest.name, "local", "smoke")
    runner = SuiteRunner(manifest, context)
    calls = []

    def cleanup(patterns, **kwargs):
        calls.append(("cleanup", kwargs))
        return {"matched_processes": [{"pid": 123}]}

    def reset(*, boundary):
        calls.append(("flush", boundary))
        return {"boundary": boundary}

    monkeypatch.setattr(runner_module, "cleanup_runtime", cleanup)
    runner._managed_redis = SimpleNamespace(reset_database=reset)
    previous = SimpleNamespace(deployment=SimpleNamespace(strategy=strategy))
    report = runner._reset_managed_redis(previous, boundary="perf->exact")
    assert calls[-1] == ("flush", "perf->exact")
    assert report == {"boundary": "perf->exact"}
    cleanup_path = runner.store.run_root / "managed_redis/worker_cleanup_0.json"
    if strategy == "local":
        assert calls[0] == ("cleanup", {"run_id": "reset-owned", "cleanup_shm": False})
        assert json.loads(cleanup_path.read_text())["cleanup"]["matched_processes"]
    else:
        assert len(calls) == 1
        assert not cleanup_path.exists()


def test_per_run_start_failure_honors_fail_fast(tmp_path, monkeypatch):
    manifest = _manifest()
    suite = manifest.suites[0]
    suite.restart_policy = "per_run"
    suite.runs.append(suite.runs[0].model_copy(update={"id": "second"}))
    context = RunContext("start-fail-fast", tmp_path, manifest.name, "single", "quality")
    starts = []

    def fail_start(self):
        starts.append(True)
        raise RuntimeError("fixture startup failure")

    monkeypatch.setattr(runner_module.DeploymentLifecycle, "start", fail_start)
    summary = SuiteRunner(manifest, context).run("quality", suite_ids=["quality-single"], fail_fast=True)
    assert summary["verdict"] == "failed"
    assert len(starts) == 1, summary
    assert "fixture startup failure" in summary["suites"][0]["failure"]


@pytest.mark.parametrize(
    "wrong_marker,empty_reads,empty_after_success",
    [(False, 1, False), (False, 30, False), (True, 1, False), (False, 0, True)],
)
def test_readiness_retries_transient_proc_environment_but_rejects_wrong_owner(
    tmp_path, wrong_marker, empty_reads, empty_after_success
):
    from types import SimpleNamespace
    import shutil
    import threading
    from omni_flow.ci.executor import CommandResult
    from omni_flow.ci.lifecycle import DeploymentLifecycle

    # Simulate empty procfs reads during exec without relying on a race,
    # including a successful read followed by an empty second read.
    probe_dir = tmp_path / "bin"
    probe_dir.mkdir()
    counter = tmp_path / "first-read"
    grep = probe_dir / "grep"
    grep.write_text(
        '#!/bin/sh\n'
        'n=0; if [ -e "$PROBE_ONCE" ]; then read n < "$PROBE_ONCE"; fi\n'
        'echo "$((n+1))" > "$PROBE_ONCE"\n'
        f'if [ "$n" -lt {empty_reads} ]; then exit 1; fi\n'
        f'if [ {int(empty_after_success)} -eq 1 ] && [ "$n" -eq 1 ]; then exit 1; fi\n'
        f'exec {shutil.which("grep")} "$@"\n'
    )
    grep.chmod(0o755)
    child = subprocess.Popen(["sleep", "30"], env={**os.environ, "OMNI_CI_RUN_ID": "owned-probe"})

    class ProbeExecutor:
        def run(self, command, *, node, timeout_s):
            result = subprocess.run(
                ["/bin/bash", "-c", command], capture_output=True, text=True,
                timeout=timeout_s,
                env={**os.environ, "PATH": str(probe_dir)+os.pathsep+os.environ["PATH"],
                     "PROBE_ONCE": str(counter)},
            )
            return CommandResult(command, node.id, result.returncode, 0, 0,
                                 result.stdout, result.stderr)

    lifecycle = object.__new__(DeploymentLifecycle)
    lifecycle.state = SimpleNamespace(background_processes={"service": {
        "pid": child.pid, "run_id": "wrong-probe" if wrong_marker else "owned-probe"
    }}, results=[])
    lifecycle.inventory = {"service": NodeBinding("service", "localhost", str(tmp_path))}
    lifecycle.executor = ProbeExecutor()
    lifecycle._state_lock = threading.Lock()
    lifecycle._persist = lambda: None
    lifecycle._background_log_tails = lambda nodes: {}
    try:
        if wrong_marker:
            with pytest.raises(RuntimeError, match="lost run ownership"):
                lifecycle._require_background_alive((SimpleNamespace(id="service"),))
        else:
            lifecycle._require_background_alive((SimpleNamespace(id="service"),))
        assert counter.exists()
        if wrong_marker:
            assert int(counter.read_text()) == empty_reads + 1
        assert child.poll() is None
    finally:
        child.terminate()
        child.wait(timeout=5)


def test_strict_exact_accepts_long_inline_reference_without_path_probe_failure(tmp_path):
    reference = "这是一段很长的参考答案。" * 100
    spec = EvaluatorSpec.model_validate({
        "id": "long_inline", "kind": "direct_score", "metric": "strict_exact",
        "reference": reference, "blocking": True,
        "tolerance": {"absolute_floor": 1.0},
    })
    matched = evaluate([spec], EvaluationContext(case_dir=tmp_path, text=reference))
    assert matched["passed"] is True
    changed = evaluate([spec], EvaluationContext(case_dir=tmp_path, text=reference + "不同"))
    assert changed["passed"] is False
    assert changed["evaluations"][0]["score"] == 0.0
