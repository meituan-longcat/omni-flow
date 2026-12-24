from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from omni_flow.ci import __main__ as cli
from omni_flow.ci import pipeline


ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "omni_flow/ci/run_ci.sh"


def test_record_baselines_without_root_fails_before_manifest_or_runner(
    monkeypatch, capsys
):
    load_manifest = Mock(side_effect=AssertionError("manifest must not be loaded"))
    suite_runner = Mock(side_effect=AssertionError("runner must not be constructed"))
    monkeypatch.setattr(cli, "load_manifest", load_manifest)
    monkeypatch.setattr(cli, "SuiteRunner", suite_runner)

    with pytest.raises(SystemExit) as exc_info:
        cli.main(
            [
                "--manifest",
                "does-not-need-to-exist.yaml",
                "--level",
                "perf",
                "--record-baselines",
            ]
        )

    assert exc_info.value.code == 2
    assert "--record-baselines requires --baseline-root" in capsys.readouterr().err
    load_manifest.assert_not_called()
    suite_runner.assert_not_called()


@pytest.mark.parametrize("command", ["examples", "tests"])
def test_package_entry_dispatches_pipeline_subcommands(monkeypatch, command):
    called = []
    monkeypatch.setattr(
        pipeline,
        "main",
        lambda argv: called.append(list(argv)) or 17,
    )

    assert cli.main([command, "--run-id", "dispatch-unit"]) == 17
    assert called == [[command, "--run-id", "dispatch-unit"]]


def test_pipeline_command_extraction_preserves_legacy_flags_entry():
    arguments = ["examples", "--resume", "run-1"]
    assert pipeline._extract_pipeline_command(arguments) == ("examples", True)
    assert arguments == ["--resume", "run-1"]

    legacy = ["--resume", "run-1"]
    assert pipeline._extract_pipeline_command(legacy) == ("pipeline", False)
    assert legacy == ["--resume", "run-1"]


@pytest.mark.parametrize("command", ["examples", "tests"])
def test_pipeline_help_does_not_acquire_a_run_lock(monkeypatch, command):
    monkeypatch.setattr(
        pipeline,
        "_acquire_pipeline_run_lock",
        Mock(side_effect=AssertionError("help must not acquire a run lock")),
    )

    with pytest.raises(SystemExit) as exc_info:
        pipeline.main([command, "--help"])

    assert exc_info.value.code == 0


def test_default_pipeline_run_ids_are_command_scoped_and_unique(monkeypatch):
    values = iter(("00112233", "44556677"))
    monkeypatch.setattr(pipeline.secrets, "token_hex", lambda _size: next(values))

    examples = pipeline._default_pipeline_run_id("examples")
    tests = pipeline._default_pipeline_run_id("tests")

    assert examples.startswith("examples-")
    assert tests.startswith("tests-")
    assert examples != tests


def test_ci_has_one_shell_launcher() -> None:
    launchers = sorted(path.name for path in (ROOT / "omni_flow/ci").glob("run*.sh"))
    assert launchers == ["run_ci.sh"]


def test_launcher_exposes_only_shared_flows() -> None:
    script = LAUNCHER.read_text(encoding="utf-8")
    assert "release)" in script
    assert "quick|release" not in script
    assert "examples|tests" in script
    for model_name in ("deepseek", "longcat", "qwen", "cosmos", "lance"):
        assert model_name not in script.casefold()


def test_unified_launcher_help_is_read_only() -> None:
    completed = subprocess.run(
        ["bash", str(LAUNCHER), "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "usage:" in completed.stdout.casefold()
    assert "quick" not in completed.stdout
    assert "release" in completed.stdout


def test_ci_package_init_defers_heavy_imports() -> None:
    probe = "\n".join(
        [
            "import sys",
            "import omni_flow.ci.heterogeneous_batch",
            "assert 'omni_flow.ci.manifest' not in sys.modules",
            "assert 'omni_flow.ci.evaluators' not in sys.modules",
            "assert 'numpy' not in sys.modules",
            "import omni_flow.ci as ci",
            "for name in ci.__all__:",
            "    assert getattr(ci, name) is not None",
        ]
    )
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
