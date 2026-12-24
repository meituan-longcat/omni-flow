"""Compatibility exceptions never suppress other resolver or runtime failures."""
import importlib.util
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("dependency_gate", ROOT / "docker/check_dependencies.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

AUDIO = "descript-audiotools 0.7.2 has requirement protobuf<3.20,>=3.9.2, but you have protobuf 6.33.6."
QWEN = "qwen-tts 0.1.1 has requirement transformers==4.57.3, but you have transformers 5.6.0."
DECORD = "decord 0.6.0 is not supported on this platform"


@pytest.mark.parametrize("line", [
    AUDIO.replace("0.7.2", "0.7.3"),
    AUDIO.replace("6.33.6", "7.0.0"),
    QWEN.replace("5.6.0", "4.56.0"),
    QWEN.replace("5.6.0", "6.0.0"),
    DECORD.replace("0.6.0", "0.6.1"),
    "decord 0.6.0 requires numpy, which is not installed.",
    "qwen-tts 0.1.1 requires accelerate, which is not installed.",
    "sglang 0.5.10 has requirement transformers==5.3.0, but you have transformers 5.6.0.",
])
def test_other_versions_and_dependencies_are_not_exempt(line):
    assert gate.compatibility_exception(line) is None


def run_gate(monkeypatch, output, *, probe_exit=0, stderr=""):
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        if argv[-2:] == ["pip", "check"]:
            return subprocess.CompletedProcess(argv, 1, output, stderr)
        return subprocess.CompletedProcess(argv, probe_exit)

    monkeypatch.setattr(gate.subprocess, "run", fake_run)
    monkeypatch.setattr(gate.sys, "argv", ["check_dependencies.py"])
    return gate.main(), calls


def test_both_exceptions_require_successful_runtime_probes(monkeypatch):
    code, calls = run_gate(monkeypatch, AUDIO + "\n" + QWEN + "\n")
    assert code == 0
    assert {call[-1] for call in calls[1:]} == {"descript-audiotools", "qwen-tts"}


def test_one_unrelated_failure_rejects_entire_check(monkeypatch):
    code, calls = run_gate(monkeypatch, AUDIO + "\nqwen-tts 0.1.1 requires accelerate, which is not installed.\n")
    assert code == 1
    assert len(calls) == 1


def test_failed_probe_is_fatal(monkeypatch):
    code, _ = run_gate(monkeypatch, QWEN, probe_exit=1)
    assert code == 1


def test_decord_platform_exception_requires_successful_probe(monkeypatch):
    code, calls = run_gate(monkeypatch, DECORD)
    assert code == 0
    assert calls[-1][-2:] == ["--probe", "decord"]
    code, _ = run_gate(monkeypatch, DECORD, probe_exit=1)
    assert code == 1


def test_pip_internal_error_is_not_ignored(monkeypatch):
    code, calls = run_gate(monkeypatch, AUDIO, stderr="ERROR: invalid package metadata\n")
    assert code == 1
    assert len(calls) == 1


def test_example_download_falls_back_without_combining_indexes(tmp_path):
    import json
    import os

    trace = tmp_path / "calls.jsonl"
    python = tmp_path / "fake-python"
    python.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "with open(os.environ['TRACE'], 'a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')\n"
        "sys.exit(1 if 'https://primary.invalid/simple' in sys.argv else 0)\n"
    )
    python.chmod(0o755)
    env = dict(os.environ, PYTHON=str(python), TRACE=str(trace),
               OMNI_FLOW_PYPI_INDEX_URL="https://primary.invalid/simple",
               OMNI_FLOW_PYPI_FALLBACK_INDEX_URL="https://fallback.invalid/simple")
    command = ["bash", str(ROOT / "docker/pip_install.sh"), "--no-deps", "qwen-tts==0.1.1"]
    result = subprocess.run(command, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in trace.read_text().splitlines()]
    assert len(calls) == 2
    assert calls[0][calls[0].index("-i") + 1] == "https://primary.invalid/simple"
    assert calls[1][calls[1].index("-i") + 1] == "https://fallback.invalid/simple"
    assert all("--no-deps" in call and "--extra-index-url" not in call for call in calls)
    trace.unlink()
    env["OMNI_FLOW_PYPI_FALLBACK_INDEX_URL"] = ""
    assert subprocess.run(command, env=env, capture_output=True).returncode != 0
    assert len(trace.read_text().splitlines()) == 1
