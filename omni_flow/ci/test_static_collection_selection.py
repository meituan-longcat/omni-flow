"""Static file selection must preserve pytest's declared fixture boundaries."""
import subprocess
import sys

from omni_flow.ci.static import _test_files


def test_static_selection_matches_pytest_while_preserving_adapter_inputs(tmp_path):
    tests = tmp_path / "tests"
    fixtures = tests / "fixtures"
    fixtures.mkdir(parents=True)
    (tests / "conftest.py").write_text(
        'collect_ignore = ["fixtures"]\ncollect_ignore_glob = ["test_optional_*.py"]\n'
    )
    (fixtures / "test_historical.py").write_text('raise RuntimeError("historical input only")\n')
    (tests / "test_optional_old.py").write_text('raise RuntimeError("excluded optional input")\n')
    (tests / "test_adapter.py").write_text(
        'from pathlib import Path\n'
        'def test_native_adapter():\n'
        '    fixture = Path(__file__).parent / "fixtures/test_historical.py"\n'
        '    assert "historical input only" in fixture.read_text()\n'
    )
    files = sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*.py"))
    assert _test_files(files, root=tmp_path) == ["tests/test_adapter.py"]
    # The input remains in the source closure; only standalone test selection
    # changes. Exercise pytest itself, including the real adapter reading it.
    assert "tests/fixtures/test_historical.py" in files
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests"], cwd=tmp_path,
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout
