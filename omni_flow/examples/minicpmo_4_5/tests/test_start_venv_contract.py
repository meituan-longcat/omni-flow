from pathlib import Path


EXAMPLE_ROOT = Path(__file__).resolve().parents[1]


def test_start_uses_current_python_environment():
    start = (EXAMPLE_ROOT / "start.sh").read_text(encoding="utf-8")
    manifest = (EXAMPLE_ROOT / "ci" / "ci.yaml").read_text(encoding="utf-8")

    assert "MINICPMO_CI_VENV_ROOT" not in start
    assert "MINICPMO_CI_VENV_ROOT" not in manifest
    assert 'export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"' in start


def test_start_has_no_commented_out_venv_shell():
    start = (EXAMPLE_ROOT / "start.sh").read_text(encoding="utf-8")

    assert '# VENV_DIR=' not in start
    assert '# if [[ -x "${VENV_DIR}/bin/python" ]]' not in start


def test_install_targets_ci_python_and_internal_index():
    install = (EXAMPLE_ROOT / "install.sh").read_text(encoding="utf-8")

    assert 'PYTHON_BIN="${OMNI_CI_PYTHON:-python3.12}"' in install
    assert "https://pypi.org/simple" in install
    assert "OMNI_FLOW_PYPI_TRUSTED_HOST" in install
    assert "--extra-index-url" not in install
    assert "pip_install_with_fallback" in install
    assert 'bash "${PROJECT_ROOT}/docker/pip_install.sh" "$@"' in install
    assert "OMNI_CI_PYPI_FALLBACK_INDEX_URL" in install
    assert "https://pypi.org/simple" in install
