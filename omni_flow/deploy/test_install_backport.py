"""Static installer contracts: do not execute installers or download packages."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_install_keeps_master_runtime_and_configurable_network():
    source = (ROOT / "docker/install.sh").read_text()
    assert "OMNI_FLOW_HTTP_PROXY" in source
    assert "OMNI_FLOW_PYPI_FALLBACK_INDEX_URL" in source
    assert 'export http_proxy=http://' not in source
    assert "--extra-index-url" not in source
    # The v0.5.10.post1 base image owns its kernel/FlashInfer stack. The host
    # installer must not silently replace it with another forced runtime.
    assert "sglang-kernel==" not in source
    assert "flashinfer_python==" not in source
    assert "cache-dit==1.3.0" not in source
    assert "install_sox.sh" not in source


def test_install_helpers_are_owned_by_their_consumers():
    install = (ROOT / "docker/install.sh").read_text()
    assert (ROOT / "docker/install_redis.sh").is_file()
    assert 'docker/install_redis.sh' in install
    if 'docker/install_triton_server.sh' in install:
        assert (ROOT / "docker/install_triton_server.sh").is_file()

    qwen_tts = ROOT / "omni_flow/examples/qwen3_tts"
    assert (qwen_tts / "install_sox.sh").is_file()
    assert 'install_sox.sh' in (qwen_tts / "install.sh").read_text()
    assert not (ROOT / "docker/install_sox.sh").exists()
    assert not (ROOT / "omni_flow/deploy/install_redis.sh").exists()
    assert not (ROOT / "omni_flow/deploy/install_sox.sh").exists()


def test_cuda129_dockerfile_uses_sglang_v100():
    dockerfile = (ROOT / "docker/Dockerfile").read_text()
    assert "ARG SGLANG_VERSION=1.0.0" in dockerfile
    assert "sglang-kernel==0.4.11" in dockerfile
    assert "mooncake-transfer-engine==0.3.14" in dockerfile
    assert "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG" in dockerfile
    if "INSTALL_TOKENSPEED_ENV" in dockerfile:
        assert (ROOT / "docker/Dockerfile.tokenspeed").is_file()


def test_mooncake_version_matches_sglang_cuda_runtime():
    import re
    import pytest

    sglang_docker_path = ROOT / 'sglang/docker/Dockerfile'
    if not sglang_docker_path.is_file():
        pytest.skip('sglang submodule not initialized')
    sglang_docker = sglang_docker_path.read_text()
    pinned = re.search(r'^ARG MOONCAKE_VERSION=(\S+)$', sglang_docker, re.MULTILINE).group(1)
    assert f'mooncake-transfer-engine=={pinned}' in (ROOT / 'setup.py').read_text()
    assert f'mooncake-transfer-engine=={pinned}' in (ROOT / 'docker/install_mooncake.sh').read_text()
    install = (ROOT / 'docker/install.sh').read_text()
    assert install.index('bash "${_PROJ_ROOT}/docker/install_mooncake.sh"') < install.index('pip_install -e')
