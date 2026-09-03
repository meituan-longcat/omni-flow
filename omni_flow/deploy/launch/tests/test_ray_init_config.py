from contextlib import nullcontext
import importlib

import pytest
from click.core import ParameterSource

from omni_flow.deploy.launch.config import (
    DEFAULT_LOCAL_RAY_OBJECT_STORE_MEMORY_BYTES,
    RayConfig,
)
from omni_flow.deploy.launch.cli import _ray_start_kwargs

launch = importlib.import_module("omni_flow.deploy.launch.launch")


class _FakeRay:
    def __init__(self):
        self.calls = []

    def is_initialized(self):
        return False

    def init(self, **kwargs):
        self.calls.append(kwargs)


def _install_fake_ray(monkeypatch):
    fake = _FakeRay()
    monkeypatch.setattr(launch, "ray", fake)
    monkeypatch.setattr(launch, "ray_env_guard", nullcontext)
    return fake


def test_ray_config_rejects_too_small_object_store():
    with pytest.raises(ValueError, match="object_store_memory_bytes"):
        RayConfig(object_store_memory_bytes=1024)


def test_local_ray_uses_bounded_platform_default(monkeypatch):
    assert (
        RayConfig().object_store_memory_bytes
        == DEFAULT_LOCAL_RAY_OBJECT_STORE_MEMORY_BYTES
    )
    fake = _install_fake_ray(monkeypatch)

    launch.initialize_ray({}, address_override="local")

    assert fake.calls == [
        {
            "address": "local",
            "ignore_reinit_error": True,
            "object_store_memory": DEFAULT_LOCAL_RAY_OBJECT_STORE_MEMORY_BYTES,
        }
    ]


def test_initialize_local_address_applies_object_store_limit(monkeypatch):
    fake = _install_fake_ray(monkeypatch)

    launch.initialize_ray(
        {
            "local_num_cpus": 4,
            "object_store_memory_bytes": 2 * 1024**3,
        },
        address_override="local",
    )

    assert fake.calls == [
        {
            "address": "local",
            "ignore_reinit_error": True,
            "num_cpus": 4,
            "object_store_memory": 2 * 1024**3,
        }
    ]


def test_initialize_remote_address_does_not_override_object_store(monkeypatch):
    fake = _install_fake_ray(monkeypatch)

    launch.initialize_ray(
        {"object_store_memory_bytes": 2 * 1024**3},
        address_override="ray://10.0.0.2:10001",
    )

    assert fake.calls == [
        {
            "address": "ray://10.0.0.2:10001",
            "ignore_reinit_error": True,
        }
    ]


class _ParameterSourceContext:
    def __init__(self, source):
        self.source = source

    def get_parameter_source(self, name):
        assert name == "object_store_memory"
        return self.source


def test_ray_start_cli_applies_bounded_default_and_preserves_override():
    defaults = _ray_start_kwargs(
        _ParameterSourceContext(ParameterSource.DEFAULT),
        {"head": True, "object_store_memory": None},
    )
    assert defaults["head"] is True
    assert (
        defaults["object_store_memory"]
        == DEFAULT_LOCAL_RAY_OBJECT_STORE_MEMORY_BYTES
    )

    explicit = _ray_start_kwargs(
        _ParameterSourceContext(ParameterSource.COMMANDLINE),
        {"head": True, "object_store_memory": 3 * 1024**3},
    )
    assert explicit["object_store_memory"] == 3 * 1024**3
