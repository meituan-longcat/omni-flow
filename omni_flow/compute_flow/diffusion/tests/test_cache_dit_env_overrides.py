import pytest

from ..migration import MigrationWave, ModelMigrationSpec, PrefixStrategy
from ..runtime.migration_runtime import _extract_cache_acceleration


_SPEC = ModelMigrationSpec(
    "cache_override_test",
    MigrationWave.IMAGE_LLM_BACKBONE,
    ("t2i",),
    ("cond",),
    PrefixStrategy.EXTERNAL_COND,
    "backbone",
    "image",
    cache_dit=True,
)


def _params():
    return {
        "cache_acceleration": {
            "backend": "cache_dit",
            "max_bytes": 1024,
            "max_cached_states": 2,
            "cache_dit": {
                "profile": "dbcache",
                "threshold": 0.05,
                "max_continuous_skips": 1,
            },
        }
    }


def test_cache_dit_tuning_environment_overrides_are_generic(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_CACHE_DIT_THRESHOLD", "0.1")
    monkeypatch.setenv("OMNI_FLOW_CACHE_DIT_MAX_CONTINUOUS_SKIPS", "2")
    config = _extract_cache_acceleration(_params(), _SPEC)
    assert config.cache_dit.threshold == 0.1
    assert config.cache_dit.max_continuous_skips == 2


def test_cache_dit_tuning_override_requires_an_enabled_policy(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_CACHE_DIT_THRESHOLD", "0.1")
    with pytest.raises(ValueError, match="require an enabled"):
        _extract_cache_acceleration({}, _SPEC)
