"""Matching policy is explicit configuration, independent of resource names."""
import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location("matching_config_test_loader", Path(__file__).with_name("_loader.py"))
loader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loader)
config = loader.load_config_module()


def test_arbitrary_parameter_names_preserve_explicit_matching_policy():
    mm = config.MemoryManagerConfig(global_params_namespace="arbitrary", native_matching={
        "sync_interval_ms": 500,
        "parameters": {"custom/state": {"require_complete": True},
                       "custom/cache": {"remote_min_blocks": 7}},
    })
    policy = mm.model_dump()["native_matching"]
    assert "strict" not in policy
    assert policy["sync_interval_ms"] == 500
    assert policy["parameters"]["custom/state"] == {"require_complete": True, "remote_min_blocks": 0}
    assert policy["parameters"]["custom/cache"] == {"require_complete": False, "remote_min_blocks": 7}


@pytest.mark.parametrize("value", [
    {"sync_interval_ms": 9}, {"max_cached_pages": 0},
    {"max_pending_announcements": 0}, {"max_pending_announcements": 1048577},
    {"parameters": {"": {}}}, {"parameters": {"a": {"remote_min_blocks": 65537}}},
    {"parameters": {"a": {"requre_complete": True}}},
])
def test_invalid_matching_configuration_is_rejected(value):
    with pytest.raises(ValueError):
        config.MemoryManagerConfig(global_params_namespace="arbitrary", native_matching=value)


def test_pending_capacity_round_trip_preserves_independent_limits():
    policy = config.NativeMatchingConfig(max_cached_pages=65536, max_pending_announcements=262144)
    restored = config.NativeMatchingConfig.model_validate_json(policy.model_dump_json())
    assert restored.max_cached_pages == 65536
    assert restored.max_pending_announcements == 262144
    assert config.NativeMatchingConfig().max_pending_announcements is None


def test_prefix_cost_profile_presets_and_overrides_serialize_compactly():
    mm = config.MemoryManagerConfig(
        global_params_namespace="cost-profile",
        native_matching={
            "parameters": {
                "kv_cache": {
                    "prefix_cost": {
                        "profile": "auto",
                        "cut_alignment_pages": 4,
                        "remote_file": {"enabled": False},
                    }
                }
            }
        },
    )
    dumped = mm.model_dump()["native_matching"]["parameters"]["kv_cache"]
    assert dumped == {
        "require_complete": False,
        "remote_min_blocks": 0,
        "prefix_cost": {
            "profile": "auto",
            "cut_alignment_pages": 4,
            "remote_file": {"enabled": False},
        },
    }
    with pytest.raises(ValueError):
        config.MemoryManagerConfig(
            global_params_namespace="cost-profile",
            native_matching={"parameters": {"kv_cache": {"prefix_cost": {"profile": "unknown"}}}},
        )
