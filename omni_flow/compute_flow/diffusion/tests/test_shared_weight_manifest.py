from __future__ import annotations

from dataclasses import replace

import pytest

from ..identity import stable_digest
from ..loading.manifest import (
    ResolvedSharedLoadProfile,
    SharedLoadProfileRegistry,
    SharedParameterSpec,
    SharedWeightManifestError,
)
from ..loading.shared_weights import SharedWeightLoadError, load_exact_shared_model


def _profile(tmp_path, *, profile_id: str = "wan.high"):
    root = str(tmp_path.resolve())
    layout = stable_digest("test", "tp2-ep2-layout")
    parameters = (
        SharedParameterSpec("model.b", "model.b", (4,), "float16", layout),
        SharedParameterSpec("model.a", "model.a", (2, 4), "float16", layout),
    )
    return ResolvedSharedLoadProfile(
        profile_id,
        root,
        "rev-1",
        "transformer/high_noise",
        parameters,
        stable_digest("test", "constructor"),
        stable_digest("test", "loader"),
        stable_digest("test", "postprocess"),
        layout,
        "fp8-e4m3fn/tp2-ep2",
        "pack-v1",
        ("model.b", "model.a"),
        True,
        True,
        True,
        finalize_before_follower_bind=True,
    )


def test_profile_is_canonical_and_profile_label_is_not_storage_identity(
    tmp_path,
) -> None:
    profile = _profile(tmp_path)
    assert tuple(item.target_fqn for item in profile.parameters) == (
        "model.a",
        "model.b",
    )
    assert profile.write_set == ("model.a", "model.b")
    peer = replace(profile, profile_id="llm.backbone")
    assert peer.digest != profile.digest
    assert peer.storage_identity_digest == profile.storage_identity_digest
    assert profile.require_exact_match(peer) is profile
    assert profile.existing_mm_weight_root.endswith("transformer/high_noise")


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("revision", "rev-2"),
        ("constructor_digest", stable_digest("test", "other-constructor")),
        ("loader_digest", stable_digest("test", "other-loader")),
        ("postprocess_digest", stable_digest("test", "other-postprocess")),
        ("shard_layout_digest", stable_digest("test", "other-layout")),
        ("quantization_identity", "bf16/tp2-ep2"),
        ("packing_version", "pack-v2"),
    ),
)
def test_profile_rejects_every_non_exact_load_dimension(tmp_path, field, value) -> None:
    profile = _profile(tmp_path)
    with pytest.raises(SharedWeightManifestError, match="exact matches"):
        profile.require_exact_match(replace(profile, **{field: value}))


def test_parameter_mapping_and_write_set_are_exact(tmp_path) -> None:
    profile = _profile(tmp_path)
    changed = replace(profile.parameters[0], source_fqn="renamed.model.a")
    with pytest.raises(SharedWeightManifestError, match="exact matches"):
        profile.require_exact_match(
            replace(profile, parameters=(changed, profile.parameters[1]))
        )
    with pytest.raises(SharedWeightManifestError, match="exactly cover"):
        replace(profile, write_set=("model.a",))


@pytest.mark.parametrize(
    ("field", "message"),
    (
        ("checkpoint_coverage_complete", "coverage"),
        ("write_set_audited", "audited"),
        ("follower_constructor_safe", "follower-safe"),
    ),
)
def test_unsafe_follower_profiles_fail_closed(tmp_path, field, message) -> None:
    with pytest.raises(SharedWeightManifestError, match=message):
        replace(_profile(tmp_path), **{field: False})
    with pytest.raises(SharedWeightManifestError, match="postprocess"):
        replace(_profile(tmp_path), postprocess_writes_shared=True)


def test_registry_rejects_same_mm_root_with_another_profile(tmp_path) -> None:
    registry = SharedLoadProfileRegistry()
    profile = _profile(tmp_path)
    registry.register(profile)
    registry.register(replace(profile, profile_id="same-storage"))
    with pytest.raises(SharedWeightManifestError, match="exact matches"):
        registry.register(replace(profile, revision="rev-2"))
    assert registry.profile(profile.existing_mm_weight_root) is profile


class _ParamsManager:
    def __init__(self, calls):
        self.calls = calls

    def mark_shared_weight_loaded(self, *, name, device):
        self.calls.append(("mark", name, device))
        return True

    def acquire_device_load_lock(self, *args, **kwargs):
        raise AssertionError("fake loader owns orchestration")

    def release_device_load_lock(self, *args, **kwargs):
        raise AssertionError("fake loader owns orchestration")

    def alloc_shared_weight(self, *args, **kwargs):
        raise AssertionError("fake loader owns orchestration")

    def get_shared_weight(self, *args, **kwargs):
        raise AssertionError("direct get is not part of the V2 API")


class _Manager:
    def __init__(self, calls):
        self.params_manager = _ParamsManager(calls)


def test_shared_load_fences_each_ready_transition_and_passes_exact_root(
    tmp_path,
) -> None:
    calls = []
    manager = _Manager(calls)
    profile = _profile(tmp_path)
    model = object()

    def synchronize():
        calls.append(("sync",))

    def fake_load_model(**kwargs):
        assert kwargs["weight_root"] == profile.existing_mm_weight_root
        assert kwargs["shared_weights"] is True
        assert kwargs["finalize_before_follower_bind"] is True
        kwargs["manager"].params_manager.mark_shared_weight_loaded(
            name="parameter", device="cuda:0"
        )
        kwargs["manager"].params_manager.mark_shared_weight_loaded(
            name="sentinel", device="cuda:0"
        )
        return model

    result = load_exact_shared_model(
        profile=profile,
        manager=manager,
        target_device="cuda:0",
        build_model=lambda: model,
        load_weights=lambda value: None,
        synchronize=synchronize,
        postprocess=lambda value: None,
        finalize_before_follower_bind=True,
        load_model_fn=fake_load_model,
    )
    assert result is model
    assert calls == [
        ("sync",),
        ("mark", "parameter", "cuda:0"),
        ("sync",),
        ("mark", "sentinel", "cuda:0"),
        ("sync",),
    ]


def test_shared_load_requires_manager_and_completion_fence(tmp_path) -> None:
    kwargs = {
        "profile": _profile(tmp_path),
        "target_device": "cuda:0",
        "build_model": object,
        "load_weights": lambda value: None,
        "load_model_fn": lambda **values: object(),
    }
    with pytest.raises(SharedWeightLoadError, match="MemoryManager"):
        load_exact_shared_model(manager=None, synchronize=lambda: None, **kwargs)
    with pytest.raises(SharedWeightLoadError, match="synchronize"):
        load_exact_shared_model(manager=_Manager([]), synchronize=None, **kwargs)
    with pytest.raises(SharedWeightLoadError, match="requires postprocess"):
        load_exact_shared_model(
            manager=_Manager([]),
            synchronize=lambda: None,
            profile=replace(
                kwargs["profile"], finalize_before_follower_bind=True
            ),
            finalize_before_follower_bind=True,
            **{key: value for key, value in kwargs.items() if key != "profile"},
        )
