from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event

import pytest

from ..backends.sglang.capabilities import (
    SglangFoundationProbe,
    build_sglang_capability_manifest,
)
from ..backends.sglang.loader import (
    SglangLoaderError,
    SglangLoaderFrontend,
    SglangLoadRecipe,
)
from ..capabilities import CapabilityError, CapabilityStatus
from ..components import ComponentLoadSpec
from ..domains import ComponentRef
from ..identity import stable_digest
from ..loading.manifest import ResolvedSharedLoadProfile, SharedParameterSpec


def test_sglang_capabilities_fail_closed_without_forward_seam() -> None:
    probe = SglangFoundationProbe(
        "0.5.2",
        True,
        operators=("linear", "rms_norm"),
        loader_frontend=True,
        group_bridge=True,
        tp=True,
        sp=True,
        ep=True,
        moe=True,
    )
    manifest = build_sglang_capability_manifest(probe)
    assert manifest.get("operator.linear").status is CapabilityStatus.SUPPORTED  # type: ignore[union-attr]
    assert manifest.get("parallel.ep").status is CapabilityStatus.SUPPORTED  # type: ignore[union-attr]
    assert manifest.get("parallel.sp").status is CapabilityStatus.SUPPORTED  # type: ignore[union-attr]
    assert manifest.get("forward").status is CapabilityStatus.UNSUPPORTED  # type: ignore[union-attr]
    with pytest.raises(CapabilityError, match="forward"):
        manifest.require("forward")

    ready = build_sglang_capability_manifest(
        SglangFoundationProbe("0.5.2", True, forward_abi_version="1")
    )
    ready.require("forward")
    unavailable = build_sglang_capability_manifest(
        SglangFoundationProbe("0.5.2", False)
    )
    assert (
        unavailable.get("loader.sglang").status  # type: ignore[union-attr]
        is CapabilityStatus.UNSUPPORTED
    )


def _shared_profile(tmp_path: Path) -> ResolvedSharedLoadProfile:
    layout = stable_digest("test", "shared-layout")
    return ResolvedSharedLoadProfile(
        "test.dit",
        str(tmp_path.resolve()),
        "revision-1",
        ".",
        (SharedParameterSpec("weight", "weight", (1,), "float32", layout),),
        stable_digest("test", "constructor"),
        stable_digest("test", "loader"),
        stable_digest("test", "postprocess"),
        layout,
        "none",
        "unpacked-v1",
        ("weight",),
        True,
        True,
        True,
    )


def _load_spec(
    *, shared: bool = False, manifest_digest: str | None = None
) -> ComponentLoadSpec:
    return ComponentLoadSpec(
        ComponentRef("dit", "dit", "checkpoint:test@1"),
        "checkpoint://test/dit",
        "revision-1",
        "float32",
        shared_weight=shared,
        source_manifest_digest=manifest_digest,
    )


def test_loader_frontend_keeps_module_private_and_handle_stable(
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    def fake_load_model(**kwargs):
        calls.append("build")
        module = kwargs["build_model"]()
        kwargs["load_weights"](module)
        if kwargs["postprocess"] is not None:
            kwargs["postprocess"](module)
        return module

    module: dict[str, object] = {}
    recipe = SglangLoadRecipe(
        _load_spec(),
        str(tmp_path.resolve()),
        lambda: module,
        lambda value: value.update({"loaded": True}),
    )
    frontend = SglangLoaderFrontend(load_model_fn=fake_load_model)
    handle = frontend.load(recipe, target_device="cpu")
    assert handle.metadata["shared_weight"] is False
    assert frontend.module_for_leaf(handle) is module
    assert frontend.load(recipe, target_device="cpu") is handle
    assert calls == ["build"]
    assert frontend.release(handle)
    assert not frontend.release(handle)


def test_loader_frontend_reserves_component_before_expensive_load(
    tmp_path: Path,
) -> None:
    entered = Event()
    resume = Event()
    calls = 0

    def blocking_load(**kwargs):
        nonlocal calls
        calls += 1
        entered.set()
        assert resume.wait(timeout=2.0)
        return kwargs["build_model"]()

    recipe = SglangLoadRecipe(
        _load_spec(), str(tmp_path.resolve()), dict, lambda _: None
    )
    frontend = SglangLoaderFrontend(load_model_fn=blocking_load)
    with ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(frontend.load, recipe, target_device="cpu")
        assert entered.wait(timeout=2.0)
        with pytest.raises(SglangLoaderError, match="already in progress"):
            frontend.load(recipe, target_device="cpu")
        resume.set()
        handle = first.result(timeout=2.0)
    assert calls == 1
    assert frontend.module_for_leaf(handle) == {}


def test_loader_frontend_clears_reservation_after_known_load_failure(
    tmp_path: Path,
) -> None:
    attempts = 0

    def flaky_load(**kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("load failed")
        return kwargs["build_model"]()

    recipe = SglangLoadRecipe(
        _load_spec(), str(tmp_path.resolve()), dict, lambda _: None
    )
    frontend = SglangLoaderFrontend(load_model_fn=flaky_load)
    with pytest.raises(RuntimeError, match="load failed"):
        frontend.load(recipe, target_device="cpu")
    handle = frontend.load(recipe, target_device="cpu")
    assert frontend.module_for_leaf(handle) == {}


def test_shared_loader_requires_audit_and_fences_mm_ready(
    tmp_path: Path,
) -> None:
    with pytest.raises(SglangLoaderError, match="ResolvedSharedLoadProfile"):
        SglangLoadRecipe(
            _load_spec(shared=True),
            str(tmp_path.resolve()),
            dict,
            lambda _: None,
        )
    finalized_profile = replace(
        _shared_profile(tmp_path), finalize_before_follower_bind=True
    )
    with pytest.raises(SglangLoaderError, match="requires postprocess"):
        SglangLoadRecipe(
            _load_spec(
                shared=True,
                manifest_digest=finalized_profile.storage_identity_digest,
            ),
            str(tmp_path.resolve()),
            dict,
            lambda _: None,
            shared_load_profile=finalized_profile,
        )

    events: list[str] = []

    class Manager:
        def acquire_device_load_lock(self, *args, **kwargs):
            return "lock"

        def release_device_load_lock(self, *args, **kwargs):
            return None

        def alloc_shared_weight(self, *args, **kwargs):
            return object(), True

        def get_shared_weight(self, *args, **kwargs):
            return object()

        def mark_shared_weight_loaded(self, *args, **kwargs):
            events.append("ready")

    def fake_load_model(**kwargs):
        assert kwargs["finalize_before_follower_bind"] is True
        module = kwargs["build_model"]()
        kwargs["load_weights"](module)
        kwargs["manager"].params_manager.mark_shared_weight_loaded(
            name="weight", device="cpu"
        )
        return module

    profile = finalized_profile
    recipe = SglangLoadRecipe(
        _load_spec(shared=True, manifest_digest=profile.storage_identity_digest),
        str(tmp_path.resolve()),
        dict,
        lambda value: value.update({"loaded": True}),
        postprocess=lambda value: value.update({"finalized": True}),
        shared_load_profile=profile,
    )
    frontend = SglangLoaderFrontend(
        manager=Manager(),
        manager_identity="mm-test",
        synchronize=lambda: events.append("sync"),
        load_model_fn=fake_load_model,
    )
    handle = frontend.load(recipe, target_device="cpu")
    assert events[:2] == ["sync", "ready"]
    assert handle.ownership.value == "shared_read_only"
    assert handle.lease is not None
    assert handle.ready_fence is not None


def test_shared_loader_rejects_profile_mismatch_and_missing_sync(
    tmp_path: Path,
) -> None:
    profile = _shared_profile(tmp_path)
    with pytest.raises(SglangLoaderError, match="source_manifest_digest"):
        SglangLoadRecipe(
            _load_spec(shared=True),
            str(tmp_path.resolve()),
            dict,
            lambda _: None,
            shared_load_profile=profile,
        )
    recipe = SglangLoadRecipe(
        _load_spec(shared=True, manifest_digest=profile.storage_identity_digest),
        str(tmp_path.resolve()),
        dict,
        lambda _: None,
        shared_load_profile=profile,
    )
    with pytest.raises(SglangLoaderError, match="producer synchronization"):
        SglangLoaderFrontend(manager=object()).load(recipe, target_device="cpu")
