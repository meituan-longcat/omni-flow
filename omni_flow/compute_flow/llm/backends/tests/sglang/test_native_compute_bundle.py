"""Startup layout contracts for auxiliary/draft native resource bundles.

Request-time bundle ownership lives in Rust ``NativeNumericalBundleDriver``;
this suite verifies the Python startup layout helpers in ``native_bundle.py``.
"""
import sys
from types import SimpleNamespace as NS

import pytest

from omni_flow.compute_flow.llm.backends.sglang import native_bundle


def test_auxiliary_registration_isolates_state_and_window_groups_only():
    token_reg = native_bundle.auxiliary_registration(
        "auxiliary.0",
        [["k", "v"], [0, 1]],
        resource_group={"kind": "token_pages", "group_id": "kv"},
        slot_group="canon",
    )
    assert token_reg["sub_names_list"] == [["auxiliary.0.k", "auxiliary.0.v"], [0, 1]]
    assert token_reg["resource_group"] == {"kind": "token_pages", "group_id": "kv"}
    assert token_reg["slot_group"] == "canon"

    state_reg = native_bundle.auxiliary_registration(
        "auxiliary.0",
        [["conv"], [0]],
        resource_group={"kind": "state_slots", "group_id": "linear"},
    )
    assert state_reg["resource_group"]["group_id"] == "auxiliary.0.linear"
    assert state_reg["slot_group"] == "auxiliary.0.linear"

    with pytest.raises(ValueError, match="nonempty namespace"):
        native_bundle.auxiliary_registration("", [["k"]], resource_group={"kind": "token_pages", "group_id": "kv"})


def test_auxiliary_state_slot_pairs_maps_resident_and_workspace_with_reservation():
    src = NS(
        resource_group="linear",
        resource_kind="state_slots",
        slots=(1, 2),
        slot_roles=("resident", "workspace"),
        canonical_positions=(0, 1),
        position_space="state",
    )
    dst = NS(
        resource_group="auxiliary.0.linear",
        resource_kind="state_slots",
        slots=(10, 11, 12),
        slot_roles=("resident", "workspace", "workspace"),
        canonical_positions=(0, 1, 2),
        position_space="state",
    )
    pairs = native_bundle.auxiliary_state_slot_pairs(
        [src, dst],
        source_group="linear",
        destination_group="auxiliary.0.linear",
        reserved_workspace=1,
    )
    assert pairs == ((1, 10), (2, 11))

    with pytest.raises(ValueError, match="independent resource group"):
        native_bundle.auxiliary_state_slot_pairs([src], source_group="linear", destination_group="linear")


def test_draft_cache_view_alloc_global_params_normalizes_npu_device(monkeypatch):
    recorded = {}
    fake_npu = NS(is_available=lambda: True, current_device=lambda: 3, device_count=lambda: 8)
    monkeypatch.setitem(sys.modules, "torch_npu", NS(npu=fake_npu))

    view = object.__new__(native_bundle.DraftCacheView)
    view.namespace = "auxiliary.0"
    view.model_runner = NS(use_mla_backend=True)
    view.model_config = NS(get_total_num_kv_heads=lambda: 4)
    view.params_manager = NS(
        alloc_global_params=lambda name, **kwargs: recorded.update({"name": name, **kwargs}) or "ok"
    )

    result = view.alloc_global_params(
        "kv_cache",
        ["k"],
        [0],
        page_count=8,
        page_size=16,
        head_ids=[0],
        shapes=(64,),
        dtype="bfloat16",
        device="npu",
        resource_group={"kind": "token_pages", "group_id": "kv"},
    )
    assert result == "ok"
    assert recorded["device"] == "npu:3"
    assert recorded["sub_names_list"] == [["auxiliary.0.k"], [0]]
