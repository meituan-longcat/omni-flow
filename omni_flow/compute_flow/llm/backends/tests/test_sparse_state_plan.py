"""Unit tests for shared sparse-state auto-derivation across SGLang and TokenSpeed."""
import importlib.util
from types import SimpleNamespace

import pytest

from omni_flow.compute_flow.llm.backends.sglang.engine import SglangEngineAdapter
from omni_flow.compute_flow.llm.sparse_state import derive_sparse_state_plan

_HAS_TOKENSPEED = importlib.util.find_spec("omni_flow.compute_flow.llm.backends.tokenspeed") is not None
if _HAS_TOKENSPEED:
    from omni_flow.compute_flow.llm.backends.tokenspeed.engine import TokenSpeedEngineAdapter
else:
    TokenSpeedEngineAdapter = None


def test_auto_derives_linear_and_swa_without_history_info():
    cfg = {
        "layer_types": ["full_attention", "linear_attention", "sliding_attention"],
        "sliding_window_size": 300,
        "linear_attn_config": {"head_dim": 128},
    }
    plan = derive_sparse_state_plan(cfg, page_size=128, overrides={"mamba_track_interval": 4096})
    assert plan.allow_partial_cow is True
    by_name = {att.name: att for att in plan.attachments}
    assert set(by_name) == {"linear_state", "swa_kv"}
    assert by_name["linear_state"].stride == 4096
    assert by_name["linear_state"].publish_scope == "checkpoint_stride"
    assert by_name["linear_state"].attach_to_terminal_page is True
    assert by_name["linear_state"].prefill_on_missing == "rollback_to_anchor"
    assert by_name["linear_state"].decode_on_missing == "error"
    assert by_name["swa_kv"].window_tokens == 384
    assert by_name["swa_kv"].required_slots(128) == 3
    assert by_name["swa_kv"].prefill_on_missing == "rollback_to_anchor"
    assert by_name["swa_kv"].decode_on_missing == "error"


def test_swa_pd_handoff_only_publish_scope():
    cfg = {
        "layer_types": ["full_attention", "sliding_attention"],
        "sliding_window_size": 512,
    }
    plan = derive_sparse_state_plan(
        cfg,
        page_size=128,
        overrides={"swa_publish_scope": "pd_handoff_only"},
    )
    by_name = {att.name: att for att in plan.attachments}
    assert by_name["swa_kv"].publish_scope == "pd_handoff_only"
    assert by_name["swa_kv"].prefill_on_missing == "rollback_to_anchor"
    assert by_name["swa_kv"].decode_on_missing == "error"


def test_pure_dense_model_plan_on_both_backends():
    cfg = {"layer_types": ["full_attention", "full_attention"]}
    sg = SglangEngineAdapter.__new__(SglangEngineAdapter)
    sg.page_size = 128
    sg.server_args = SimpleNamespace(mamba_track_interval=256)
    adapters = [sg]
    if _HAS_TOKENSPEED:
        adapters.append(TokenSpeedEngineAdapter(engine=SimpleNamespace(), page_size=128))

    for adapter in adapters:
        plan = adapter.sparse_state_plan(cfg)
        assert plan["page_size"] == 128
        assert plan["attachments"] == []


def test_mimo_style_hybrid_swa_works_identically_on_sglang_and_tokenspeed():
    cfg = {
        "text_config": {
            "layer_types": ["full_attention", "sliding_attention"],
            "sliding_window_size": 1024,
        }
    }
    sg = SglangEngineAdapter.__new__(SglangEngineAdapter)
    sg.page_size = 128
    sg.server_args = SimpleNamespace(mamba_track_interval=512)
    sg_plan = sg.sparse_state_plan(cfg)
    if _HAS_TOKENSPEED:
        ts = TokenSpeedEngineAdapter(engine=SimpleNamespace(), page_size=128)
        assert sg_plan == ts.sparse_state_plan(cfg)
    assert len(sg_plan["attachments"]) == 1
    assert sg_plan["attachments"][0]["name"] == "swa_kv"
    assert sg_plan["attachments"][0]["window_tokens"] == 1024
    assert sg_plan["attachments"][0]["decode_on_missing"] == "error"


def test_adapters_ignore_legacy_history_and_tokenspeed_preserves_window_pages():
    cfg = {"layer_types": ["full_attention"]}
    sg = SglangEngineAdapter.__new__(SglangEngineAdapter)
    sg.page_size = 128
    sg.server_args = SimpleNamespace(mamba_track_interval=None)
    sg_plan = sg.sparse_state_plan(cfg)
    assert sg_plan["attachments"] == []
    if _HAS_TOKENSPEED:
        ts = TokenSpeedEngineAdapter(engine=SimpleNamespace(), page_size=128)
        ts_plan = ts.sparse_state_plan(cfg)
        assert sg_plan == ts_plan
        policy = ts.native_resource_policy(
            [
                {
                    "group_id": "swa",
                    "kind": "window_pages",
                    "components": [{"layout": {"tensor": {"page_size": 128, "sliding_window": 1024}}}],
                }
            ]
        )
        assert policy["groups"] == [
            {"group_id": "swa", "kind": "window_pages", "page_size": 128, "sliding_window": 1024}
        ]


@pytest.mark.skipif(not _HAS_TOKENSPEED, reason="optional tokenspeed backend not installed")
def test_tokenspeed_sparse_state_plan_inherits_mamba_track_interval_from_engine_server_args():
    cfg = {
        "layer_types": ["full_attention", "linear_attention"],
        "linear_attn_config": {"head_dim": 128},
    }
    engine = SimpleNamespace(
        server_args=SimpleNamespace(mamba_track_interval=512, chunked_prefill_size=2048)
    )
    ts = TokenSpeedEngineAdapter(engine=engine, page_size=128)
    plan = ts.sparse_state_plan(cfg)
    by_name = {att["name"]: att for att in plan["attachments"]}
    assert by_name["linear_state"]["stride"] == 512
    # Explicit override wins over engine server_args.
    overridden = ts.sparse_state_plan(cfg, overrides={"mamba_track_interval": 256})
    assert overridden["attachments"][0]["stride"] == 256
    policy = ts.native_resource_policy(
        [
            {
                "group_id": "kv",
                "kind": "token_pages",
                "components": [{"layout": {"tensor": {"page_size": 128}}}],
            }
        ]
    )
    assert policy["chunk_tokens"] == 2048


def test_slot_projector_decoupled_full_and_swa_window_mapping():
    import torch
    from omni_flow.compute_flow.llm.backends.slot_projection import SlotProjector

    # Decoupled Full storage page = 4096 tokens, SWA window page = 128 tokens (32x ratio).
    projector = SlotProjector(page_size=4096, device="cpu")
    # Request has 2 full pages (slots [1, 2]) covering tokens [0, 8192),
    # and 8 SWA window pages (slots [1..8]) covering a 512-token window + forward chunk.
    src, dst = projector.expand_window_mapping(
        full_slot_tables=[[1, 2]],
        window_slot_tables=[[1, 2, 3, 4, 5, 6, 7, 8]],
        starts=[4000],
        ends=[4200],
        full_offsets=[0],
        window=512,
        reserved_tokens=4096,
        full_physical_capacity=3 * 4096,
        swa_physical_capacity=16 * 128,
        swa_page_size=128,
    )
    assert src is not None and dst is not None
    # begin_page = (4000 - 512) // 128 = 27, end_page = ceil(4200 / 128) = 33 -> 6 SWA pages * 128 = 768 tokens.
    assert src.numel() == 6 * 128
    assert dst.numel() == 6 * 128
    # Page 27 lies in full slot 1 at sub-page 27 -> base = 1*4096 + 27*128 = 7552.
    assert int(src[0]) == 1 * 4096 + 27 * 128
    # Page 32 crosses into full slot 2 at sub-page 0 -> base = 2*4096 = 8192.
    assert int(src[5 * 128]) == 2 * 4096
    # TokenSpeed block-table expansion for 4K/128 = 32x ratio.
    table = projector.project_block_table([[1, 3]], storage_to_compute_ratio=32)
    assert tuple(table.shape) == (1, 64)
    assert table[0, :32].tolist() == list(range(32, 64))
    assert table[0, 32:64].tolist() == list(range(96, 128))


def test_publish_swa_toggle_still_enforces_pd_decode_mandatory():
    cfg = {
        "layer_types": ["full_attention", "sliding_attention"],
        "sliding_window": 512,
    }
    plan_off = derive_sparse_state_plan(
        cfg, page_size=128, overrides={"publish_swa": False}
    )
    swa_off = plan_off.attachments[0]
    assert swa_off.publish_scope == "pd_handoff_only"
    assert swa_off.decode_on_missing == "error"

    plan_on = derive_sparse_state_plan(
        cfg, page_size=128, overrides={"publish_swa": True}
    )
    swa_on = plan_on.attachments[0]
    assert swa_on.publish_scope == "checkpoint_stride"
    assert swa_on.decode_on_missing == "error"


def test_macro_page_aligns_linear_and_swa_to_one_boundary_checkpoint_per_macro_page():
    cfg = {
        "layer_types": ["full_attention", "linear_attention", "sliding_attention"],
        "sliding_window": 512,
        "mamba_track_interval": 64,
    }
    plan = derive_sparse_state_plan(
        cfg, page_size=64, overrides={"macro_page_tokens": 8192}
    )
    by_name = {att.name: att for att in plan.attachments}
    assert by_name["linear_state"].stride == 8192
    assert by_name["linear_state"].attach_to_terminal_page is True
    assert by_name["linear_state"].decode_on_missing == "error"
    assert by_name["swa_kv"].stride == 8192
    assert by_name["swa_kv"].attach_to_terminal_page is True
    assert by_name["swa_kv"].decode_on_missing == "error"
