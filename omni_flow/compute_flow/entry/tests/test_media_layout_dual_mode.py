"""Cross-validation tests for generic Rust media layout geometry, unified hash_id,
dual-mode EPD cache_route graphs, and per-example custom sampling overrides."""

from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest


def _qwen_smart_resize_tokens(height: int, width: int, patch_size: int, merge_size: int, min_pixels: int, max_pixels: int) -> int:
    factor = patch_size * merge_size
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = max(factor, math.ceil(height * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width * beta / factor) * factor)
    return (h_bar // patch_size) * (w_bar // patch_size) // (merge_size * merge_size)


def test_rust_grid_patch_merge_matches_qwen_smart_resize_matrix():
    from omni_flow.control_flow import native as get_cf_native
    cf_native = get_cf_native()

    patch_size, merge_size = 16, 2
    min_pixels = 4 * 32 * 32
    max_pixels = 16384 * 32 * 32
    spec_json = json.dumps({
        "family": "grid_patch_merge",
        "patch_size": patch_size,
        "spatial_merge_size": merge_size,
        "min_pixels": min_pixels,
        "max_pixels": max_pixels,
        "max_aspect_ratio": 200.0,
        "extra_tokens": 0,
        "apply_exif_orientation": False,
    })
    dims = [
        (32, 32), (48, 48), (80, 80), (112, 112), (224, 224),
        (333, 517), (512, 768), (720, 1280), (1080, 1920),
        (1024, 1024), (2048, 1536), (3840, 2160), (6000, 4000),
        (20, 20), (16, 128), (128, 16), (999, 1001),
    ]
    for height, width in dims:
        expected = _qwen_smart_resize_tokens(height, width, patch_size, merge_size, min_pixels, max_pixels)
        actual = cf_native.compute_modality_token_len(height, width, spec_json)
        assert actual == expected, f"mismatch for ({height}, {width}): rust={actual} py={expected}"


def test_rust_aspect_grid_matches_deepseek_v41_vision_model_matrix():
    from omni_flow.control_flow import native as get_cf_native
    cf_native = get_cf_native()
    from omni_flow.examples.deepseek_v41_flash.role_impl.vision_model import (
        DeepseekV41VisionParams,
        num_image_tokens,
        plan_image_grid,
    )

    params = DeepseekV41VisionParams(
        vision_patch_size=14,
        vision_downsample_ratio=2,
        vision_min_pixels=256 * 256,
        vision_max_n_token=1024,
        vision_max_wh_ratio=2.0,
    )
    spec_json = json.dumps({
        "family": "aspect_grid_with_newlines",
        "patch_size": params.vision_patch_size,
        "downsample_ratio": params.vision_downsample_ratio,
        "min_pixels": params.vision_min_pixels,
        "max_n_token": params.vision_max_n_token,
        "max_wh_ratio": params.vision_max_wh_ratio,
        "row_sep_tokens": 1,
        "boundary_tokens": 2,
        "apply_exif_orientation": False,
    })
    dims = [
        (64, 64), (128, 256), (256, 128), (336, 336), (560, 560),
        (720, 1280), (1080, 1920), (1920, 1080), (2048, 2048),
        (4096, 4096), (300, 1200), (1200, 300), (999, 777),
    ]
    for height, width in dims:
        n_h, n_w, _, _ = plan_image_grid(width, height, params)
        expected = num_image_tokens(n_h, n_w)
        actual = cf_native.compute_modality_token_len(height, width, spec_json)
        assert actual == expected, f"mismatch for ({height}, {width}): rust={actual} py={expected}"


def test_rust_modality_hash_id_matches_vision_encoder():
    from omni_flow.compute_flow.encoder.vision_encoder.role import BatchedVisionEncoderRole
    from omni_flow.control_flow import native as get_cf_native
    cf_native = get_cf_native()

    for seed in ("url:https://img/a.png", "hash:abcdef", "local://img-560"):
        py_hid = BatchedVisionEncoderRole._stable_content_hash_id(seed, {}, None)
        rs_hid = cf_native.compute_modality_hash_id(seed, "")
        assert rs_hid == py_hid

    # Raw image_url resolved via VisionEncoder._resolve_l1_key matches local_rust canonical `url:` prefix.
    raw_url = "https://example.com/cat.png"
    l1_key = BatchedVisionEncoderRole._resolve_l1_key(None, {"image_url": raw_url}, None)
    assert l1_key == f"url:{raw_url}"
    py_hid = BatchedVisionEncoderRole._stable_content_hash_id(l1_key, {}, None)
    rs_hid = cf_native.compute_modality_hash_id(f"url:{raw_url}", "")
    assert rs_hid == py_hid


def test_explicit_epd_graphs_parse_cleanly_without_env_toggle():
    from omni_flow.control_flow.sdk.graph import GraphParser

    repo_root = Path(__file__).resolve().parents[4]
    local_graphs = [
        repo_root / "omni_flow/examples/qwen4/graph_epd_cache_aware.py",
        repo_root / "omni_flow/examples/deepseek_v41_flash/graph_epd_cache_aware.py",
    ]
    for graph_path in local_graphs:
        parser_local = GraphParser(str(graph_path), cur_role="entry")
        nodes_local = set(parser_local.structured_graph.interface_nodes.keys())
        assert "vision_encoder.interface.inspect_meta" not in nodes_local
        assert "vision_encoder.interface.encode" in nodes_local
        assert "entry.interface.cache_route" in nodes_local

    inspect_graph = repo_root / "omni_flow/examples/qwen4/graph_epd_cache_aware_inspect.py"
    parser_enc = GraphParser(str(inspect_graph), cur_role="entry")
    nodes_enc = set(parser_enc.structured_graph.interface_nodes.keys())
    assert "vision_encoder.interface.inspect_meta" in nodes_enc
    assert "vision_encoder.interface.encode" in nodes_enc
    assert "entry.interface.cache_route" in nodes_enc


def test_custom_example_entry_override_estimate_modality_meta():
    from omni_flow.compute_flow.entry.entry import EntryImpl

    class CustomSamplingEntry(EntryImpl):
        async def estimate_modality_meta(self, meta, item):
            return (7777 + int(item["index"]), 192)

    inst = object.__new__(CustomSamplingEntry)
    inst.name = "entry"
    inst.config = {}
    inst.global_config = {}
    inst.resource_config = {}
    inst.memory_manager = None
    inst.server_register = None
    inst.plans = {}
    inst._engine_forward_fns = {}
    inst._forward_fns = {}
    inst._forward_legacy = {}

    # Native binding must detect override and leave Python callback active.
    inst._initialize_native_cache_route()
    assert inst._engine_forward_fns == {}

    async def _run():
        frames = []
        meta = SimpleNamespace(
            session_id="s-custom",
            config_from_graph={
                "modality_meta_mode": "local_rust",
                "short_prefill_role": "llm_prefill",
                "long_prefill_role": "llm_prefill_long",
                "decode_role": "llm",
                "page_tokens": 64,
            },
        )
        params = {
            "full_text_ids": [10, 99, 20],
            "modality_count": 1,
            "image_count": 1,
            "request_step": 0,
            "image": ["data:image/png;base64,dummy"],
            "image_url": ["custom://img-0"],
            "modality_offset": [1],
            "modality_source_length": [1],
            "pad_token_id": [99],
        }
        async for frame in inst.cache_route(meta, params):
            frames.append(frame)
        return frames

    frames = asyncio.run(_run())
    assert len(frames) == 2
    assert frames[0]["cache_affinity_hints"]["total_tokens"] == 194
    assert frames[1]["modality_hash_id"] == 7777
    assert frames[1]["modality_token_len"] == 192
    assert frames[1]["image_url"] == "custom://img-0"


def test_derived_entry_override_decide_cache_route_branch_reuses_shared_pipeline():
    from omni_flow.compute_flow.entry.cache_route import build_cache_route_hints
    from omni_flow.compute_flow.entry.entry import EntryImpl

    class MultimodalLongEntry(EntryImpl):
        def decide_cache_route_branch(
            self,
            meta,
            *,
            total_tokens,
            affinity_by_role,
            policy,
            params,
            primary_available=True,
            long_prefill_available=True,
        ):
            if int(params.get("image_count") or 0) >= 2 and long_prefill_available and policy.long_prefill_role:
                hints = build_cache_route_hints(
                    branch="long",
                    reason="custom_multi_image_long",
                    total_tokens=total_tokens,
                    affinity_by_role=affinity_by_role,
                    policy=policy,
                )
                return "long", hints
            return super().decide_cache_route_branch(
                meta,
                total_tokens=total_tokens,
                affinity_by_role=affinity_by_role,
                policy=policy,
                params=params,
                primary_available=primary_available,
                long_prefill_available=long_prefill_available,
            )

    inst = object.__new__(MultimodalLongEntry)
    inst.name = "entry"
    inst.config = {}
    inst.global_config = {}
    inst.resource_config = {}
    inst.memory_manager = None
    inst.server_register = None
    inst.plans = {}
    inst._engine_forward_fns = {}
    inst._forward_fns = {}
    inst._forward_legacy = {}

    inst._initialize_native_cache_route()
    assert inst._engine_forward_fns == {}

    async def _run(image_count: int):
        frames = []
        meta = SimpleNamespace(
            session_id=f"s-{image_count}",
            config_from_graph={
                "modality_meta_mode": "encoder_inspect",
                "short_prefill_role": "llm_prefill",
                "long_prefill_role": "llm_prefill_long",
                "decode_role": "llm",
                "page_tokens": 64,
                "short_max_uncached_tokens": 8192,
            },
        )
        params = {
            "full_text_ids": [1, 99, 2, 99, 3] if image_count == 2 else [1, 99, 2],
            "modality_count": image_count,
            "image_count": image_count,
            "request_step": 0,
            "modality_hash_id": [101, 202][:image_count],
            "modality_token_len": [64, 64][:image_count],
            "image_url": ["u://a", "u://b"][:image_count],
            "modality_offset": [1, 3][:image_count],
            "modality_source_length": [1, 1][:image_count],
            "pad_token_id": [99] * image_count,
        }
        async for frame in inst.cache_route(meta, params):
            frames.append(frame)
        return frames

    frames_multi = asyncio.run(_run(2))
    assert frames_multi[0]["route_branch"] == "long"
    assert frames_multi[0]["to_long_prefill"] is True
    assert frames_multi[0]["cache_affinity_hints"]["reason"] == "custom_multi_image_long"
    assert frames_multi[0]["cache_affinity_hints"]["excluded_target_roles"] == ["llm_prefill"]
    assert len(frames_multi) == 3

    frames_single = asyncio.run(_run(1))
    assert frames_single[0]["route_branch"] == "short"
    assert frames_single[0]["to_short_prefill"] is True
    assert frames_single[0]["cache_affinity_hints"]["excluded_target_roles"] == ["llm_prefill_long"]
    assert len(frames_single) == 2


def test_derived_entry_override_config_only_preserves_native_rust_binding():
    from omni_flow.compute_flow.entry.cache_route import CacheRoutePolicy
    from omni_flow.compute_flow.entry.entry import EntryImpl

    class TunedPolicyEntry(EntryImpl):
        def resolve_cache_route_config(self, graph_cfg=None, *, live=False):
            node_cfg, _, backend_cfg = super().resolve_cache_route_config(graph_cfg, live=live)
            node_cfg["short_max_uncached_tokens"] = 2048
            return node_cfg, CacheRoutePolicy.from_config(node_cfg), backend_cfg

        def resolve_media_layout_spec(self, modality="image"):
            return {"family": "fixed_tokens", "tokens_per_item": 256}

    captured = []

    inst = object.__new__(TunedPolicyEntry)
    inst.name = "entry"
    inst.config = {}
    inst.global_config = {}
    inst.resource_config = {}
    inst.memory_manager = None
    inst.server_register = None
    inst._engine_forward_fns = {}
    inst._forward_fns = {}
    inst._forward_legacy = {}
    fake_blob_service = object()
    inst._media_store = SimpleNamespace(native_read_service=lambda: fake_blob_service)

    fake_plan = SimpleNamespace(
        interface_nodes={"entry.interface.cache_route": SimpleNamespace(load_balance=None)},
        config_for=lambda node: {
            "modality_meta_mode": "local_rust",
            "short_prefill_role": "llm_prefill",
            "long_prefill_role": "llm_prefill_long",
            "decode_role": "llm",
            "page_tokens": 64,
        },
    )
    inst.plans = {"send_request": fake_plan}

    def _fake_bind(impl_name, cfg, forward_service=None):
        captured.append((impl_name, cfg, forward_service))
        return object()

    inst.bind_rust_implementation = _fake_bind
    inst._initialize_native_cache_route()

    assert len(captured) == 1
    impl_name, native_cfg, forward_service = captured[0]
    assert impl_name == "entry.cache_route"
    assert native_cfg["short_max_uncached_tokens"] == 2048
    assert native_cfg["media_layout"] == {"family": "fixed_tokens", "tokens_per_item": 256}
    assert forward_service is fake_blob_service
    assert "entry.interface.cache_route" in inst._engine_forward_fns

    # Generic model_root resolution handles arbitrary role names and skips unexpanded placeholders
    inst.global_config = {
        "custom_encoder": {"backend_params": {"model_path": "${UNSET_PLACEHOLDER_VAR}"}},
        "custom_worker": {"backend_params": {"model_path": "/models/generic"}},
    }
    assert inst.resolve_model_root() == "/models/generic"

    # Instance-level override of a per-request hook must disable native Rust bypass
    inst._engine_forward_fns.clear()
    inst.postprocess_cache_route_result = lambda meta, result, *, params, policy: result
    inst._initialize_native_cache_route()
    assert inst._engine_forward_fns == {}


def test_python_route_cache_aware_commits_chosen_decision_and_sets_strict_pin():
    from omni_flow.compute_flow.entry.cache_route import CacheRoutePolicy, route_cache_aware_async

    committed = []

    class _Decision:
        def __init__(self, role_name, routes):
            self._role = role_name
            self.routes = routes

        def commit(self):
            committed.append(self._role)

    class _Registry:
        def get_route_candidates(self, sid, spec_map, level=True, meta=None, *, fresh=True, save_decision=True):
            role = next(iter(spec_map))
            iface = next(iter(spec_map[role]))
            cand = {
                "instance_id": f"{role}-inst-1",
                "boot_id": f"boot-{role}-1",
                "ip": "10.9.0.2",
                "port": 18080,
                "dp_idx": 1,
            }
            return _Decision(role, {role: {iface: [cand]}})

    policy = CacheRoutePolicy(
        short_prefill_role="llm_prefill",
        long_prefill_role="llm_prefill_long",
        decode_role="llm",
        short_max_uncached_tokens=4,
    )
    out = asyncio.run(
        route_cache_aware_async(
            registry=_Registry(),
            namespace="ns",
            full_text_ids=[1, 99, 2],
            pad_token_id=99,
            modality_hash_ids=[12345],
            modality_token_lens=[16],
            policy=policy,
            session_id="sess-pin",
        )
    )
    assert out["route_branch"] == "long"
    assert committed == ["llm_prefill_long"]
    pin = out["cache_affinity_hints"]["pinned_targets"]["llm_prefill_long"]
    assert pin["instance_id"] == "llm_prefill_long-inst-1"
    assert pin["dp_idx"] == 1
    assert pin["strict"] is True
    assert pin["eval_committed"] is True
