"""Contract tests for DeepSeek-V4.1-Flash EPD architecture, configs, and vision tower."""
from __future__ import annotations

from pathlib import Path

import torch
import yaml
from PIL import Image

from omni_flow.examples.deepseek_v41_flash.entry import (
    DSV41_REASONING_EXIT_MARKERS,
    DSV41_TOOL_PROTOCOL,
    Entry,
    resolve_thinking_enabled,
)
from omni_flow.examples.deepseek_v41_flash.role_impl.vision_model import (
    DeepseekV41VisionParams,
    DeepseekV41VisionTower,
    num_image_tokens,
    patchify_image,
)

EXAMPLE_DIR = Path(__file__).resolve().parents[1]


def test_entry_hooks_and_thinking_precedence():
    assert resolve_thinking_enabled({"messages": [{"role": "user", "content": "hi"}]}) is True
    assert resolve_thinking_enabled({"reasoning_effort": "none"}) is False
    assert resolve_thinking_enabled({"reasoning_effort": "minimal"}) is False
    assert resolve_thinking_enabled({"reasoning_effort": "high"}) is True
    assert resolve_thinking_enabled({"chat_template_kwargs": {"enable_thinking": False}}) is False
    spec = Entry.OUTPUT_PROTOCOLS["send_request"]
    assert spec["reasoning_tags"] is True
    assert spec["reasoning_exit_markers"] == DSV41_REASONING_EXIT_MARKERS
    assert spec["tool_protocol"] == DSV41_TOOL_PROTOCOL


def test_epd_configs_declare_uniform_page_and_swa_pd_handoff_only():
    config_names = ["sglang_epd.yaml"]
    if (EXAMPLE_DIR / "configs" / "tokenspeed_epd.yaml").is_file():
        config_names.append("tokenspeed_epd.yaml")
    for name in config_names:
        cfg = yaml.safe_load((EXAMPLE_DIR / "configs" / name).read_text())
        llm = cfg["llm"]
        assert "storage_page_size" not in llm
        assert llm["backend_params"]["page_size"] == 128
        assert llm["sequence_checkpoint_stride"] == 4096
        assert llm["sparse_state_overrides"]["swa_publish_scope"] == "pd_handoff_only"
        assert cfg["llm_prefill"]["__extends__"] == "llm"
        assert (
            cfg["vision_encoder"]["backend_params"]["hook_class"]
            == "omni_flow.examples.deepseek_v41_flash.role_impl.vision_encoder.DeepseekV41VisionEncoderHook"
        )


def test_resource_and_graph_declare_url_routing_and_sys_prompt_session_routing():
    res = yaml.safe_load((EXAMPLE_DIR / "resource_epd.yaml").read_text())["resources"]
    assert res["scheduling"]["enabled"] is True
    assert res["scheduling"]["prefix_affinity"]["mode"] == "on"
    role_names = {r["name"] for r in res["resource_groups"][0]["roles"]}
    assert role_names == {"vision_encoder", "llm_prefill", "llm", "entry"}

    graph_src = (EXAMPLE_DIR / "graph_epd.py").read_text()
    assert 'KeyedLoadBalance(input_key_name="image_url")' in graph_src
    assert "SessionLoadBalance()" in graph_src
    assert '"as_llm_prefill": True' in graph_src
    assert '"implementation": "deepseek_v41_flash.parse_request"' in graph_src


def test_vision_tower_patchify_and_sentinel_span_shapes():
    params = DeepseekV41VisionParams(
        vision_dim=32,
        vision_n_heads=4,
        vision_n_layers=2,
        vision_inter_dim=64,
        vision_patch_size=14,
        vision_downsample_ratio=3,
        vision_min_pixels=14 * 14,
        vision_max_n_token=128,
        llm_hidden_size=48,
    )
    image = Image.new("RGB", (84, 56), color=(100, 150, 200))
    patches, (n_vit_h, n_vit_w), (n_llm_h, n_llm_w), types = patchify_image(
        image, params, dtype=torch.float32
    )
    assert patches.shape == (n_vit_h * n_vit_w, 3, 14, 14)
    assert types.shape == (num_image_tokens(n_llm_h, n_llm_w),)
    tower = DeepseekV41VisionTower(params)
    span = tower.forward_one(patches, n_vit_h, n_vit_w, types)
    assert span.shape == (num_image_tokens(n_llm_h, n_llm_w), 48)


def test_cache_aware_route_multimodal_expansion_and_short_long_split():
    from omni_flow.compute_flow.entry.cache_route import (
        CacheRoutePolicy,
        build_sequence_hash_ids,
        decide_prefill_branch,
    )

    # 1. Multimodal expansion: pad_token_id runs replaced by hash_id repeated len times
    expanded = build_sequence_hash_ids(
        full_text_ids=[1, 2, 999, 3, 999, 999, 4],
        pad_token_id=999,
        modality_hash_ids=[1001, 2002],
        modality_token_lens=[3, 2],
    )
    expected = [
        1,
        2,
        *[(1001 ^ (i * 2654435761)) & 0x7FFFFFFF for i in range(3)],
        3,
        *[(2002 ^ (i * 2654435761)) & 0x7FFFFFFF for i in range(2)],
        4,
    ]
    assert expanded == expected
    from omni_flow_data_flow_v2_native import assemble_modality_input
    _, native_hashes, _, _ = assemble_modality_input(
        [1, 2, 999, 3, 999, 999, 4],
        [(2, 1, 3, 999, 1001), (4, 2, 2, 999, 2002)],
        2,
    )
    assert expanded == list(native_hashes)

    policy = CacheRoutePolicy(
        short_prefill_role="llm_prefill",
        long_prefill_role="llm_prefill_long",
        decode_role="llm",
        page_tokens=4096,
        top_k=3,
        short_max_uncached_tokens=8192,
        warm_hit_ratio_threshold=0.70,
    )

    # 2. Mostly-cached long prompt (32K total, 28K cached on short -> 4K uncached) prefers short
    branch, hints = decide_prefill_branch(
        32768,
        {
            "llm_prefill": [{"endpoint": "10.0.0.1:19001", "matched_tokens": 28672, "device_tokens": 28672, "host_tokens": 0, "file_tokens": 0, "uncached_tokens": 4096}],
            "llm_prefill_long": [],
            "llm": [{"endpoint": "10.0.0.2:19002", "matched_tokens": 28672, "device_tokens": 28672, "host_tokens": 0, "file_tokens": 0, "uncached_tokens": 4096}],
        },
        policy,
    )
    assert branch == "short"
    assert hints["reason"] == "warm_short_cache_hit"
    assert hints["by_role"]["llm_prefill_long"] == []

    # 3. Cold ultra-long prompt (32K total, empty Top-K hits) routes to llm_prefill_long
    branch_cold, hints_cold = decide_prefill_branch(
        32768,
        {"llm_prefill": [], "llm_prefill_long": [], "llm": []},
        policy,
    )
    assert branch_cold == "long"
    assert hints_cold["reason"] == "long_cold_uncached_prompt"

    policy_with_fb = CacheRoutePolicy(
        short_prefill_role="llm_prefill",
        long_prefill_role="llm_prefill_long",
        decode_role="llm",
        page_tokens=4096,
        short_max_uncached_tokens=8192,
        secondary_feedback_to_primary=True,
    )
    branch_fb, hints_fb = decide_prefill_branch(
        32768,
        {"llm_prefill": [], "llm_prefill_long": [], "llm": []},
        policy_with_fb,
    )
    assert branch_fb == "long"
    assert hints_fb["parameter_subscriptions"]["kv_cache"]["llm_prefill_long"]["upstream"] == [
        {"role": "llm_prefill", "placement": "below_l1"}
    ]

    # 4. Graph & config declare single zero-hop local_rust cache-aware routing and independent prefill roles
    graph_src = (EXAMPLE_DIR / "graph_epd_cache_aware.py").read_text()
    assert "entry.cache_route" in graph_src
    assert "vision_encoder.inspect_meta" not in graph_src
    assert '"modality_meta_mode": "local_rust"' in graph_src
    assert 'KeyedLoadBalance(input_key_name="image_url")' in graph_src
    assert "to_short_prefill" in graph_src
    assert "to_long_prefill" in graph_src
    assert "llm_prefill_long" in graph_src
    assert "SessionLoadBalance(session_ttl_seconds=0)" in graph_src
    assert '"llm_prefill_long": {"upstream": ["llm_prefill"], "downstream": ["llm"]}' in graph_src

    from omni_flow.control_flow.sdk.graph import GraphParser
    compiled = GraphParser(str(EXAMPLE_DIR / "graph_epd_cache_aware.py")).compile()
    assert compiled is not None

    res = yaml.safe_load((EXAMPLE_DIR / "resource_epd.yaml").read_text())["resources"]
    assert res["scheduling"]["session_ttl_seconds"] == 300
    assert res["scheduling"]["cache_affinity"]["top_k"] == 3


def test_deepseek_entry_media_layout_spec_matches_vision_params(tmp_path):
    import json

    (tmp_path / "config.json").write_text(
        json.dumps({"vision_config": {"vision_patch_size": 14, "vision_max_n_token": 768}}),
        encoding="utf-8",
    )
    entry = object.__new__(Entry)
    entry.config = {}
    entry.global_config = {"llm_prefill": {"backend_params": {"model_path": str(tmp_path)}}}
    spec = entry.resolve_media_layout_spec("image")
    assert spec is not None
    assert spec["family"] == "aspect_grid_with_newlines"
    assert spec["patch_size"] == 14
    assert spec["downsample_ratio"] == 3
    assert spec["min_pixels"] == 14 * 14 * 9
    assert spec["max_n_token"] == 768
    assert spec["max_wh_ratio"] == 4.0


def test_vision_encoder_two_level_cache_url_only_second_call():
    import asyncio
    from collections import OrderedDict
    import threading
    import types
    from omni_flow.compute_flow.encoder.vision_encoder.role import BatchedVisionEncoderRole
    from omni_flow.compute_flow.encoder.vision_encoder.pipeline import (
        PreparedVisionMember,
        PreparedVisionPayload,
        VisionBatchMember,
    )

    # Unwrap supports URL-only stage-2 input after inspect_meta populated L1 cache
    payload, modality = BatchedVisionEncoderRole._unwrap_payload({"image_url": ["https://img.example/a.png"]})
    assert payload == "https://img.example/a.png"
    assert modality == "image"

    # Verify L1 cache hit reuses prepared item by image_url without re-running prepare
    role = object.__new__(BatchedVisionEncoderRole)
    role._l1_cache_lock = threading.Lock()
    role._l1_cache_capacity = 16
    role._l1_cache_ttl_s = 60.0
    role._l1_prepared_cache = OrderedDict()

    prepare_calls = []
    released_permits = []

    class _FakePermit:
        def __init__(self, tag):
            self.tag = tag
        def release(self):
            released_permits.append(self.tag)

    async def _fake_prepare(member, fn, meta):
        prepare_calls.append(member.payload)
        return PreparedVisionMember(
            cache_key=member.cache_key,
            prepared=PreparedVisionPayload(
                value={"patches": "cached_patches"},
                execution_ms=1.0,
                permit=_FakePermit("prepare"),
            ),
            cache_checked_epoch=member.cache_checked_epoch,
        )

    async def _fake_wrap_cached(member, value, *, ready_event=None):
        return PreparedVisionMember(
            cache_key=member.cache_key,
            prepared=PreparedVisionPayload(
                value=value,
                execution_ms=0.0,
                permit=_FakePermit("cached"),
                ready_event=ready_event,
            ),
            cache_checked_epoch=member.cache_checked_epoch,
        )

    async def _fake_resource_hook(name, *args, **kwargs):
        if name == "_prepare_member":
            inp = args[0]
            p, mod = BatchedVisionEncoderRole._unwrap_payload(inp)
            opts = dict(inp)
            opts["modality"] = mod
            return VisionBatchMember(p, opts, None)
        if name == "_query_cached_result":
            return None
        raise AssertionError(name)

    role._resource_hook = _fake_resource_hook
    role._pipeline = types.SimpleNamespace(
        stopping=types.SimpleNamespace(is_set=lambda: False),
        device_adapter=None,
        prepare=_fake_prepare,
        wrap_cached_prepared=_fake_wrap_cached,
    )
    role._batch_executor = types.SimpleNamespace(cache_publish_epoch=1)
    role.hook = types.SimpleNamespace(
        prepare=lambda p, o: p,
        prepared_token_count=lambda prepared: 256,
    )

    # Stage 1: inspect_meta runs prepare once and caches prepared + (hash_id, token_len=256)
    meta1 = asyncio.run(
        role.inspect_meta(None, {"image": b"raw-bytes", "image_url": "https://img.example/a.png", "hash_id": 4242})
    )
    assert meta1 == {"modality_hash_id": 4242, "modality_token_len": 256}
    assert len(prepare_calls) == 1
    assert released_permits == ["prepare"]

    # List-wrapped graph fan-in inputs (e.g. `image_url=["https://..."]`, `hash_id=[4242]`)
    # must resolve to the exact same L1 key and content hash.
    assert (
        BatchedVisionEncoderRole._resolve_l1_key(None, {"image_url": ["https://img.example/a.png"]}, None)
        == "url:https://img.example/a.png"
    )
    assert (
        BatchedVisionEncoderRole._stable_content_hash_id(None, {"hash_id": [4242]}, None)
        == 4242
    )

    # Stage 2: encode called with ONLY image_url -> reuses L1 prepared item with 0 extra prepare calls!
    admission = asyncio.run(
        role._prepare_dynamic_batch("encode", None, {"image_url": "https://img.example/a.png"})
    )
    assert len(prepare_calls) == 1
    assert isinstance(admission.input_params, PreparedVisionMember)
    assert admission.input_params.prepared.value == {"patches": "cached_patches"}
    admission.input_params.prepared.permit.release()
    assert released_permits == ["prepare", "cached"]

    # L2 key alignment: stage-2 URL-only encode must prefer canonical L2 key stored by stage-1 inspect_meta
    # even when stage-2 computes a different URL-only member.cache_key.
    queried_l2_keys = []

    async def _fake_resource_hook_l2(name, *args, **kwargs):
        if name == "_prepare_member":
            inp = args[0]
            p, mod = BatchedVisionEncoderRole._unwrap_payload(inp)
            opts = dict(inp)
            opts["modality"] = mod
            ck = "l2-from-raw-image" if "image" in inp else "l2-from-url-only"
            return VisionBatchMember(p, opts, ck)
        if name == "_query_cached_result":
            queried_l2_keys.append(args[1])
            return None
        raise AssertionError(name)

    role._l1_prepared_cache.clear()
    role._resource_hook = _fake_resource_hook_l2
    meta_l2 = asyncio.run(
        role.inspect_meta(None, {"image": b"raw-bytes", "image_url": "https://img.example/b.png", "hash_id": 5151})
    )
    assert meta_l2 == {"modality_hash_id": 5151, "modality_token_len": 256}
    adm_l2 = asyncio.run(
        role._prepare_dynamic_batch("encode", None, {"image_url": "https://img.example/b.png"})
    )
    assert queried_l2_keys[-1] == "l2-from-raw-image"
    assert adm_l2.input_params.cache_key == "l2-from-raw-image"
    adm_l2.input_params.prepared.permit.release()


def test_cache_route_resolves_canonical_data_flow_identity(monkeypatch):
    from omni_flow.compute_flow.entry.cache_route import (
        CacheRoutePolicy,
        resolve_data_flow_namespace,
        resolve_data_flow_parameter_identity,
    )

    monkeypatch.setenv("OMNI_FLOW_V2_NATIVE_REVISION", "rev-abc123")
    res_cfg = {
        "resources": {
            "resource_groups": [
                {
                    "name": "pd",
                    "memory_manager": {
                        "global_params_namespace": "ns-custom",
                        "global_params_model_path": "/models/ds",
                    },
                }
            ]
        }
    }
    assert resolve_data_flow_namespace({}, res_cfg) == "ns-custom"
    policy = CacheRoutePolicy.from_config({"global_parameter": "kv_cache", "page_tokens": 128})
    param, rev, schema, comp = resolve_data_flow_parameter_identity(
        policy=policy,
        backend_config={"model_path": "/models/ds"},
        resource_config=res_cfg,
    )
    assert (param, rev, schema, comp) == ("/models/ds:kv_cache", "rev-abc123", "native-paged-v2", "*")
