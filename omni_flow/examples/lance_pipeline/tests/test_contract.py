import asyncio
import ast
import base64
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from omni_flow.compute_flow.utils.attention_masks import (
    materialize_compact_attention_mask,
)

from omni_flow.compute_flow.decoder.vae_decoder import VaeDecoderRole
from omni_flow.compute_flow.encoder.output import declared_output_device
from omni_flow.compute_flow.encoder.vae_encoder.base import VaeEncoderBatch
from omni_flow.compute_flow.encoder.vision_encoder.base import VisionEncoderBatch
from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.control_flow.sdk.graph import ABC_MERGE_GROUP, compile_graph
from omni_flow.control_flow.sdk.graph import GraphParser, assemble_graph_parsers
from omni_flow.examples.lance_pipeline.entry import Entry
from omni_flow.examples.lance_pipeline.request import build_payload
from omni_flow.examples.lance_pipeline.role_impl.decoder import LanceDecoderRole
from omni_flow.examples.lance_pipeline.role_impl.source import (
    _materialize_data_uri_media,
    request_payload,
)
from omni_flow.examples.lance_pipeline.role_impl.modeling.lance import LanceForCausalLM
from omni_flow.examples.lance_pipeline.role_impl.modeling.lance import (
    build_lance_custom_mask,
    lance_cfg_keep_mask,
)
from omni_flow.examples.lance_pipeline.role_impl.sglang_backend import (
    LanceLlmBackend,
)
from omni_flow.examples.lance_pipeline.role_impl.diffusion_backend import (
    LanceDiffusionBackend,
    _LanceNumerics,
    _align_edit_target_to_source,
)
from omni_flow.examples.lance_pipeline.role_impl import (
    diffusion_backend as lance_diffusion_backend,
)
from omni_flow.examples.lance_pipeline.role_impl.diffusion_v2_adapter import (
    build_lance_schedule,
)
from omni_flow.examples.lance_pipeline.role_impl.backend_common import (
    _build_lance_mrope_positions,
    _compact_encoder_request,
    _source_vae_mrope_positions,
    _lance_cfg_branch_names,
)
from omni_flow.compute_flow.utils.modeling.mot import MoTTimestepEmbedder, route_select
from omni_flow.examples.lance_pipeline.role_impl.vae_hook import LanceVaeEncoderHook
from omni_flow.examples.lance_pipeline.role_impl import vae_hook as lance_vae_hook
from omni_flow.examples.lance_pipeline.role_impl.lance_vae import build_wan_vae
from omni_flow.examples.lance_pipeline.role_impl.vision_hook import (
    LanceVisionEncoderHook,
)


ROOT = Path(__file__).parents[1]


def test_all_stages_are_compute_flow_roles():
    assert LanceVisionEncoderHook.model_family == "lance"
    assert LanceVaeEncoderHook.model_family == "lance"
    backend_source = ROOT.joinpath("role_impl/sglang_backend.py").read_text()
    diffusion_source = ROOT.joinpath("role_impl/diffusion_backend.py").read_text()
    assert "class LanceLlmBackend(SglangBackend)" in backend_source
    assert "class LanceDiffusionBackend(DiffusionV2RoleBase)" in diffusion_source
    assert "compute_flow.diffusion" not in backend_source
    assert "compute_flow.llm" not in diffusion_source
    assert (
        "role_impl.diffusion_backend.LanceDiffusionBackend"
        in ROOT.joinpath("resource.yaml").read_text()
    )
    assert LanceForCausalLM.supports_lance_generation_route is True
    model_source = ROOT.joinpath("role_impl/modeling/lance.py").read_text()
    for contract in (
        "DualRouteModel",
        "llm2vae",
        "vae2llm",
        "time_embedder",
        "latent_pos_embed",
        "build_lance_custom_mask",
    ):
        assert contract in model_source
    assert issubclass(LanceDecoderRole, VaeDecoderRole)


def test_cache_dit_is_not_bypassed_by_cross_request_physical_batching():
    backend = SimpleNamespace(
        memory_manager=object(), model_path="/model", _model_class="Lance"
    )
    bundle = SimpleNamespace(orchestrator=object())
    with mock.patch.object(
        lance_diffusion_backend,
        "build_paged_sglang_runtime",
        return_value=bundle,
    ) as build:
        orchestrator = LanceDiffusionBackend._build_diffusion_orchestrator(
            backend,
            {"llm_backbone_params": {"max_running_requests": 4}},
        )

    assert orchestrator is bundle.orchestrator
    assert build.call_args.kwargs["max_request_batch_size"] == 1


def test_lance_vision_split_publishes_one_cpu_bundle():
    hook = object.__new__(LanceVisionEncoderHook)
    batch = VisionEncoderBatch(
        tensors={},
        token_lengths=torch.tensor([2], dtype=torch.int32),
        metadata={"grids": [torch.tensor([[1, 2, 4]], dtype=torch.int64)]},
    )

    result = hook.split(torch.ones((2, 8), dtype=torch.bfloat16), batch)[0]

    assert result.embedding.device.type == "cpu"
    assert result.auxiliary["vit_grid_thw"].device.type == "cpu"
    assert result.auxiliary["vit_grid_thw"].dtype == torch.int32
    assert declared_output_device(result.embedding) == "cpu"
    assert declared_output_device(result.auxiliary["vit_grid_thw"]) == "cpu"


def test_lance_vae_roles_only_construct_their_owned_branch():
    with torch.device("meta"):
        encoder = build_wan_vae(
            mode="encoder", temperal_downsample=[False, True, True]
        )
        decoder = build_wan_vae(
            mode="decoder", temperal_downsample=[False, True, True]
        )
        full = build_wan_vae(
            mode="full", temperal_downsample=[False, True, True]
        )

    encoder_names = set(encoder.state_dict())
    decoder_names = set(decoder.state_dict())
    assert not encoder_names & decoder_names
    assert encoder_names | decoder_names == set(full.state_dict())
    assert hasattr(encoder, "encoder") and not hasattr(encoder, "decoder")
    assert not hasattr(decoder, "encoder") and hasattr(decoder, "decoder")

    encoder_source = ROOT.joinpath("role_impl/vae_hook.py").read_text()
    decoder_source = ROOT.joinpath("role_impl/decoder.py").read_text()
    vision_source = ROOT.joinpath("role_impl/vision_hook.py").read_text()
    assert 'mode="encoder"' in encoder_source
    assert 'mode="decoder"' in decoder_source
    for source in (encoder_source, decoder_source, vision_source):
        assert "model_loader=self.load_managed_model" in source


def test_lance_decoder_restores_flattened_shared_memory_latent():
    decoder = object.__new__(LanceDecoderRole)
    request = decoder._normalize_decode_request(
        None,
        {
            "latent": torch.zeros(256, 48),
            "decode_metadata_json": {
                "height": 256,
                "width": 256,
                "num_frames": 1,
            },
        },
    )
    assert request.latent.shape == (1, 16, 16, 48)

    try:
        decoder._normalize_decode_request(
            None,
            {
                "latent": torch.zeros(255, 48),
                "decode_metadata_json": {"height": 256, "width": 256},
            },
        )
    except ValueError as exc:
        assert "does not match decode metadata" in str(exc)
    else:
        raise AssertionError("mismatched Lance latent length must fail")


def test_lance_decoder_recognizes_public_and_internal_video_tasks():
    for task in (
        "text2video", "image2video", "video2video",
        "t2v", "i2v", "video_edit",
    ):
        assert LanceDecoderRole._is_video_task({"task": task})
    assert not LanceDecoderRole._is_video_task({"task": "text2img"})


def test_lance_materializes_data_uri_for_path_only_upstream_dataset():
    raw = b"not-a-real-png-but-the-adapter-must-preserve-these-bytes"
    request, paths = _materialize_data_uri_media({
        "image": "data:image/png;base64," + base64.b64encode(raw).decode(),
        "prompt": "test",
    })
    try:
        assert request["prompt"] == "test"
        assert Path(request["image"]).suffix == ".png"
        assert Path(request["image"]).read_bytes() == raw
    finally:
        for path in paths:
            path.unlink(missing_ok=True)


def test_lance_condition_vae_discards_validation_target_row(monkeypatch):
    hook = object.__new__(LanceVaeEncoderHook)
    hook.model_path = "unused"
    hook.tokenizer = object()
    hook.new_token_ids = {}
    hook.config = {}
    source = torch.ones(1, 3, 8, 8)
    target = torch.zeros(1, 3, 8, 8)
    monkeypatch.setattr(
        lance_vae_hook,
        "build_request_batch",
        lambda *args, **kwargs: (
            {
                "padded_videos": [source, target],
                "video_sizes": torch.tensor([[1, 8, 8], [1, 8, 8]]),
            },
            None,
            None,
        ),
    )
    monkeypatch.setattr(
        lance_vae_hook,
        "request_payload",
        lambda options, payload: {"payload": payload},
    )
    prepared = hook.prepare("reference", {"vae_count": 1, "seed": 42})
    assert len(prepared.videos) == 1
    assert prepared.videos[0] is source
    assert prepared.video_sizes.tolist() == [[1, 8, 8]]


def test_lance_vae_split_publishes_cross_role_bundle_on_cpu():
    hook = object.__new__(LanceVaeEncoderHook)
    hook.hidden_size = 4
    batch = VaeEncoderBatch(
        tensors={},
        lengths=torch.tensor([1]),
        metadata={"sizes": [torch.tensor([[1, 8, 8]])]},
    )
    result = hook.split(
        (
            torch.ones(1, 1, 1, 1, 4),
            torch.ones(1, 1, 1, 1, 48),
        ),
        batch,
    )[0]

    assert result.embeddings.device.type == "cpu"
    assert result.spatial_shapes.device.type == "cpu"
    assert result.auxiliary["vae_video_sizes"].device.type == "cpu"
    assert result.auxiliary["vae_raw_latents"].device.type == "cpu"
    assert declared_output_device(result.embeddings) == "cpu"
    assert declared_output_device(result.auxiliary["vae_raw_latents"]) == "cpu"


def test_lance_i2v_uses_source_vae_as_fixed_target_first_frame():
    request = {
        "task": "image2video",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "the fox looks up"},
                {"type": "image_url", "image_url": {"url": "/tmp/fox.png"}},
            ],
        }],
        "diffusion_params": {
            "height": 32, "width": 32, "num_frames": 9, "task": "i2v",
        },
    }
    from omni_flow.examples.lance_pipeline.tests.test_lance_pipeline_native_request import native_frames
    frames = native_frames(request)
    assert len(frames) == 1
    frame = frames[0]
    assert json.loads(frame["lance_modality_kinds_json"])["kinds"] == []
    assert frame["init_vae_count"] == 1
    assert frame["vae_image"] == "/tmp/fox.png"
    encoder_request = json.loads(frame["lance_encoder_request_json"])
    assert encoder_request["_normalized_task"] == "image2video"
    assert encoder_request["num_frames"] == 9
    assert not {
        "init_vae_image",
        "init_vae_encoder_request_json",
        "init_vae_diffusion_params",
    }.intersection(frame)

    source = torch.arange(1 * 3 * 2 * 2 * 4, dtype=torch.float32).reshape(
        1, 3, 2, 2, 4
    )
    source = source.repeat_interleave(12, dim=-1)
    numerics = object.__new__(_LanceNumerics)
    numerics.kv_planner = SimpleNamespace(forward=lambda plans, callback, **kwargs: callback(**kwargs))
    numerics.runtime = SimpleNamespace(device=torch.device("cpu"))
    values = {
        "token_frames": 3, "token_height": 2, "token_width": 2,
        "task": "i2v", "init_latents": source,
        "joined_modality_codes": torch.tensor([], dtype=torch.int32),
        "denoising_strength": 1.0,
    }
    latent, update_mask = numerics._prepare_latent(
        SimpleNamespace(sampling=SimpleNamespace(seed=42)), values
    )
    torch.testing.assert_close(latent[:, :1], source.to(torch.bfloat16)[:, :1])
    assert not update_mask[0].any()
    assert update_mask[1:].all()
    assert not torch.equal(latent[:, 1:], source.to(torch.bfloat16)[:, 1:])


def test_lance_edit_noise_matches_upstream_target_rng():
    numerics = object.__new__(_LanceNumerics)
    numerics.kv_planner = SimpleNamespace(forward=lambda plans, callback, **kwargs: callback(**kwargs))
    numerics.runtime = SimpleNamespace(device=torch.device("cpu"))
    values = {
        "token_frames": 3, "token_height": 2, "token_width": 2,
        "task": "video_edit", "init_latents": None,
        "joined_modality_codes": torch.tensor(
            [2] * 12 + [-1, 0, 4], dtype=torch.int32
        ),
        "denoising_strength": 1.0,
    }
    latent, _update_mask = numerics._prepare_latent(
        SimpleNamespace(sampling=SimpleNamespace(seed=42)), values
    )
    generator = torch.Generator(device="cpu").manual_seed(42)
    expected = torch.randn(
        (1, 3, 2, 2, 48), generator=generator, dtype=torch.bfloat16
    )
    torch.testing.assert_close(
        latent, expected
    )


def test_lance_edit_target_geometry_follows_preprocessed_source():
    query = torch.tensor([3] + [5] * 12 + [4], dtype=torch.int32)
    params, aligned = _align_edit_target_to_source(
        {
            "task": "video_edit",
            "num_frames": 9,
            "height": 32,
            "width": 32,
        },
        query,
        torch.tensor([[6, 30, 53]], dtype=torch.int32),
    )
    assert params["token_frames"] == 6
    assert params["token_height"] == 30
    assert params["token_width"] == 53
    assert params["num_frames"] == 21
    assert params["height"] == 480
    assert params["width"] == 848
    assert isinstance(aligned, tuple)
    assert len(aligned) == 6 * 30 * 53 + 2
    assert int(aligned[0]) == 3
    assert set(aligned[1:-1]) == {5}
    assert int(aligned[-1]) == 4


def test_lance_non_edit_geometry_ignores_source_shape():
    query = torch.tensor([3, 5, 4], dtype=torch.int32)
    params = {"task": "i2v", "num_frames": 9}
    actual_params, actual_query = _align_edit_target_to_source(
        params, query, torch.tensor([[6, 30, 53]])
    )
    assert actual_params == params
    assert actual_query is query


def test_lance_zero_seed_is_deterministic():
    numerics = object.__new__(_LanceNumerics)
    numerics.kv_planner = SimpleNamespace(forward=lambda plans, callback, **kwargs: callback(**kwargs))
    numerics.runtime = SimpleNamespace(device=torch.device("cpu"))
    values = {
        "token_frames": 1,
        "token_height": 2,
        "token_width": 2,
        "task": "text2img",
        "init_latents": None,
        "joined_modality_codes": torch.tensor([], dtype=torch.int32),
        "denoising_strength": 1.0,
    }
    request = SimpleNamespace(sampling=SimpleNamespace(seed=0))

    first, _ = numerics._prepare_latent(request, values)
    second, _ = numerics._prepare_latent(request, values)

    torch.testing.assert_close(first, second)


def test_lance_batch_forward_packs_distinct_requests_into_one_model_call(
    monkeypatch,
):
    class Runtime:
        device = torch.device("cpu")
        model_config = {"hidden_size": 4, "lance_max_latent_size": 64}

        def __init__(self):
            self.calls = []

        async def forward_async(self, **kwargs):
            self.calls.append(kwargs)
            element_count = 1
            for dimension in kwargs["output_shape"]:
                element_count *= dimension
            return torch.arange(
                element_count, dtype=torch.bfloat16
            ).reshape(kwargs["output_shape"])

    numerics = object.__new__(_LanceNumerics)
    async def forward_async(plans, callback, **kwargs):
        return await callback(**kwargs)
    numerics.kv_planner = SimpleNamespace(forward_async=forward_async)
    runtime = Runtime()
    numerics.runtime = runtime
    numerics._layouts = {}
    numerics._slot_plans = {}

    def make_plan(digest, *, step, prefix_len, derived_lens, slot_base):
        query_len = 4
        latent = torch.zeros((1, 1, 1, 2, 48), dtype=torch.bfloat16)
        rows = []
        for index, length in enumerate(derived_lens):
            rows.append({
                "ids": torch.arange(length, dtype=torch.int32),
                "modalities": torch.zeros(length, dtype=torch.int32),
                "positions": torch.zeros((length, 3), dtype=torch.long),
                "blocks": torch.full((length,), -1, dtype=torch.long),
                "fill": torch.zeros(length, dtype=torch.bool),
                "embeds": torch.zeros((length, 4), dtype=torch.bfloat16),
                "source_positions": torch.zeros((query_len, 3), dtype=torch.long),
            })
        layout = {
            "prefix_rows": rows,
            "update_mask": torch.ones(2, dtype=torch.bool),
            "cond_source_positions": torch.zeros((query_len, 3), dtype=torch.long),
        }
        private = [query_len] + [query_len + length for length in derived_lens]
        slot_count = sum(private)
        numerics._layouts[digest] = layout
        numerics._slot_plans[digest] = SimpleNamespace(
            slot_ids=torch.arange(
                slot_base, slot_base + slot_count, dtype=torch.long
            ),
            prefix_slot_ids=torch.arange(
                slot_base + 100, slot_base + 100 + prefix_len, dtype=torch.long
            ),
        )
        values = {
            "branch_names": ("cond", "text_uncond", "image_uncond"),
            "query_row": torch.arange(query_len, dtype=torch.int32),
            "prefix_len": prefix_len,
        }
        schedule = SimpleNamespace(
            steps=(SimpleNamespace(sigma=0.75), SimpleNamespace(sigma=0.25))
        )
        inputs = [
            SimpleNamespace(spec=SimpleNamespace(name="condition.ready"), value=values),
            SimpleNamespace(spec=SimpleNamespace(name="latent.loop"), value=latent),
            SimpleNamespace(spec=SimpleNamespace(name="timestep.schedule"), value=schedule),
        ]
        return SimpleNamespace(
            plan_id=f"plan-{digest}",
            request_generation=SimpleNamespace(digest=digest),
            rows=(SimpleNamespace(inputs=inputs, metadata={"step_index": step}),),
            operation=SimpleNamespace(outputs=(SimpleNamespace(name="noise"),)),
        )

    first = make_plan(
        "first", step=0, prefix_len=1, derived_lens=(2, 3), slot_base=0
    )
    second = make_plan(
        "second", step=1, prefix_len=2, derived_lens=(1, 4), slot_base=1000
    )
    monkeypatch.setattr(
        lance_diffusion_backend,
        "ArtifactValue",
        lambda spec, value: SimpleNamespace(spec=spec, value=value),
    )

    result = asyncio.run(numerics.batch_forward_async(
        runtime, SimpleNamespace(batch_id="physical-c4", plans=(first, second))
    ))

    # Only the first-step request contributes its two unconditional prefix
    # rows, then both requests (six CFG rows) share one packed model call.
    assert len(runtime.calls) == 2
    prefix_call, model_call = runtime.calls
    assert prefix_call["seq_lens"] == [2, 3]
    assert model_call["seq_lens"] == [5, 6, 7, 6, 5, 8]
    assert model_call["req_pool_indices"] == list(range(6))
    assert set(model_call["extras"]["lance_noise_block_ids"].tolist()) == set(
        range(6)
    )
    assert model_call["rid"] == "physical-c4"
    assert set(result) == {"plan-first", "plan-second"}
    assert all(len(result[key]) == 3 for key in result)
    assert all(
        row[0].value.shape == (1, 1, 2, 48)
        for rows in result.values()
        for row in rows
    )

    source = (ROOT / "role_impl/diffusion_backend.py").read_text()
    assert '"first_step": step == 0' not in source
    assert '"packing": "lance-variable-sequence-v1"' in source
    assert '"step_index": int(step)' not in source


def test_lance_encoder_resolution_tracks_requested_image_size():
    from omni_flow.examples.lance_pipeline.role_impl import source as lance_source

    _model, _data, inference = lance_source.build_arguments(
        str(ROOT / "fake-video-model"),
        {
            "_normalized_task": "img2img",
            "height": 256,
            "width": 256,
            "num_frames": 1,
        },
    )
    assert inference.resolution == "image_256res"


def test_lance_runtime_does_not_require_external_source_checkout(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_LANCE_SOURCE", "/path/that/must/not/be-used")
    from omni_flow.examples.lance_pipeline.role_impl import source

    assert not hasattr(source, "activate_source")
    assert "OMNI_FLOW_LANCE_SOURCE" not in (ROOT / "config.yaml").read_text()
    assert "OMNI_FLOW_LANCE_SOURCE" not in (ROOT / "start.sh").read_text()


def test_lance_start_uses_a_model_scoped_shared_memory_prefix():
    source = (ROOT / "start.sh").read_text()
    assert "OMNI_FLOW_SHM_PREFIX" in source
    assert "/dev/shm/omni_flow_${USER}_lance" in source


def test_lance_launcher_defaults_to_the_official_image_checkpoint():
    source = (ROOT / "start.sh").read_text()
    assert 'MODE="image"' in source
    assert 'DEFAULT_MODEL="Lance_3B"' in source
    assert 'DEFAULT_WEBUI_CONFIG="${SCRIPT_DIR}/webui/model_image.yaml"' in source
    assert 'DEFAULT_WEBUI_CONFIG="${SCRIPT_DIR}/webui/model.yaml"' in source


def test_video_service_graph_set_has_role_and_global_parameter_owners():
    parsers = assemble_graph_parsers(
        [
            str(ROOT / "graph_image.py"),
            str(ROOT / "graph_video.py"),
            str(ROOT / "graph_understand.py"),
        ],
        role_label="lance-video-service",
    )
    assert set(parsers) == {"generate_image", "generate_video", "understand"}


def test_combined_service_graph_set_shares_role_and_global_parameter_owners():
    parsers = assemble_graph_parsers(
        [
            str(ROOT / "graph_image.py"),
            str(ROOT / "graph_video.py"),
            str(ROOT / "graph_understand.py"),
        ],
        role_label="lance-combined-service",
    )
    assert set(parsers) == {"generate_image", "generate_video", "understand"}


def test_generation_graphs_use_global_cond_kv_and_compile():
    for graph in ("graph_image.py", "graph_video.py", "graph_understand.py"):
        path = ROOT / graph
        compiled = compile_graph(GraphParser(str(path)).structured_graph)
        assert compiled.groups
    for graph in ("graph_image.py", "graph_video.py"):
        source = ROOT.joinpath(graph).read_text()
        assert "cond_kv" not in source
        assert "cfg_text_kv" not in source
        assert "cfg_img_kv" not in source
        assert "llm.generate" in source
        assert "as_llm_prefill" not in source
        assert "diffusion.generate_image" in source
        assert "vae_decoder.decode" in source
        assert "activate_by_count" in source
        if graph == "graph_video.py":
            # I2V keeps its source first frame inside the target latent.
            assert "init_latents" in source
        else:
            assert "init_latents" not in source
        for current_edge in (
            "joined_input_ids",
            "joined_hash_ids",
            "joined_emb",
            "input_start_len",
            "lance_modality_codes",
            "lance_forward_position_ids",
        ):
            assert current_edge in source

    understand = ROOT.joinpath("graph_understand.py").read_text()
    assert '"assemble_input": True' in understand
    assert "activate_by_count" in understand
    assert "llm.generate" in understand


def test_image_decoder_uses_local_accelerator_latent_replica():
    for graph in ("graph_image.py", "graph_video.py"):
        parsed = GraphParser(str(ROOT / graph)).structured_graph
        decoder = parsed.interface_nodes["vae_decoder.interface.decode"]
        latent_inputs = [
            dependency
            for group in decoder.inputs_or
            for dependency in group
            if dependency.source_output == "latents"
        ]
        assert len(latent_inputs) == 1
        # Shared transport follows the source allocation and selects a local
        # replica; graphs must not force a host staging copy.
        assert latent_inputs[0].device == "auto"

    from omni_flow.examples.lance_pipeline.role_impl.diffusion_backend import LanceDiffusionBackend
    from omni_flow.data_flow.client.types import ACCELERATOR_REPLICAS_DEVICE

    # Residency is chosen during allocation, never by the output copy helper.
    role = object.__new__(LanceDiffusionBackend)
    role._prepared_graph_outputs = {}
    allocations = []
    async def allocate(method, **spec):
        assert method == "create_output"
        allocations.append(spec)
        return torch.empty(spec["shape"], dtype=spec["dtype"])
    role._call_memory_manager = allocate
    product = SimpleNamespace(product_id="latents", shape=(1, 2, 3), dtype="float32")
    from omni_flow.compute_flow.diffusion.identity import RequestGeneration, RequestKey
    generation = RequestGeneration(RequestKey("session", "request"), 0)
    request = SimpleNamespace(request_generation=generation, output=SimpleNamespace(products=(product,)))
    asyncio.run(role._prepare_graph_outputs(SimpleNamespace(gc_id="request", session_id="session"), request))
    assert allocations[0]["device"] == ACCELERATOR_REPLICAS_DEVICE
    assert allocations[0]["shape"] == (2, 3)
    assert role.prepared_graph_outputs(generation)["latents"].shape == (2, 3)
    resource_source = ROOT.joinpath("resource.yaml").read_text(encoding="utf-8")
    assert "hbm_capacity_gb:" not in resource_source


def test_join_counts_vae_and_vit_wire_names_before_forward_rename():
    for graph in ("graph_image.py", "graph_video.py"):
        parsed = GraphParser(str(ROOT / graph)).structured_graph
        plan = compile_graph(parsed)
        node = "llm.interface.generate"
        abc = plan.group_plan(node, ABC_MERGE_GROUP)
        assert dict(abc.count_thresholds) == {
            "image_emb": "vit_count",
            "vae_emb": "vae_count",
            "full_text_ids": 1,
        }
        assert plan.input_name_map(node) == {"vae_emb": "image_emb"}
        facets = {facet.group_id: facet for facet in abc.abc_facets}
        assert facets["input_0"].trigger_fields == {"image_emb"}
        assert facets["input_1"].trigger_fields == {"vae_emb"}
        assert facets["input_2"].trigger_fields == {"full_text_ids"}


def test_pipeline_has_no_external_runtime_imports():
    for path in ROOT.rglob("*.py"):
        if path.name == "vllm_omni_lance_benchmark.py":
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(not alias.name.startswith("vllm") for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("vllm")
    assert not ROOT.joinpath("role_impl/runtime.py").exists()
    assert not ROOT.joinpath("request_adapter.py").exists()


def test_lance_hierarchical_cfg_branch_contract():
    assert _lance_cfg_branch_names({
        "diffusion_params": {"cfg_text_scale": 4.0, "cfg_vit_scale": 2.0},
        "lance_modality_codes": torch.tensor([-1, 0, 2, 3, 4]),
    }) == ["cond", "text_uncond", "text_vision_uncond"]
    assert _lance_cfg_branch_names({
        "diffusion_params": {"cfg_text_scale": 4.0, "cfg_vit_scale": 2.0},
        "lance_modality_codes": torch.tensor([-1, 0]),
    }) == ["cond", "text_uncond"]

    modality = torch.tensor([-1, 0, 2, 3, 4, 0], dtype=torch.int32)
    text = lance_cfg_keep_mask(modality, "text_uncond")
    vision = lance_cfg_keep_mask(modality, "text_vision_uncond")
    assert text.tolist() == [True, False, True, True, True, False]
    assert vision.tolist() == [True, False, True, True, False, False]
    assert int(text.sum()) > 0 and int(vision.sum()) > 0

    ordinary = torch.tensor([[1.0], [2.0], [3.0]])
    generation = ordinary + 10
    assert route_select(
        torch.tensor([False, True, False]), ordinary, generation
    ).flatten().tolist() == [1.0, 12.0, 3.0]
    assert LanceForCausalLM._mapped_weight(
        "language_model.model.layers.0.self_attn.q_proj_moe_gen.weight"
    ) == ("model.layers.0.self_attn.qkv_proj_moe_gen.weight", "q")


def test_shared_mot_timestep_embedding_matches_loaded_weight_dtype():
    embedder = MoTTimestepEmbedder(8, frequency_embedding_size=4).to(
        dtype=torch.bfloat16
    )
    output = embedder(torch.tensor([0.25, 0.75], dtype=torch.float32))
    assert output.shape == (2, 8)
    assert output.dtype == torch.bfloat16


def test_lance_route_and_position_cache_axes_are_input_only():
    backend = object.__new__(LanceLlmBackend)
    config = {
        "request_cache_name_dtype_dim": [],
        "request_cache_input_names": [],
        "request_cache_output_names": [],
    }

    backend._configure_request_cache_config(
        config,
        model_dtype="bfloat16",
        model_hidden_size=2048,
    )
    for name in ("lance_modality_codes", "lance_forward_position_ids"):
        assert name in config["request_cache_input_names"]
        assert name not in config["request_cache_output_names"]


def _call_lance_prompt(monkeypatch, request):
    # Exercise the production byte-only native service ABI, preserving the
    # original layout goldens after removal of Python business overrides.
    monkeypatch.syspath_prepend(str(ROOT.parents[1] / "data_flow/tests/native_python"))
    from native_service_probe import calls
    backend = object.__new__(LanceLlmBackend)
    declaration, service = backend._native_prompt_hook()
    assert declaration["history_only"] is False
    assert declaration["metadata_fields"] == ["prefill_atomic_ranges"]
    result = json.loads(calls(service, [json.dumps(request).encode()])[0])
    assert result["version"] == 1 and "error" not in result, result
    return result


def test_lance_join_rebuilds_token_modalities_from_compact_layout(monkeypatch):
    result = _call_lance_prompt(monkeypatch, {
        "version": 1,
        "input_ids": list(range(9)),
        "history_rows": 0,
        "history_metadata": {},
        "assembled": False,
        "input_context": {"joined_ranges": [[[4, 7]]]},
        "controls": {
            "lance_modality_kinds_json": {
                "version": 1, "system_end": 2,
                "kinds": ["cond_vae_image"], "text_ranges": [[6, 7]],
            },
            "modality_offset": [4], "modality_source_length": [1],
            "vae_spatial_shapes": [[1, 1, 3]],
        },
    })
    assert result["fields"]["lance_modality_codes"] == [-1, -1, -1, 2, 2, 2, 2, 2, 0]
    expected_positions = torch.tensor([
        [0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3],
        [4, 4, 4], [4, 4, 5], [4, 4, 6], [7, 7, 7], [8, 8, 8],
    ])
    torch.testing.assert_close(torch.tensor(result["fields"]["lance_forward_position_ids"]),
                               expected_positions, rtol=0, atol=0)
    assert result["metadata"]["prefill_atomic_ranges"] == [[3, 8]]


def test_lance_vit_mrope_matches_qwen_merge_and_shift():
    codes = torch.tensor([0, 4, 4, 4, 4, 4, 4, 0, 0])
    actual = _build_lance_mrope_positions(
        9,
        codes,
        [{"inner_start": 2, "inner_end": 6, "shape": [1, 4, 4]}],
    )
    expected = torch.tensor([
        [0, 0, 0], [1000, 1, 1],
        [1001, 2, 2], [1001, 2, 3],
        [1001, 3, 2], [1001, 3, 3],
        [1003, 4, 4], [5, 5, 5], [6, 6, 6],
    ])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_lance_source_vae_positions_cover_the_complete_target_block():
    codes = torch.tensor([-1, 2, 2, 2, 2, 0])
    positions = torch.arange(18).reshape(6, 3)
    selected = _source_vae_mrope_positions(
        codes, positions, 4, device=torch.device("cpu")
    )
    torch.testing.assert_close(selected, positions[1:5], rtol=0, atol=0)
    assert _source_vae_mrope_positions(
        codes, positions, 3, device=torch.device("cpu")
    ) is None


def test_lance_vae_markers_keep_the_language_route():
    route = LanceForCausalLM._route_mask(
        torch.tensor([151652, 151656, 151656, 151653]),
        {"lance_modality_codes": torch.tensor([2, 2, 2, 2])},
    )
    assert route.tolist() == [False, True, True, False]


class _OfficialT2ITokenizerFixture:
    """Small fixture cut from the Lance_3B Qwen tokenizer."""

    _special_ids = {
        "<|im_start|>": 151644,
        "<|im_end|>": 151645,
        "<|vision_start|>": 151652,
        "<|vision_end|>": 151653,
        "<|video_pad|>": 151656,
    }
    _encoded = {
        "system\nDescribe the image by detailing the color, quantity, text, "
        "shape, size, texture, spatial relationships of the objects and "
        "background:": [
            8948, 198, 74785, 279, 2168, 553, 44193, 279, 1894, 11,
            12194, 11, 1467, 11, 6083, 11, 1379, 11, 10434, 11, 27979,
            11871, 315, 279, 6171, 323, 4004, 25,
        ],
        "\n": [198],
        "user\n": [872, 198],
        "A red fox sitting in a snowy forest": [
            32, 2518, 38835, 11699, 304, 264, 89773, 13638,
        ],
        "assistant\n": [77091, 198],
    }

    def convert_tokens_to_ids(self, literal):
        return self._special_ids[literal]

    def encode(self, value, add_special_tokens=False):
        assert add_special_tokens is False
        return list(self._encoded[value])


def test_lance_t2i_prompt_tokens_match_official_validation_dataset():
    backend = object.__new__(LanceLlmBackend)
    request = {
        "task": "text2img",
        "mode": "text2img",
        "messages": [{
            "role": "user",
            "content": "A red fox sitting in a snowy forest",
        }],
        "diffusion_params": {
            "height": 256,
            "width": 256,
            "num_frames": 1,
        },
    }
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
    from omni_flow.examples.lance_pipeline.tests.test_lance_pipeline_native_request import native_frames
    # Export the same recorded official encodings as a Rust tokenizer fixture.
    encoded = _OfficialT2ITokenizerFixture._encoded
    vocab = {f"id{value}": value for row in encoded.values() for value in row}
    vocab["unk"] = 0
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="unk"))
    tokenizer.normalizer = normalizers.Sequence([
        normalizers.Replace(text, " ".join(f"id{value}" for value in row))
        for text, row in sorted(encoded.items(), key=lambda item: -len(item[0]))])
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    frame = native_frames(request, tokenizer)[-1]
    ids = frame["full_text_ids"]
    assert ids == [
        151644, 8948, 198, 74785, 279, 2168, 553, 44193, 279, 1894,
        11, 12194, 11, 1467, 11, 6083, 11, 1379, 11, 10434, 11,
        27979, 11871, 315, 279, 6171, 323, 4004, 25, 151645, 198,
        151644, 872, 198, 32, 2518, 38835, 11699, 304, 264, 89773,
        13638, 151645, 198, 151644, 77091, 198,
    ]
    assert json.loads(frame["lance_modality_kinds_json"])["text_ranges"] == [[34, 42]]
    assert json.loads(frame["dynamic_input_ids"])[0] == (
        [151652] + [151656] * 256 + [151653]
    )


def test_lance_dynamic_mrope_matches_official_qwen_grid_positions():
    actual = _LanceNumerics._dynamic_mrope_positions(
        prefix_len=47,
        frames=1,
        height=16,
        width=16,
        device=torch.device("cpu"),
    )
    expected = torch.tensor(
        [[47, 47, 47]]
        + [[48, 48 + h, 48 + w] for h in range(16) for w in range(16)]
        + [[64, 64, 64]],
        dtype=torch.long,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_lance_sampling_defaults_match_official_model_config():
    backend = object.__new__(LanceLlmBackend)
    request = {"task": "text2img"}
    from omni_flow.examples.lance_pipeline.tests.test_lance_pipeline_native_request import native_frames
    diffusion = json.loads(native_frames(request)[-1]["diffusion_params"])
    assert diffusion["timestep_shift"] == 3.0
    assert diffusion["cfg_interval"] == [0.4, 1.0]

    schedule = build_lance_schedule(2)
    torch.testing.assert_close(
        torch.tensor([step.sigma for step in schedule.steps]),
        torch.tensor([1.0, 0.75]),
        rtol=0,
        atol=0,
    )


def test_lance_graph_does_not_transport_redundant_cfg_or_dense_source_plan():
    for graph in ("graph_image.py", "graph_video.py", "graph_understand.py"):
        source = ROOT.joinpath(graph).read_text()
        assert "lance_source_modalities" not in source
        assert "lance_cfg_branch_plan" not in source
        assert "lance_layout_json" not in source
        assert "lance_encoder_request_json" in source
    assert '"vae_spatial_shapes": "edit_source_shapes"' in ROOT.joinpath(
        "graph_image.py"
    ).read_text()
    assert '"vae_spatial_shapes": "edit_source_shapes"' in ROOT.joinpath(
        "graph_video.py"
    ).read_text()


def test_lance_encoder_request_is_compact_and_has_upstream_task_name():
    compact = _compact_encoder_request({
            "task": "img2img",
            "mode": "image_edit",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "make it blue"},
                    {"type": "image_url", "image_url": {"url": "data:large"}},
                ],
            }],
            "height": 768,
            "_lance_segments": [{"payload": "data:large"}],
            "_lance_dynamic_input_ids": list(range(100)),
        })
    assert compact == {
        "_normalized_task": "img2img",
        "prompt": "make it blue",
        "height": 768,
    }
    restored = request_payload(
        {"lance_encoder_request_json": compact}, "/tmp/reference.png"
    )
    assert restored["image"] == "/tmp/reference.png"
    video = request_payload(
        {"lance_encoder_request_json": {"_normalized_task": "video2text"}},
        "/tmp/reference.mp4",
    )
    assert video["video"] == "/tmp/reference.mp4"
    try:
        request_payload(
            {"lance_encoder_request_json": {"_normalized_task": "text2img"}},
            "/tmp/unexpected.png",
        )
    except ValueError as error:
        assert "source-free task" in str(error)
    else:
        raise AssertionError("source-free task accepted an encoder payload")


def test_lance_custom_mask_consumes_the_namespaced_stage_fields():
    forward = SimpleNamespace(
        request_cache_input={},
        extra={
            "lance_attention_block_ids": torch.tensor([7, 7, 7]),
            "lance_noise_block_ids": torch.tensor([3, 3, 3]),
            "custom_mask_required": True,
        },
        seq_lens=torch.tensor([3], dtype=torch.int32),
        extend_seq_lens=torch.tensor([3], dtype=torch.int32),
    )
    ctx = SimpleNamespace(
        device=torch.device("cpu"), mask_indptr_buf=None,
        enable_deterministic=False,
    )
    compact = build_lance_custom_mask(
        forward, torch.tensor([0, 3], dtype=torch.int32), 1, ctx
    )
    assert compact.full_attention
    mask, indptr = materialize_compact_attention_mask(
        compact,
        torch.tensor([0, 3], dtype=torch.int32),
        forward.seq_lens,
        forward.extend_seq_lens,
    )
    # Same full/noise block is bidirectional, including upper-triangular cells.
    assert mask.reshape(3, 3).all()
    assert indptr.tolist() == [0, 9]

    # Dynamic queries can all read the frozen prefix while remaining full
    # attention inside their own noise block.
    forward.seq_lens = torch.tensor([5], dtype=torch.int32)
    compact = build_lance_custom_mask(
        forward, torch.tensor([0, 3], dtype=torch.int32), 1, ctx
    )
    mask, indptr = materialize_compact_attention_mask(
        compact,
        torch.tensor([0, 3], dtype=torch.int32),
        forward.seq_lens,
        forward.extend_seq_lens,
    )
    assert mask.reshape(3, 5).all()
    assert indptr.tolist() == [0, 15]


def test_lance_uncond_prefixes_use_independent_local_prefill_owners():
    source = ROOT.joinpath("role_impl/diffusion_backend.py").read_text()
    assert "def _prefill_uncond_batch" in source
    assert "PagedKVBranch(name" in source
    assert "prefix_slot_ids=torch.cat(tuple(prefix_slots))" in source


def test_lance_prefill_hook_marks_registered_buffers_as_in_place():
    from omni_flow.examples.lance_pipeline.role_impl.modeling.lance import (
        LANCE_ATTENTION_BLOCK_IDS_KEY,
        LANCE_FORWARD_POSITIONS_KEY,
        LANCE_MODALITY_CODES_KEY,
        LANCE_NOISE_BLOCK_IDS_KEY,
        fill_lance_input_buffer_prefill,
    )

    buffers = {
        LANCE_FORWARD_POSITIONS_KEY: torch.zeros((2, 3), dtype=torch.long),
        LANCE_MODALITY_CODES_KEY: torch.zeros((2, 1), dtype=torch.int32),
        LANCE_ATTENTION_BLOCK_IDS_KEY: torch.zeros((2, 1), dtype=torch.long),
        LANCE_NOISE_BLOCK_IDS_KEY: torch.zeros((2, 1), dtype=torch.long),
    }
    req = SimpleNamespace(input_extra_infos={})
    result = fill_lance_input_buffer_prefill(
        buffers=buffers,
        req=req,
        history_offset=0,
        buffer_offset=0,
        length=2,
    )
    assert all(result[key] is True for key in buffers)
    assert result["custom_mask_required"] is True


def test_lance_prefill_preserves_post_visual_text_mrope():
    from omni_flow.examples.lance_pipeline.role_impl.modeling.lance import (
        LANCE_ATTENTION_BLOCK_IDS_KEY,
        LANCE_FORWARD_POSITIONS_KEY,
        LANCE_MODALITY_CODES_KEY,
        LANCE_NOISE_BLOCK_IDS_KEY,
        fill_lance_input_buffer_prefill,
    )

    # The last text token follows a visual block at absolute offset 4, but its
    # official Qwen mRoPE coordinate resumes from the visual grid at 3.
    expected = torch.tensor(
        [[0, 0, 0], [1, 1, 1], [1, 1, 1], [1, 1, 2], [3, 3, 3]],
        dtype=torch.long,
    )
    buffers = {
        LANCE_FORWARD_POSITIONS_KEY: expected.clone(),
        LANCE_MODALITY_CODES_KEY: torch.tensor(
            [[-1], [4], [4], [4], [0]], dtype=torch.int32
        ),
        LANCE_ATTENTION_BLOCK_IDS_KEY: torch.empty((5, 1), dtype=torch.long),
        LANCE_NOISE_BLOCK_IDS_KEY: torch.empty((5, 1), dtype=torch.long),
    }
    req = SimpleNamespace(input_extra_infos={})
    fill_lance_input_buffer_prefill(
        buffers=buffers,
        req=req,
        history_offset=0,
        buffer_offset=0,
        length=5,
    )
    torch.testing.assert_close(buffers[LANCE_FORWARD_POSITIONS_KEY], expected)
    assert buffers[LANCE_FORWARD_POSITIONS_KEY][-1].tolist() == [3, 3, 3]


def test_lance_kv_match_rolls_back_from_inside_visual_block(monkeypatch):
    import omni_flow_data_flow_v2_native as native
    result = _call_lance_prompt(monkeypatch, {
        "version": 1, "input_ids": [], "history_rows": 30,
        "assembled": True, "controls": {},
        "history_metadata": {"lance": {"version": 1, "blocks": [
            {"start": 5, "end": 17, "attention": "full"},
            {"start": 20, "end": 25, "attention": "full"},
        ]}},
    })
    ranges = result["metadata"]["prefill_atomic_ranges"]
    assert ranges == [[5, 17], [20, 25]]
    # CausalPolicy's atomic-prefix planner delegates to this same shared Rust
    # sequence kernel; a partial visual block must rewind to its start.
    metadata = {"atomic_groups": [{"start": a, "end": b} for a, b in ranges]}
    assert native.constrain_atomic_prefix(12, metadata) == 5
    assert native.constrain_atomic_prefix(17, metadata) == 17
    assert native.constrain_atomic_prefix(19, metadata) == 19


def test_webui_covers_image_and_video_tasks():
    import yaml

    image = ROOT.joinpath("webui/model_image.yaml").read_text()
    video = ROOT.joinpath("webui/model_video.yaml").read_text()
    combined = ROOT.joinpath("webui/model.yaml").read_text()
    for model in ("lance-text2img", "lance-image-edit", "lance-image-understand"):
        assert model in image
    for model in (
        "lance-text2video",
        "lance-image2video",
        "lance-video-edit",
        "lance-video-understand",
    ):
        assert model in video
    for model in (
        "lance-text2img", "lance-image-edit", "lance-image-understand",
        "lance-text2video", "lance-image2video", "lance-video-edit",
        "lance-video-understand",
    ):
        assert model in combined
    image_manifest = yaml.safe_load(image)
    video_manifest = yaml.safe_load(video)
    combined_manifest = yaml.safe_load(combined)
    for path, manifest in (
        (ROOT / "webui/model_image.yaml", image_manifest),
        (ROOT / "webui/model_video.yaml", video_manifest),
        (ROOT / "webui/model.yaml", combined_manifest),
    ):
        EntryImpl._validate_webui_models(manifest["models"], path)
        generation_parameters = {
            item["id"]
            for model in manifest["models"]
            if model["task"] in {"generation", "editing"}
            for item in model.get("parameters", [])
        }
        assert {
            "cfg_vit_scale", "timestep_shift", "cfg_renorm_min",
            "cfg_renorm_type",
        }.issubset(generation_parameters)
    routes = {
        model["id"]: model["request_defaults"]["graph_name"]
        for model in image_manifest["models"] + video_manifest["models"]
    }
    assert routes == {
        "lance-text2img": "generate_image",
        "lance-image-edit": "generate_image",
        "lance-image-understand": "understand",
        "lance-text2video": "generate_video",
        "lance-image2video": "generate_video",
        "lance-video-edit": "generate_video",
        "lance-video-understand": "understand",
    }
    combined_by_id = {model["id"]: model for model in combined_manifest["models"]}
    expected_multi_turn = {
        "lance-text2img": False,
        "lance-image-edit": True,
        "lance-image-understand": False,
        "lance-text2video": False,
        "lance-image2video": False,
        "lance-video-edit": True,
        "lance-video-understand": False,
    }
    assert {
        model_id: model["capabilities"]["multi_turn"]
        for model_id, model in combined_by_id.items()
    } == expected_multi_turn
    assert {
        model["id"]: model["capabilities"]["multi_turn"]
        for model in image_manifest["models"] + video_manifest["models"]
    } == expected_multi_turn
    assert combined_by_id["lance-image-edit"]["constraints"]["attachments"]["image"] == {"min": 1, "max": 1}
    assert combined_by_id["lance-video-edit"]["constraints"]["attachments"]["video"] == {"min": 1, "max": 1}

    # The 256x256/9-frame setting is useful for fast numerical parity checks,
    # but the released video checkpoint can produce severely cropped subjects
    # at that size.  Product-facing presets stay on the official 480p regime.
    for manifest in (video_manifest, combined_manifest):
        for model in manifest["models"]:
            if model["id"] not in {
                "lance-text2video", "lance-image2video", "lance-video-edit",
            }:
                continue
            dimensions = {
                item["id"]: item for item in model.get("parameters", [])
            }
            assert dimensions["height"]["min"] >= 480
            assert dimensions["width"]["min"] >= 480
            assert dimensions["num_frames"]["min"] >= 5


def test_lance_start_allows_full_480p_video_runtime():
    source = ROOT.joinpath("start.sh").read_text()
    assert '__OMNI_FLOW_SEND_TIMEOUT__:-3600' in source


def test_entry_and_native_request_use_common_graph_adapter():
    assert issubclass(Entry, EntryImpl)
    assert Entry.WEBUI_API == "openai_chat"
    image = build_payload(task="text2img", prompt="a paper boat")
    assert image["name"] == "generate_image"
    video = build_payload(task="text2video", prompt="a paper boat", num_frames=61)
    assert video["name"] == "generate_video"
    assert video["input_params"]["input_request"]["num_frames"] == 61
    assert video["timeout"] == 3600
    assert build_payload(
        task="text2video", prompt="a paper boat", num_frames=61, timeout=7200
    )["timeout"] == 7200
    manifest = ROOT.joinpath("ci/ci.yaml").read_text(encoding="utf-8")
    assert '__OMNI_FLOW_SEND_TIMEOUT__: "7200"' in manifest
    assert (
        '__OMNI_FLOW_REMOTE_CONTEXT_HARD_ORPHAN_TTL_SEC__: "14400"'
        in manifest
    )
    assert not ROOT.joinpath("runtime.py").exists()
    assert not ROOT.joinpath("request_adapter.py").exists()
    for relative in ("entry.py", "request.py", "role_impl/source.py"):
        source = ROOT.joinpath(relative).read_text()
        assert "_mot_entry" not in source
        assert "_mot_request_utils" not in source


def test_path_only_dataset_materializes_already_read_media_bytes():
    request, paths = _materialize_data_uri_media({"image": b"image-bytes", "video": memoryview(b"video-bytes")})
    try:
        assert Path(request["image"]).read_bytes() == b"image-bytes"
        assert Path(request["video"]).read_bytes() == b"video-bytes"
        assert Path(request["image"]).suffix == ".png"
        assert Path(request["video"]).suffix == ".mp4"
    finally:
        for path in paths:
            path.unlink(missing_ok=True)


def test_materialized_media_is_cleaned_when_a_later_payload_is_invalid(tmp_path, monkeypatch):
    import pytest
    import tempfile
    from omni_flow.examples.lance_pipeline.role_impl import source
    original = tempfile.NamedTemporaryFile
    monkeypatch.setattr(source.tempfile, "NamedTemporaryFile", lambda **kwargs: original(dir=tmp_path, **kwargs))
    with pytest.raises(ValueError, match="invalid base64"):
        _materialize_data_uri_media({"image": b"pixels", "video": "data:video/mp4;base64,!!!"})
    assert list(tmp_path.iterdir()) == []


def test_materialized_media_is_cleaned_when_argument_construction_fails(tmp_path, monkeypatch):
    import pytest
    import tempfile
    from omni_flow.examples.lance_pipeline.role_impl import source
    original = tempfile.NamedTemporaryFile
    monkeypatch.setattr(source.tempfile, "NamedTemporaryFile", lambda **kwargs: original(dir=tmp_path, **kwargs))
    def fail(*args, **kwargs):
        raise ValueError("invalid request geometry")
    monkeypatch.setattr(source, "build_arguments", fail)
    with pytest.raises(ValueError, match="invalid request geometry"):
        source.build_request_batch("unused", {"image": b"pixels"}, object(), {})
    assert list(tmp_path.iterdir()) == []
