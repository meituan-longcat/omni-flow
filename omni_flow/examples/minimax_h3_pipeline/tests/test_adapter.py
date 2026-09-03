from __future__ import annotations

import json
import multiprocessing
import os
import struct
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from omni_flow.control_flow.protocol.ids import RequestKey
from omni_flow.compute_flow.utils.modeling.parallel import TensorParallelContext
from omni_flow.compute_flow.utils.modeling.weights import load_parameter

from omni_flow.compute_flow.diffusion_v2.contracts import (
    BranchInput,
    DiffusionRequest,
    DiffusionSamplingParams,
    GuidanceMode,
    OutputModality,
    OutputProductSpec,
    OutputSpec,
    RequestStreamMode,
    StreamPolicy,
)
from omni_flow.compute_flow.diffusion_v2.capabilities import (
    CapabilityManifest,
    CapabilityResult,
)
from omni_flow.compute_flow.diffusion_v2.domains import (
    BackendRef,
    BatchProfile,
    ExecutionDomainSpec,
)
from omni_flow.compute_flow.diffusion_v2.identity import FrozenParams, RequestGeneration
from omni_flow.compute_flow.diffusion_v2.program.compiler import ProgramCompiler
from omni_flow.compute_flow.diffusion_v2.program.ir import LoopRegion, SequenceRegion
from omni_flow.compute_flow.diffusion_v2.program.validator import ProgramValidator
from omni_flow.compute_flow.diffusion_v2.registry import DiffusionRegistry
from omni_flow.compute_flow.diffusion_v2.runtime.state import ArtifactValue
from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3 import (
    H3CheckpointError,
    MiniMaxH3Adapter,
    build_h3_program,
    h3_operation_catalog,
    register_minimax_h3,
)
from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.adapter import (
    H3RequestError,
)
from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.loading import (
    load_managed_h3_transformer,
    load_native_h3_transformer,
)
from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.math import (
    H3ShapePlan,
    build_dual_schedule,
    dual_euler_step,
    pack_audio_latent,
    patchify_video_latent,
    unpack_audio_tokens,
    unpatchify_video_tokens,
)
from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.native import (
    H3CacheDitState,
    H3NativeConfig,
    H3NativeDenoiserLeaf,
    H3NativeModelError,
    H3PackedForwardInput,
    MiniMaxH3NativeTransformer,
    configure_h3_compile,
)
from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.runtime import (
    H3GenerateSpec,
    H3GenerationRuntime,
    H3TextCondition,
)
from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.weights import (
    audit_h3_transformer,
)


def test_h3_implementation_is_example_owned_and_graph_keeps_thin_roles() -> None:
    repository = Path(__file__).resolve().parents[4]
    compute_root = repository / "omni_flow/compute_flow/diffusion_v2"
    assert not [
        path for path in compute_root.rglob("*.py") if "minimax_h3" in path.name
    ]
    graph = (
        repository / "omni_flow/examples/minimax_h3_pipeline/graph_generate.py"
    ).read_text(encoding="utf-8")
    for role in (
        "request_parser",
        "context",
        "diffusion",
        "muxer",
    ):
        assert f"{role} = Role(" in graph
    assert "diffusion.generate(" in graph
    assert "class PipelineStage" not in graph
    assert "import PipelineStage" not in graph
    assert "GlobalParameters" not in graph


def _write_index_component(
    root: Path, partition: str, class_name: str, *, tensor_count: int = 2
) -> None:
    directory = root / partition
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(
        json.dumps({"_class_name": class_name}), encoding="utf-8"
    )
    shard_name = "model-00001-of-00001.safetensors"
    (directory / shard_name).write_bytes(b"x" * 128)
    weight_map = {f"weight_{index}": shard_name for index in range(tensor_count)}
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 128}, "weight_map": weight_map}),
        encoding="utf-8",
    )


def _write_single_component(root: Path, partition: str, class_name: str) -> None:
    directory = root / partition
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(
        json.dumps({"_class_name": class_name}), encoding="utf-8"
    )
    header = json.dumps(
        {"weight": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}},
        separators=(",", ":"),
    ).encode()
    (directory / "model.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header + b"\0" * 16
    )


@pytest.fixture()
def h3_root(tmp_path: Path) -> Path:
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "MiniMaxH3ModularPipeline"}), encoding="utf-8"
    )
    _write_index_component(tmp_path, "transformer", "MiniMaxH3Transformer3DModel")
    _write_index_component(tmp_path, "transformer_ref", "MiniMaxH3Transformer3DModel")
    _write_index_component(tmp_path, "text_encoder", "Qwen3VLForConditionalGeneration")
    _write_index_component(tmp_path, "vae", "AutoencoderKLMiniMaxH3")
    _write_single_component(tmp_path, "audio_vae", "AutoencoderKLMiniMaxH3Audio")
    return tmp_path


def _request(adapter: MiniMaxH3Adapter) -> DiffusionRequest:
    duration = 4.0
    height, width = 256, 448
    frames = int(round(duration * 24))
    while frames % 17 != 5:
        frames += 1
    return DiffusionRequest(
        RequestGeneration(RequestKey("h3-session", "h3-call"), 0),
        adapter.manifest.model_id,
        adapter.manifest.model_revision,
        "fl2va",
        adapter.manifest.digest,
        "t2va",
        (BranchInput("positive", prompt="A red panda plays a tiny piano."),),
        DiffusionSamplingParams(
            "euler",
            8,
            1101,
            guidance_mode=GuidanceMode.DISTILLED,
            additional_rng_streams=(
                {
                    "name": "audio_diffusion",
                    "seed": 1101,
                    "algorithm": "philox",
                    "version": "1",
                },
            ),
        ),
        OutputSpec(
            (
                OutputProductSpec(
                    "video",
                    OutputModality.VIDEO,
                    (frames, height, width, 3),
                    dtype="float32",
                    timebase_num=1,
                    timebase_den=24,
                ),
                OutputProductSpec(
                    "audio",
                    OutputModality.AUDIO,
                    (2, round((frames / 24) * 40) * 800),
                    dtype="float32",
                    timebase_num=1,
                    timebase_den=32_000,
                ),
            ),
            mux_policy="h3_av",
        ),
        cache_profile_ref="none",
        controls=FrozenParams(
            {
                "duration_seconds": duration,
                "fps": 24,
                "height": height,
                "width": width,
                "video_flow_shift": 12.0,
                "audio_flow_shift": 3.0,
            }
        ),
    )


def test_checkpoint_inventory_is_deterministic_and_does_not_authorize_sharing(
    h3_root: Path,
) -> None:
    first = MiniMaxH3Adapter(h3_root)
    second = MiniMaxH3Adapter(h3_root)
    assert first.inventory.digest == second.inventory.digest
    assert first.inventory.revision.startswith("local-")
    assert first.inventory.strong_content_verified is False
    assert first.inventory.component("h3.dit.fl2va").tensor_count == 2
    assert first.inventory.component("h3.audio_vae").logical_weight_bytes == 16
    assert first.inventory.variant_logical_weight_bytes("fl2va") == 400
    assert first.manifest.metadata["weight_sharing_authorized"] is False


def test_checkpoint_inventory_fails_closed_on_missing_shard(h3_root: Path) -> None:
    (h3_root / "transformer" / "model-00001-of-00001.safetensors").unlink()
    with pytest.raises(H3CheckpointError, match="missing checkpoint shard"):
        MiniMaxH3Adapter(h3_root)


def test_h3_program_is_joint_av_step_loop_and_validates(h3_root: Path) -> None:
    adapter = MiniMaxH3Adapter(h3_root)
    program = adapter.build_program(_request(adapter))
    ProgramValidator().validate(
        program,
        require_terminal=False,
        allow_system_ops=False,
    )
    assert program.program_id == "minimax_h3.fl2va_joint_av"
    assert program.metadata["semantic_chunk"] is True
    assert isinstance(program.root, SequenceRegion)
    loops = tuple(
        item for item in program.root.children if isinstance(item, LoopRegion)
    )
    assert len(loops) == 1
    assert {item.result.name for item in loops[0].carried} == {
        "video.latent.final",
        "audio.latent.final",
    }


def test_h3_request_accepts_semantic_chunk_and_rejects_bad_task_conditions(
    h3_root: Path,
) -> None:
    adapter = MiniMaxH3Adapter(h3_root)
    request = _request(adapter)
    chunk = replace(
        request,
        stream=StreamPolicy(
            RequestStreamMode.CHUNK,
            max_chunks=1,
            semantic_chunk_profile_ref="minimax_h3.causal_latent.v1",
        ),
    )
    adapter.validate_request(chunk)
    invalid_chunk = replace(
        request,
        stream=StreamPolicy(
            RequestStreamMode.CHUNK,
            max_chunks=1,
            semantic_chunk_profile_ref="wrong",
        ),
    )
    with pytest.raises(H3RequestError, match="require profile"):
        adapter.validate_request(invalid_chunk)

    accelerated = replace(request, cache_profile_ref="h3.high")
    with pytest.raises(H3RequestError, match="unsupported H3 cache profile"):
        adapter.validate_request(accelerated)
    adapter.validate_request(replace(request, cache_profile_ref="dbcache"))
    cache_capability = adapter.manifest.capabilities.get("cache.dit")
    step_capability = adapter.manifest.capabilities.get("scheduling.step_execution")
    assert cache_capability is not None and cache_capability.is_supported
    assert step_capability is not None and step_capability.is_supported

    conditioned_t2va = replace(
        request,
        branches=(
            replace(
                request.branches[0],
                conditions=(
                    {
                        "condition_id": "frame",
                        "modality": "image",
                        "content_digest": "a" * 64,
                        "condition_profile_ref": "h3.image",
                        "media_shape": [256, 448, 3],
                        "source": {
                            "source_id": "frame",
                            "uri": "https://example.invalid/frame.png",
                            "transport": "https",
                            "durability": "external_immutable",
                            "content_digest": "a" * 64,
                            "mime_type": "image/png",
                        },
                    },
                ),
            ),
        ),
    )
    with pytest.raises(H3RequestError, match="t2va does not accept"):
        adapter.validate_request(conditioned_t2va)


def test_ref2va_program_uses_an_isolated_dit_identity(h3_root: Path) -> None:
    adapter = MiniMaxH3Adapter(h3_root)
    fl2va = build_h3_program("fl2va")
    ref2va = build_h3_program("ref2va")
    assert fl2va.digest != ref2va.digest
    assert adapter.inventory.component("h3.dit.fl2va").metadata_digest != (
        adapter.inventory.component("h3.dit.ref2va").metadata_digest
    )


def test_h3_shape_plan_counts_current_packed_rows() -> None:
    shape = H3ShapePlan.build(4.0, 768, 1344)
    assert shape.frames == 107
    assert shape.video_latent_t == 32
    assert (shape.video_latent_h, shape.video_latent_w) == (48, 84)
    assert shape.video_tokens == 32 * 24 * 42
    assert shape.audio_latent_t == 178
    assert shape.audio_tokens == 356
    assert shape.current_tokens(text_tokens=512, reference_tokens=1000) == (
        512 + 1000 + shape.video_tokens + shape.audio_tokens
    )


def test_h3_patchify_round_trip_and_dual_euler_preserve_condition_rows() -> None:
    latent = torch.arange(2 * 24 * 3 * 4 * 6, dtype=torch.float32).reshape(
        2, 24, 3, 4, 6
    )
    tokens = patchify_video_latent(latent)
    assert tokens.shape == (2, 3 * 2 * 3, 96)
    torch.testing.assert_close(
        unpatchify_video_tokens(tokens, frames=3, height=4, width=6), latent
    )

    schedule = build_dual_schedule(2)
    assert schedule.num_steps == 1
    assert schedule.video_sigmas == pytest.approx((1.0, 0.0))
    five_points = build_dual_schedule(5)
    assert five_points.video_sigmas == pytest.approx(
        (1.0, 0.9729729729, 0.9230769230, 0.8, 0.0)
    )
    video = torch.ones((1, 4, 2), dtype=torch.float32)
    audio = torch.ones((1, 3, 2), dtype=torch.float32)
    video_mask = torch.tensor([[[False], [True], [True], [True]]])
    audio_mask = torch.tensor([[[False], [False], [True]]])
    video_next, audio_next = dual_euler_step(
        video,
        audio,
        torch.full_like(video, 2.0),
        torch.full_like(audio, 3.0),
        schedule,
        0,
        video_update_mask=video_mask,
        audio_update_mask=audio_mask,
    )
    torch.testing.assert_close(video_next[:, :1], video[:, :1])
    torch.testing.assert_close(audio_next[:, :2], audio[:, :2])
    assert not torch.equal(video_next[:, 1:], video[:, 1:])
    assert not torch.equal(audio_next[:, 2:], audio[:, 2:])


def test_h3_audio_rows_are_channel_major_and_round_trip() -> None:
    audio = torch.arange(1 * 2 * 3 * 32).reshape(1, 2, 3, 32)
    rows = pack_audio_latent(audio)
    assert rows.shape == (1, 6, 32)
    assert torch.equal(rows[:, :3], audio[:, 0])
    assert torch.equal(rows[:, 3:], audio[:, 1])
    assert torch.equal(unpack_audio_tokens(rows, steps=3), audio)


def test_h3_semantic_chunks_carry_prior_clean_latent_as_next_anchor() -> None:
    runtime = H3GenerationRuntime(lambda packed: packed, device="cpu")
    calls = []

    def generate(spec, text, *, visual=None, reference=None, abort_token=None):
        calls.append((spec.task, visual, reference))
        shape = H3ShapePlan.build(spec.duration_seconds, spec.height, spec.width)
        return SimpleNamespace(
            video_latent=torch.full(
                (1, 24, 2, shape.video_latent_h, shape.video_latent_w),
                float(len(calls)),
            ),
            audio_latent=torch.full((1, 2, 2, 32), float(len(calls))),
            shape=shape,
            cache_dit_skip_steps=0,
            cache_dit_refresh_steps=0,
        )

    runtime.generate_latents = generate
    chunks = []
    result = runtime.generate_semantic_chunks(
        H3GenerateSpec("t2va", 8.0, 256, 448, 2, 7, "stream"),
        H3TextCondition(
            torch.zeros(1, 5120),
            torch.ones(1, dtype=torch.long),
        ),
        max_chunks=2,
        on_chunk=lambda index, chunk: chunks.append(index),
    )
    assert result.profile_id == "minimax_h3.causal_latent.v1"
    assert result.causal_modalities == ("video",)
    assert len(result.chunks) == 2
    assert chunks == [0, 1]
    assert calls[0] == ("t2va", None, None)
    assert calls[1][0] == "fl2va"
    assert calls[1][1].keyframe_indices == (0,)
    assert torch.all(calls[1][1].rows == 1)


def test_h3_program_compiles_against_context_and_dit_domains(h3_root: Path) -> None:
    adapter = MiniMaxH3Adapter(h3_root)
    capabilities = CapabilityManifest(
        "h3.test.backend",
        (
            ("forward", CapabilityResult.supported()),
            ("dtype.bfloat16", CapabilityResult.supported()),
        ),
    )
    backend = BackendRef("h3_test", "1", capabilities.digest)
    by_id = {item.component_id: item for item in adapter.manifest.component_refs}
    batch = BatchProfile(
        max_request_batch_size=1,
        max_model_batch_rows=1,
        max_total_tokens=100_000,
        max_inflight_requests=2,
    )

    def domain(domain_id: str, component_ids: tuple[str, ...]) -> ExecutionDomainSpec:
        return ExecutionDomainSpec(
            domain_id,
            backend,
            tuple(by_id[item] for item in component_ids),
            batch=batch,
            capabilities=capabilities,
            required_capabilities=("forward",),
            dtype="bfloat16",
        )

    domains = (
        domain(
            "h3.context",
            ("h3.text_encoder", "h3.video_vae", "h3.audio_vae"),
        ),
        domain("h3.dit.fl2va", ("h3.dit.fl2va",)),
    )
    bound = ProgramCompiler(
        catalog=h3_operation_catalog(),
        runtime_capabilities=capabilities,
        execution_domains=domains,
    ).compile(adapter.build_program(_request(adapter)))
    assert {item.domain_id for item in bound.execution_domains} == {
        "h3.context",
        "h3.dit.fl2va",
    }


def test_h3_registration_is_explicit_and_checkpoint_bound(h3_root: Path) -> None:
    registry = DiffusionRegistry()
    manifest = register_minimax_h3(registry, h3_root)
    registry.freeze()
    adapter = registry.model(manifest.model_id, manifest.model_revision)
    assert adapter.manifest.digest == manifest.digest


@pytest.mark.skipif(
    not os.getenv("OMNI_FLOW_H3_MODEL_PATH"),
    reason="set OMNI_FLOW_H3_MODEL_PATH for the local 228GB checkpoint audit",
)
def test_real_h3_checkpoint_and_tp2_schema() -> None:
    adapter = MiniMaxH3Adapter(os.environ["OMNI_FLOW_H3_MODEL_PATH"])
    assert adapter.inventory.variant_logical_weight_bytes("fl2va") == 144_015_992_484
    for variant in ("fl2va", "ref2va"):
        audit = audit_h3_transformer(
            adapter.inventory,
            variant,
            tensor_parallel_size=2,
        )
        assert audit.parameter_count == 33_122_992_896
        assert audit.architecture.num_layers == 50
        assert audit.architecture.num_attention_heads == 56
        assert audit.dtypes == ("BF16", "F32")
        assert audit.local_weight_upper_bound_bytes == 33_202_772_992

    from safetensors import safe_open

    checkpoint_shapes: dict[str, tuple[int, ...]] = {}
    root = Path(os.environ["OMNI_FLOW_H3_MODEL_PATH"]) / "transformer"
    for shard in sorted(root.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as stream:
            checkpoint_shapes.update(
                {
                    name: tuple(stream.get_slice(name).get_shape())
                    for name in stream.keys()
                }
            )
    with torch.device("meta"):
        model = MiniMaxH3NativeTransformer()
    model_shapes = {
        name: tuple(value.shape) for name, value in model.state_dict().items()
    }
    assert model_shapes == checkpoint_shapes


def test_tiny_native_h3_transformer_executes_joint_packed_forward() -> None:
    config = H3NativeConfig(
        num_attention_heads=2,
        attention_head_dim=12,
        hidden_size=8,
        num_layers=2,
        num_refiner_layers=1,
        ffn_dim=16,
        in_channels=2,
        audio_in_channels=3,
        text_dim=6,
        freq_dim=4,
        time_embed_hidden_dim=8,
        time_embed_dim=4,
        rope_freq_dim=2,
    )
    model = MiniMaxH3NativeTransformer(config).eval()
    video = torch.randn(1, 2, 8)
    audio = torch.randn(1, 2, 3)
    text = torch.randn(1, 3, 6)
    video_indices = torch.tensor([0, 4])
    audio_indices = torch.tensor([2, 6])
    text_indices = torch.tensor([1, 3, 5])
    timestep = torch.tensor([1.0, 0.2])
    timestep_indices = torch.tensor([0, 0, 1, 0, 1, 0, 1])
    token_tags = torch.tensor([0, 1, 2, 1, 0, 1, 2])
    positions = torch.arange(21).reshape(7, 3)
    with torch.inference_mode():
        output = model(
            video,
            audio,
            text,
            timestep,
            timestep_indices,
            token_tags,
            positions,
            video_indices,
            audio_indices,
            text_indices,
        )
        encoded_text = model.encode_text(text)
        cached_output = model(
            video,
            audio,
            text,
            timestep,
            timestep_indices,
            token_tags,
            positions,
            video_indices,
            audio_indices,
            text_indices,
            encoded_text=encoded_text,
        )
        rotary = model.prepare_rotary(positions)
        encoded_video, encoded_audio = model.encode_media_conditions(
            video[:, :1], audio[:, :1]
        )
        static_output = model(
            video,
            audio,
            text,
            timestep,
            timestep_indices,
            token_tags,
            positions,
            video_indices,
            audio_indices,
            text_indices,
            encoded_text=encoded_text,
            rotary=rotary,
            encoded_video_condition=encoded_video,
            encoded_audio_condition=encoded_audio,
        )
        batched_output = model(
            torch.cat((video, video * 0.5)),
            torch.cat((audio, audio * 0.5)),
            torch.cat((text, text * 0.5)),
            timestep,
            timestep_indices,
            token_tags,
            positions,
            video_indices,
            audio_indices,
            text_indices,
        )
        second_serial = model(
            video * 0.5,
            audio * 0.5,
            text * 0.5,
            timestep,
            timestep_indices,
            token_tags,
            positions,
            video_indices,
            audio_indices,
            text_indices,
        )
    assert output.video.shape == video.shape
    assert output.audio.shape == audio.shape
    assert output.video.dtype == torch.float32
    assert output.audio.dtype == torch.float32
    assert torch.isfinite(output.video).all()
    assert torch.isfinite(output.audio).all()
    assert torch.equal(cached_output.video, output.video)
    assert torch.equal(cached_output.audio, output.audio)
    torch.testing.assert_close(static_output.video, output.video, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(static_output.audio, output.audio, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(batched_output.video[:1], output.video)
    torch.testing.assert_close(batched_output.audio[:1], output.audio)
    torch.testing.assert_close(batched_output.video[1:], second_serial.video)
    torch.testing.assert_close(batched_output.audio[1:], second_serial.audio)

    with pytest.raises(H3NativeModelError, match="partition"):
        model(
            video,
            audio,
            text,
            timestep,
            timestep_indices,
            token_tags,
            positions,
            torch.tensor([0, 1]),
            audio_indices,
            text_indices,
        )


def test_native_h3_loader_replaces_meta_parameters_without_dtype_loss(
    tmp_path: Path,
) -> None:
    from safetensors.torch import save_file

    config = H3NativeConfig(
        num_attention_heads=2,
        attention_head_dim=12,
        hidden_size=8,
        num_layers=2,
        num_refiner_layers=1,
        ffn_dim=16,
        in_channels=2,
        audio_in_channels=3,
        text_dim=6,
        freq_dim=4,
        time_embed_hidden_dim=8,
        time_embed_dim=4,
        rope_freq_dim=2,
    )
    source = MiniMaxH3NativeTransformer(config).eval()
    source.proj_in.to(torch.float32)
    source.context_embedder.to(torch.bfloat16)
    component = tmp_path / "transformer"
    component.mkdir()
    raw_config = {
        "_class_name": "MiniMaxH3Transformer3DModel",
        **{
            name: (list(value) if name == "patch_size" else value)
            for name, value in asdict(config).items()
        },
    }
    (component / "config.json").write_text(json.dumps(raw_config), encoding="utf-8")
    save_file(
        {
            name: value.detach().contiguous()
            for name, value in source.state_dict().items()
        },
        component / "diffusion_pytorch_model.safetensors",
    )

    loaded, stats = load_native_h3_transformer(component, device="cpu")
    assert stats.tensor_count == len(source.state_dict())
    assert stats.shard_count == 1
    assert stats.logical_weight_bytes == sum(
        value.numel() * value.element_size() for value in source.state_dict().values()
    )
    assert not any(value.is_meta for value in loaded.state_dict().values())
    assert loaded.proj_in.weight.dtype is torch.float32
    assert loaded.context_embedder.weight.dtype is torch.bfloat16
    for name, expected in source.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], expected), name

    managed = load_managed_h3_transformer(
        component,
        device="cpu",
        memory_manager=object(),
        shared_weights=False,
    )
    for name, expected in source.state_dict().items():
        assert torch.equal(managed.state_dict()[name], expected), name


def test_native_h3_loader_materializes_exact_tp2_parameter_shards(
    tmp_path: Path,
) -> None:
    from safetensors.torch import save_file

    config = H3NativeConfig(
        num_attention_heads=2,
        attention_head_dim=12,
        hidden_size=8,
        num_layers=2,
        num_refiner_layers=1,
        ffn_dim=16,
        in_channels=2,
        audio_in_channels=3,
        text_dim=6,
        freq_dim=4,
        time_embed_hidden_dim=8,
        time_embed_dim=4,
        rope_freq_dim=2,
    )
    source = MiniMaxH3NativeTransformer(config).eval()
    component = tmp_path / "transformer"
    component.mkdir()
    raw_config = {
        "_class_name": "MiniMaxH3Transformer3DModel",
        **{
            name: (list(value) if name == "patch_size" else value)
            for name, value in asdict(config).items()
        },
    }
    (component / "config.json").write_text(json.dumps(raw_config), encoding="utf-8")
    full_state = {
        name: value.detach().contiguous() for name, value in source.state_dict().items()
    }
    save_file(full_state, component / "diffusion_pytorch_model.safetensors")

    for rank in range(2):
        context = TensorParallelContext(world_size=2, rank=rank)
        loaded, stats = load_native_h3_transformer(
            component, device="cpu", tp_context=context
        )
        assert stats.logical_weight_bytes == sum(
            value.numel() * value.element_size() for value in full_state.values()
        )
        local_parameters = dict(loaded.named_parameters())
        assert local_parameters
        for name, parameter in local_parameters.items():
            expected = full_state[name]
            spec = getattr(parameter, "_omni_flow_shard", None)
            if spec is not None and tuple(expected.shape) != tuple(parameter.shape):
                expected = spec.extract(expected)
            assert torch.equal(parameter, expected), name
            if spec is not None:
                assert spec.world_size == 2
                assert spec.rank == rank


def _distributed_h3_tp_worker(
    rank: int,
    world_size: int,
    init_path: str,
    output: multiprocessing.Queue,
) -> None:
    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_path}",
        rank=rank,
        world_size=world_size,
    )
    try:
        config = H3NativeConfig(
            num_attention_heads=2,
            attention_head_dim=12,
            hidden_size=8,
            num_layers=2,
            num_refiner_layers=1,
            ffn_dim=16,
            in_channels=2,
            audio_in_channels=3,
            text_dim=6,
            freq_dim=4,
            time_embed_hidden_dim=8,
            time_embed_dim=4,
            rope_freq_dim=2,
        )
        torch.manual_seed(1234)
        reference = MiniMaxH3NativeTransformer(config).eval()
        context = TensorParallelContext.from_torch_distributed()
        parallel = MiniMaxH3NativeTransformer(config, tp_context=context).eval()
        sequence_parallel = MiniMaxH3NativeTransformer(
            config,
            sequence_parallel=True,
            sequence_parallel_context=context,
        ).eval()
        full_state = reference.state_dict()
        for name, parameter in parallel.named_parameters():
            load_parameter(parameter, full_state[name])
        sequence_parallel.load_state_dict(full_state)

        video = torch.arange(16, dtype=torch.float32).reshape(1, 2, 8) / 17
        audio = torch.arange(6, dtype=torch.float32).reshape(1, 2, 3) / 7
        text = torch.arange(18, dtype=torch.float32).reshape(1, 3, 6) / 19
        video_indices = torch.tensor([0, 4])
        audio_indices = torch.tensor([2, 6])
        text_indices = torch.tensor([1, 3, 5])
        timestep = torch.tensor([1.0, 0.2])
        timestep_indices = torch.tensor([0, 0, 1, 0, 1, 0, 1])
        token_tags = torch.tensor([0, 1, 2, 1, 0, 1, 2])
        positions = torch.arange(21).reshape(7, 3)
        with torch.inference_mode():
            expected = reference(
                video,
                audio,
                text,
                timestep,
                timestep_indices,
                token_tags,
                positions,
                video_indices,
                audio_indices,
                text_indices,
            )
            actual = parallel(
                video,
                audio,
                text,
                timestep,
                timestep_indices,
                token_tags,
                positions,
                video_indices,
                audio_indices,
                text_indices,
            )
            actual_sp = sequence_parallel(
                video,
                audio,
                text,
                timestep,
                timestep_indices,
                token_tags,
                positions,
                video_indices,
                audio_indices,
                text_indices,
            )
        video_error = float((actual.video - expected.video).abs().max())
        audio_error = float((actual.audio - expected.audio).abs().max())
        sp_video_error = float((actual_sp.video - expected.video).abs().max())
        sp_audio_error = float((actual_sp.audio - expected.audio).abs().max())
        rank_checksum = float(actual.video.sum() + actual.audio.sum())
        sp_rank_checksum = float(actual_sp.video.sum() + actual_sp.audio.sum())
        output.put(
            (
                rank,
                video_error,
                audio_error,
                rank_checksum,
                sp_video_error,
                sp_audio_error,
                sp_rank_checksum,
            )
        )
    finally:
        dist.destroy_process_group()


def _distributed_h3_hybrid_worker(
    rank: int,
    world_size: int,
    init_path: str,
    output: multiprocessing.Queue,
) -> None:
    import torch.distributed as dist

    from omni_flow.compute_flow.diffusion_v2.parallel.contracts import (
        ParallelTopology,
    )
    from omni_flow.compute_flow.diffusion_v2.parallel.torch_mesh import (
        materialize_torch_mesh,
    )

    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_path}",
        rank=rank,
        world_size=world_size,
    )
    try:
        mesh = materialize_torch_mesh(
            ParallelTopology(tp_size=2, sp_size=2), global_rank=rank
        )
        tp = mesh.axis("tp")
        sp = mesh.axis("sp")
        tp_context = TensorParallelContext(
            tp.world_size, tp.local_rank, tp.process_group
        )
        sp_context = TensorParallelContext(
            sp.world_size, sp.local_rank, sp.process_group
        )
        config = H3NativeConfig(
            num_attention_heads=2,
            attention_head_dim=12,
            hidden_size=8,
            num_layers=2,
            num_refiner_layers=1,
            ffn_dim=16,
            in_channels=2,
            audio_in_channels=3,
            text_dim=6,
            freq_dim=4,
            time_embed_hidden_dim=8,
            time_embed_dim=4,
            rope_freq_dim=2,
        )
        torch.manual_seed(1234)
        reference = MiniMaxH3NativeTransformer(config).eval()
        hybrid = MiniMaxH3NativeTransformer(
            config,
            tp_context=tp_context,
            sequence_parallel=True,
            sequence_parallel_context=sp_context,
        ).eval()
        full_state = reference.state_dict()
        for name, parameter in hybrid.named_parameters():
            load_parameter(parameter, full_state[name])
        video = torch.arange(16, dtype=torch.float32).reshape(1, 2, 8) / 17
        audio = torch.arange(6, dtype=torch.float32).reshape(1, 2, 3) / 7
        text = torch.arange(18, dtype=torch.float32).reshape(1, 3, 6) / 19
        metadata = (
            torch.tensor([1.0, 0.2]),
            torch.tensor([0, 0, 1, 0, 1, 0, 1]),
            torch.tensor([0, 1, 2, 1, 0, 1, 2]),
            torch.arange(21).reshape(7, 3),
            torch.tensor([0, 4]),
            torch.tensor([2, 6]),
            torch.tensor([1, 3, 5]),
        )
        with torch.inference_mode():
            expected = reference(video, audio, text, *metadata)
            actual = hybrid(video, audio, text, *metadata)
        output.put(
            (
                rank,
                tuple(tp.ranks),
                tuple(sp.ranks),
                float((actual.video - expected.video).abs().max()),
                float((actual.audio - expected.audio).abs().max()),
                float(actual.video.sum() + actual.audio.sum()),
            )
        )
    finally:
        dist.destroy_process_group()


def test_native_h3_tp2_distributed_forward_matches_unsharded(
    tmp_path: Path,
) -> None:
    context = multiprocessing.get_context("spawn")
    output = context.Queue()
    init_path = str(tmp_path / "h3-tp-init")
    processes = [
        context.Process(
            target=_distributed_h3_tp_worker,
            args=(rank, 2, init_path, output),
        )
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    results = [output.get(timeout=60) for _ in processes]
    for process in processes:
        process.join(timeout=60)
        assert process.exitcode == 0
    results.sort()
    assert max(item[1] for item in results) < 1e-5
    assert max(item[2] for item in results) < 1e-5
    assert results[0][3] == pytest.approx(results[1][3], abs=1e-6)
    assert max(item[4] for item in results) < 1e-5
    assert max(item[5] for item in results) < 1e-5
    assert results[0][6] == pytest.approx(results[1][6], abs=1e-6)


def test_native_h3_tp2_x_sp2_uses_orthogonal_groups_and_matches_reference(
    tmp_path: Path,
) -> None:
    context = multiprocessing.get_context("spawn")
    output = context.Queue()
    init_path = str(tmp_path / "h3-hybrid-init")
    processes = [
        context.Process(
            target=_distributed_h3_hybrid_worker,
            args=(rank, 4, init_path, output),
        )
        for rank in range(4)
    ]
    for process in processes:
        process.start()
    results = [output.get(timeout=60) for _ in processes]
    for process in processes:
        process.join(timeout=60)
        assert process.exitcode == 0
    results.sort()
    assert [item[1] for item in results] == [(0, 1), (0, 1), (2, 3), (2, 3)]
    assert [item[2] for item in results] == [(0, 2), (1, 3), (0, 2), (1, 3)]
    assert max(item[3] for item in results) < 1e-5
    assert max(item[4] for item in results) < 1e-5
    checksums = [item[5] for item in results]
    assert max(checksums) == pytest.approx(min(checksums), abs=1e-6)


def test_native_h3_cache_dit_is_request_local_and_skips_identical_probe() -> None:
    config = H3NativeConfig(
        num_attention_heads=2,
        attention_head_dim=12,
        hidden_size=8,
        num_layers=2,
        num_refiner_layers=1,
        ffn_dim=16,
        in_channels=2,
        audio_in_channels=3,
        text_dim=6,
        freq_dim=4,
        time_embed_hidden_dim=8,
        time_embed_dim=4,
        rope_freq_dim=2,
    )
    model = MiniMaxH3NativeTransformer(config).eval()
    video = torch.randn(1, 1, 8)
    audio = torch.randn(1, 1, 3)
    text = torch.randn(1, 1, 6)
    metadata = dict(
        timestep=torch.tensor([0.5]),
        timestep_indices=torch.zeros(3, dtype=torch.long),
        token_tags=torch.tensor([0, 1, 2]),
        position_ids=torch.zeros(3, 3),
        video_indices=torch.tensor([0]),
        audio_indices=torch.tensor([2]),
        text_indices=torch.tensor([1]),
    )
    state = H3CacheDitState(
        front_block_count=1,
        warmup_steps=1,
        threshold=0.0,
        max_continuous_skips=2,
    )
    with torch.inference_mode():
        first = model(video, audio, text, cache_state=state, step_index=0, **metadata)
        second = model(video, audio, text, cache_state=state, step_index=1, **metadata)
    torch.testing.assert_close(first.video, second.video, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(first.audio, second.audio, rtol=1e-6, atol=1e-6)
    assert state.refresh_steps == 1
    assert state.skip_steps == 1
    assert state.resident_bytes > 0


def test_native_h3_regional_compile_wraps_each_block_after_load(monkeypatch) -> None:
    config = H3NativeConfig(
        num_attention_heads=2,
        attention_head_dim=12,
        hidden_size=8,
        num_layers=2,
        num_refiner_layers=1,
        ffn_dim=16,
        in_channels=2,
        audio_in_channels=3,
        text_dim=6,
        freq_dim=4,
        time_embed_hidden_dim=8,
        time_embed_dim=4,
        rope_freq_dim=2,
    )
    model = MiniMaxH3NativeTransformer(config)
    seen = []

    def compile_block(block, *, dynamic, fullgraph):
        seen.append((block, dynamic, fullgraph))
        return block

    monkeypatch.setattr(torch, "compile", compile_block)
    assert configure_h3_compile(model, mode="eager") is model
    assert model.resolved_attention_backend == "sdpa"
    assert configure_h3_compile(model, mode="regional") is model
    assert len(seen) == config.num_layers
    assert all(dynamic and not fullgraph for _, dynamic, fullgraph in seen)


def test_native_h3_compile_fallback_is_explicit(monkeypatch) -> None:
    model = MiniMaxH3NativeTransformer(
        H3NativeConfig(
            num_attention_heads=2,
            attention_head_dim=12,
            hidden_size=8,
            num_layers=1,
            num_refiner_layers=1,
            ffn_dim=16,
            in_channels=2,
            audio_in_channels=3,
            text_dim=6,
            freq_dim=4,
            time_embed_hidden_dim=8,
            time_embed_dim=4,
            rope_freq_dim=2,
        )
    )

    def fail_compile(*args, **kwargs):
        raise RuntimeError("compile failed")

    monkeypatch.setattr(torch, "compile", fail_compile)
    assert (
        configure_h3_compile(model, mode="regional", fallback_policy="eager") is model
    )
    with pytest.raises(RuntimeError, match="compile failed"):
        configure_h3_compile(model, mode="regional", fallback_policy="error")

    class LazyCompileFailure(RuntimeError):
        pass

    LazyCompileFailure.__module__ = "torch._dynamo.exc"

    def lazy_failure(block, **kwargs):
        def invoke(*args, **call_kwargs):
            raise LazyCompileFailure("lazy compile failed")

        return invoke

    monkeypatch.setattr(torch, "compile", lazy_failure)
    compiled = configure_h3_compile(
        model, mode="regional", fallback_policy="eager"
    ).eval()
    with torch.inference_mode():
        output = compiled(
            torch.randn(1, 1, 8),
            torch.randn(1, 1, 3),
            torch.randn(1, 1, 6),
            torch.tensor([0.5]),
            torch.zeros(3, dtype=torch.long),
            torch.tensor([0, 1, 2]),
            torch.zeros(3, 3),
            torch.tensor([0]),
            torch.tensor([2]),
            torch.tensor([1]),
        )
    assert torch.isfinite(output.video).all()


def test_native_h3_leaf_binds_joint_sequence_to_declared_outputs() -> None:
    config = H3NativeConfig(
        num_attention_heads=2,
        attention_head_dim=12,
        hidden_size=8,
        num_layers=1,
        num_refiner_layers=1,
        ffn_dim=16,
        in_channels=2,
        audio_in_channels=3,
        text_dim=6,
        freq_dim=4,
        time_embed_hidden_dim=8,
        time_embed_dim=4,
        rope_freq_dim=2,
    )
    model = MiniMaxH3NativeTransformer(config).eval()
    packed = H3PackedForwardInput(
        video=torch.randn(1, 1, 8),
        audio=torch.randn(1, 1, 3),
        text=torch.randn(1, 1, 6),
        timestep=torch.tensor([1.0, 0.0, 1.0]),
        timestep_indices=torch.tensor([0, 1, 2]),
        token_tags=torch.tensor([0, 1, 2]),
        position_ids=torch.zeros(3, 3, dtype=torch.long),
        video_indices=torch.tensor([0]),
        audio_indices=torch.tensor([2]),
        text_indices=torch.tensor([1]),
    )
    program = build_h3_program("fl2va")
    loop = program.root.children[4]
    denoiser = loop.body.children[2]
    row = SimpleNamespace(
        inputs=(
            ArtifactValue(denoiser.operation.inputs[0], packed),
            ArtifactValue(denoiser.operation.inputs[1], {"skip": False}),
        )
    )
    outputs = H3NativeDenoiserLeaf(model)(
        row, SimpleNamespace(operation=denoiser.operation)
    )
    assert tuple(item.spec.name for item in outputs) == (
        "video.noise",
        "audio.noise",
    )
    assert outputs[0].value.shape == (1, 1, 8)
    assert outputs[1].value.shape == (1, 1, 3)
