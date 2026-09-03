# SPDX-License-Identifier: Apache-2.0
"""MiniMax H3 model contract and structured joint audio/video program."""

from __future__ import annotations

import math
from pathlib import Path

from omni_flow.compute_flow.diffusion_v2.artifacts import ArtifactKind, ArtifactSpec
from omni_flow.compute_flow.diffusion_v2.capabilities import (
    CapabilityManifest,
    CapabilityResult,
)
from omni_flow.compute_flow.diffusion_v2.contracts import (
    DiffusionRequest,
    GuidanceMode,
    OutputModality,
    PrefixMode,
    RequestStreamMode,
)
from omni_flow.compute_flow.diffusion_v2.domains import ComponentRef
from omni_flow.compute_flow.diffusion_v2.identity import FrozenParams
from omni_flow.compute_flow.diffusion_v2.models.adapter import (
    ModelAdapterError,
    ModelManifest,
    ModelVariantManifest,
)
from omni_flow.compute_flow.diffusion_v2.program.ir import (
    DiffusionProgram,
    JoinRegion,
    LoopCarrySpec,
    LoopKind,
    LoopRegion,
    OperationNode,
    SequenceRegion,
)
from omni_flow.compute_flow.diffusion_v2.program.ops import (
    AbortContract,
    BatchContract,
    CacheContract,
    CompileContract,
    EffectKind,
    OperationCatalog,
    OperationDefinition,
    OperationScope,
    OperationSpec,
    RNGContract,
    ResourceContract,
)
from .checkpoint import H3CheckpointInventory, inventory_summary

H3_MODEL_ID = "MiniMaxAI/MiniMax-H3"
H3_PROGRAM_VERSION = "1"
H3_FPS = 24
H3_AUDIO_SAMPLE_RATE = 32_000
H3_MIN_DURATION_SECONDS = 4.0
H3_MAX_DURATION_SECONDS = 15.0
H3_VIDEO_FLOW_SHIFT = 12.0
H3_AUDIO_FLOW_SHIFT = 3.0
H3_MAX_STEPS = 100

_FL2VA_TASKS = frozenset({"t2va", "fl2va"})
_REF2VA_TASKS = frozenset({"ref2va"})
_CACHE_PROFILES = frozenset({"none", "dbcache"})
H3_SEMANTIC_CHUNK_PROFILE = "minimax_h3.causal_latent.v1"
_PROGRAM_BY_VARIANT = {
    "fl2va": "minimax_h3.fl2va_joint_av",
    "ref2va": "minimax_h3.ref2va_joint_av",
}
_DIT_BY_VARIANT = {
    "fl2va": "h3.dit.fl2va",
    "ref2va": "h3.dit.ref2va",
}


class H3RequestError(ModelAdapterError):
    """Raised when a canonical request violates the H3 public contract."""


def _artifact(
    name: str,
    kind: ArtifactKind,
    shape: tuple[object, ...],
    dtype: str = "bfloat16",
    *,
    optional: bool = False,
) -> ArtifactSpec:
    return ArtifactSpec(name, kind, shape, dtype, optional=optional)


def _operation(
    op_id: str,
    kind: str,
    *,
    inputs: tuple[ArtifactSpec, ...],
    outputs: tuple[ArtifactSpec, ...],
    scope: OperationScope = OperationScope.REQUEST,
    execution_domain_id: str | None = None,
    component_ids: tuple[str, ...] = (),
    effects: tuple[EffectKind, ...] = (EffectKind.PURE,),
    rng: RNGContract | None = None,
    cache: CacheContract | None = None,
    max_rows: int = 1,
    metadata: FrozenParams | None = None,
) -> OperationNode:
    leaf = execution_domain_id is not None
    return OperationNode(
        f"node.{op_id}",
        OperationSpec(
            op_id,
            kind,
            H3_PROGRAM_VERSION,
            inputs=inputs,
            outputs=outputs,
            scope=scope,
            effects=effects,
            execution_domain_id=execution_domain_id,
            component_ids=component_ids,
            required_capabilities=("forward",) if leaf else (),
            batch=BatchContract(
                fusible=False,
                compatibility_fields=(
                    (
                        "request.model_variant",
                        "request.output.products",
                        "request.sampling.num_steps",
                        "request.cache_profile_ref",
                    )
                    if leaf
                    else ()
                ),
                max_rows=max_rows,
            ),
            cache=cache or CacheContract(),
            rng=rng or RNGContract(),
            abort=AbortContract(safe_point=scope is OperationScope.STEP),
            resources=ResourceContract(estimator="h3_packed"),
            compile=CompileContract(
                modes=("eager", "regional", "cuda_graph"),
                dynamic_shapes=True,
                bucket_fields=("height", "width", "frames", "packed_tokens"),
            ),
            metadata=metadata or FrozenParams(),
        ),
    )


def build_h3_program(variant: str) -> DiffusionProgram:
    """Build the immutable H3 joint A/V program for one task-specific DiT."""

    if variant not in _PROGRAM_BY_VARIANT:
        raise H3RequestError(f"unsupported H3 variant: {variant!r}")
    dit_component = _DIT_BY_VARIANT[variant]
    request = _artifact(
        "request.condition", ArtifactKind.CONDITION, ("request",), "uint8"
    )
    normalized = _artifact("condition.normalized", ArtifactKind.CONDITION, ("batch",))
    text = _artifact("text.embeddings", ArtifactKind.EMBEDDINGS, ("text_tokens", 5120))
    references = _artifact(
        "reference.condition", ArtifactKind.CONDITION, ("reference_tokens", 96)
    )
    schedule = _artifact("schedule", ArtifactKind.TIMESTEP, ("steps",), "float32")
    video_initial = _artifact(
        "video.latent.initial",
        ArtifactKind.LATENT,
        (1, 24, "latent_t", "latent_h", "latent_w"),
    )
    audio_initial = _artifact(
        "audio.latent.initial", ArtifactKind.LATENT, (1, 2, "audio_t", 32)
    )
    video_current = _artifact(
        "video.latent.current", ArtifactKind.LATENT, video_initial.shape
    )
    audio_current = _artifact(
        "audio.latent.current", ArtifactKind.LATENT, audio_initial.shape
    )
    joint = _artifact("joint.packed", ArtifactKind.TENSOR, ("packed_tokens", 5376))
    plan = _artifact("denoiser.plan", ArtifactKind.METADATA, (1,), "uint8")
    video_prediction = _artifact(
        "video.noise", ArtifactKind.NOISE_PREDICTION, ("video_tokens", 96), "float32"
    )
    audio_prediction = _artifact(
        "audio.noise", ArtifactKind.NOISE_PREDICTION, ("audio_tokens", 32), "float32"
    )
    video_next = _artifact(
        "video.latent.next", ArtifactKind.LATENT, video_initial.shape
    )
    audio_next = _artifact(
        "audio.latent.next", ArtifactKind.LATENT, audio_initial.shape
    )
    video_final = _artifact(
        "video.latent.final", ArtifactKind.LATENT, video_initial.shape
    )
    audio_final = _artifact(
        "audio.latent.final", ArtifactKind.LATENT, audio_initial.shape
    )
    video_decoded = _artifact(
        "video.decoded", ArtifactKind.VIDEO, ("frames", "height", "width", 3), "float32"
    )
    audio_decoded = _artifact(
        "audio.decoded", ArtifactKind.AUDIO, (2, "audio_samples"), "float32"
    )
    media = _artifact("media.final", ArtifactKind.BYTES, ("container_bytes",), "uint8")

    normalize = _operation(
        "normalize",
        "minimax_h3.normalize",
        inputs=(request,),
        outputs=(normalized,),
    )
    text_encode = _operation(
        "text_encode",
        "minimax_h3.text_encode",
        inputs=(normalized,),
        outputs=(text,),
        execution_domain_id="h3.context",
        component_ids=("h3.text_encoder",),
    )
    reference_encode = _operation(
        "reference_encode",
        "minimax_h3.reference_encode",
        inputs=(normalized,),
        outputs=(references,),
        execution_domain_id="h3.context",
        component_ids=("h3.text_encoder", "h3.video_vae", "h3.audio_vae"),
    )
    initialize = _operation(
        "initialize",
        "minimax_h3.initialize_joint_latents",
        inputs=(normalized, references),
        outputs=(schedule, video_initial, audio_initial),
        effects=(EffectKind.SCRATCH_WRITE,),
        rng=RNGContract(("diffusion", "audio_diffusion"), values_per_row=1),
    )
    pack = _operation(
        "pack_joint",
        "minimax_h3.pack_joint_sequence",
        inputs=(video_current, audio_current, text, references, schedule),
        outputs=(joint,),
        scope=OperationScope.STEP,
    )
    cache_plan = _operation(
        "cache_plan",
        "minimax_h3.cache_plan",
        inputs=(joint, schedule),
        outputs=(plan,),
        scope=OperationScope.STEP,
        effects=(EffectKind.CACHE_READ, EffectKind.SCRATCH_WRITE),
        cache=CacheContract(
            read_namespaces=(f"feature.minimax_h3.{variant}",),
            identity_fields=(
                "request.model_revision",
                "request.model_variant",
                "request.cache_profile_ref",
                "request.execution_profile_ref",
            ),
            invalidation_fields=(
                "base_weight_epoch",
                "adapter_version",
                "quantization",
            ),
        ),
    )
    denoise = _operation(
        "denoise",
        "minimax_h3.denoiser_forward",
        inputs=(joint, plan),
        outputs=(video_prediction, audio_prediction),
        scope=OperationScope.STEP,
        execution_domain_id=f"h3.dit.{variant}",
        component_ids=(dit_component,),
        effects=(EffectKind.SCRATCH_WRITE,),
        cache=CacheContract(
            read_namespaces=(f"feature.minimax_h3.{variant}",),
            identity_fields=(
                "request.model_revision",
                "request.model_variant",
                "request.cache_profile_ref",
            ),
            invalidation_fields=(
                "base_weight_epoch",
                "adapter_version",
                "quantization",
            ),
        ),
        metadata=FrozenParams(
            {
                "attention": "packed_full",
                "joint_modalities": ["video", "audio"],
                "cfg_distilled": True,
                "cache_state_scope": "request",
            }
        ),
    )
    solve = _operation(
        "solve",
        "minimax_h3.dual_euler_step",
        inputs=(
            video_current,
            audio_current,
            video_prediction,
            audio_prediction,
            schedule,
        ),
        outputs=(video_next, audio_next),
        scope=OperationScope.STEP,
        effects=(EffectKind.SCRATCH_WRITE,),
        metadata=FrozenParams(
            {
                "video_shift": H3_VIDEO_FLOW_SHIFT,
                "audio_shift": H3_AUDIO_FLOW_SHIFT,
                "condition_rows_immutable": True,
            }
        ),
    )
    loop = LoopRegion(
        "denoise_steps",
        LoopKind.DENOISE_STEP,
        "request.num_denoise_intervals",
        H3_MAX_STEPS - 1,
        SequenceRegion("denoise_step.body", (pack, cache_plan, denoise, solve)),
        (
            LoopCarrySpec(
                "video.latent.initial", video_current, "video.latent.next", video_final
            ),
            LoopCarrySpec(
                "audio.latent.initial", audio_current, "audio.latent.next", audio_final
            ),
        ),
    )
    decode_video = _operation(
        "decode_video",
        "minimax_h3.video_vae_decode",
        inputs=(video_final,),
        outputs=(video_decoded,),
        execution_domain_id="h3.context",
        component_ids=("h3.video_vae",),
    )
    decode_audio = _operation(
        "decode_audio",
        "minimax_h3.audio_vae_decode",
        inputs=(audio_final,),
        outputs=(audio_decoded,),
        execution_domain_id="h3.context",
        component_ids=("h3.audio_vae",),
    )
    mux = _operation(
        "mux",
        "minimax_h3.mux_audio_video",
        inputs=(video_decoded, audio_decoded),
        outputs=(media,),
        effects=(EffectKind.EXTERNAL_IO,),
        metadata=FrozenParams(
            {"fps": H3_FPS, "audio_sample_rate": H3_AUDIO_SAMPLE_RATE}
        ),
    )
    decode_and_mux = JoinRegion(
        "decode_and_mux",
        (decode_video, decode_audio),
        mux,
    )
    return DiffusionProgram(
        _PROGRAM_BY_VARIANT[variant],
        H3_PROGRAM_VERSION,
        SequenceRegion(
            "minimax_h3.root",
            (
                normalize,
                text_encode,
                reference_encode,
                initialize,
                loop,
                decode_and_mux,
            ),
        ),
        (request,),
        ("media.final",),
        required_capabilities=("forward",),
        metadata=FrozenParams(
            {
                "model": H3_MODEL_ID,
                "variant": variant,
                "joint_audio_video": True,
                "semantic_chunk": True,
                "semantic_chunk_profile": H3_SEMANTIC_CHUNK_PROFILE,
                "cfg_distilled": True,
                "num_inference_steps_are_sigma_points": True,
            }
        ),
    )


def h3_operation_catalog() -> OperationCatalog:
    leaf_kinds = {
        "minimax_h3.text_encode",
        "minimax_h3.reference_encode",
        "minimax_h3.denoiser_forward",
        "minimax_h3.video_vae_decode",
        "minimax_h3.audio_vae_decode",
    }
    kinds = (
        "minimax_h3.normalize",
        "minimax_h3.text_encode",
        "minimax_h3.reference_encode",
        "minimax_h3.initialize_joint_latents",
        "minimax_h3.pack_joint_sequence",
        "minimax_h3.cache_plan",
        "minimax_h3.denoiser_forward",
        "minimax_h3.dual_euler_step",
        "minimax_h3.video_vae_decode",
        "minimax_h3.audio_vae_decode",
        "minimax_h3.mux_audio_video",
    )
    return OperationCatalog(
        "minimax_h3.catalog",
        tuple(
            OperationDefinition(
                kind,
                H3_PROGRAM_VERSION,
                tuple(OperationScope),
                tuple(EffectKind),
                requires_execution_domain=kind in leaf_kinds,
                required_capabilities=("forward",) if kind in leaf_kinds else (),
            )
            for kind in kinds
        ),
    )


class MiniMaxH3Adapter:
    """Checkpoint-bound H3 request validator and immutable program factory."""

    def __init__(self, model_root: str | Path) -> None:
        self.inventory = H3CheckpointInventory.discover(model_root)
        components = tuple(
            ComponentRef(
                item.component_id,
                item.kind,
                f"minimax-h3:{item.metadata_digest}",
                item.source_partition,
            )
            for item in self.inventory.components
        )
        capabilities = CapabilityManifest(
            "minimax_h3.model",
            (
                ("forward", CapabilityResult.supported()),
                ("joint.audio_video", CapabilityResult.supported()),
                ("task.t2va", CapabilityResult.supported()),
                ("task.fl2va", CapabilityResult.supported()),
                ("task.ref2va", CapabilityResult.supported()),
                (
                    "cache.dit",
                    CapabilityResult.supported(
                        reason="request-local dbcache lowering; disabled unless explicitly configured"
                    ),
                ),
                (
                    "scheduling.step_execution",
                    CapabilityResult.supported(
                        reason="dual-schedule denoise loop with per-step abort safe points"
                    ),
                ),
                (
                    "scheduling.semantic_chunk",
                    CapabilityResult.supported(
                        reason="bidirectional temporal chunks with causal clean-latent carry"
                    ),
                ),
                (
                    "kv.paged_prefix",
                    CapabilityResult.not_applicable(
                        "H3 packed joint attention has no causal history prefix"
                    ),
                ),
            ),
        )
        common = ("h3.text_encoder", "h3.video_vae", "h3.audio_vae")
        self._manifest = ModelManifest(
            H3_MODEL_ID,
            self.inventory.revision,
            "omni_flow.diffusion_v2.minimax_h3",
            H3_PROGRAM_VERSION,
            components,
            (
                ModelVariantManifest(
                    "fl2va",
                    tuple(_FL2VA_TASKS),
                    common + ("h3.dit.fl2va",),
                    (_PROGRAM_BY_VARIANT["fl2va"],),
                    ("forward",),
                    FrozenParams({"residency": "single_task_partition"}),
                ),
                ModelVariantManifest(
                    "ref2va",
                    tuple(_REF2VA_TASKS),
                    common + ("h3.dit.ref2va",),
                    (_PROGRAM_BY_VARIANT["ref2va"],),
                    ("forward",),
                    FrozenParams({"residency": "single_task_partition"}),
                ),
            ),
            capabilities,
            FrozenParams(
                {
                    "checkpoint": inventory_summary(self.inventory).to_dict(),
                    "fps": H3_FPS,
                    "audio_sample_rate": H3_AUDIO_SAMPLE_RATE,
                    "duration_seconds": [
                        H3_MIN_DURATION_SECONDS,
                        H3_MAX_DURATION_SECONDS,
                    ],
                    "strong_content_verified": False,
                    "weight_sharing_authorized": False,
                }
            ),
        )

    @property
    def manifest(self) -> ModelManifest:
        return self._manifest

    def build_program(self, request: DiffusionRequest) -> DiffusionProgram:
        variant = self.manifest.validate_request(request)
        self.validate_request(request)
        return build_h3_program(variant.variant_id)

    def validate_request(self, request: DiffusionRequest) -> None:
        variant = self.manifest.validate_request(request)
        expected_tasks = (
            _FL2VA_TASKS if variant.variant_id == "fl2va" else _REF2VA_TASKS
        )
        if request.task not in expected_tasks:
            raise H3RequestError("H3 task does not match its task-specific DiT")
        if len(request.branches) != 1:
            raise H3RequestError("H3 CFG-distilled inference requires one branch")
        branch = request.branches[0]
        if branch.prefix_mode is not PrefixMode.NONE or branch.prefix_ref is not None:
            raise H3RequestError("H3 does not consume causal or paged prefix KV")
        if branch.prompt is None and not branch.messages:
            raise H3RequestError("H3 requires a text prompt or message sequence")
        if request.sampling.guidance_mode not in {
            GuidanceMode.NONE,
            GuidanceMode.DISTILLED,
        }:
            raise H3RequestError("H3 released checkpoints are CFG-distilled")
        if request.sampling.guidance_scale != 1.0:
            raise H3RequestError("H3 distilled inference requires guidance_scale=1")
        if request.sampling.eta != 0.0:
            raise H3RequestError("H3 V2 currently supports only deterministic eta=0")
        if request.sampling.solver.lower() not in {"euler", "euler_ancestral"}:
            raise H3RequestError("H3 V2 currently supports the Euler solver family")
        if request.sampling.num_steps > H3_MAX_STEPS:
            raise H3RequestError(f"H3 num_steps exceeds {H3_MAX_STEPS}")
        if request.sampling.num_steps < 2:
            raise H3RequestError("H3 num_steps requires at least two sigma points")
        if request.sampling.num_outputs != 1:
            raise H3RequestError(
                "H3 first implementation supports one output per request"
            )
        if request.stream.mode not in {
            RequestStreamMode.FINAL,
            RequestStreamMode.CHUNK,
        }:
            raise H3RequestError(
                "H3 supports final or semantic chunk output; preview is unavailable"
            )
        if request.stream.mode is RequestStreamMode.CHUNK:
            if request.stream.semantic_chunk_profile_ref != H3_SEMANTIC_CHUNK_PROFILE:
                raise H3RequestError(
                    "H3 semantic chunks require profile "
                    f"{H3_SEMANTIC_CHUNK_PROFILE!r}"
                )
            duration = float(request.controls.get("duration_seconds", 0.0))
            possible = max(1, int(duration // H3_MIN_DURATION_SECONDS))
            assert request.stream.max_chunks is not None
            if request.stream.max_chunks > possible:
                raise H3RequestError(
                    "H3 semantic chunks must each cover at least four seconds"
                )
        if request.cache_profile_ref not in _CACHE_PROFILES:
            raise H3RequestError(
                f"unsupported H3 cache profile: {request.cache_profile_ref!r}"
            )
        self._validate_shape_and_output(request)
        self._validate_conditions(request)

    @staticmethod
    def _validate_shape_and_output(request: DiffusionRequest) -> None:
        controls = request.controls
        required = ("duration_seconds", "fps", "height", "width")
        missing = [name for name in required if name not in controls]
        if missing:
            raise H3RequestError("missing H3 controls: " + ", ".join(missing))
        duration = controls["duration_seconds"]
        fps = controls["fps"]
        height = controls["height"]
        width = controls["width"]
        if isinstance(duration, bool) or not isinstance(duration, (int, float)):
            raise H3RequestError("duration_seconds must be numeric")
        if not H3_MIN_DURATION_SECONDS <= float(duration) <= H3_MAX_DURATION_SECONDS:
            raise H3RequestError("H3 duration_seconds must be between 4 and 15")
        if fps != H3_FPS:
            raise H3RequestError(f"H3 fps must equal {H3_FPS}")
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in (height, width)
        ):
            raise H3RequestError("H3 height and width must be integers")
        if height <= 0 or width <= 0 or height % 32 or width % 32:
            raise H3RequestError("H3 height and width must be positive multiples of 32")
        aspect = width / height
        if not 0.25 <= aspect <= 4.0:
            raise H3RequestError("H3 output aspect ratio must be between 1:4 and 4:1")
        for name, expected in (
            ("video_flow_shift", H3_VIDEO_FLOW_SHIFT),
            ("audio_flow_shift", H3_AUDIO_FLOW_SHIFT),
        ):
            value = controls.get(name, expected)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise H3RequestError(f"{name} must be numeric")
            if not math.isclose(float(value), expected, rel_tol=0.0, abs_tol=1e-6):
                raise H3RequestError(f"{name} must equal checkpoint value {expected:g}")
        products = {item.modality: item for item in request.output.products}
        if set(products) != {OutputModality.VIDEO, OutputModality.AUDIO}:
            raise H3RequestError(
                "H3 output must contain exactly video and audio products"
            )
        video = products[OutputModality.VIDEO]
        audio = products[OutputModality.AUDIO]
        if len(video.shape) != 4 or video.shape[1:] != (height, width, 3):
            raise H3RequestError(
                "H3 video output shape must be [frames,height,width,3]"
            )
        if video.timebase_num != 1 or video.timebase_den != H3_FPS:
            raise H3RequestError("H3 video timebase must be 1/24")
        if len(audio.shape) != 2 or audio.shape[0] != 2:
            raise H3RequestError("H3 audio output shape must be [2,samples]")
        if audio.timebase_num != 1 or audio.timebase_den != H3_AUDIO_SAMPLE_RATE:
            raise H3RequestError("H3 audio timebase must be 1/32000")
        expected_frames = int(round(float(duration) * H3_FPS))
        while expected_frames % 17 != 5:
            expected_frames += 1
        if video.shape[0] != expected_frames:
            raise H3RequestError(
                f"H3 video frames must equal temporal-VAE-aligned value {expected_frames}"
            )
        expected_audio_t = round(expected_frames / H3_FPS * 40)
        expected_samples = expected_audio_t * (H3_AUDIO_SAMPLE_RATE // 40)
        if audio.shape[1] != expected_samples:
            raise H3RequestError(
                f"H3 audio samples must match the AudioVAE hop geometry ({expected_samples})"
            )
        if request.output.mux_policy not in {"none", "h3_av"}:
            raise H3RequestError("H3 mux_policy must be 'h3_av' or 'none'")

    @staticmethod
    def _validate_conditions(request: DiffusionRequest) -> None:
        conditions = request.branches[0].conditions
        modalities = [item.modality for item in conditions]
        unsupported = sorted(set(modalities) - {"image", "video", "audio"})
        if unsupported:
            raise H3RequestError(
                "unsupported H3 condition modalities: " + ", ".join(unsupported)
            )
        image_count = modalities.count("image")
        video_count = modalities.count("video")
        audio_count = modalities.count("audio")
        if request.task == "t2va" and conditions:
            raise H3RequestError("t2va does not accept media conditions")
        if request.task == "fl2va":
            if video_count or audio_count or image_count not in {1, 2}:
                raise H3RequestError("fl2va requires one or two image keyframes")
            roles = {item.role for item in conditions}
            allowed_roles = {"first_frame", "last_frame"}
            if not roles.issubset(allowed_roles) or len(roles) != image_count:
                raise H3RequestError(
                    "fl2va keyframe roles must be unique first_frame/last_frame"
                )
        if request.task == "ref2va":
            if image_count > 9 or video_count > 3 or audio_count > 3:
                raise H3RequestError("ref2va exceeds per-modality reference limits")
            if len(conditions) == 0 or len(conditions) > 12:
                raise H3RequestError("ref2va requires 1..12 references")
            if audio_count and image_count + video_count == 0:
                raise H3RequestError(
                    "ref2va audio requires an image or video reference"
                )
            for condition in conditions:
                if condition.modality in {"video", "audio"}:
                    duration_ns = (
                        None
                        if condition.source is None
                        else condition.source.duration_ns
                    )
                    if duration_ns is None:
                        raise H3RequestError(
                            "ref2va video/audio media sources require duration_ns"
                        )
                    seconds = duration_ns / 1_000_000_000
                    if not 2.0 <= seconds <= 15.0:
                        raise H3RequestError(
                            "ref2va video/audio references must be 2..15 seconds"
                        )
            for modality in ("video", "audio"):
                total = sum(
                    item.source.duration_ns
                    for item in conditions
                    if item.modality == modality and item.source is not None
                )
                if total > 15_000_000_000:
                    raise H3RequestError(
                        f"ref2va total {modality} reference duration exceeds 15 seconds"
                    )


__all__ = (
    "H3_AUDIO_FLOW_SHIFT",
    "H3_AUDIO_SAMPLE_RATE",
    "H3_FPS",
    "H3_MAX_DURATION_SECONDS",
    "H3_MIN_DURATION_SECONDS",
    "H3_MODEL_ID",
    "H3RequestError",
    "MiniMaxH3Adapter",
    "build_h3_program",
    "h3_operation_catalog",
)
