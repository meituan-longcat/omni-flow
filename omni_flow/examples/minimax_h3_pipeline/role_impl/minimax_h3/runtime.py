# SPDX-License-Identifier: Apache-2.0
"""Request-local MiniMax-H3 generation runtime.

This module implements model semantics only.  Deployment, admission, batching,
distributed collectives, and tensor transport remain owned by OmniFlow.  The
same runtime is used by unit-sized components and real checkpoint components.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import monotonic_ns
from typing import Any, Callable, Protocol

import torch

from omni_flow.compute_flow.diffusion.runtime.abort import RequestAbortToken
from omni_flow.compute_flow.diffusion.config import CacheDitConfig
from omni_flow.compute_flow.diffusion.identity import RequestGeneration
from omni_flow.compute_flow.diffusion.runtime.chunk import (
    CommittedChunk,
    SemanticChunkCommit,
    SemanticChunkProfile,
    SemanticChunkSession,
    execute_semantic_chunks,
)
from omni_flow.control_flow.sdk.protocol import RequestKey

from .layout import (
    H3PackedLayout,
    H3ReferenceBlock,
    build_fl2va_layout,
    build_ref2va_layout,
)
from .math import (
    H3DualSchedule,
    H3ShapePlan,
    build_dual_schedule,
    dual_euler_step,
    unpack_audio_tokens,
    pack_audio_latent,
    patchify_video_latent,
    unpatchify_video_tokens,
)
from .native import H3CacheDitState, H3NativeOutput, H3PackedForwardInput


class H3RuntimeError(RuntimeError):
    """Raised when an H3 request or component violates the runtime ABI."""


H3_IMAGE_CONDITION_TIMESTEP = 0.999
H3_AUDIO_CONDITION_TIMESTEP = 1.0


@dataclass(frozen=True, slots=True)
class H3TextCondition:
    embeddings: torch.Tensor
    token_tags: torch.Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.embeddings, torch.Tensor) or self.embeddings.ndim != 2:
            raise H3RuntimeError("text embeddings must be rank two")
        if self.embeddings.shape[1] != 5120:
            raise H3RuntimeError("H3 text embeddings must have width 5120")
        if (
            not isinstance(self.token_tags, torch.Tensor)
            or self.token_tags.dtype != torch.long
            or self.token_tags.shape != (self.embeddings.shape[0],)
        ):
            raise H3RuntimeError("text token tags must align with embeddings")
        if self.embeddings.shape[0] <= 0:
            raise H3RuntimeError("H3 text condition cannot be empty")


@dataclass(frozen=True, slots=True)
class H3VisualCondition:
    rows: torch.Tensor
    keyframe_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.rows, torch.Tensor) or self.rows.ndim != 2:
            raise H3RuntimeError("visual condition rows must be rank two")
        if self.rows.shape[1] != 96:
            raise H3RuntimeError("visual condition rows must have width 96")
        object.__setattr__(self, "keyframe_indices", tuple(self.keyframe_indices))


@dataclass(frozen=True, slots=True)
class H3ReferenceCondition:
    """Encoded Ref2VA anchors and their ordered layout descriptors."""

    blocks: tuple[H3ReferenceBlock, ...]
    visual_rows: torch.Tensor
    audio_rows: torch.Tensor

    def __post_init__(self) -> None:
        blocks = tuple(self.blocks)
        if not blocks or not all(isinstance(item, H3ReferenceBlock) for item in blocks):
            raise H3RuntimeError("Ref2VA condition requires typed reference blocks")
        for name, value, width in (
            ("visual_rows", self.visual_rows, 96),
            ("audio_rows", self.audio_rows, 32),
        ):
            if not isinstance(value, torch.Tensor) or value.ndim != 2:
                raise H3RuntimeError(f"{name} must be rank two")
            if value.shape[1] != width:
                raise H3RuntimeError(f"{name} must have width {width}")
        expected_visual = sum(item.visual_rows for item in blocks)
        expected_audio = sum(item.audio_rows for item in blocks)
        if self.visual_rows.shape[0] != expected_visual:
            raise H3RuntimeError("reference visual rows do not match block metadata")
        if self.audio_rows.shape[0] != expected_audio:
            raise H3RuntimeError("reference audio rows do not match block metadata")
        if expected_visual <= 0:
            raise H3RuntimeError("Ref2VA requires an image or video reference")
        object.__setattr__(self, "blocks", blocks)


@dataclass(frozen=True, slots=True)
class H3GenerateSpec:
    task: str
    duration_seconds: float
    height: int
    width: int
    num_steps: int
    seed: int
    output_id: str = "0"

    def __post_init__(self) -> None:
        if self.task not in {"t2va", "fl2va", "ref2va"}:
            raise H3RuntimeError("H3 task must be t2va, fl2va, or ref2va")
        if isinstance(self.num_steps, bool) or not isinstance(self.num_steps, int):
            raise H3RuntimeError("num_steps must be an integer")
        if not 2 <= self.num_steps <= 100:
            raise H3RuntimeError("num_steps must be in [2,100] sigma points")
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise H3RuntimeError("seed must be a non-negative integer")
        if not isinstance(self.output_id, str) or not self.output_id:
            raise H3RuntimeError("output_id must be non-empty")


@dataclass(frozen=True, slots=True)
class H3StepMetric:
    step_index: int
    video_sigma: float
    audio_sigma: float
    elapsed_ns: int


@dataclass(frozen=True, slots=True)
class H3LatentResult:
    video_latent: torch.Tensor
    audio_latent: torch.Tensor
    shape: H3ShapePlan
    layout: H3PackedLayout
    schedule: H3DualSchedule
    metrics: tuple[H3StepMetric, ...]
    condition_refine_ns: int = 0
    condition_refine_reuses: int = 0
    static_prepare_ns: int = 0
    static_prepare_reuses: int = 0
    cache_dit_skip_steps: int = 0
    cache_dit_refresh_steps: int = 0
    cache_dit_resident_bytes: int = 0


@dataclass(frozen=True, slots=True)
class H3SemanticChunkResult:
    """Ordered causal chunks; each item is independently decodable."""

    chunks: tuple[H3LatentResult, ...]
    profile_id: str
    requested_duration_seconds: float
    causal_modalities: tuple[str, ...]


class H3Denoiser(Protocol):
    def __call__(self, packed: H3PackedForwardInput) -> H3NativeOutput: ...


class H3NativeModelDenoiser:
    """Adapt a native H3 module to the compact runtime callable."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model

    def prepare_text(self, text: torch.Tensor) -> torch.Tensor:
        encode = getattr(self.model, "encode_text", None)
        if not callable(encode):
            raise H3RuntimeError("native denoiser has no exact text encoder")
        with torch.inference_mode():
            return encode(text)

    def prepare_rotary(
        self, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prepare = getattr(self.model, "prepare_rotary", None)
        if not callable(prepare):
            raise H3RuntimeError("native denoiser has no rotary preparation")
        with torch.inference_mode():
            return prepare(position_ids)

    def prepare_media_conditions(
        self, video: torch.Tensor, audio: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        prepare = getattr(self.model, "encode_media_conditions", None)
        if not callable(prepare):
            raise H3RuntimeError("native denoiser has no media condition encoder")
        with torch.inference_mode():
            return prepare(video, audio)

    @property
    def num_layers(self) -> int:
        blocks = getattr(self.model, "transformer_blocks", ())
        return len(blocks)

    def begin_request(self) -> None:
        controller = getattr(self.model, "module_offload_controller", None)
        if controller is not None:
            controller.begin_request()

    def end_request(self) -> None:
        controller = getattr(self.model, "module_offload_controller", None)
        if controller is not None:
            controller.end_request()

    def __call__(self, packed: H3PackedForwardInput) -> H3NativeOutput:
        with torch.inference_mode():
            output = self.model(
                packed.video,
                packed.audio,
                packed.text,
                packed.timestep,
                packed.timestep_indices,
                packed.token_tags,
                packed.position_ids,
                packed.video_indices,
                packed.audio_indices,
                packed.text_indices,
                packed.attention_mask,
                packed.encoded_text,
                packed.rotary,
                packed.encoded_video_condition,
                packed.encoded_audio_condition,
                packed.cache_state,
                packed.step_index,
                packed.force_cache_refresh,
                packed.metadata_prevalidated,
                packed.sequence_lengths,
            )
        if not isinstance(output, H3NativeOutput):
            raise H3RuntimeError("denoiser returned an incompatible output")
        return output


def _seeded_noise(
    shape: tuple[int, ...], seed: int, device: torch.device
) -> torch.Tensor:
    # CPU generation is deterministic across batch packing and does not consume
    # the process-global CUDA RNG stream.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float32).to(device)


def _initial_video_rows(
    shape: H3ShapePlan, seed: int, device: torch.device
) -> torch.Tensor:
    """Draw checkpoint-compatible channel-major noise, then patchify it."""

    generator = torch.Generator(device="cpu").manual_seed(seed)
    latent = torch.randn(
        (
            1,
            24,
            shape.video_latent_t,
            shape.video_latent_h,
            shape.video_latent_w,
        ),
        generator=generator,
        dtype=torch.float32,
    )
    return patchify_video_latent(latent)[0].to(device)


def _augment_visual_condition(
    visual: H3VisualCondition,
    shape: H3ShapePlan,
    *,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Apply the released FL2VA fixed condition-noise recipe."""

    count = len(visual.keyframe_indices)
    spatial_rows = (shape.video_latent_h // 2) * (shape.video_latent_w // 2)
    if count <= 0 or visual.rows.shape[0] != count * spatial_rows:
        raise H3RuntimeError("FL2VA visual rows do not match the keyframe layout")
    clean = visual.rows.detach().to(device="cpu", dtype=torch.float32)
    output: list[torch.Tensor] = []
    for index in range(count):
        # Each condition restarts the same deterministic stream.  The draw is
        # sized using the target temporal extent before taking its first
        # latent frame; drawing only the condition shape changes the stream.
        generator = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(
            (
                1,
                24,
                shape.video_latent_t + count,
                shape.video_latent_h,
                shape.video_latent_w,
            ),
            generator=generator,
            dtype=torch.float32,
        )[:, :, :1]
        noise_rows = patchify_video_latent(noise)[0]
        start = index * spatial_rows
        clean_rows = clean[start : start + spatial_rows]
        output.append(
            H3_IMAGE_CONDITION_TIMESTEP * clean_rows
            + (1.0 - H3_IMAGE_CONDITION_TIMESTEP) * noise_rows
        )
    return torch.cat(output, dim=0).to(device)


def _augment_reference_visuals(
    reference: H3ReferenceCondition,
    shape: H3ShapePlan,
    *,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Apply the fixed 0.999 anchor noise independently per visual reference."""

    visual_blocks = tuple(item for item in reference.blocks if item.visual_rows)
    clean = reference.visual_rows.detach().to(device="cpu", dtype=torch.float32)
    row_offset = 0
    output: list[torch.Tensor] = []
    for block in visual_blocks:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        draw_t = max(shape.video_latent_t + len(visual_blocks), block.latent_t)
        noise = torch.randn(
            (1, 24, draw_t, block.latent_h, block.latent_w),
            generator=generator,
            dtype=torch.float32,
        )[:, :, : block.latent_t]
        noise_rows = patchify_video_latent(noise)[0]
        clean_rows = clean[row_offset : row_offset + block.visual_rows]
        output.append(
            H3_IMAGE_CONDITION_TIMESTEP * clean_rows
            + (1.0 - H3_IMAGE_CONDITION_TIMESTEP) * noise_rows
        )
        row_offset += block.visual_rows
    if row_offset != clean.shape[0]:
        raise H3RuntimeError("reference visual row accounting mismatch")
    return torch.cat(output).to(device)


def _step_metadata(
    layout: H3PackedLayout,
    *,
    video_sigma: float,
    audio_sigma: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    video_t = 1.0 - video_sigma
    audio_t = 1.0 - audio_sigma
    row_timesteps = torch.full(
        (layout.used_length,), video_t, dtype=torch.float32, device=device
    )
    video_indices = layout.video_indices.to(device)
    condition_indices = video_indices[(~layout.video_update_mask).to(device)]
    if condition_indices.numel():
        row_timesteps[condition_indices] = max(video_t, H3_IMAGE_CONDITION_TIMESTEP)
    audio_indices = layout.audio_indices.to(device)
    row_timesteps[audio_indices] = audio_t
    audio_condition_indices = audio_indices[(~layout.audio_update_mask).to(device)]
    if audio_condition_indices.numel():
        row_timesteps[audio_condition_indices] = max(
            audio_t, H3_AUDIO_CONDITION_TIMESTEP
        )
    return torch.unique(row_timesteps, sorted=True, return_inverse=True)


@dataclass(frozen=True, slots=True)
class _StepMetadataPlan:
    """Map four modality/timestep classes without sorting every packed row."""

    categories: torch.Tensor

    @classmethod
    def build(
        cls, layout: H3PackedLayout, *, device: torch.device
    ) -> _StepMetadataPlan:
        categories = torch.zeros(layout.used_length, dtype=torch.long, device=device)
        video_indices = layout.video_indices.to(device)
        video_condition = video_indices[(~layout.video_update_mask).to(device)]
        categories[video_condition] = 1
        audio_indices = layout.audio_indices.to(device)
        categories[audio_indices] = 2
        audio_condition = audio_indices[(~layout.audio_update_mask).to(device)]
        categories[audio_condition] = 3
        return cls(categories)

    def materialize(
        self, *, video_sigma: float, audio_sigma: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        video_t = 1.0 - video_sigma
        audio_t = 1.0 - audio_sigma
        values = torch.tensor(
            (
                video_t,
                max(video_t, H3_IMAGE_CONDITION_TIMESTEP),
                audio_t,
                max(audio_t, H3_AUDIO_CONDITION_TIMESTEP),
            ),
            dtype=torch.float32,
            device=self.categories.device,
        )
        timesteps, category_inverse = torch.unique(
            values, sorted=True, return_inverse=True
        )
        return timesteps, category_inverse[self.categories]


def _cache_front_block_count(config: CacheDitConfig, num_layers: int) -> int:
    if num_layers < 2:
        raise H3RuntimeError("Cache-DiT requires at least two transformer blocks")

    def indices(names: tuple[str, ...], label: str) -> tuple[int, ...]:
        result = []
        for name in names:
            prefix = "transformer_blocks."
            if not name.startswith(prefix) or not name[len(prefix) :].isdigit():
                raise H3RuntimeError(
                    f"H3 Cache-DiT {label} must use transformer_blocks.N names"
                )
            result.append(int(name[len(prefix) :]))
        return tuple(result)

    if not config.front_blocks and not config.back_blocks:
        return min(5, num_layers - 1)
    front = indices(config.front_blocks, "front_blocks")
    back = indices(config.back_blocks, "back_blocks")
    if not front or not back:
        raise H3RuntimeError("H3 Cache-DiT requires both front and back blocks")
    expected_front = tuple(range(len(front)))
    expected_back = tuple(range(len(front), num_layers))
    if front != expected_front or back != expected_back:
        raise H3RuntimeError(
            "H3 Cache-DiT blocks must partition one contiguous front prefix "
            "and the remaining back suffix"
        )
    return len(front)


def _batch_compatibility_key(spec: H3GenerateSpec, layout: H3PackedLayout) -> str:
    """Return model/schedule compatibility, deliberately excluding layout.

    Variable shapes, modality counts and reference layouts are represented by
    the public variable-batch offsets.  Including them here would silently
    disable padding-free continuous batching.
    """

    del layout
    # The physical forward ABI is determined by task/layout, not by the
    # request's schedule length.  Each queued row carries its current sigma in
    # ``timestep``; excluding num_steps lets a late request join an older one
    # even when their current denoise-step indices differ.
    return f"h3-step-batch-v3:{spec.task}"


class H3GenerationRuntime:
    """Complete request-local packed denoise path through latent production."""

    def __init__(
        self,
        denoiser: H3Denoiser,
        *,
        device: str | torch.device,
        cache_dit: CacheDitConfig | None = None,
    ) -> None:
        if not callable(denoiser):
            raise H3RuntimeError("denoiser must be callable")
        self.denoiser = denoiser
        self.device = torch.device(device)
        if cache_dit is not None and not isinstance(cache_dit, CacheDitConfig):
            raise H3RuntimeError("cache_dit must be CacheDitConfig")
        self.cache_dit = cache_dit

    def generate_latents(
        self,
        spec: H3GenerateSpec,
        text: H3TextCondition,
        *,
        visual: H3VisualCondition | None = None,
        reference: H3ReferenceCondition | None = None,
        abort_token: RequestAbortToken | None = None,
        on_step: Callable[[H3StepMetric], None] | None = None,
    ) -> H3LatentResult:
        begin = getattr(self.denoiser, "begin_request", None)
        end = getattr(self.denoiser, "end_request", None)
        if callable(begin):
            begin()
        try:
            return self._generate_latents_impl(
                spec,
                text,
                visual=visual,
                reference=reference,
                abort_token=abort_token,
                on_step=on_step,
            )
        finally:
            if callable(end):
                end()

    def generate_semantic_chunks(
        self,
        spec: H3GenerateSpec,
        text: H3TextCondition,
        *,
        max_chunks: int,
        visual: H3VisualCondition | None = None,
        reference: H3ReferenceCondition | None = None,
        abort_token: RequestAbortToken | None = None,
        on_chunk: Callable[[int, H3LatentResult], None] | None = None,
    ) -> H3SemanticChunkResult:
        """Generate temporal chunks with model-native causal latent carry.

        H3 has no LLM-style attention KV. Its released FL2VA checkpoint carries
        the prior clean latent plane as the next chunk's first-frame anchor;
        Ref2VA carries the prior clean video/audio latents as a reference block.
        The public semantic-chunk session still owns ordering, extend-token
        accounting, abort and commit. Models with causal attention instead bind
        the same session to paged prefix KV refs.
        """

        if (
            isinstance(max_chunks, bool)
            or not isinstance(max_chunks, int)
            or max_chunks <= 0
        ):
            raise H3RuntimeError("max_chunks must be positive")
        possible = max(1, int(spec.duration_seconds // 4.0))
        chunk_count = min(max_chunks, possible)
        chunk_duration = spec.duration_seconds / chunk_count
        profile = SemanticChunkProfile(
            "minimax_h3.causal_latent.v1",
            chunk_tokens=1,
            max_chunks=chunk_count,
            publish_prefix_kv=False,
            cache_dit_cross_chunk=False,
        )
        session = SemanticChunkSession(
            RequestGeneration(RequestKey("minimax-h3", spec.output_id), 0),
            profile,
        )
        next_visual = visual
        next_reference = reference
        shape = H3ShapePlan.build(chunk_duration, spec.height, spec.width)
        # Admission counts only this extend. Previously committed causal carry
        # remains visible to attention but must not consume max-total-token
        # budget again.
        initial_condition_tokens = (
            int(visual.rows.shape[0])
            if visual is not None
            else (
                0
                if reference is None
                else int(reference.visual_rows.shape[0] + reference.audio_rows.shape[0])
            )
        )

        def current_tokens(_chunk_index: int) -> int:
            return shape.current_tokens(
                text_tokens=int(text.embeddings.shape[0]),
                reference_tokens=initial_condition_tokens,
            )

        def denoise(execution: Any) -> H3LatentResult:
            chunk_index = execution.layout.chunk_index
            chunk_task = (
                "fl2va" if chunk_index and spec.task in {"t2va", "fl2va"} else spec.task
            )
            chunk_spec = H3GenerateSpec(
                chunk_task,
                chunk_duration,
                spec.height,
                spec.width,
                spec.num_steps,
                spec.seed + chunk_index * 1_000_003,
                f"{spec.output_id}:chunk:{chunk_index}",
            )
            return self.generate_latents(
                chunk_spec,
                text,
                visual=next_visual if chunk_task == "fl2va" else None,
                reference=next_reference if chunk_task == "ref2va" else None,
                abort_token=abort_token,
            )

        def finalize(execution: Any, result: H3LatentResult) -> SemanticChunkCommit:
            nonlocal next_visual, next_reference
            if spec.task in {"t2va", "fl2va"}:
                last_plane = (
                    patchify_video_latent(result.video_latent[:, :, -1:])[0]
                    .detach()
                    .cpu()
                )
                next_visual = H3VisualCondition(last_plane, (0,))
            else:
                assert next_reference is not None
                previous = H3ReferenceBlock(
                    "video",
                    latent_t=result.shape.video_latent_t,
                    latent_h=result.shape.video_latent_h,
                    latent_w=result.shape.video_latent_w,
                    audio_t=result.shape.audio_latent_t,
                )
                next_reference = H3ReferenceCondition(
                    next_reference.blocks + (previous,),
                    torch.cat(
                        (
                            next_reference.visual_rows.detach().cpu(),
                            patchify_video_latent(result.video_latent)[0]
                            .detach()
                            .cpu(),
                        )
                    ),
                    torch.cat(
                        (
                            next_reference.audio_rows.detach().cpu(),
                            pack_audio_latent(result.audio_latent)[0].detach().cpu(),
                        )
                    ),
                )
            return SemanticChunkCommit(
                result,
                carry={
                    "chunk_index": execution.layout.chunk_index,
                    "video_latent_t": result.shape.video_latent_t,
                    "audio_latent_t": result.shape.audio_latent_t,
                    "causal_modalities": (
                        ("video", "audio")
                        if spec.task == "ref2va"
                        else ("video",)
                    ),
                },
                cache_dit_state=(
                    {
                        "skip_steps": result.cache_dit_skip_steps,
                        "refresh_steps": result.cache_dit_refresh_steps,
                    }
                    if profile.cache_dit_cross_chunk
                    else None
                ),
            )

        def committed(item: CommittedChunk) -> None:
            if on_chunk is not None:
                on_chunk(item.chunk_index, item.output)

        outputs = execute_semantic_chunks(
            session,
            current_tokens=current_tokens,
            denoise=denoise,
            finalize=finalize,
            on_commit=committed,
        )
        return H3SemanticChunkResult(
            tuple(item.output for item in outputs),
            profile.profile_id,
            spec.duration_seconds,
            ("video", "audio") if spec.task == "ref2va" else ("video",),
        )

    def _generate_latents_impl(
        self,
        spec: H3GenerateSpec,
        text: H3TextCondition,
        *,
        visual: H3VisualCondition | None = None,
        reference: H3ReferenceCondition | None = None,
        abort_token: RequestAbortToken | None = None,
        on_step: Callable[[H3StepMetric], None] | None = None,
    ) -> H3LatentResult:
        if not isinstance(spec, H3GenerateSpec) or not isinstance(
            text, H3TextCondition
        ):
            raise H3RuntimeError("invalid generation input")
        if spec.task == "t2va" and visual is not None:
            raise H3RuntimeError("t2va does not accept a visual condition")
        if spec.task == "fl2va" and visual is None:
            raise H3RuntimeError("fl2va requires a visual condition")
        if spec.task != "ref2va" and reference is not None:
            raise H3RuntimeError("reference anchors are only valid for ref2va")
        if spec.task == "ref2va" and reference is None:
            raise H3RuntimeError("ref2va requires encoded reference anchors")
        if spec.task == "ref2va" and visual is not None:
            raise H3RuntimeError("ref2va uses reference, not FL2VA visual anchors")
        shape = H3ShapePlan.build(spec.duration_seconds, spec.height, spec.width)
        if reference is not None:
            layout = build_ref2va_layout(
                shape,
                text_tags=text.token_tags.cpu(),
                references=reference.blocks,
            )
        else:
            keyframes = visual.keyframe_indices if visual is not None else ()
            layout = build_fl2va_layout(
                shape,
                text_tags=text.token_tags.cpu(),
                keyframe_indices=keyframes,
            )
        condition_count = int((~layout.video_update_mask).sum().item())
        if visual is not None and visual.rows.shape[0] != condition_count:
            raise H3RuntimeError(
                f"visual rows {visual.rows.shape[0]} do not match layout {condition_count}"
            )
        schedule = build_dual_schedule(spec.num_steps)
        target_video = _initial_video_rows(shape, spec.seed, self.device)
        target_audio = _seeded_noise((shape.audio_tokens, 32), spec.seed, self.device)
        if reference is not None:
            video = torch.empty(
                (condition_count + shape.video_tokens, 96), device=self.device
            )
            video[:condition_count] = _augment_reference_visuals(
                reference, shape, seed=spec.seed, device=self.device
            )
            video[condition_count:] = target_video
            audio_condition_count = int((~layout.audio_update_mask).sum().item())
            audio = torch.empty(
                (audio_condition_count + shape.audio_tokens, 32), device=self.device
            )
            audio[:audio_condition_count] = reference.audio_rows.to(
                self.device, dtype=torch.float32
            )
            audio[audio_condition_count:] = target_audio
        elif condition_count:
            video = torch.empty(
                (condition_count + shape.video_tokens, 96), device=self.device
            )
            video[:condition_count] = _augment_visual_condition(
                visual, shape, seed=spec.seed, device=self.device
            )
            video[condition_count:] = target_video
            audio = target_audio
        else:
            video = target_video
            audio = target_audio
        text_embeddings = text.embeddings.to(self.device)
        prepare_text = getattr(self.denoiser, "prepare_text", None)
        prepare_rotary = getattr(self.denoiser, "prepare_rotary", None)
        prepare_media = getattr(self.denoiser, "prepare_media_conditions", None)
        condition_refine_ns = 0
        static_prepare_ns = 0
        static_started_ns = monotonic_ns()
        if callable(prepare_text):
            from omni_flow.compute_flow.utils.device import DeviceAdapter

            device_adapter = DeviceAdapter(self.device)
            if device_adapter.is_accelerator:
                refine_started = device_adapter.create_timing_event()
                refine_finished = device_adapter.create_timing_event()
                refine_started.record()
                encoded_text = prepare_text(text_embeddings.unsqueeze(0))
                refine_finished.record()
                refine_finished.synchronize()
                condition_refine_ns = int(
                    refine_started.elapsed_time(refine_finished) * 1_000_000
                )
            else:
                refine_started_ns = monotonic_ns()
                encoded_text = prepare_text(text_embeddings.unsqueeze(0))
                condition_refine_ns = monotonic_ns() - refine_started_ns
        else:
            encoded_text = None
        used_positions = layout.position_ids[: layout.used_length].to(self.device)
        rotary = prepare_rotary(used_positions) if callable(prepare_rotary) else None
        video_condition_count = int((~layout.video_update_mask).sum().item())
        audio_condition_count = int((~layout.audio_update_mask).sum().item())
        if callable(prepare_media) and (video_condition_count or audio_condition_count):
            encoded_video_condition, encoded_audio_condition = prepare_media(
                video[:video_condition_count].unsqueeze(0),
                audio[:audio_condition_count].unsqueeze(0),
            )
        else:
            encoded_video_condition = encoded_audio_condition = None
        from omni_flow.compute_flow.utils.device import DeviceAdapter

        device_adapter = DeviceAdapter(self.device)
        if device_adapter.is_accelerator:
            static_finished = device_adapter.create_timing_event()
            # The text path above already synchronized its own event. Record a
            # completion marker so preparation is complete before denoise.
            static_finished.record()
            static_finished.synchronize()
        static_prepare_ns = monotonic_ns() - static_started_ns
        if abort_token is not None and abort_token.requested:
            raise H3RuntimeError("H3 request aborted after static preparation")
        metrics: list[H3StepMetric] = []
        used_tags = layout.token_tags[: layout.used_length].to(self.device)
        video_indices = layout.video_indices.to(self.device)
        audio_indices = layout.audio_indices.to(self.device)
        text_indices = layout.text_indices.to(self.device)
        video_mask = layout.video_update_mask.to(self.device)
        audio_mask = layout.audio_update_mask.to(self.device)
        step_metadata = _StepMetadataPlan.build(layout, device=self.device)
        cache_state = None
        if self.cache_dit is not None:
            num_layers = int(getattr(self.denoiser, "num_layers", 0))
            front_blocks = _cache_front_block_count(self.cache_dit, num_layers)
            cache_state = H3CacheDitState(
                front_blocks,
                self.cache_dit.warmup_steps,
                float(self.cache_dit.threshold or 0.0),
                self.cache_dit.max_continuous_skips,
                self.cache_dit.force_refresh_steps,
            )
        batch_base_key = (
            _batch_compatibility_key(spec, layout) if cache_state is None else None
        )
        if device_adapter.is_accelerator:
            started_event = device_adapter.create_timing_event()
            finished_event = device_adapter.create_timing_event()
        else:
            started_event = finished_event = None

        for step in range(schedule.num_steps):
            if abort_token is not None and abort_token.requested:
                raise H3RuntimeError("H3 request aborted at denoise safe point")
            if started_event is not None:
                started_event.record()
                started_ns = None
            else:
                started_ns = monotonic_ns()
            timesteps, inverse = step_metadata.materialize(
                video_sigma=schedule.video_sigmas[step],
                audio_sigma=schedule.audio_sigmas[step],
            )
            packed = H3PackedForwardInput(
                video=video.unsqueeze(0),
                audio=audio.unsqueeze(0),
                text=text_embeddings.unsqueeze(0),
                timestep=timesteps,
                timestep_indices=inverse,
                token_tags=used_tags,
                position_ids=used_positions,
                video_indices=video_indices,
                audio_indices=audio_indices,
                text_indices=text_indices,
                attention_mask=None,
                encoded_text=encoded_text,
                rotary=rotary,
                encoded_video_condition=encoded_video_condition,
                encoded_audio_condition=encoded_audio_condition,
                cache_state=cache_state,
                step_index=step,
                force_cache_refresh=step == schedule.num_steps - 1,
                batch_key=(
                    batch_base_key
                ),
                # Semantic chunks carry prior clean latents separately. This
                # field remains the current/extend count, never causal history
                # plus extend attention length.
                batch_token_count=layout.used_length,
                metadata_prevalidated=True,
                batch_row_key=spec.output_id,
            )
            prediction = self.denoiser(packed)
            if (
                prediction.video.shape != packed.video.shape
                or prediction.audio.shape != packed.audio.shape
            ):
                raise H3RuntimeError("denoiser output shape differs from packed inputs")
            video, audio = dual_euler_step(
                video,
                audio,
                prediction.video[0],
                prediction.audio[0],
                schedule,
                step,
                video_update_mask=video_mask[:, None],
                audio_update_mask=audio_mask[:, None],
            )
            if finished_event is not None:
                finished_event.record()
                # This is the request's documented abort/preemption safe
                # point. Waiting once per step keeps cancellation bounded and
                # makes per-step telemetry measure GPU work, not enqueue time.
                finished_event.synchronize()
                elapsed_ns = int(started_event.elapsed_time(finished_event) * 1_000_000)
            else:
                assert started_ns is not None
                elapsed_ns = monotonic_ns() - started_ns
            metric = H3StepMetric(
                step,
                schedule.video_sigmas[step],
                schedule.audio_sigmas[step],
                elapsed_ns,
            )
            metrics.append(metric)
            if on_step is not None:
                on_step(metric)

        target_video_rows = video[video_mask].unsqueeze(0)
        target_audio_rows = audio[audio_mask].unsqueeze(0)
        video_latent = unpatchify_video_tokens(
            target_video_rows,
            frames=shape.video_latent_t,
            height=shape.video_latent_h,
            width=shape.video_latent_w,
        )
        audio_latent = unpack_audio_tokens(
            target_audio_rows,
            steps=shape.audio_latent_t,
        )
        return H3LatentResult(
            video_latent,
            audio_latent,
            shape,
            layout,
            schedule,
            tuple(metrics),
            condition_refine_ns,
            schedule.num_steps - 1 if encoded_text is not None else 0,
            static_prepare_ns,
            (
                schedule.num_steps - 1
                if any(
                    value is not None
                    for value in (
                        rotary,
                        encoded_video_condition,
                        encoded_audio_condition,
                    )
                )
                else 0
            ),
            0 if cache_state is None else cache_state.skip_steps,
            0 if cache_state is None else cache_state.refresh_steps,
            0 if cache_state is None else cache_state.resident_bytes,
        )


__all__ = (
    "H3Denoiser",
    "H3GenerateSpec",
    "H3GenerationRuntime",
    "H3LatentResult",
    "H3NativeModelDenoiser",
    "H3ReferenceCondition",
    "H3RuntimeError",
    "H3SemanticChunkResult",
    "H3StepMetric",
    "H3TextCondition",
    "H3VisualCondition",
)
