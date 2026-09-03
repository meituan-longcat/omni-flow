# SPDX-License-Identifier: Apache-2.0
"""Common migration policy for legacy diffusion model families.

The records here describe deployment defaults and semantic differences only.
They contain no model forward, scheduler, allocator or backend-private type.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Iterable

from .artifacts import ArtifactKind, ArtifactSpec
from .capabilities import CapabilityManifest, CapabilityResult
from .config import (
    AttentionConfig,
    CacheAccelerationConfig,
    CacheDitConfig,
    DiffusionV2Config,
    GroupProvider,
    KVConfig,
    ParallelConfig,
    QuantizationConfig,
    RuntimeConfig,
    SharedWeightsConfig,
)
from .identity import FrozenParams
from .domains import (
    BackendRef,
    BatchProfile,
    ComponentRef,
    ExecutionDomainSpec,
    GroupRef,
)
from .program.compiler import BoundProgram, ProgramCompiler
from .program.ir import (
    DiffusionProgram,
    LoopCarrySpec,
    LoopKind,
    LoopRegion,
    OperationNode,
    SequenceRegion,
)
from .program.ops import (
    AbortContract,
    BatchContract,
    CacheContract,
    CompileContract,
    EffectKind,
    OperationScope,
    OperationCatalog,
    OperationDefinition,
    OperationSpec,
    ParallelContract,
    ResourceContract,
)


class MigrationContractError(ValueError):
    """Raised when a model cannot satisfy the selected V2 baseline."""


class MigrationWave(str, Enum):
    IMAGE_LLM_BACKBONE = "image_llm_backbone"
    VIDEO_VLA = "video_vla"
    REMAINING = "remaining"


class PrefixStrategy(str, Enum):
    NONE = "none"
    EXTERNAL_COND = "external_cond"
    EXTERNAL_ALL_BRANCHES = "external_all_branches"
    EXTERNAL_COND_DERIVED_UNCOND = "external_cond_derived_uncond"


@dataclass(frozen=True, slots=True)
class ModelMigrationSpec:
    model_id: str
    wave: MigrationWave
    variants: tuple[str, ...]
    branch_names: tuple[str, ...]
    prefix_strategy: PrefixStrategy
    cache_component_id: str
    output_modality: str
    solver_id: str = "flow_euler"
    current_attention: str = "bidirectional"
    semantic_chunk: bool = False
    weight_sharing: bool = True
    # Model specs opt in only after their real numerical forward binds the
    # common Cache-DiT runtime. Eligibility metadata alone is not execution.
    cache_dit: bool = False
    # True only when the model adapter lowers multiple logical requests into
    # one physical model invocation. Serial batch_forward loops remain false.
    supports_physical_batching: bool = False
    # True only when that physical invocation accepts per-request timesteps.
    # A scheduler batch is not sufficient: the numerical adapter must pack a
    # distinct timestep tensor for every request row.
    supports_mixed_timestep_batching: bool = False

    def __post_init__(self) -> None:
        for name in (
            "model_id",
            "cache_component_id",
            "output_modality",
            "solver_id",
            "current_attention",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise MigrationContractError(f"{name} must be non-empty")
        if self.current_attention not in {"bidirectional", "causal"}:
            raise MigrationContractError(
                "current_attention must be bidirectional or causal"
            )
        if not isinstance(self.wave, MigrationWave):
            object.__setattr__(self, "wave", MigrationWave(self.wave))
        if not isinstance(self.prefix_strategy, PrefixStrategy):
            object.__setattr__(
                self, "prefix_strategy", PrefixStrategy(self.prefix_strategy)
            )
        for name in ("variants", "branch_names"):
            values = tuple(getattr(self, name))
            if not values or not all(
                isinstance(value, str) and value for value in values
            ):
                raise MigrationContractError(f"{name} must be non-empty")
            if len(set(values)) != len(values):
                raise MigrationContractError(f"{name} contains duplicates")
            object.__setattr__(self, name, values)
        if self.branch_names[0] != "cond":
            raise MigrationContractError("branch row zero must be cond")
        for name in (
            "semantic_chunk",
            "weight_sharing",
            "cache_dit",
            "supports_physical_batching",
            "supports_mixed_timestep_batching",
        ):
            if not isinstance(getattr(self, name), bool):
                raise MigrationContractError(f"{name} must be boolean")
        if self.supports_mixed_timestep_batching and not self.supports_physical_batching:
            raise MigrationContractError(
                "mixed-timestep batching requires physical batching"
            )


_LAYER_RE = re.compile(r"^(?P<prefix>.+\.layers)\.(?P<index>[0-9]+)(?:\.|$)")


def resolve_cache_dit_blocks(
    module_names: Iterable[str],
    *,
    front_count: int = 1,
    back_count: int = 1,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Resolve stable transformer block roots after model construction.

    Layer counts differ across Hunyuan/BAGEL/Lance checkpoints, so migration
    config must not hard-code a last-layer index.  Ambiguous stacks fail closed.
    """

    if isinstance(front_count, bool) or not isinstance(front_count, int) or front_count < 1:
        raise MigrationContractError("front_count must be positive")
    if isinstance(back_count, bool) or not isinstance(back_count, int) or back_count < 1:
        raise MigrationContractError("back_count must be positive")
    stacks: dict[str, set[int]] = {}
    for raw in module_names:
        if not isinstance(raw, str):
            raise MigrationContractError("module names must be strings")
        match = _LAYER_RE.match(raw)
        if match is not None:
            stacks.setdefault(match.group("prefix"), set()).add(
                int(match.group("index"))
            )
    if len(stacks) != 1:
        raise MigrationContractError(
            "Cache-DiT requires exactly one unambiguous transformer layer stack"
        )
    prefix, indices = next(iter(stacks.items()))
    ordered = tuple(sorted(indices))
    required = front_count + back_count
    if len(ordered) < required:
        raise MigrationContractError(
            f"Cache-DiT requires at least {required} transformer blocks"
        )
    front_indices = ordered[:front_count]
    back_indices = ordered[-back_count:]
    if set(front_indices).intersection(back_indices):
        raise MigrationContractError("Cache-DiT front/back blocks overlap")
    return (
        tuple(f"{prefix}.{index}" for index in front_indices),
        tuple(f"{prefix}.{index}" for index in back_indices),
    )


def build_migration_config(
    spec: ModelMigrationSpec,
    *,
    module_names: Iterable[str] = (),
    tp_size: int = 2,
    sp_size: int = 2,
    require_distributed_baseline: bool = True,
    max_running_requests: int = 8,
    max_total_tokens: int = 65_536,
    cache_dit_threshold: float = 0.05,
    cache_dit_max_bytes: int = 1 << 30,
) -> DiffusionV2Config:
    """Build the strict distributed BF16 baseline for a migrated model.

    TP and SP are intentionally enabled by default.  Single-device numerical
    golden runs must explicitly set ``require_distributed_baseline=False``;
    production migration profiles therefore cannot silently lose either axis.
    """

    if not isinstance(spec, ModelMigrationSpec):
        raise MigrationContractError("spec must be ModelMigrationSpec")
    if not isinstance(require_distributed_baseline, bool):
        raise MigrationContractError(
            "require_distributed_baseline must be a boolean"
        )
    for name, value in (("tp_size", tp_size), ("sp_size", sp_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise MigrationContractError(f"{name} must be positive")
    if require_distributed_baseline and (tp_size < 2 or sp_size < 2):
        raise MigrationContractError(
            "migration baseline requires tp_size>=2 and sp_size>=2"
        )
    cache = CacheAccelerationConfig()
    if spec.cache_dit:
        front, back = resolve_cache_dit_blocks(module_names)
        cache = CacheAccelerationConfig(
            backend="cache_dit",
            feature_dtype="bfloat16",
            max_bytes=cache_dit_max_bytes,
            max_cached_states=max_running_requests * len(spec.branch_names),
            cache_dit=CacheDitConfig(
                profile="dbcache",
                warmup_steps=2,
                front_blocks=front,
                back_blocks=back,
                threshold=cache_dit_threshold,
                max_continuous_skips=1,
                cross_chunk_state=False,
            ),
        )
    return DiffusionV2Config(
        runtime=RuntimeConfig(
            max_running_requests=max_running_requests,
            max_total_tokens=max_total_tokens,
            # Zero keeps admission token/workspace based rather than imposing
            # a second, conflicting request-count batch limit.
            max_batch_size=0,
        ),
        parallel=ParallelConfig(
            group_provider=GroupProvider.SRT_BRIDGE,
            tp_size=tp_size,
            sp_size=sp_size,
        ),
        kv=KVConfig(prefix_cache=spec.prefix_strategy is not PrefixStrategy.NONE),
        cache_acceleration=cache,
        shared_weights=SharedWeightsConfig(
            enabled=spec.weight_sharing,
            group=f"{spec.model_id}_llm_diffusion",
        ),
        # The migration baseline is BF16/FP32 with no weight or activation
        # quantization.  Quantized profiles remain explicit opt-ins.
        quantization=QuantizationConfig(
            weight=None,
            activation=None,
            kv_dtype="auto",
            cache_feature_dtype="bfloat16" if spec.cache_dit else "auto",
        ),
        attention=AttentionConfig(backend="sglang.external_forward"),
    )


def validate_migration_accelerators(
    config: DiffusionV2Config, available_accelerators: int
) -> int:
    """Validate one execution domain against the Cartesian parallel mesh."""

    if not isinstance(config, DiffusionV2Config):
        raise MigrationContractError("config must be DiffusionV2Config")
    if (
        isinstance(available_accelerators, bool)
        or not isinstance(available_accelerators, int)
        or available_accelerators < 1
    ):
        raise MigrationContractError("available_accelerators must be positive")
    parallel = config.parallel
    required = (
        parallel.tp_size
        * parallel.sp_size
        * parallel.cfg_size
        * parallel.ep_size
        * parallel.dp_size
        * parallel.pp_size
    )
    if available_accelerators < required:
        raise MigrationContractError(
            "insufficient accelerators for diffusion parallel mesh: "
            f"required={required} available={available_accelerators}"
        )
    return required


def _artifact(
    name: str,
    kind: ArtifactKind,
    shape: tuple[int | str | None, ...],
    dtype: str,
) -> ArtifactSpec:
    return ArtifactSpec(name, kind, shape, dtype)


def _local_operation(
    model_id: str,
    op_id: str,
    *,
    inputs: tuple[ArtifactSpec, ...],
    outputs: tuple[ArtifactSpec, ...],
    scope: OperationScope = OperationScope.REQUEST,
    metadata: FrozenParams | None = None,
) -> OperationNode:
    return OperationNode(
        f"node.{op_id}",
        OperationSpec(
            op_id,
            f"{model_id}.{op_id}",
            "1",
            inputs=inputs,
            outputs=outputs,
            scope=scope,
            metadata=metadata or FrozenParams(),
        ),
    )


def build_migration_program(
    spec: ModelMigrationSpec,
    *,
    max_steps: int = 256,
    max_model_batch_rows: int = 128,
) -> DiffusionProgram:
    """Build the common stage-free program skeleton for a migrated model.

    Numerical implementations remain model-owned handlers, while the denoise
    loop, safe-point abort, cache ownership and distributed leaf ABI are
    uniform V2 contracts.
    """

    if not isinstance(spec, ModelMigrationSpec):
        raise MigrationContractError("spec must be ModelMigrationSpec")
    if max_steps < 1 or max_model_batch_rows < 1:
        raise MigrationContractError("program limits must be positive")

    condition = _artifact(
        "condition.input", ArtifactKind.CONDITION, ("condition_tokens",), "json"
    )
    condition_ready = _artifact(
        "condition.ready", ArtifactKind.CONDITION, ("condition_tokens",), "json"
    )
    schedule = _artifact(
        "timestep.schedule", ArtifactKind.TIMESTEP, ("steps",), "float32"
    )
    latent_initial = _artifact(
        "latent.initial", ArtifactKind.LATENT, ("batch", "latent_tokens", "channels"), "bfloat16"
    )
    latent_loop = _artifact(
        "latent.loop", ArtifactKind.LATENT, ("batch", "latent_tokens", "channels"), "bfloat16"
    )
    branch_noise = _artifact(
        "noise.branches",
        ArtifactKind.NOISE_PREDICTION,
        ("physical_rows", "latent_tokens", "channels"),
        "float32",
    )
    guided_noise = _artifact(
        "noise.guided",
        ArtifactKind.NOISE_PREDICTION,
        ("batch", "latent_tokens", "channels"),
        "float32",
    )
    latent_next = _artifact(
        "latent.next", ArtifactKind.LATENT, ("batch", "latent_tokens", "channels"), "bfloat16"
    )
    latent_final = _artifact(
        "latent.final", ArtifactKind.LATENT, ("batch", "latent_tokens", "channels"), "bfloat16"
    )

    normalize = _local_operation(
        spec.model_id,
        "normalize_condition",
        inputs=(condition,),
        outputs=(condition_ready,),
    )
    prepare_schedule = _local_operation(
        spec.model_id,
        "prepare_schedule",
        inputs=(condition_ready,),
        outputs=(schedule,),
    )
    prepare_latent = _local_operation(
        spec.model_id,
        "prepare_latent",
        inputs=(condition_ready, schedule),
        outputs=(latent_initial,),
    )
    denoise = OperationNode(
        "node.denoiser_forward",
        OperationSpec(
            "denoiser_forward",
            f"{spec.model_id}.denoiser_forward",
            "1",
            inputs=(condition_ready, schedule, latent_loop),
            outputs=(branch_noise,),
            scope=OperationScope.STEP,
            effects=(EffectKind.CACHE_READ, EffectKind.SCRATCH_WRITE),
            execution_domain_id=f"{spec.model_id}.backbone",
            component_ids=(spec.cache_component_id,),
            required_capabilities=("forward", "parallel.sp", "parallel.tp"),
            batch=BatchContract(
                fusible=True,
                compatibility_fields=(
                    "branch_count",
                    "collective_signature",
                    "dtype",
                    "latent_shape",
                ),
                allows_variable_shape=True,
                allows_variable_timestep=True,
                max_rows=max_model_batch_rows,
            ),
            parallel=ParallelContract(
                group_roles=("sp", "tp"),
                collective_signature=(
                    "sp.input_shard",
                    "tp.model_forward",
                    "sp.output_gather",
                ),
            ),
            cache=CacheContract(
                read_namespaces=(
                    ("global_param.prefix_kv", "cache_dit.features")
                    if spec.cache_dit
                    else ("global_param.prefix_kv",)
                ),
                identity_fields=(
                    "branch_id",
                    "component_id",
                    "model_revision",
                    "parallel_digest",
                ),
            ),
            abort=AbortContract(safe_point=True),
            resources=ResourceContract(estimator=f"{spec.model_id}.extend_tokens"),
            compile=CompileContract(
                modes=("eager", "regional", "cuda_graph"),
                dynamic_shapes=True,
                bucket_fields=(
                    "branch_count",
                    "dtype",
                    "latent_shape",
                    "token_layout",
                ),
            ),
            metadata=FrozenParams(
                {
                    "branch_names": spec.branch_names,
                    "cache_dit_eligible": spec.cache_dit,
                    "prefix_strategy": spec.prefix_strategy.value,
                    "current_attention": spec.current_attention,
                }
            ),
        ),
    )
    guidance = _local_operation(
        spec.model_id,
        "guidance_combine",
        inputs=(branch_noise,),
        outputs=(guided_noise,),
        scope=OperationScope.STEP,
    )
    solver = _local_operation(
        spec.model_id,
        "solver_step",
        inputs=(latent_loop, guided_noise, schedule),
        outputs=(latent_next,),
        scope=OperationScope.STEP,
        metadata=FrozenParams({"solver_id": spec.solver_id}),
    )
    loop = LoopRegion(
        "denoise.steps",
        LoopKind.DENOISE_STEP,
        "request.num_steps",
        max_steps,
        SequenceRegion("denoise.body", (denoise, guidance, solver)),
        (
            LoopCarrySpec(
                "latent.initial", latent_loop, "latent.next", latent_final
            ),
        ),
    )
    return DiffusionProgram(
        f"{spec.model_id}.generate",
        "1",
        SequenceRegion(
            f"{spec.model_id}.root",
            (normalize, prepare_schedule, prepare_latent, loop),
        ),
        (condition,),
        ("latent.final",),
        required_capabilities=("forward", "parallel.sp", "parallel.tp"),
        metadata=FrozenParams(
            {
                "migration_wave": spec.wave.value,
                "output_modality": spec.output_modality,
                "semantic_chunk": spec.semantic_chunk,
                "current_attention": spec.current_attention,
                "solver_id": spec.solver_id,
                "stage_free": True,
                "supports_physical_batching": spec.supports_physical_batching,
                "supports_mixed_timestep_batching": (
                    spec.supports_mixed_timestep_batching
                ),
            }
        ),
    )


def build_migration_execution_domain(
    spec: ModelMigrationSpec,
    *,
    weight_identity: str,
    max_request_batch_size: int = 8,
    max_model_batch_rows: int = 128,
    max_total_tokens: int = 65_536,
    max_inflight_requests: int = 32,
    tp_size: int = 1,
    sp_size: int = 1,
) -> ExecutionDomainSpec:
    """Build the single resident SRT leaf domain used by migrated programs."""

    if not isinstance(spec, ModelMigrationSpec):
        raise MigrationContractError("spec must be ModelMigrationSpec")
    capabilities = CapabilityManifest(
        f"{spec.model_id}.srt_external_forward",
        tuple(
            (name, CapabilityResult.supported())
            for name in (
                f"attention.layout.{spec.current_attention}",
                "dtype.bfloat16",
                "forward",
                "parallel.sp",
                "parallel.tp",
            )
        ),
    )
    component = ComponentRef(
        spec.cache_component_id,
        "llm_backbone",
        weight_identity,
    )
    backend = BackendRef(
        "sglang.external_forward",
        "1",
        capabilities.digest,
    )
    for name, value in (("tp_size", tp_size), ("sp_size", sp_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise MigrationContractError(f"{name} must be positive")
    groups = (
        GroupRef(
            f"{spec.model_id}.tp",
            "tp",
            tp_size,
            tuple(range(tp_size)),
            0,
            f"srt:{spec.model_id}:tp",
        ),
        GroupRef(
            f"{spec.model_id}.sp",
            "sp",
            sp_size,
            tuple(range(sp_size)),
            0,
            f"srt:{spec.model_id}:sp",
        ),
    )
    return ExecutionDomainSpec(
        f"{spec.model_id}.backbone",
        backend,
        (component,),
        group_refs=groups,
        batch=BatchProfile(
            max_request_batch_size=max_request_batch_size,
            max_model_batch_rows=max_model_batch_rows,
            max_total_tokens=max_total_tokens,
            max_inflight_requests=max_inflight_requests,
        ),
        capabilities=capabilities,
        required_capabilities=(
            "forward",
            "parallel.sp",
            "parallel.tp",
        ),
        dtype="bfloat16",
        artifact_kinds=("latent", "noise_prediction"),
        attention_layouts=(spec.current_attention,),
    )


def compile_migration_program(
    spec: ModelMigrationSpec,
    domain: ExecutionDomainSpec,
    *,
    max_steps: int = 256,
) -> BoundProgram:
    """Compile the common stage-free program against one concrete domain."""

    if domain.domain_id != f"{spec.model_id}.backbone":
        raise MigrationContractError("migration domain targets another model")
    local_kinds = (
        "normalize_condition",
        "prepare_schedule",
        "prepare_latent",
        "guidance_combine",
        "solver_step",
    )
    definitions = [
        OperationDefinition(
            f"{spec.model_id}.{name}",
            "1",
            tuple(OperationScope),
            (EffectKind.PURE,),
            requires_execution_domain=False,
        )
        for name in local_kinds
    ]
    definitions.append(
        OperationDefinition(
            f"{spec.model_id}.denoiser_forward",
            "1",
            (OperationScope.STEP,),
            (EffectKind.CACHE_READ, EffectKind.SCRATCH_WRITE),
            required_capabilities=("forward", "parallel.sp", "parallel.tp"),
        )
    )
    catalog = OperationCatalog(
        f"{spec.model_id}.migration",
        tuple(definitions),
    )
    return ProgramCompiler(
        catalog=catalog,
        runtime_capabilities=domain.capabilities,
        execution_domains=(domain,),
    ).compile(
        build_migration_program(
            spec,
            max_steps=max_steps,
            max_model_batch_rows=domain.batch.max_model_batch_rows,
        )
    )


__all__ = (
    "MigrationContractError",
    "MigrationWave",
    "ModelMigrationSpec",
    "PrefixStrategy",
    "build_migration_config",
    "build_migration_execution_domain",
    "build_migration_program",
    "compile_migration_program",
    "resolve_cache_dit_blocks",
    "validate_migration_accelerators",
)
