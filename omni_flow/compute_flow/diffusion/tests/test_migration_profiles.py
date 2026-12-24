from __future__ import annotations

from dataclasses import replace

import pytest

from ..config import GroupProvider
from ..migration import (
    MigrationContractError,
    MigrationWave,
    ModelMigrationSpec,
    PrefixStrategy,
    build_migration_config,
    build_migration_program,
    resolve_cache_dit_blocks,
    validate_migration_accelerators,
)
from ..program.ir import LoopRegion, SequenceRegion
from ..program.validator import ProgramValidator
from ..runtime.migration_runtime import (
    _extract_cache_acceleration,
    _reserve_physical_request_rows,
    build_paged_sglang_runtime,
    build_stage_free_runtime,
)


_TEST_MIGRATIONS = {
    "hunyuan_image3": ModelMigrationSpec(
        "hunyuan_image3",
        MigrationWave.IMAGE_LLM_BACKBONE,
        ("t2i", "ti2i"),
        ("cond", "uncond"),
        PrefixStrategy.EXTERNAL_COND,
        "hunyuan_image3_backbone",
        "image",
        supports_physical_batching=True,
        supports_mixed_timestep_batching=True,
    ),
    "bagel": ModelMigrationSpec(
        "bagel",
        MigrationWave.IMAGE_LLM_BACKBONE,
        ("t2i", "image_edit"),
        ("cond", "text_uncond", "image_uncond"),
        PrefixStrategy.EXTERNAL_COND_DERIVED_UNCOND,
        "bagel_backbone",
        "image",
        supports_physical_batching=True,
        supports_mixed_timestep_batching=True,
    ),
    "lance": ModelMigrationSpec(
        "lance",
        MigrationWave.IMAGE_LLM_BACKBONE,
        ("t2i", "image_edit", "i2v", "video_edit"),
        ("cond", "text_uncond", "text_vision_uncond"),
        PrefixStrategy.EXTERNAL_COND_DERIVED_UNCOND,
        "lance_backbone",
        "multimodal",
        supports_physical_batching=True,
        supports_mixed_timestep_batching=True,
    ),
    "cosmos3": ModelMigrationSpec(
        "cosmos3",
        MigrationWave.VIDEO_VLA,
        ("text_to_video", "forward_dynamics", "policy", "inverse_dynamics"),
        ("cond", "uncond"),
        PrefixStrategy.EXTERNAL_COND,
        "cosmos3_backbone",
        "multimodal",
        solver_id="flow_unipc",
        supports_physical_batching=True,
        supports_mixed_timestep_batching=True,
    ),
    "smolvla": ModelMigrationSpec(
        "smolvla",
        MigrationWave.VIDEO_VLA,
        ("action_chunk",),
        ("cond",),
        PrefixStrategy.EXTERNAL_ALL_BRANCHES,
        "smolvla_action_expert",
        "action",
        current_attention="causal",
        cache_dit=False,
        supports_physical_batching=True,
        supports_mixed_timestep_batching=True,
    ),
}


def _modules(count: int = 8):
    for index in range(count):
        yield f"model.layers.{index}"
        yield f"model.layers.{index}.self_attn"
        yield f"model.layers.{index}.mlp"


def test_first_wave_model_differences_are_explicit() -> None:
    hunyuan = _TEST_MIGRATIONS["hunyuan_image3"]
    bagel = _TEST_MIGRATIONS["bagel"]
    lance = _TEST_MIGRATIONS["lance"]
    assert {item.wave for item in (hunyuan, bagel, lance)} == {
        MigrationWave.IMAGE_LLM_BACKBONE
    }
    assert all(
        item.supports_physical_batching for item in (hunyuan, bagel, lance)
    )
    assert all(
        item.supports_mixed_timestep_batching
        for item in (hunyuan, bagel, lance)
    )
    assert _TEST_MIGRATIONS["smolvla"].supports_physical_batching is True
    assert _TEST_MIGRATIONS["smolvla"].supports_mixed_timestep_batching is True
    assert hunyuan.branch_names == ("cond", "uncond")
    assert bagel.branch_names == ("cond", "text_uncond", "image_uncond")
    assert lance.branch_names == (
        "cond",
        "text_uncond",
        "text_vision_uncond",
    )
    assert bagel.prefix_strategy is PrefixStrategy.EXTERNAL_COND_DERIVED_UNCOND
    assert lance.prefix_strategy is PrefixStrategy.EXTERNAL_COND_DERIVED_UNCOND


def test_cache_dit_blocks_resolve_from_checkpoint_layer_count() -> None:
    front, back = resolve_cache_dit_blocks(_modules(32), front_count=2, back_count=2)
    assert front == ("model.layers.0", "model.layers.1")
    assert back == ("model.layers.30", "model.layers.31")
    with pytest.raises(MigrationContractError, match="exactly one"):
        resolve_cache_dit_blocks(
            tuple(_modules(4)) + tuple(
                name.replace("model.layers", "other.layers")
                for name in _modules(4)
            )
        )


def test_cache_dit_requires_explicit_model_opt_in() -> None:
    spec = replace(_TEST_MIGRATIONS["bagel"], cache_dit=True)
    config = build_migration_config(
        spec, module_names=_modules(28)
    )
    assert config.parallel.group_provider is GroupProvider.SRT_BRIDGE
    assert config.parallel.tp_size == 2
    assert config.parallel.sp_size == 2
    assert config.runtime.max_batch_size == 0
    assert config.cache_acceleration.backend == "cache_dit"
    assert config.cache_acceleration.cache_dit is not None
    assert config.cache_acceleration.cache_dit.max_continuous_skips == 1
    assert config.quantization.weight is None
    assert config.quantization.activation is None
    assert config.shared_weights.enabled

    default = build_migration_config(
        _TEST_MIGRATIONS["bagel"], module_names=()
    )
    assert default.cache_acceleration.backend == "none"


def test_default_profile_does_not_silently_disable_parallel_axis() -> None:
    with pytest.raises(MigrationContractError, match="tp_size>=2"):
        build_migration_config(
            _TEST_MIGRATIONS["hunyuan_image3"],
            module_names=_modules(32),
            tp_size=1,
        )

    single = build_migration_config(
        _TEST_MIGRATIONS["hunyuan_image3"],
        module_names=_modules(32),
        tp_size=1,
        sp_size=1,
        require_distributed_baseline=False,
    )
    assert single.parallel.tp_size == 1
    assert single.parallel.sp_size == 1


def test_default_tp_x_sp_profile_requires_four_accelerators() -> None:
    config = build_migration_config(
        _TEST_MIGRATIONS["hunyuan_image3"], module_names=_modules(32)
    )
    assert validate_migration_accelerators(config, 4) == 4
    with pytest.raises(MigrationContractError, match="required=4 available=2"):
        validate_migration_accelerators(config, 2)


def test_smolvla_keeps_causal_action_chunk_without_cache_dit() -> None:
    spec = _TEST_MIGRATIONS["smolvla"]
    config = build_migration_config(spec, module_names=())
    assert not spec.semantic_chunk
    assert spec.current_attention == "causal"
    assert config.cache_acceleration.backend == "none"


@pytest.mark.parametrize(
    ("backend_params", "message"),
    (
        ({"sequence_parallel_size": 2}, "no physical SP lowering"),
    ),
)
def test_external_runtime_rejects_declared_but_unbound_optimizations(
    backend_params, message
) -> None:
    with pytest.raises(NotImplementedError, match=message):
        build_paged_sglang_runtime(
            spec=_TEST_MIGRATIONS["hunyuan_image3"],
            backend_params=backend_params,
            memory_manager=object(),
            numerics_factory=lambda runtime, planner: object(),
            weight_identity="test",
            model_path="/model",
        )


def test_external_runtime_extracts_only_model_bound_cache_policy() -> None:
    raw = {
        "cache_acceleration": {
            "backend": "cache_dit",
            "feature_dtype": "bfloat16",
            "max_bytes": 1024,
            "max_cached_states": 2,
            "cache_dit": {
                "profile": "dbcache",
                "warmup_steps": 1,
                "threshold": 0.05,
                "max_continuous_skips": 1,
            },
        },
        "tensor_parallel_size": 2,
    }
    eligible = replace(_TEST_MIGRATIONS["hunyuan_image3"], cache_dit=True)
    config = _extract_cache_acceleration(raw, eligible)
    assert config.backend == "cache_dit"
    assert "cache_acceleration" not in raw
    assert raw["tensor_parallel_size"] == 2

    with pytest.raises(ValueError, match="does not bind Cache-DiT"):
        _extract_cache_acceleration(
            {
                "cache_acceleration": config.to_dict(),
            },
            _TEST_MIGRATIONS["smolvla"],
        )


def test_external_runtime_can_disable_cache_dit_for_controlled_ab(
    monkeypatch,
) -> None:
    monkeypatch.setenv("OMNI_FLOW_CACHE_DIT_MODE", "off")
    raw = {
        "cache_acceleration": {
            "backend": "cache_dit",
            "max_bytes": 1024,
            "max_cached_states": 2,
            "cache_dit": {"profile": "dbcache"},
        }
    }

    config = _extract_cache_acceleration(
        raw, replace(_TEST_MIGRATIONS["hunyuan_image3"], cache_dit=True)
    )

    assert config.backend == "none"
    assert "cache_acceleration" not in raw


def test_external_runtime_rejects_unknown_cache_dit_ab_mode(monkeypatch) -> None:
    monkeypatch.setenv("OMNI_FLOW_CACHE_DIT_MODE", "maybe")
    with pytest.raises(ValueError, match="must be 'config' or 'off'"):
        _extract_cache_acceleration(
            {}, replace(_TEST_MIGRATIONS["hunyuan_image3"], cache_dit=True)
        )


def test_cosmos_covers_forward_dynamics_and_uses_unipc() -> None:
    spec = _TEST_MIGRATIONS["cosmos3"]
    assert "forward_dynamics" in spec.variants
    assert spec.solver_id == "flow_unipc"


def test_stage_free_runtime_binds_discovered_paged_kv_capacity() -> None:
    class FakeRuntime:
        tp_size = 1
        device = "cpu"

        def load_model(self) -> None:
            pass

        def unload(self) -> None:
            pass

        async def forward_async(self, **kwargs):
            del kwargs

        async def prepare_workspace_async(self, *args, **kwargs):
            pass

        async def release_workspace_async(self, *args, **kwargs):
            pass

    bundle = build_stage_free_runtime(
        spec=_TEST_MIGRATIONS["cosmos3"],
        numerics=object(),
        runtime=FakeRuntime(),
        batch_forward=lambda runtime, batch: {},
        weight_identity="test",
        model_path="/model",
        max_running_requests=4,
        max_total_tokens=65_536,
        max_model_batch_rows=12,
        max_batched_kv_pages=1_996,
    )

    budget = bundle.orchestrator.scheduler.admission.budget
    assert budget.max_running_requests == 4
    assert budget.max_batched_kv_pages == 1_996
    assert bundle.orchestrator.scheduler.config.batch_wait_ns == 100_000_000
    assert (
        bundle.orchestrator.scheduler.config.initial_batch_wait_ns
        == 1_000_000_000
    )


def test_stage_free_runtime_queues_more_inflight_than_admission_activates() -> None:
    class FakeRuntime:
        tp_size = 1
        device = "cpu"

        def load_model(self) -> None:
            pass

        def unload(self) -> None:
            pass

        async def forward_async(self, **kwargs):
            del kwargs

        async def prepare_workspace_async(self, *args, **kwargs):
            pass

        async def release_workspace_async(self, *args, **kwargs):
            pass

    bundle = build_stage_free_runtime(
        spec=_TEST_MIGRATIONS["cosmos3"],
        numerics=object(),
        runtime=FakeRuntime(),
        batch_forward=lambda runtime, batch: {},
        weight_identity="test",
        model_path="/model",
        max_running_requests=2,
        max_inflight_requests=4,
        max_model_batch_rows=6,
    )

    assert bundle.orchestrator.max_inflight_requests == 4
    assert bundle.orchestrator.max_active_requests == 2
    assert bundle.orchestrator.scheduler.admission.budget.max_running_requests == 2
    domain = next(iter(bundle.orchestrator.bindings.values())).domain
    assert domain.batch.max_inflight_requests == 4


def test_stage_free_runtime_can_disable_cross_request_batch_wait() -> None:
    class FakeRuntime:
        tp_size = 1
        device = "cpu"

        def load_model(self) -> None:
            pass

        def unload(self) -> None:
            pass

        async def forward_async(self, **kwargs):
            del kwargs

        async def prepare_workspace_async(self, *args, **kwargs):
            pass

        async def release_workspace_async(self, *args, **kwargs):
            pass

    bundle = build_stage_free_runtime(
        spec=_TEST_MIGRATIONS["cosmos3"],
        numerics=object(),
        runtime=FakeRuntime(),
        batch_forward=lambda runtime, batch: {},
        weight_identity="test",
        model_path="/model",
        enable_cross_request_batch_wait=False,
        cooperative_window_seconds=0.001,
    )

    assert bundle.orchestrator.scheduler.config.batch_wait_ns == 0
    assert bundle.orchestrator.scheduler.config.initial_batch_wait_ns == 0
    assert bundle.orchestrator.cooperative_window_seconds == pytest.approx(0.001)


def test_sglang_request_pool_is_sized_for_expanded_physical_rows() -> None:
    params = {"max_running_requests": 4}

    _reserve_physical_request_rows(params, 12)

    assert params["max_running_requests"] == 12


@pytest.mark.parametrize("model_id", ("hunyuan_image3", "bagel", "lance"))
def test_first_wave_program_is_stage_free_and_step_schedulable(model_id: str) -> None:
    program = build_migration_program(_TEST_MIGRATIONS[model_id])
    ProgramValidator().validate(
        program, require_terminal=False, allow_system_ops=False
    )
    assert program.metadata["stage_free"] is True
    assert isinstance(program.root, SequenceRegion)
    loop = program.root.children[-1]
    assert isinstance(loop, LoopRegion)
    assert loop.safe_yield
    denoise = loop.body.children[0]
    assert denoise.operation.execution_domain_id == f"{model_id}.backbone"
    assert denoise.operation.parallel.group_roles == ("sp", "tp")
    assert denoise.operation.metadata["branch_names"] == (
        _TEST_MIGRATIONS[model_id].branch_names
    )


@pytest.mark.parametrize("flags", [{"enable_cuda_graph": True}, {"disable_cuda_graph": False}])
def test_resident_graph_flags_lower_to_bounded_pure_regions(flags):
    from ..runtime.migration_runtime import _extract_model_compile
    config = _extract_model_compile(dict(flags))
    assert config.mode.value == "cuda_graph"
    assert config.max_capture_buckets == 128
    assert config.max_capture_bytes == 512 << 20
    assert config.fallback_policy.value == "error"


def test_resident_graph_compile_policy_rejects_conflicting_flags():
    from ..runtime.migration_runtime import _extract_model_compile
    with pytest.raises(ValueError, match="conflict"):
        _extract_model_compile({"enable_cuda_graph": True, "compile": {"mode": "eager"}})
