from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import pytest

from ..capabilities import (
    CapabilityError,
    CapabilityManifest,
    CapabilityResult,
    CapabilityStatus,
    NOT_APPLICABLE,
    SUPPORTED,
    UNSUPPORTED,
    intersect_manifests,
)
from ..domains import (
    BackendRef,
    BatchProfile,
    ComponentRef,
    ExecutionDomainSpec,
    GroupRef,
    KVAccess,
    LoaderProfile,
    ProcessGroupRef,
    QuantizationProfile,
    ResourceProfile,
)


def _manifest() -> CapabilityManifest:
    return CapabilityManifest.from_mapping(
        {
            "name": "ready.wan",
            "schema_version": "1",
            "capabilities": {
                "forward": {
                    "status": "SUPPORTED",
                    "details": {"abi": "1", "layouts": ["full", "block_causal"]},
                },
                "parallel.tp": "SUPPORTED",
                "parallel.ep": "SUPPORTED",
                "kv.paged_view": "SUPPORTED",
                "quant.weight.fp8": "SUPPORTED",
                "quant.weight.mxfp4": "SUPPORTED",
                "quant.kv.fp8": "SUPPORTED",
                "weights.shared": "SUPPORTED",
                "operator.moe": "SUPPORTED",
                "operator.paged_attention": "SUPPORTED",
                "cache.dit": "SUPPORTED",
                "attention.layout.full": "SUPPORTED",
                "attention.layout.block_causal": "SUPPORTED",
                "dtype.bfloat16": "SUPPORTED",
                "compile.inductor": "SUPPORTED",
                "offload.blockwise": "SUPPORTED",
                "residency.on_demand": "SUPPORTED",
            },
        }
    )


def _domain(**overrides: object) -> ExecutionDomainSpec:
    capabilities = _manifest()
    values: dict[str, object] = {
        "domain_id": "wan.high_noise",
        "backend_ref": BackendRef(
            "sglang_srt", "0.5.2", capability_digest=capabilities.digest
        ),
        "component_refs": (
            ComponentRef(
                "dit.high_noise",
                "dit",
                "hf:wan2.2@0123456789abcdef",
                "transformer/high_noise",
            ),
        ),
        "group_refs": (
            GroupRef(
                "world.0",
                "world",
                4,
                (0, 1, 2, 3),
                local_rank=0,
                handle_ref="world/local",
            ),
            GroupRef(
                "tp.0", "tp", 2, (0, 1), local_rank=0, handle_ref="tp/local"
            ),
            GroupRef(
                "ep.0", "ep", 2, (0, 1), local_rank=0, handle_ref="ep/local"
            ),
        ),
        "kv_access": KVAccess.GP_NON_OWNING_PAGED_VIEW,
        "quantization": QuantizationProfile(
            weight_format="fp8", kv_format="fp8", compute_dtype="bfloat16"
        ),
        "loader": LoaderProfile(
            loader_id="sglang_srt",
            version="0.5.2",
            shared_weight=True,
        ),
        "batch": BatchProfile(
            max_request_batch_size=4,
            max_model_batch_rows=8,
            max_total_tokens=32768,
            max_inflight_requests=8,
        ),
        "resources": ResourceProfile(
            device_type="cuda",
            device_ids=(0, 1),
            workspace_bytes=1024,
            reserved_memory_bytes=2048,
            max_output_bytes=1 << 20,
            timeout_ms=30_000,
        ),
        "capabilities": capabilities,
        "required_capabilities": ("forward",),
        "artifact_kinds": ("latents", "conditioning"),
        "attention_layouts": ("full", "block_causal"),
        "operator_capabilities": ("moe", "paged_attention"),
        "cache_instrumentation": ("cache_dit",),
        "dtype": "bfloat16",
    }
    values.update(overrides)
    return ExecutionDomainSpec(**values)  # type: ignore[arg-type]


def test_capability_results_are_explicit_and_immutable() -> None:
    assert SUPPORTED is CapabilityStatus.SUPPORTED
    assert UNSUPPORTED is CapabilityStatus.UNSUPPORTED
    assert NOT_APPLICABLE is CapabilityStatus.NOT_APPLICABLE
    assert CapabilityResult.from_value("SUPPORTED").is_supported

    with pytest.raises(ValueError, match="include a reason"):
        CapabilityResult.from_value("UNSUPPORTED")
    with pytest.raises(ValueError, match="include a reason"):
        CapabilityResult(CapabilityStatus.NOT_APPLICABLE)
    with pytest.raises(ValueError, match="non-finite"):
        CapabilityResult.supported(details={"score": float("nan")})

    result = CapabilityResult.supported(details={"nested": {"b": 2, "a": 1}})
    with pytest.raises(FrozenInstanceError):
        result.reason = "changed"  # type: ignore[misc]
    assert result.to_canonical()["details"] == {"nested": {"a": 1, "b": 2}}


def test_manifest_intersection_is_strict_and_deterministic() -> None:
    left = CapabilityManifest.from_mapping(
        {
            "forward": {"status": "SUPPORTED", "details": {"abi": "1"}},
            "ep": "SUPPORTED",
            "cache": {"status": "NOT_APPLICABLE", "reason": "not requested"},
        },
        name="model",
    )
    right = CapabilityManifest.from_mapping(
        {
            "forward": {"status": "SUPPORTED", "details": {"abi": "1"}},
            "ep": {"status": "UNSUPPORTED", "reason": "kernel missing"},
            "cache": {"status": "NOT_APPLICABLE", "reason": "not configured"},
            "sp": "SUPPORTED",
        },
        name="backend",
    )

    result = intersect_manifests(left, right, name="ready")
    assert result.get("forward").status is CapabilityStatus.SUPPORTED  # type: ignore[union-attr]
    assert result.get("ep").status is CapabilityStatus.UNSUPPORTED  # type: ignore[union-attr]
    assert result.get("cache").status is CapabilityStatus.NOT_APPLICABLE  # type: ignore[union-attr]
    assert result.get("sp").status is CapabilityStatus.UNSUPPORTED  # type: ignore[union-attr]
    assert "not declared by model" in result.get("sp").reason  # type: ignore[union-attr]
    assert result.digest == left.intersection(right, name="ready").digest

    result.require("forward")
    with pytest.raises(CapabilityError, match="ep: UNSUPPORTED"):
        result.require("forward", "ep")
    with pytest.raises(CapabilityError, match="not declared"):
        result.require("unknown")


def test_manifest_intersection_preserves_mixed_not_applicable() -> None:
    model = CapabilityManifest.from_mapping(
        {
            "cache.dit": {
                "status": "NOT_APPLICABLE",
                "reason": "model has no cache instrumentation contract",
            }
        },
        name="model",
    )
    backend = CapabilityManifest.from_mapping(
        {"cache.dit": "SUPPORTED"}, name="backend"
    )

    ready = model.intersection(backend, name="ready")
    result = ready.get("cache.dit")
    assert result is not None
    assert result.status is CapabilityStatus.NOT_APPLICABLE
    assert "model has no cache" in result.reason
    with pytest.raises(CapabilityError, match="NOT_APPLICABLE"):
        ready.require("cache.dit")

    unavailable_backend = CapabilityManifest.from_mapping(
        {
            "cache.dit": {
                "status": "UNSUPPORTED",
                "reason": "backend hook missing",
            }
        },
        name="unavailable_backend",
    )
    assert (
        model.intersection(unavailable_backend, name="unavailable")
        .get("cache.dit")
        .status
        is CapabilityStatus.UNSUPPORTED
    )


def test_capability_names_are_canonical_and_schema_versions_do_not_mix() -> None:
    first = CapabilityManifest.from_mapping(
        {"Paged_KV": "SUPPORTED"}, name="first", schema_version="1"
    )
    second = CapabilityManifest.from_mapping(
        {"paged_kv": "SUPPORTED"}, name="second", schema_version="2"
    )

    assert first.get("PAGED_KV").is_supported  # type: ignore[union-attr]
    assert "paged_kv" in first
    with pytest.raises(CapabilityError, match="schema migrator"):
        first.intersection(second)
    same_version = second.intersection(second, name="v2.intersection")
    assert same_version.schema_version == "2"


def test_manifest_rejects_duplicate_unknown_and_incompatible_details() -> None:
    with pytest.raises(ValueError, match="duplicate capability"):
        CapabilityManifest(
            "bad", (("forward", CapabilityResult.supported()), ("forward", CapabilityResult.supported()))
        )
    with pytest.raises(ValueError, match="unknown capability result fields"):
        CapabilityResult.from_value({"status": "SUPPORTED", "fallback": True})

    a = CapabilityManifest.from_mapping(
        {"forward": {"status": "SUPPORTED", "details": {"abi": "1"}}},
        name="a",
    )
    b = CapabilityManifest.from_mapping(
        {"forward": {"status": "SUPPORTED", "details": {"abi": "2"}}},
        name="b",
    )
    assert a.intersection(b).get("forward").status is CapabilityStatus.UNSUPPORTED  # type: ignore[union-attr]


def test_execution_domain_round_trip_and_stable_digest() -> None:
    domain = _domain()
    parsed = ExecutionDomainSpec.from_mapping(domain.to_canonical())

    assert parsed == domain
    assert parsed.digest == domain.digest
    assert len(domain.digest) == 64
    assert domain.component("dit.high_noise").kind == "dit"
    assert domain.group("tp").ranks == (0, 1)  # type: ignore[union-attr]
    assert domain.group("cfg") is None
    assert ProcessGroupRef is GroupRef
    assert domain.require_valid() is domain
    assert set(domain.required_capabilities) == {
        "forward",
        "parallel.tp",
        "parallel.ep",
        "kv.paged_view",
        "quant.weight.fp8",
        "quant.kv.fp8",
        "weights.shared",
        "operator.moe",
        "operator.paged_attention",
        "cache.dit",
        "attention.layout.full",
        "attention.layout.block_causal",
        "dtype.bfloat16",
    }
    assert "parallel.world" not in domain.required_capabilities
    assert not any(
        capability.startswith("artifact.")
        for capability in domain.required_capabilities
    )


def test_ready_domain_derives_non_default_profile_capabilities() -> None:
    manifest_data = _manifest().to_canonical()
    manifest_data["capabilities"].update(  # type: ignore[union-attr]
        {
            "quant.activation.fp8": "SUPPORTED",
            "weights.shared.read_only": "SUPPORTED",
            "compile.inductor": "SUPPORTED",
            "offload.blockwise": "SUPPORTED",
            "residency.on_demand": "SUPPORTED",
        }
    )
    manifest = CapabilityManifest.from_mapping(manifest_data)
    domain = _domain(
        backend_ref=BackendRef(
            "sglang_srt", "0.5.2", capability_digest=manifest.digest
        ),
        capabilities=manifest,
        quantization=QuantizationProfile(
            weight_format="fp8",
            activation_format="fp8",
            kv_format="fp8",
            compute_dtype="bfloat16",
        ),
        loader=LoaderProfile(
            loader_id="sglang_srt",
            version="0.5.2",
            shared_weight=True,
            follower_read_only=True,
        ),
        compile_profile="inductor",
        offload_profile="blockwise",
        residency_profile="on_demand",
    )

    assert {
        "quant.activation.fp8",
        "weights.shared.read_only",
        "compile.inductor",
        "offload.blockwise",
        "residency.on_demand",
    }.issubset(domain.required_capabilities)


def test_ready_domain_requires_complete_capability_evidence() -> None:
    mapping = _domain().to_canonical()
    mapping["backend_ref"]["capability_digest"] = ""  # type: ignore[index]
    with pytest.raises(CapabilityError, match="backend capability_digest"):
        ExecutionDomainSpec.from_mapping(mapping)

    mapping = _domain().to_canonical()
    mapping["capabilities"] = {
        "name": "empty",
        "schema_version": "1",
        "capabilities": {},
    }
    with pytest.raises(CapabilityError, match="non-empty capability manifest"):
        ExecutionDomainSpec.from_mapping(mapping)

    mapping = _domain().to_canonical()
    mapping["required_capabilities"] = []
    with pytest.raises(CapabilityError, match="requires explicit required_capabilities"):
        ExecutionDomainSpec.from_mapping(mapping)

    for field_name in ("capabilities", "required_capabilities"):
        mapping = _domain().to_canonical()
        del mapping[field_name]
        with pytest.raises(ValueError, match="missing fields"):
            ExecutionDomainSpec.from_mapping(mapping)


@pytest.mark.parametrize(
    "capability",
    [
        "parallel.tp",
        "parallel.ep",
        "kv.paged_view",
        "quant.weight.fp8",
        "quant.kv.fp8",
        "weights.shared",
        "operator.moe",
        "operator.paged_attention",
        "cache.dit",
        "attention.layout.full",
        "attention.layout.block_causal",
        "dtype.bfloat16",
    ],
)
def test_ready_domain_rejects_missing_derived_capability(capability: str) -> None:
    mapping = _domain().to_canonical()
    del mapping["capabilities"]["capabilities"][capability]  # type: ignore[index]

    with pytest.raises(CapabilityError) as error:
        ExecutionDomainSpec.from_mapping(mapping)
    assert f"{capability}: not declared" in str(error.value)


def test_execution_domain_copies_and_canonicalizes_input_sequences() -> None:
    component = ComponentRef("dit.high_noise", "dit", "weights:1", "high")
    components = [component]
    layouts = ["full", "block_causal"]
    domain = _domain(component_refs=components, attention_layouts=layouts)
    components.append(ComponentRef("vae", "vae", "weights:2", "vae"))
    layouts.append("packed")

    assert len(domain.component_refs) == 1
    assert domain.attention_layouts == ("block_causal", "full")
    with pytest.raises(FrozenInstanceError):
        domain.dtype = "float16"  # type: ignore[misc]


@pytest.mark.parametrize(
    "factory, match",
    [
        (lambda: BackendRef("native", "latest"), "must be pinned"),
        (lambda: BackendRef("native", "1", "ABC"), "capability_digest"),
        (lambda: ComponentRef("dit", "dit", "weights", "../dit"), "must not"),
        (lambda: GroupRef("tp", "tp", 2, (0,)), "does not match"),
        (lambda: GroupRef("tp", "tp", 2, (0, 0)), "duplicates"),
        (lambda: GroupRef("tp", "tp", 2, (0, 1), local_rank=2), "smaller"),
        (lambda: QuantizationProfile(group_size=128), "requires a quantized"),
        (lambda: LoaderProfile(follower_read_only=True), "requires shared_weight"),
        (
            lambda: LoaderProfile(
                shared_weight=True, follower_read_only=True, allow_partial=True
            ),
            "cannot allow partial",
        ),
        (
            lambda: BatchProfile(
                max_request_batch_size=2,
                max_model_batch_rows=2,
                max_total_tokens=0,
                max_inflight_requests=2,
            ),
            "must be a positive integer",
        ),
        (
            lambda: ResourceProfile(device_type="cuda", device_ids=()),
            "at least one device_id",
        ),
    ],
)
def test_nested_contracts_reject_invalid_values(factory, match: str) -> None:
    with pytest.raises((TypeError, ValueError), match=match):
        factory()


def test_domain_rejects_duplicate_components_and_groups() -> None:
    component = ComponentRef("dit", "dit", "weights:1")
    with pytest.raises(ValueError, match="duplicate component_id"):
        _domain(component_refs=(component, component))

    group = GroupRef("tp.0", "tp", 2, (0, 1))
    with pytest.raises(ValueError, match="duplicate group_id"):
        _domain(group_refs=(group, group))

    with pytest.raises(ValueError, match="duplicate role"):
        _domain(
            group_refs=(
                GroupRef("tp.0", "tp", 2, (0, 1)),
                GroupRef("tp.1", "tp", 2, (2, 3)),
            )
        )


def test_ready_domain_requires_bound_groups_and_parallel_symmetry() -> None:
    groups = _domain().group_refs
    for role in ("world", "tp", "ep"):
        without_local_rank = tuple(
            replace(group, local_rank=None) if group.role == role else group
            for group in groups
        )
        with pytest.raises(CapabilityError, match="requires local_rank"):
            _domain(group_refs=without_local_rank)

        without_handle = tuple(
            replace(group, handle_ref="") if group.role == role else group
            for group in groups
        )
        with pytest.raises(CapabilityError, match="requires handle_ref"):
            _domain(group_refs=without_handle)

    mismatched_rank = tuple(
        replace(group, local_rank=1) if group.role == "tp" else group
        for group in groups
    )
    with pytest.raises(CapabilityError, match="same global rank"):
        _domain(group_refs=mismatched_rank)

    with pytest.raises(CapabilityError, match="corresponding 'cfg' group"):
        _domain(required_capabilities=("forward", "parallel.cfg"))

    without_ep = tuple(group for group in groups if group.role != "ep")
    with pytest.raises(CapabilityError, match="operator.moe requires an 'ep' group"):
        _domain(group_refs=without_ep)


def test_h3_single_request_can_expand_to_multiple_model_rows() -> None:
    # Initial H3 admission is one request at a time, while CFG branches and
    # multiple requested outputs expand that request into several forward rows.
    profile = BatchProfile(
        max_request_batch_size=1,
        max_model_batch_rows=8,
        max_total_tokens=8_192,
        max_inflight_requests=1,
    )

    assert profile.max_request_batch_size == 1
    assert profile.max_model_batch_rows == 8
    physical_row_query_lengths = (1_024,) * 8
    assert sum(physical_row_query_lengths) == profile.max_total_tokens
    assert 2 * 4 <= profile.max_model_batch_rows  # 2 CFG branches x 4 outputs.
    assert profile.to_canonical()["max_request_batch_size"] == 1
    assert profile.to_canonical()["max_model_batch_rows"] == 8


def test_batch_profile_keeps_request_and_model_row_limits_distinct() -> None:
    with pytest.raises(ValueError, match="cannot exceed max_inflight_requests"):
        BatchProfile(
            max_request_batch_size=2,
            max_model_batch_rows=2,
            max_inflight_requests=1,
        )
    with pytest.raises(ValueError, match="cannot be smaller"):
        BatchProfile(
            max_request_batch_size=2,
            max_model_batch_rows=1,
            max_inflight_requests=2,
        )

    with pytest.raises(ValueError, match="unknown batch profile fields"):
        BatchProfile.from_mapping({"max_batch_size": 1})
    with pytest.raises(ValueError, match="unknown batch profile fields"):
        BatchProfile.from_mapping({"max_extend_tokens": 1})
    with pytest.raises(ValueError, match="unknown batch profile fields"):
        BatchProfile.from_mapping({"stream_extend_only": True})

    # The two caps are independent: a row cap may be unreachable under a much
    # smaller current-Q/extend work budget, but that is not an invalid profile.
    independent = BatchProfile(
        max_request_batch_size=1,
        max_model_batch_rows=8,
        max_total_tokens=1,
        max_inflight_requests=1,
    )
    assert independent.max_model_batch_rows == 8
    assert independent.max_total_tokens == 1


def test_domain_rejects_inconsistent_topology_and_kv_configuration() -> None:
    with pytest.raises(ValueError, match="outside world"):
        _domain(
            group_refs=(
                GroupRef("world.0", "world", 2, (0, 1)),
                GroupRef("ep.0", "ep", 2, (0, 2)),
            )
        )
    with pytest.raises(ValueError, match="KV quantization requires"):
        _domain(kv_access=KVAccess.NONE)


def test_domain_rejects_unsatisfied_required_capability_and_unknown_fields() -> None:
    mapping = _domain().to_canonical()
    mapping["capabilities"]["capabilities"]["cache.dit"] = {  # type: ignore[index]
        "status": "NOT_APPLICABLE",
        "reason": "cache instrumentation is unavailable",
        "details": {},
    }
    with pytest.raises(CapabilityError, match="cache.dit: NOT_APPLICABLE"):
        ExecutionDomainSpec.from_mapping(mapping)

    mapping = _domain().to_canonical()
    mapping["scheduler"] = "sglang"
    with pytest.raises(ValueError, match="unknown execution domain fields"):
        ExecutionDomainSpec.from_mapping(mapping)


def test_domain_digest_is_sensitive_to_every_profile_family() -> None:
    base = _domain()
    variants = (
        replace(base, backend_ref=replace(base.backend_ref, version="0.5.3")),
        replace(
            base,
            component_refs=(
                replace(base.component_refs[0], source_partition="transformer/low_noise"),
            ),
        ),
        replace(base, group_refs=base.group_refs[:-1]),
        replace(base, quantization=replace(base.quantization, weight_format="mxfp4")),
        replace(base, loader=replace(base.loader, format="gguf")),
        replace(base, batch=replace(base.batch, max_total_tokens=65536)),
        replace(base, resources=replace(base.resources, workspace_bytes=4096)),
        replace(base, compile_profile="inductor"),
        replace(base, offload_profile="blockwise"),
        replace(base, residency_profile="on_demand"),
    )
    assert all(variant.digest != base.digest for variant in variants)
    assert len({variant.digest for variant in variants}) == len(variants)


def test_topology_digest_is_global_while_domain_digest_is_rank_local() -> None:
    rank_zero = _domain(
        group_refs=(
            GroupRef(
                "world.0", "world", 2, (0, 1), local_rank=0, handle_ref="world/r0"
            ),
            GroupRef("tp.0", "tp", 2, (0, 1), local_rank=0, handle_ref="tp/r0"),
            GroupRef("ep.0", "ep", 2, (0, 1), local_rank=0, handle_ref="ep/r0"),
        )
    )
    rank_one = _domain(
        group_refs=(
            GroupRef(
                "world.0", "world", 2, (0, 1), local_rank=1, handle_ref="world/r1"
            ),
            GroupRef("tp.0", "tp", 2, (0, 1), local_rank=1, handle_ref="tp/r1"),
            GroupRef("ep.0", "ep", 2, (0, 1), local_rank=1, handle_ref="ep/r1"),
        )
    )

    assert rank_zero.topology_digest == rank_one.topology_digest
    assert rank_zero.digest != rank_one.digest

    reordered_topology = _domain(
        group_refs=(
            GroupRef(
                "world.0", "world", 2, (1, 0), local_rank=0, handle_ref="world/r0"
            ),
            GroupRef(
                "tp.0", "tp", 2, (1, 0), local_rank=0, handle_ref="tp/r0"
            ),
            GroupRef(
                "ep.0", "ep", 2, (1, 0), local_rank=0, handle_ref="ep/r0"
            ),
        )
    )
    assert reordered_topology.topology_digest != rank_zero.topology_digest


def test_from_mapping_rejects_bad_versions_sizes_and_profile_types() -> None:
    mapping = _domain().to_canonical()
    mapping["forward_abi_version"] = "latest"
    with pytest.raises(ValueError, match="must be pinned"):
        ExecutionDomainSpec.from_mapping(mapping)

    mapping = _domain().to_canonical()
    mapping["group_refs"][0]["size"] = 0  # type: ignore[index]
    with pytest.raises(ValueError, match="positive integer"):
        ExecutionDomainSpec.from_mapping(mapping)

    mapping = _domain().to_canonical()
    mapping["loader"]["shared_weight"] = "yes"  # type: ignore[index]
    with pytest.raises(TypeError, match="must be a boolean"):
        ExecutionDomainSpec.from_mapping(mapping)
