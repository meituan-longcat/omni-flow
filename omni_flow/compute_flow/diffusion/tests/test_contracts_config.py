from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import json

import pytest

from ..artifacts import ArtifactKind, ArtifactSpec, LeaseRef, TensorHandle
from ..capabilities import CapabilityManifest
from ..config import (
    AdapterConfig,
    CacheAccelerationConfig,
    CacheDitConfig,
    ConfigError,
    DiffusionV2Config,
    KVConfig,
    OutputConfig,
    ParallelConfig,
    RuntimeConfig,
    SharedWeightsConfig,
    StreamConfig,
)
from ..contracts import (
    BranchInput,
    ConditionInput,
    DiffusionRequest,
    DiffusionSamplingParams,
    MediaSourceRef,
    NamedTensor,
    OutputProductSpec,
    OutputSpec,
    PrefixCacheRef,
    RNGStreamSpec,
    RequestContractError,
    StreamPolicy,
    token_ids_digest,
)
from ..identity import FrozenParams, RequestGeneration, RequestKey, stable_digest


def _generation(branch: str = "request") -> RequestGeneration:
    return RequestGeneration(RequestKey("session", branch), 2)


def _handle(
    name: str = "embeds", token_ids: tuple[int, ...] = (1, 2, 3, 4)
) -> TensorHandle:
    return TensorHandle(
        handle_id=f"handle/{name}",
        spec=ArtifactSpec(
            name=name,
            kind=ArtifactKind.EMBEDDINGS,
            shape=(len(token_ids), 16),
            dtype="torch.float16",
            metadata={"token_ids_digest": token_ids_digest(token_ids)},
        ),
        device="cuda:0",
    )


def _media_source(source_id: str = "reference-0") -> MediaSourceRef:
    return MediaSourceRef(
        source_id=source_id,
        uri=f"omniflow-media://session/{source_id}",
        transport="omniflow_media",
        durability="request",
        content_digest=stable_digest("test/media", source_id),
        mime_type="image/png",
        byte_length=1024,
        lease=LeaseRef(f"media-lease/{source_id}"),
    )


def _condition(condition_id: str = "reference-0") -> ConditionInput:
    source = _media_source(condition_id)
    return ConditionInput(
        condition_id=condition_id,
        modality="image",
        content_digest=source.content_digest,
        condition_profile_ref="wan2.2/i2v-reference-v1",
        source=source,
        tensors=(NamedTensor("vision", _handle("vision")),),
        source_tensor_equivalence_digest=stable_digest(
            "test/media-equivalence", condition_id
        ),
        media_shape=(3, 480, 832),
        token_offset=64,
        token_length=4,
        metadata={"strength": 0.75},
    )


def _prefix(branch_id: str = "cond") -> PrefixCacheRef:
    return PrefixCacheRef(
        cache_id=f"cache/{branch_id}",
        owner=_generation("owner"),
        branch_id=branch_id,
        prefix_length=64,
        content_digest=stable_digest("test", "content-v1"),
        prefix_token_ids_digest=token_ids_digest(tuple(range(64))),
        semantic_layout_digest=stable_digest("test", "block-causal-mask-v1"),
        source_layout_digest=stable_digest("test", "source-layout-v1"),
        source_topology_digest=stable_digest("test", "tp2-sp1"),
        component_identity_digest=stable_digest("test", "wan2.2/dit@0123456789abcdef"),
        model_revision="revision-1",
        tokenizer_digest=stable_digest("test", "tokenizer-1"),
        base_weight_epoch=3,
        adapter_version="none",
        quantization_identity="bf16",
        kv_generation=4,
        page_size=16,
        commit_rule_version="clean-forward/v1",
        lease=LeaseRef("prefix-lease", generation=4),
    )


def _request() -> DiffusionRequest:
    branch = BranchInput(
        branch_id="cond",
        prefix_mode="external_kv",
        dynamic_input_ids=(101, 102),
        prefix_ref=_prefix(),
        conditions=(_condition(),),
    )
    return DiffusionRequest(
        request_generation=_generation(),
        model_id="wan2.2",
        model_revision="0123456789abcdef",
        model_variant="i2v-a14b",
        model_manifest_digest=stable_digest("test/manifest", "wan2.2-i2v"),
        task="image_to_video",
        branches=(branch,),
        sampling=DiffusionSamplingParams(
            solver="unipc",
            num_steps=8,
            seed=42,
            params={"boundary": 0.5},
        ),
        output=OutputSpec(
            products=(
                OutputProductSpec(
                    product_id="video",
                    modality="video",
                    shape=(1, 81, 3, 480, 832),
                    dtype="float16",
                    timebase_num=1,
                    timebase_den=24,
                    codec="h264",
                    container="mp4",
                ),
            ),
            artifacts=("final", "latents"),
        ),
        metadata={"client": {"request": 1}},
    )


def _domain() -> dict[str, object]:
    capabilities = CapabilityManifest.from_mapping(
        {
            "forward": "SUPPORTED",
            "dtype.bfloat16": "SUPPORTED",
            "dtype.float16": "SUPPORTED",
            "operator.moe": "SUPPORTED",
            "operator.paged_attention": "SUPPORTED",
            "parallel.ep": "SUPPORTED",
        },
        name="denoiser.high/capabilities",
    )
    return {
        "domain_id": "denoiser.high",
        "backend_ref": {
            "backend_id": "sglang_srt",
            "version": "0.5.2",
            "capability_digest": capabilities.digest,
        },
        "component_refs": [
            {
                "component_id": "dit.high",
                "kind": "dit",
                "weight_identity": "hf:wan2.2@0123456789abcdef",
                "source_partition": "transformer/high_noise",
            }
        ],
        "group_refs": [
            {
                "group_id": "ep.0",
                "role": "ep",
                "size": 1,
                "ranks": [0],
                "local_rank": 0,
                "handle_ref": "process-group://ep/0",
            }
        ],
        "dtype": "bfloat16",
        "capabilities": capabilities.to_canonical(),
        "required_capabilities": ["forward"],
        "operator_capabilities": ["moe", "paged_attention"],
    }


def test_request_round_trip_and_digest_are_stable() -> None:
    request = _request()
    parsed = DiffusionRequest.from_dict(request.to_dict())

    assert parsed == request
    assert parsed.digest == request.digest
    assert parsed.request_id == request.request_generation.digest
    assert parsed.branches[0].prefix_ref.compatibility_digest
    json.dumps(request.to_dict(), allow_nan=False)


def test_request_defensively_freezes_caller_metadata() -> None:
    raw = {"nested": {"values": [1, 2]}}
    request = replace(_request(), metadata=FrozenParams(raw))
    raw["nested"]["values"].append(3)

    assert request.metadata.to_dict() == {"nested": {"values": [1, 2]}}
    with pytest.raises(FrozenInstanceError):
        request.priority = 1  # type: ignore[misc]


def test_request_parser_rejects_legacy_or_unknown_aliases() -> None:
    wire = _request().to_dict()
    wire["history_info"] = {"legacy": True}

    with pytest.raises(RequestContractError, match="unknown diffusion request"):
        DiffusionRequest.from_dict(wire)


def test_external_prefix_requires_typed_matching_reference() -> None:
    with pytest.raises(RequestContractError, match="requires prefix_ref"):
        BranchInput("cond", prefix_mode="external_kv")

    with pytest.raises(RequestContractError, match="does not match"):
        BranchInput(
            "uncond",
            prefix_mode="external_kv",
            prefix_ref=_prefix("cond"),
        )

    with pytest.raises(RequestContractError, match="only valid for external_kv"):
        BranchInput("cond", prefix_ref=_prefix())


def test_prefix_semantic_identity_is_independent_of_source_topology() -> None:
    source_tp2 = _prefix()
    source_tp4 = replace(
        source_tp2,
        source_layout_digest=stable_digest("test", "source-layout-resharded-v2"),
        source_topology_digest=stable_digest("test", "tp4-sp1"),
    )

    assert source_tp2.compatibility_digest == source_tp4.compatibility_digest
    assert source_tp2.digest != source_tp4.digest

    with pytest.raises(RequestContractError, match="BLAKE2b-256"):
        replace(source_tp2, content_digest="weak-hash")


def test_recompute_embeds_never_replaces_token_identity() -> None:
    with pytest.raises(RequestContractError, match="both full_input_ids"):
        BranchInput(
            "cond",
            prefix_mode="recompute_embeds",
            full_input_embeds=_handle(),
        )

    branch = BranchInput(
        "cond",
        prefix_mode="recompute_embeds",
        full_input_ids=(1, 2, 3, 4),
        full_input_embeds=_handle(),
    )
    assert branch.full_input_ids == (1, 2, 3, 4)

    with pytest.raises(RequestContractError, match="recompute_ids cannot"):
        BranchInput(
            "cond",
            prefix_mode="recompute_ids",
            full_input_ids=(1, 2, 3, 4),
            full_input_embeds=_handle(),
        )
    latent_handle = TensorHandle(
        "latent",
        ArtifactSpec("latent", "latent", (4, 16), "float16"),
        "cuda:0",
    )
    with pytest.raises(RequestContractError, match="kind must be embeddings"):
        BranchInput(
            "cond",
            prefix_mode="recompute_embeds",
            full_input_ids=(1, 2, 3, 4),
            full_input_embeds=latent_handle,
        )


def test_dynamic_suffix_and_prefix_miss_fallback_are_explicit() -> None:
    with pytest.raises(RequestContractError, match="exact suffix"):
        BranchInput(
            "cond",
            prefix_mode="recompute_ids",
            full_input_ids=(1, 2, 3, 4),
            dynamic_input_ids=(9, 4),
        )
    with pytest.raises(RequestContractError, match="requires IDs"):
        BranchInput(
            "cond",
            prefix_mode="external_kv",
            prefix_ref=_prefix(),
            prefix_miss_policy="recompute_ids",
        )
    with pytest.raises(RequestContractError, match="prefix plus dynamic"):
        BranchInput(
            "cond",
            prefix_mode="external_kv",
            prefix_ref=_prefix(),
            dynamic_input_ids=(62, 63),
            prefix_miss_policy="recompute_ids",
            fallback_input_ids=tuple(range(64)),
            fallback_prefix_content_digest=_prefix().content_digest,
        )

    fallback_ids = tuple(range(64)) + (101, 102)
    with pytest.raises(RequestContractError, match="fallback_prefix_content_digest"):
        BranchInput(
            "cond",
            prefix_mode="external_kv",
            prefix_ref=_prefix(),
            dynamic_input_ids=(101, 102),
            prefix_miss_policy="recompute_ids",
            fallback_input_ids=fallback_ids,
        )
    with pytest.raises(RequestContractError, match="must match"):
        BranchInput(
            "cond",
            prefix_mode="external_kv",
            prefix_ref=_prefix(),
            dynamic_input_ids=(101, 102),
            prefix_miss_policy="recompute_ids",
            fallback_input_ids=fallback_ids,
            fallback_prefix_content_digest=stable_digest("test", "wrong-prefix"),
        )
    with pytest.raises(RequestContractError, match="token IDs do not match"):
        BranchInput(
            "cond",
            prefix_mode="external_kv",
            prefix_ref=_prefix(),
            dynamic_input_ids=(101, 102),
            prefix_miss_policy="recompute_ids",
            fallback_input_ids=(999,) + tuple(range(1, 64)) + (101, 102),
            fallback_prefix_content_digest=_prefix().content_digest,
        )

    branch = BranchInput(
        "cond",
        prefix_mode="external_kv",
        prefix_ref=_prefix(),
        dynamic_input_ids=(101, 102),
        prefix_miss_policy="recompute_ids",
        fallback_input_ids=fallback_ids,
        fallback_prefix_content_digest=_prefix().content_digest,
    )
    assert BranchInput.from_dict(branch.to_dict()) == branch

    hit = BranchInput(
        "cond",
        prefix_mode="external_kv",
        prefix_ref=_prefix(),
        dynamic_input_ids=(101, 102),
    )
    assert branch.fallback_prefix_content_digest == hit.prefix_ref.content_digest
    assert branch.prefix_ref.compatibility_digest == hit.prefix_ref.compatibility_digest
    assert branch.digest != hit.digest


def test_recompute_embeds_are_bound_to_their_token_ids() -> None:
    with pytest.raises(RequestContractError, match="token_ids_digest is required"):
        BranchInput(
            "cond",
            prefix_mode="recompute_embeds",
            full_input_ids=(1, 2, 3, 4),
            full_input_embeds=TensorHandle(
                "missing-token-digest",
                ArtifactSpec("embeds", "embeddings", (4, 16), "float16"),
                "cuda:0",
            ),
        )
    with pytest.raises(RequestContractError, match="does not match input IDs"):
        BranchInput(
            "cond",
            prefix_mode="recompute_embeds",
            full_input_ids=(1, 2, 3, 4),
            full_input_embeds=_handle("mismatch", (5, 6, 7, 8)),
        )

    fallback_ids = tuple(range(64)) + (101, 102)
    fallback = BranchInput(
        "cond",
        prefix_mode="external_kv",
        prefix_ref=_prefix(),
        dynamic_input_ids=(101, 102),
        prefix_miss_policy="recompute_embeds",
        fallback_input_ids=fallback_ids,
        fallback_input_embeds=_handle("fallback", fallback_ids),
        fallback_prefix_content_digest=_prefix().content_digest,
    )
    assert BranchInput.from_dict(fallback.to_dict()) == fallback

    with pytest.raises(RequestContractError, match="does not match input IDs"):
        BranchInput(
            "cond",
            prefix_mode="external_kv",
            prefix_ref=_prefix(),
            dynamic_input_ids=(101, 102),
            prefix_miss_policy="recompute_embeds",
            fallback_input_ids=fallback_ids,
            fallback_input_embeds=_handle("fallback-mismatch", tuple(range(66))),
            fallback_prefix_content_digest=_prefix().content_digest,
        )


def test_prompt_and_structured_messages_are_unambiguous() -> None:
    with pytest.raises(RequestContractError, match="mutually exclusive"):
        BranchInput(
            "cond",
            prompt="hello",
            messages=(FrozenParams({"role": "user", "content": "hello"}),),
        )

    branch = BranchInput(
        "cond",
        messages=(FrozenParams({"role": "user", "content": "hello"}),),
    )
    assert BranchInput.from_dict(branch.to_dict()) == branch

    with pytest.raises(RequestContractError, match="cannot be combined"):
        BranchInput(
            "cond",
            prefix_mode="recompute_ids",
            prompt="hello",
            full_input_ids=(1, 2),
        )


def test_branch_and_condition_semantic_ids_are_unique() -> None:
    with pytest.raises(RequestContractError, match="condition_id"):
        BranchInput(
            "cond",
            conditions=(_condition("same"), _condition("same")),
        )

    with pytest.raises(RequestContractError, match="branch_id"):
        replace(
            _request(),
            branches=(BranchInput("same"), BranchInput("same")),
            sampling=DiffusionSamplingParams("euler", 4, 0, guidance_mode="custom"),
        )


def test_guidance_mode_validates_semantic_branch_count() -> None:
    with pytest.raises(RequestContractError, match="classical guidance"):
        replace(
            _request(),
            branches=(BranchInput("cond"),),
            sampling=DiffusionSamplingParams("euler", 4, 0, guidance_mode="classical"),
        )

    joint = replace(
        _request(),
        branches=(BranchInput("positive"), BranchInput("reference")),
        sampling=DiffusionSamplingParams("euler", 4, 0, guidance_mode="custom"),
        output=OutputSpec(
            products=(
                OutputProductSpec(
                    "video", "video", (1, 124, 3, 768, 1344), "float16", 1, 24
                ),
                OutputProductSpec(
                    "audio", "audio", (1, 2, 248_000), "float32", 1, 48_000
                ),
            ),
            primary_product_id="video",
            mux_policy="synchronized_av",
        ),
    )
    assert len(joint.branches) == 2
    assert {product.modality.value for product in joint.output.products} == {
        "video",
        "audio",
    }


def test_media_source_is_typed_leased_and_content_aligned() -> None:
    condition = _condition()
    assert ConditionInput.from_dict(condition.to_dict()) == condition

    with pytest.raises(RequestContractError, match="uri scheme"):
        replace(_media_source(), uri="/tmp/reference.png")
    with pytest.raises(RequestContractError, match="requires a media source"):
        ConditionInput(
            condition_id="empty",
            modality="control",
            content_digest=stable_digest("test", "empty"),
            condition_profile_ref="control/empty-v1",
        )
    with pytest.raises(RequestContractError, match="equivalence"):
        ConditionInput(
            condition_id="both",
            modality="image",
            content_digest=_media_source().content_digest,
            condition_profile_ref="wan2.2/i2v-reference-v1",
            source=_media_source(),
            tensors=(NamedTensor("vision", _handle("vision")),),
            media_shape=(3, 64, 64),
        )


def test_stream_policy_separates_preview_from_committed_chunks() -> None:
    with pytest.raises(RequestContractError, match="preview_interval_steps"):
        StreamPolicy(mode="preview")
    with pytest.raises(RequestContractError, match="max_chunks"):
        StreamPolicy(mode="chunk")
    with pytest.raises(RequestContractError, match="must be 0"):
        StreamPolicy(preview_interval_steps=1)
    with pytest.raises(RequestContractError, match="must be 0"):
        StreamPolicy(
            mode="chunk",
            preview_interval_steps=1,
            max_chunks=2,
            semantic_chunk_profile_ref="wan2.2/s2v-clip-v1",
        )

    policy = StreamPolicy(
        mode="preview_and_chunk",
        preview_interval_steps=2,
        max_chunks=8,
        semantic_chunk_profile_ref="wan2.2/s2v-clip-v1",
    )
    assert StreamPolicy.from_dict(policy.to_dict()) == policy


def test_sampling_rejects_non_finite_and_boolean_numbers() -> None:
    with pytest.raises(RequestContractError, match="num_steps"):
        DiffusionSamplingParams("euler", True, 0)  # type: ignore[arg-type]
    with pytest.raises(RequestContractError, match="finite"):
        DiffusionSamplingParams("euler", 4, 0, guidance_scale=float("nan"))

    sampling = DiffusionSamplingParams(
        "euler",
        4,
        0,
        rng_algorithm="philox",
        rng_version="cuda-1",
        additional_rng_streams=(
            RNGStreamSpec("audio", 2, "philox", "cuda-1"),
            RNGStreamSpec("video", 1, "philox", "cuda-1"),
        ),
    )
    assert DiffusionSamplingParams.from_dict(sampling.to_dict()) == sampling
    assert [stream.name for stream in sampling.additional_rng_streams] == [
        "audio",
        "video",
    ]


def test_output_request_shapes_are_concrete_and_products_are_unique() -> None:
    with pytest.raises(RequestContractError, match="must be an integer"):
        OutputProductSpec("video", "video", (1, "frames", 3))  # type: ignore[arg-type]
    with pytest.raises(RequestContractError, match="product_id"):
        OutputSpec(
            products=(
                OutputProductSpec("same", "video", (1, 4, 3, 64, 64)),
                OutputProductSpec("same", "audio", (1, 2, 16_000)),
            )
        )


def test_default_config_round_trip_and_digest_are_stable() -> None:
    config = DiffusionV2Config()
    parsed = DiffusionV2Config.from_mapping(config.to_dict())

    assert parsed == config
    assert parsed.digest == config.digest
    assert parsed.runtime.max_total_tokens == 65_536
    assert parsed.runtime.max_batch_size == 0
    json.dumps(config.to_dict(), allow_nan=False)


def test_inactive_stream_fields_and_output_artifact_order_are_canonical() -> None:
    with pytest.raises(ConfigError, match="must be 0"):
        StreamConfig(preview_interval_steps=1)
    with pytest.raises(ConfigError, match="must be 0"):
        StreamConfig(mode="chunk", preview_interval_steps=1)

    first = OutputConfig(artifacts=("latents", "final", "timesteps"))
    reordered = OutputConfig(artifacts=("timesteps", "final", "latents"))
    assert first.artifacts == ("final", "timesteps", "latents")
    assert reordered == first
    assert reordered.digest == first.digest


def test_inactive_embedding_axes_are_rejected() -> None:
    with pytest.raises(RequestContractError, match="embedding_token_axis"):
        BranchInput("cond", embedding_token_axis=1)
    with pytest.raises(RequestContractError, match="fallback_embedding_token_axis"):
        BranchInput("cond", fallback_embedding_token_axis=1)


@pytest.mark.parametrize(
    "factory",
    (
        lambda: ConditionInput(
            condition_id="bad",
            modality="control",
            content_digest=stable_digest("test", "bad"),
            condition_profile_ref="control/v1",
            tensors=None,
        ),
        lambda: BranchInput("bad", messages=None),
        lambda: BranchInput("bad", conditions=None),
        lambda: DiffusionSamplingParams("euler", 1, 0, additional_rng_streams=None),
        lambda: OutputSpec(products=None),
        lambda: OutputSpec(
            products=(OutputProductSpec("image", "image", (1, 3, 64, 64)),),
            artifacts=None,
        ),
        lambda: replace(_request(), branches=None),
    ),
)
def test_direct_constructor_sequence_errors_use_request_contract_error(factory) -> None:
    with pytest.raises(RequestContractError):
        factory()


def test_config_rejects_unknown_fields_at_every_level() -> None:
    with pytest.raises(ConfigError, match="unknown diffusion_v2"):
        DiffusionV2Config.from_mapping({"typo": True})
    with pytest.raises(ConfigError, match="unknown runtime"):
        RuntimeConfig.from_mapping({"max_total_token": 10})


def test_current_extend_token_budget_is_positive_and_independent() -> None:
    runtime = RuntimeConfig.from_mapping(
        {
            "max_total_tokens": 4096,
            "max_batch_size": 0,
            "max_model_batch_rows": 32,
            "max_attention_work": 1_000_000,
            "max_batched_kv_pages": 256,
        }
    )
    assert runtime.max_total_tokens == 4096
    assert runtime.max_batch_size == 0
    assert runtime.max_attention_work == 1_000_000

    with pytest.raises(ConfigError, match="max_total_tokens"):
        RuntimeConfig(max_total_tokens=0)


def test_chunk_runtime_supports_semantic_carry_and_optional_paged_kv() -> None:
    semantic_carry = DiffusionV2Config.from_mapping(
        {
            "runtime": {"execution_mode": "chunk"},
            "stream": {"mode": "chunk"},
        }
    )
    assert semantic_carry.kv.chunk_size is None

    config = DiffusionV2Config.from_mapping(
        {
            "runtime": {"execution_mode": "chunk"},
            "kv": {"chunk_size": 256, "window_chunks": 8, "sink_chunks": 1},
            "stream": {"mode": "chunk"},
        }
    )
    assert config.kv.chunk_size == 256
    assert config.stream.mode.value == "chunk"

    with pytest.raises(ConfigError, match="chunk streaming"):
        DiffusionV2Config.from_mapping({"stream": {"mode": "chunk"}})

    with pytest.raises(ConfigError, match="preview streaming"):
        DiffusionV2Config.from_mapping(
            {
                "runtime": {"execution_mode": "request"},
                "stream": {"mode": "preview", "preview_interval_steps": 1},
            }
        )


def test_kv_history_publish_policy_is_fail_closed() -> None:
    with pytest.raises(ConfigError, match="requires append"):
        KVConfig(publish_policy="session")

    config = KVConfig(
        publish_policy="session",
        history_write_policy="append",
        chunk_size=128,
        window_chunks=4,
        sink_chunks=1,
    )
    assert KVConfig.from_mapping(config.to_dict()) == config


def test_cache_dit_has_typed_strict_profile_and_chunk_gate() -> None:
    with pytest.raises(ConfigError, match="requires a cache_dit"):
        CacheAccelerationConfig(backend="cache_dit")
    with pytest.raises(ConfigError, match="unknown cache_dit"):
        CacheDitConfig.from_mapping({"profile": "dbcache", "typo": 1})

    with pytest.raises(ConfigError, match="cross_chunk_state"):
        DiffusionV2Config.from_mapping(
            {
                "cache_acceleration": {
                    "backend": "cache_dit",
                    "max_bytes": 1024,
                    "max_cached_states": 1,
                    "cache_dit": {
                        "profile": "dbcache",
                        "cross_chunk_state": True,
                    },
                }
            }
        )


def test_unimplemented_cache_backend_and_pipeline_parallel_fail_closed() -> None:
    for backend in ("teacache", "magcache", "step_cache", "custom"):
        with pytest.raises(ConfigError, match="not implemented"):
            CacheAccelerationConfig(backend=backend)

    with pytest.raises(ConfigError, match="max_bytes and max_cached_states"):
        CacheAccelerationConfig(
            backend="cache_dit",
            cache_dit=CacheDitConfig(),
        )
    with pytest.raises(ConfigError, match="cache budgets require"):
        CacheAccelerationConfig(max_bytes=1024)
    with pytest.raises(ConfigError, match="reserved but not implemented"):
        ParallelConfig(pp_size=2)


def test_cache_dit_refresh_steps_are_a_canonical_set() -> None:
    first = CacheDitConfig(force_refresh_steps=(5, 1, 3))
    reordered = CacheDitConfig(force_refresh_steps=(3, 5, 1))

    assert first.force_refresh_steps == (1, 3, 5)
    assert reordered == first
    assert reordered.digest == first.digest

    with pytest.raises(ConfigError, match="force_refresh_steps must be unique"):
        CacheDitConfig(force_refresh_steps=(1, 1))


def test_shared_weight_aliases_require_strong_manifest_identity() -> None:
    with pytest.raises(ConfigError, match="manifest_v1"):
        SharedWeightsConfig.from_mapping(
            {
                "enabled": True,
                "identity_mode": "exact_path",
                "canonical_source_aliases": {"a": "b"},
            }
        )

    config = SharedWeightsConfig.from_mapping(
        {
            "enabled": True,
            "identity_mode": "manifest_v1",
            "canonical_source_aliases": {"llm.qwen": "h3.qwen"},
        }
    )
    assert config.to_dict()["canonical_source_aliases"] == {"llm.qwen": "h3.qwen"}


def test_shared_weight_aliases_reject_self_reference_and_cycles() -> None:
    with pytest.raises(ConfigError, match="itself"):
        SharedWeightsConfig.from_mapping(
            {
                "enabled": True,
                "identity_mode": "manifest_v1",
                "canonical_source_aliases": {"qwen": "qwen"},
            }
        )

    with pytest.raises(ConfigError, match="contains a cycle"):
        SharedWeightsConfig.from_mapping(
            {
                "enabled": True,
                "identity_mode": "manifest_v1",
                "canonical_source_aliases": {
                    "h3.qwen": "shared.qwen",
                    "shared.qwen": "llm.qwen",
                    "llm.qwen": "h3.qwen",
                },
            }
        )


def test_adapter_allowlist_is_a_canonical_set() -> None:
    first = AdapterConfig(allowlist=("wan.motion", "h3.qwen"))
    reordered = AdapterConfig(allowlist=("h3.qwen", "wan.motion"))

    assert first.allowlist == ("h3.qwen", "wan.motion")
    assert reordered == first
    assert reordered.digest == first.digest

    with pytest.raises(ConfigError, match="allowlist must be unique"):
        AdapterConfig(allowlist=("h3.qwen", "h3.qwen"))


def test_execution_domains_round_trip_and_change_config_identity() -> None:
    config = DiffusionV2Config.from_mapping({"execution_domains": [_domain()]})
    parsed = DiffusionV2Config.from_mapping(config.to_dict())

    assert parsed == config
    assert parsed.execution_domains[0].domain_id == "denoiser.high"

    changed_domain = _domain()
    changed_domain["dtype"] = "float16"
    changed = DiffusionV2Config.from_mapping({"execution_domains": [changed_domain]})
    assert changed.digest != config.digest


def test_domain_and_quantization_dtype_aliases_are_canonical() -> None:
    domain = _domain()
    domain["dtype"] = "torch.float16"
    config = DiffusionV2Config.from_mapping(
        {
            "execution_domains": [domain],
            "quantization": {
                "weight": "int8_weight_only",
                "kv_dtype": "torch.float16",
                "cache_feature_dtype": "bf16",
            },
        }
    )

    assert config.execution_domains[0].dtype == "float16"
    assert config.quantization.kv_dtype == "float16"
    assert config.quantization.cache_feature_dtype == "bfloat16"
    assert config.quantization.weight_enabled
    assert not replace(config.quantization, weight="none").weight_enabled


def test_execution_domain_ids_must_be_unique() -> None:
    with pytest.raises(ConfigError, match="domain ids must be unique"):
        DiffusionV2Config.from_mapping({"execution_domains": [_domain(), _domain()]})
