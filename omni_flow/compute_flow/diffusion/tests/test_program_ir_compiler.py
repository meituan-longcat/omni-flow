from __future__ import annotations

from dataclasses import replace

import pytest

from ..artifacts import ArtifactKind, ArtifactSpec
from ..capabilities import CapabilityManifest, CapabilityResult
from ..domains import BackendRef, ComponentRef, ExecutionDomainSpec
from ..program.compiler import BoundProgram, ProgramCompileError, ProgramCompiler
from ..program.ir import (
    ConditionalCase,
    ConditionalRegion,
    DiffusionProgram,
    JoinRegion,
    LoopCarrySpec,
    LoopKind,
    LoopRegion,
    MapOutputSpec,
    MapRegion,
    OperationNode,
    ParallelRegion,
    PredicateOperator,
    PredicateSpec,
    ProgramContractError,
    SequenceRegion,
    TransactionRegion,
)
from ..program.ops import (
    AbortContract,
    CacheContract,
    EffectKind,
    OperationCatalog,
    OperationContractError,
    OperationDefinition,
    OperationScope,
    OperationSpec,
    OutputContract,
    OutputDisposition,
    ParallelContract,
)
from ..program.validator import ProgramValidationError, ProgramValidator

_KINDS = (
    "model.test.audio",
    "model.test.canonical",
    "model.test.decode",
    "model.test.denoise",
    "model.test.emit",
    "model.test.high_noise",
    "model.test.join",
    "model.test.low_noise",
    "model.test.map",
    "model.test.prepare",
    "model.test.publish",
    "model.test.video",
)


def _artifact(
    name: str,
    kind: ArtifactKind = ArtifactKind.LATENT,
    shape: tuple[object, ...] = ("batch", "tokens", 8),
) -> ArtifactSpec:
    return ArtifactSpec(name=name, kind=kind, shape=shape, dtype="float32")


def _operation(
    op_id: str,
    kind: str,
    *,
    inputs: tuple[ArtifactSpec, ...] = (),
    outputs: tuple[ArtifactSpec, ...] = (),
    effects: tuple[EffectKind, ...] = (EffectKind.PURE,),
    scope: OperationScope = OperationScope.REQUEST,
    parallel: ParallelContract | None = None,
    cache: CacheContract | None = None,
    abort: AbortContract | None = None,
    output: OutputContract | None = None,
) -> OperationNode:
    return OperationNode(
        node_id=f"node.{op_id}",
        operation=OperationSpec(
            op_id=op_id,
            kind=kind,
            version="1",
            inputs=inputs,
            outputs=outputs,
            scope=scope,
            effects=effects,
            execution_domain_id="test.domain",
            component_ids=("dit",),
            required_capabilities=("forward",),
            parallel=parallel or ParallelContract(),
            cache=cache or CacheContract(),
            abort=abort or AbortContract(),
            output=output or OutputContract(),
        ),
    )


def _manifest(
    name: str,
    *,
    include_scheduler: bool = True,
) -> CapabilityManifest:
    values = {
        "forward": CapabilityResult.supported(),
        "dtype.float32": CapabilityResult.supported(),
    }
    if include_scheduler:
        values["scheduling.semantic_chunk"] = CapabilityResult.supported()
    return CapabilityManifest(name, tuple(values.items()))


def _domain() -> ExecutionDomainSpec:
    manifest = _manifest("test.domain", include_scheduler=False)
    return ExecutionDomainSpec(
        domain_id="test.domain",
        backend_ref=BackendRef("test_backend", "1", manifest.digest),
        component_refs=(ComponentRef("dit", "dit", "test:weights@1"),),
        capabilities=manifest,
        required_capabilities=("forward",),
    )


def _catalog() -> OperationCatalog:
    return OperationCatalog(
        "test.catalog",
        tuple(
            OperationDefinition(
                kind=kind,
                version="1",
                allowed_scopes=tuple(OperationScope),
                allowed_effects=tuple(EffectKind),
                required_capabilities=("forward",),
            )
            for kind in _KINDS
        ),
    )


def _compiler(*, include_scheduler: bool = True) -> ProgramCompiler:
    return ProgramCompiler(
        catalog=_catalog(),
        runtime_capabilities=_manifest(
            "test.runtime", include_scheduler=include_scheduler
        ),
        execution_domains=(_domain(),),
    )


def _walk_operations(region: object) -> tuple[OperationSpec, ...]:
    if isinstance(region, OperationNode):
        return (region.operation,)
    if isinstance(region, SequenceRegion):
        return tuple(
            operation
            for child in region.children
            for operation in _walk_operations(child)
        )
    if isinstance(region, (ParallelRegion, JoinRegion)):
        operations = tuple(
            operation
            for branch in region.branches
            for operation in _walk_operations(branch)
        )
        if isinstance(region, JoinRegion):
            operations += _walk_operations(region.join)
        return operations
    if isinstance(region, ConditionalRegion):
        return tuple(
            operation
            for case in region.cases
            for operation in _walk_operations(case.body)
        ) + _walk_operations(region.default)
    if isinstance(region, (MapRegion, LoopRegion, TransactionRegion)):
        return _walk_operations(region.body)
    raise TypeError(type(region))


def _linear_program() -> DiffusionProgram:
    condition = _artifact("condition", ArtifactKind.CONDITION)
    latent_initial = _artifact("latent.initial")
    latent_loop = _artifact("latent.loop")
    latent_next = _artifact("latent.next")
    latent_final = _artifact("latent.final")
    video = _artifact("video", ArtifactKind.VIDEO, ("batch", "frames", 3, 64, 64))
    prepare = _operation(
        "prepare",
        "model.test.prepare",
        inputs=(condition,),
        outputs=(latent_initial,),
    )
    denoise = _operation(
        "denoise",
        "model.test.denoise",
        inputs=(latent_loop,),
        outputs=(latent_next,),
        scope=OperationScope.STEP,
    )
    loop = LoopRegion(
        region_id="steps",
        loop_kind=LoopKind.DENOISE_STEP,
        iteration_source="request.num_steps",
        max_iterations=100,
        body=denoise,
        carried=(
            LoopCarrySpec(
                initial_artifact="latent.initial",
                body_input=latent_loop,
                body_output="latent.next",
                result=latent_final,
            ),
        ),
    )
    decode = _operation(
        "decode",
        "model.test.decode",
        inputs=(latent_final,),
        outputs=(video,),
    )
    return DiffusionProgram(
        program_id="test.linear",
        version="1",
        root=SequenceRegion("linear", (prepare, loop, decode)),
        inputs=(condition,),
        outputs=("video",),
    )


def test_linear_program_round_trip_and_compile_injects_guards() -> None:
    source = _linear_program()
    assert DiffusionProgram.from_dict(source.to_dict()) == source
    assert DiffusionProgram.from_dict(source.to_dict()).digest == source.digest

    bound = _compiler().compile(source)
    operations = _walk_operations(bound.program.root)
    system_kinds = [item.kind for item in operations if item.kind.startswith("system.")]
    assert system_kinds.count("system.terminal") == 1
    assert "system.admission" in system_kinds
    assert "system.abort.before" in system_kinds
    assert "system.abort.loop" in system_kinds
    assert "system.cleanup" in system_kinds
    assert bound.source_program_digest == source.digest
    restored = BoundProgram.from_dict(bound.to_dict())
    assert restored == bound
    assert restored.digest == bound.digest
    assert OperationCatalog.from_dict(_catalog().to_dict()) == _catalog()
    ProgramValidator().validate(
        bound.program, require_terminal=True, allow_system_ops=True
    )


def test_bound_program_digest_is_cached_after_construction(monkeypatch) -> None:
    bound = _compiler().compile(_linear_program())
    expected = bound.digest
    monkeypatch.setattr(
        "omni_flow.compute_flow.diffusion.program.compiler.stable_digest",
        lambda *args, **kwargs: pytest.fail("digest was recomputed"),
    )

    assert bound.digest == expected


def test_program_capability_is_runtime_scoped_not_forced_on_leaf_domain() -> None:
    source = replace(
        _linear_program(),
        required_capabilities=("scheduling.semantic_chunk",),
    )
    assert "scheduling.semantic_chunk" not in _domain().capabilities
    _compiler(include_scheduler=True).compile(source)
    with pytest.raises(ProgramCompileError, match="scheduling.semantic_chunk"):
        _compiler(include_scheduler=False).compile(source)


def test_wan_dual_dit_conditional_has_one_typed_result() -> None:
    latent = _artifact("latent")
    noise = _artifact("noise", ArtifactKind.NOISE_PREDICTION)
    high = _operation(
        "wan.high",
        "model.test.high_noise",
        inputs=(latent,),
        outputs=(noise,),
        scope=OperationScope.STEP,
    )
    low = _operation(
        "wan.low",
        "model.test.low_noise",
        inputs=(latent,),
        outputs=(noise,),
        scope=OperationScope.STEP,
    )
    conditional = ConditionalRegion(
        "wan.boundary",
        cases=(
            ConditionalCase(
                "high",
                PredicateSpec(
                    "request.timestep_region",
                    PredicateOperator.EQUALS,
                    {"value": "high"},
                ),
                high,
            ),
        ),
        default=low,
    )
    program = DiffusionProgram(
        "wan2.2.dual_dit",
        "1",
        conditional,
        (latent,),
        ("noise",),
    )
    bound = _compiler().compile(program)
    assert bound.source_program_digest == program.digest


def test_h3_parallel_modalities_join_into_joint_result() -> None:
    latent = _artifact("latent")
    video_noise = _artifact("video.noise", ArtifactKind.NOISE_PREDICTION)
    audio_noise = _artifact("audio.noise", ArtifactKind.NOISE_PREDICTION)
    joint = _artifact("joint.noise", ArtifactKind.NOISE_PREDICTION)
    video = _operation(
        "h3.video",
        "model.test.video",
        inputs=(latent,),
        outputs=(video_noise,),
        scope=OperationScope.BRANCH,
    )
    audio = _operation(
        "h3.audio",
        "model.test.audio",
        inputs=(latent,),
        outputs=(audio_noise,),
        scope=OperationScope.BRANCH,
    )
    join = _operation(
        "h3.join",
        "model.test.join",
        inputs=(video_noise, audio_noise),
        outputs=(joint,),
        scope=OperationScope.STEP,
    )
    program = DiffusionProgram(
        "minimax.h3.joint_av",
        "1",
        JoinRegion("h3.fork_join", (video, audio), join),
        (latent,),
        ("joint.noise",),
    )
    _compiler().compile(program)


def _chunk_transaction(*, canonical_first: bool = True) -> DiffusionProgram:
    noisy = _artifact("chunk.noisy")
    clean = _artifact("chunk.clean")
    canonical = _operation(
        "chunk.canonical",
        "model.test.canonical",
        inputs=(noisy,),
        outputs=(clean,),
        effects=(EffectKind.CANONICAL_FORWARD,),
        scope=OperationScope.CHUNK,
    )
    publish = _operation(
        "chunk.publish",
        "model.test.publish",
        inputs=((clean if canonical_first else noisy),),
        effects=(EffectKind.CACHE_PUBLISH, EffectKind.HISTORY_APPEND),
        scope=OperationScope.CHUNK,
        cache=CacheContract(
            write_namespaces=("page_kv", "session_history"),
            identity_fields=("session_id", "chunk_index", "weight_epoch"),
            invalidation_fields=("adapter_version", "layout_generation"),
        ),
        abort=AbortContract(
            idempotent=False,
            compensation="rollback_uncommitted_pages",
        ),
    )
    body = (canonical, publish) if canonical_first else (publish, canonical)
    transaction = TransactionRegion(
        "chunk.commit.transaction",
        "chunk.clean_commit",
        SequenceRegion("chunk.commit.sequence", body),
    )
    emit = _operation(
        "chunk.emit",
        "model.test.emit",
        inputs=(clean,),
        effects=(EffectKind.DURABLE_EMIT,),
        scope=OperationScope.CHUNK,
        output=OutputContract(
            OutputDisposition.DURABLE,
            requires_commit_ack=True,
            max_bytes=1 << 20,
        ),
    )
    return DiffusionProgram(
        "stream.chunk",
        "1",
        SequenceRegion("chunk.sequence", (transaction, emit)),
        (noisy,),
        ("chunk.clean",),
        required_capabilities=("scheduling.semantic_chunk",),
    )


def test_chunk_commit_is_transactional_and_compiler_adds_commit_ack() -> None:
    bound = _compiler().compile(_chunk_transaction())
    effects = {
        effect
        for operation in _walk_operations(bound.program.root)
        for effect in operation.effects
    }
    assert EffectKind.COMMIT_ACK in effects
    assert EffectKind.ABORT_SAFE_POINT in effects
    assert EffectKind.TERMINAL_EMIT in effects


def test_publish_before_canonical_forward_is_rejected() -> None:
    with pytest.raises(ProgramCompileError, match="before canonical forward"):
        _compiler().compile(_chunk_transaction(canonical_first=False))


def test_publish_contract_requires_explicit_compensation() -> None:
    with pytest.raises(OperationContractError, match="explicit compensation"):
        OperationSpec(
            "bad.publish",
            "model.test.publish",
            "1",
            effects=(EffectKind.CACHE_PUBLISH,),
            cache=CacheContract(
                write_namespaces=("page_kv",),
                identity_fields=("prefix",),
                invalidation_fields=("epoch",),
            ),
        )


def test_publish_outside_transaction_is_rejected() -> None:
    clean = _artifact("clean")
    publish = _operation(
        "publish.outside",
        "model.test.publish",
        inputs=(clean,),
        effects=(EffectKind.CACHE_PUBLISH,),
        cache=CacheContract(
            write_namespaces=("page_kv",),
            identity_fields=("prefix",),
            invalidation_fields=("epoch",),
        ),
        abort=AbortContract(idempotent=False, compensation="rollback"),
    )
    program = DiffusionProgram("bad.publish", "1", publish, (clean,), ("clean",))
    with pytest.raises(ProgramCompileError, match="outside TransactionRegion"):
        _compiler().compile(program)


def test_missing_and_duplicate_artifact_producers_are_rejected() -> None:
    missing = _artifact("missing")
    output = _artifact("out")
    node = _operation(
        "missing.consumer",
        "model.test.decode",
        inputs=(missing,),
        outputs=(output,),
    )
    program = DiffusionProgram("bad.missing", "1", node, (), ("out",))
    with pytest.raises(ProgramCompileError, match="no producer"):
        _compiler().compile(program)

    source = _artifact("source")
    first = _operation(
        "duplicate.one", "model.test.prepare", inputs=(source,), outputs=(output,)
    )
    second = _operation(
        "duplicate.two", "model.test.prepare", inputs=(source,), outputs=(output,)
    )
    duplicate = DiffusionProgram(
        "bad.duplicate",
        "1",
        SequenceRegion("duplicate.sequence", (first, second)),
        (source,),
        ("out",),
    )
    with pytest.raises(ProgramCompileError, match="multiple producers"):
        _compiler().compile(duplicate)


def test_parallel_collective_signatures_must_be_symmetric() -> None:
    source = _artifact("source")
    left = _operation(
        "parallel.left",
        "model.test.video",
        inputs=(source,),
        outputs=(_artifact("left"),),
        parallel=ParallelContract(("tp",), ("all_reduce",)),
    )
    right = _operation(
        "parallel.right",
        "model.test.audio",
        inputs=(source,),
        outputs=(_artifact("right"),),
        parallel=ParallelContract(("tp",), ("all_gather",)),
    )
    program = DiffusionProgram(
        "bad.collectives",
        "1",
        ParallelRegion("parallel", (left, right), lockstep_collectives=True),
        (source,),
        ("left", "right"),
    )
    with pytest.raises(ProgramValidationError, match="asymmetric"):
        ProgramValidator().validate(
            program, require_terminal=False, allow_system_ops=False
        )


def test_map_is_bounded_typed_and_round_trips() -> None:
    collection = _artifact("outputs", ArtifactKind.TENSOR, ("outputs", 8))
    item = _artifact("output.item")
    transformed = _artifact("output.transformed")
    result = _artifact("output.results")
    body = _operation(
        "map.output",
        "model.test.map",
        inputs=(item,),
        outputs=(transformed,),
        scope=OperationScope.OUTPUT,
    )
    program = DiffusionProgram(
        "map.outputs",
        "1",
        MapRegion(
            "map.region",
            "output",
            "outputs",
            item,
            body,
            (MapOutputSpec("output.transformed", result),),
            max_items=16,
        ),
        (collection,),
        ("output.results",),
    )
    assert DiffusionProgram.from_dict(program.to_dict()) == program
    _compiler().compile(program)


def test_loop_requires_positive_bound_and_explicit_carry() -> None:
    with pytest.raises(ProgramContractError, match="max_iterations"):
        LoopRegion(
            "bad.loop",
            LoopKind.DENOISE_STEP,
            "request.num_steps",
            0,
            _operation("noop", "model.test.denoise"),
            (),
        )


def test_model_cannot_emit_terminal_and_compiled_program_requires_exactly_one() -> None:
    value = _artifact("value")
    terminal = OperationNode(
        "node.model.terminal",
        OperationSpec(
            "model.terminal",
            "model.test.emit",
            "1",
            inputs=(value,),
            effects=(EffectKind.TERMINAL_EMIT,),
            execution_domain_id="test.domain",
            component_ids=("dit",),
            required_capabilities=("forward",),
            output=OutputContract(OutputDisposition.TERMINAL),
        ),
    )
    program = DiffusionProgram("bad.terminal", "1", terminal, (value,), ("value",))
    with pytest.raises(ProgramCompileError, match="compiler-owned effects"):
        _compiler().compile(program)

    one = replace(
        terminal,
        node_id="node.system.one",
        operation=replace(
            terminal.operation,
            op_id="system.one",
            kind="system.terminal",
            execution_domain_id=None,
            component_ids=(),
            required_capabilities=(),
        ),
    )
    two = replace(
        one,
        node_id="node.system.two",
        operation=replace(one.operation, op_id="system.two"),
    )
    doubled = DiffusionProgram(
        "bad.double_terminal",
        "1",
        SequenceRegion("double.terminal", (one, two)),
        (value,),
        ("value",),
    )
    with pytest.raises(ProgramValidationError, match="got 2"):
        ProgramValidator().validate(
            doubled, require_terminal=True, allow_system_ops=True
        )


def test_model_cannot_forge_commit_ack_or_cleanup() -> None:
    value = _artifact("value")
    for index, effect in enumerate((EffectKind.COMMIT_ACK, EffectKind.CLEANUP)):
        forged = _operation(
            f"forged.{index}",
            "model.test.emit",
            inputs=(value,),
            effects=(effect,),
        )
        program = DiffusionProgram(
            f"bad.forged.{index}", "1", forged, (value,), ("value",)
        )
        with pytest.raises(ProgramCompileError, match="compiler-owned effects"):
            _compiler().compile(program)


def test_catalog_and_compiler_reject_unknown_or_reserved_operations() -> None:
    source = _artifact("source")
    unknown = _operation(
        "unknown", "model.unknown", inputs=(source,), outputs=(_artifact("out"),)
    )
    with pytest.raises(ProgramCompileError, match="not registered"):
        _compiler().compile(
            DiffusionProgram("bad.unknown", "1", unknown, (source,), ("out",))
        )

    reserved = replace(unknown, node_id="__system__.forged")
    with pytest.raises(ProgramCompileError, match="reserved identifier"):
        _compiler().compile(
            DiffusionProgram("bad.reserved", "1", reserved, (source,), ("out",))
        )

    with pytest.raises(OperationContractError, match=r"system\.\*"):
        OperationCatalog(
            "bad.catalog",
            (
                OperationDefinition(
                    "system.callback",
                    "1",
                    (OperationScope.REQUEST,),
                    (EffectKind.PURE,),
                ),
            ),
        )


def test_contracts_reject_unknown_fields_instead_of_opaque_callbacks() -> None:
    value = _operation("strict", "model.test.prepare").operation.to_dict()
    value["callback"] = "module:function"
    with pytest.raises(OperationContractError, match="unknown operation spec fields"):
        OperationSpec.from_dict(value)
