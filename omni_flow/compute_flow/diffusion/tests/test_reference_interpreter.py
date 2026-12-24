from __future__ import annotations

from dataclasses import replace

import pytest

from omni_flow.control_flow.sdk.protocol import RequestKey

from ..artifacts import ArtifactKind, ArtifactSpec
from ..identity import FrozenParams, RequestGeneration
from ..program.interpreter import (
    InterpreterError,
    OperationContext,
    OperationHandlerRegistry,
    OperationResult,
    ReferenceInterpreter,
)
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
    PredicateOperator,
    PredicateSpec,
    SequenceRegion,
)
from ..program.ops import EffectKind, OperationSpec, RNGContract
from ..runtime.cursor import CursorStatus, ProgramCursor
from ..runtime.state import (
    ArtifactValue,
    DiffusionRequestState,
    NamedRNGState,
    TerminalDisposition,
)
from .test_program_ir_compiler import (
    _artifact,
    _chunk_transaction,
    _compiler,
    _linear_program,
    _operation,
)


def _generation(name: str = "request", generation: int = 0) -> RequestGeneration:
    return RequestGeneration(RequestKey("session", name), generation)


def _state(
    program: DiffusionProgram,
    values: dict[str, object],
    *,
    request_name: str = "request",
    generation: int = 0,
    parameters: dict[str, object] | None = None,
    seed: int = 7,
    rows: int = 1,
) -> DiffusionRequestState:
    return DiffusionRequestState(
        request_generation=_generation(request_name, generation),
        initial_artifacts=tuple(
            ArtifactValue(spec, values[spec.name]) for spec in program.inputs
        ),
        parameters=FrozenParams(parameters),
        base_seed=seed,
        physical_rows=rows,
    )


def _result(
    context: OperationContext,
    values: tuple[object, ...] = (),
) -> OperationResult:
    assert len(values) == len(context.operation.outputs)
    return OperationResult(
        tuple(
            ArtifactValue(spec, value)
            for spec, value in zip(context.operation.outputs, values, strict=True)
        ),
        context.operation.effects,
    )


def test_linear_loop_suspends_restores_and_finishes_without_raw_request() -> None:
    program = _linear_program()
    bound = _compiler().compile(program)
    seen_contexts: list[OperationContext] = []

    def prepare(context: OperationContext) -> OperationResult:
        seen_contexts.append(context)
        return _result(context, (context.input("condition").value,))

    def denoise(context: OperationContext) -> OperationResult:
        seen_contexts.append(context)
        return _result(context, (context.input("latent.loop").value + 1,))

    def decode(context: OperationContext) -> OperationResult:
        seen_contexts.append(context)
        return _result(context, (context.input("latent.final").value * 10,))

    interpreter = ReferenceInterpreter(
        bound,
        OperationHandlerRegistry(
            {
                ("model.test.prepare", "1"): prepare,
                ("model.test.denoise", "1"): denoise,
                ("model.test.decode", "1"): decode,
            }
        ),
    )
    state = _state(
        program,
        {"condition": 5},
        parameters={"request": {"num_steps": 3}},
    )
    cursor = interpreter.execute(state, max_operations=5)
    assert cursor.status is CursorStatus.SUSPENDED
    restored = ProgramCursor.from_dict(cursor.to_dict())
    assert restored.digest == cursor.digest

    cursor = interpreter.execute(state, cursor=restored)
    assert cursor.status is CursorStatus.COMPLETED
    assert state.terminal is TerminalDisposition.COMPLETED
    assert state.artifact("video").value == 80
    assert (
        len([item for item in seen_contexts if item.operation.kind.endswith("denoise")])
        == 3
    )
    assert [
        item.iteration_index
        for item in seen_contexts
        if item.operation.kind.endswith("denoise")
    ] == [0, 1, 2]
    assert [
        item.op_id
        for item in state.trace
        if item.op_id is not None and not item.op_id.startswith("__system__.")
    ] == ["prepare", "denoise", "denoise", "denoise", "decode"]
    assert all(not hasattr(context, "request") for context in seen_contexts)
    assert all(not hasattr(context, "state") for context in seen_contexts)
    assert all(not hasattr(context, "parameters") for context in seen_contexts)


def _rng_program() -> DiffusionProgram:
    source = _artifact("source")
    generated = _artifact("generated")
    node = _operation(
        "rng.generate",
        "model.test.prepare",
        inputs=(source,),
        outputs=(generated,),
    )
    node = replace(
        node,
        operation=replace(
            node.operation,
            rng=RNGContract(("noise",), values_per_row=2),
        ),
    )
    return DiffusionProgram("rng.program", "1", node, (source,), ("generated",))


def test_native_rng_preserves_original_hash_values_and_large_seed() -> None:
    import hashlib
    from ..identity import canonical_json, IDENTITY_SCHEMA_VERSION
    generation = _generation()
    seed = 2**130 + 7
    rng = NamedRNGState(generation, seed, {"noise": 13})
    reservation = rng.reserve("noise", 5)
    expected = tuple(int(hashlib.blake2b(
        canonical_json((IDENTITY_SCHEMA_VERSION, "diffusion-v2/rng-value",
                        (generation, seed, "noise", counter))),
        digest_size=32, person=b"omni.diffusionv2",
    ).hexdigest()[:16], 16) for counter in range(13, 18))
    assert reservation.values == expected
    assert rng.counter("noise") == 13
    assert rng.reserve("noise", 5) == reservation
    rng.commit((reservation,))
    assert rng.counter("noise") == 18


def test_named_rng_is_retry_stable_and_independent_of_request_execution_order() -> None:
    program = _rng_program()
    bound = _compiler().compile(program)

    def generate(context: OperationContext) -> OperationResult:
        return _result(context, (context.rng_values("noise"),))

    interpreter = ReferenceInterpreter(
        bound,
        OperationHandlerRegistry({("model.test.prepare", "1"): generate}),
    )
    first = _state(program, {"source": 1}, request_name="a", rows=2)
    second = _state(program, {"source": 1}, request_name="b", rows=2)

    # Consume only the compiler guards, then inspect the same pending model op
    # twice (including a cursor wire round-trip) before acknowledging it.
    cursor = interpreter.execute(first, max_operations=3)
    pending_one = interpreter.next_invocation(first, cursor)
    assert pending_one is not None
    restored = ProgramCursor.from_dict(cursor.to_dict())
    pending_two = interpreter.next_invocation(first, restored)
    assert pending_two is not None
    assert pending_one.invocation_id == pending_two.invocation_id
    assert pending_one.context.rng_values("noise") == pending_two.context.rng_values(
        "noise"
    )
    assert first.rng.counter("noise") == 0
    from ..identity import stable_digest
    assert pending_one.invocation_id == stable_digest(
        "diffusion-v2/operation-invocation", bound.digest, first.request_generation,
        cursor.invocation_count, pending_one.node_id,
        tuple((frame.target_id, frame.iteration, frame.index) for frame in cursor.frames),
    )

    first_cursor = interpreter.execute(first, cursor=restored)
    assert first_cursor.status is CursorStatus.COMPLETED
    first_values = first.artifact("generated").value
    assert len(first_values) == 4
    assert first.rng.counter("noise") == 4

    # Executing a peer in either order cannot perturb request A's stream.
    interpreter.execute(second)
    repeated = _state(program, {"source": 1}, request_name="a", rows=2)
    interpreter.execute(repeated)
    assert repeated.artifact("generated").value == first_values
    assert second.artifact("generated").value != first_values

    rng_snapshot = first.rng.snapshot()
    restored_rng = NamedRNGState.from_snapshot(rng_snapshot)
    assert restored_rng.snapshot() == rng_snapshot
    assert (
        restored_rng.reserve("noise", 2).values == first.rng.reserve("noise", 2).values
    )


def test_wan_conditional_executes_only_selected_dit() -> None:
    latent = _artifact("latent")
    noise = _artifact("noise", ArtifactKind.NOISE_PREDICTION)
    high = _operation(
        "wan.runtime.high",
        "model.test.high_noise",
        inputs=(latent,),
        outputs=(noise,),
    )
    low = _operation(
        "wan.runtime.low",
        "model.test.low_noise",
        inputs=(latent,),
        outputs=(noise,),
    )
    program = DiffusionProgram(
        "wan.runtime",
        "1",
        ConditionalRegion(
            "wan.route",
            (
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
            low,
        ),
        (latent,),
        ("noise",),
    )
    calls: list[str] = []

    def handler(context: OperationContext) -> OperationResult:
        calls.append(context.operation.kind)
        return _result(context, (context.operation.kind,))

    interpreter = ReferenceInterpreter(
        _compiler().compile(program),
        OperationHandlerRegistry(
            {
                ("model.test.high_noise", "1"): handler,
                ("model.test.low_noise", "1"): handler,
            }
        ),
    )
    state = _state(
        program,
        {"latent": 0},
        parameters={"request": {"timestep_region": "low"}},
    )
    interpreter.execute(state)
    assert calls == ["model.test.low_noise"]
    assert state.artifact("noise").value == "model.test.low_noise"


def test_h3_reference_fork_join_is_deterministic() -> None:
    latent = _artifact("latent")
    video_noise = _artifact("video.noise", ArtifactKind.NOISE_PREDICTION)
    audio_noise = _artifact("audio.noise", ArtifactKind.NOISE_PREDICTION)
    joint = _artifact("joint.noise", ArtifactKind.NOISE_PREDICTION)
    video = _operation(
        "h3.runtime.video",
        "model.test.video",
        inputs=(latent,),
        outputs=(video_noise,),
    )
    audio = _operation(
        "h3.runtime.audio",
        "model.test.audio",
        inputs=(latent,),
        outputs=(audio_noise,),
    )
    join = _operation(
        "h3.runtime.join",
        "model.test.join",
        inputs=(video_noise, audio_noise),
        outputs=(joint,),
    )
    program = DiffusionProgram(
        "h3.runtime",
        "1",
        JoinRegion("h3.join", (video, audio), join),
        (latent,),
        ("joint.noise",),
    )

    def video_handler(context: OperationContext) -> OperationResult:
        return _result(context, (context.input("latent").value + 1,))

    def audio_handler(context: OperationContext) -> OperationResult:
        return _result(context, (context.input("latent").value + 2,))

    def join_handler(context: OperationContext) -> OperationResult:
        return _result(
            context,
            (
                (
                    context.input("video.noise").value,
                    context.input("audio.noise").value,
                ),
            ),
        )

    interpreter = ReferenceInterpreter(
        _compiler().compile(program),
        OperationHandlerRegistry(
            {
                ("model.test.video", "1"): video_handler,
                ("model.test.audio", "1"): audio_handler,
                ("model.test.join", "1"): join_handler,
            }
        ),
    )
    state = _state(program, {"latent": 10})
    interpreter.execute(state)
    assert state.artifact("joint.noise").value == (11, 12)


def test_map_uses_scoped_body_artifacts_and_collects_results() -> None:
    source = ArtifactSpec("items", ArtifactKind.TENSOR, (3,), "float32")
    item = _artifact("item")
    transformed = _artifact("transformed")
    results = _artifact("results")
    transform = _operation(
        "map.runtime",
        "model.test.map",
        inputs=(item,),
        outputs=(transformed,),
    )
    program = DiffusionProgram(
        "map.runtime",
        "1",
        MapRegion(
            "map.items",
            "output",
            "items",
            item,
            transform,
            (MapOutputSpec("transformed", results),),
            8,
        ),
        (source,),
        ("results",),
    )

    def handler(context: OperationContext) -> OperationResult:
        return _result(context, (context.input("item").value * 2,))

    state = _state(program, {"items": (1, 2, 3)})
    ReferenceInterpreter(
        _compiler().compile(program),
        OperationHandlerRegistry({("model.test.map", "1"): handler}),
    ).execute(state)
    assert state.artifact("results").value == (2, 4, 6)
    assert "item" not in state.artifacts
    assert "transformed" not in state.artifacts


def test_nested_semantic_chunk_and_step_loops_keep_state_request_local() -> None:
    initial = _artifact("latent.initial")
    chunk_input = _artifact("chunk.input")
    step_input = _artifact("step.input")
    step_output = _artifact("step.output")
    chunk_denoised = _artifact("chunk.denoised")
    chunk_output = _artifact("chunk.output")
    final = _artifact("latent.final")
    denoise = _operation(
        "nested.denoise",
        "model.test.denoise",
        inputs=(step_input,),
        outputs=(step_output,),
    )
    step_loop = LoopRegion(
        "nested.steps",
        LoopKind.DENOISE_STEP,
        "request.num_steps",
        16,
        denoise,
        (LoopCarrySpec("chunk.input", step_input, "step.output", chunk_denoised),),
    )
    finish_chunk = _operation(
        "nested.finish_chunk",
        "model.test.prepare",
        inputs=(chunk_denoised,),
        outputs=(chunk_output,),
    )
    chunk_loop = LoopRegion(
        "nested.chunks",
        LoopKind.SEMANTIC_CHUNK,
        "request.num_chunks",
        8,
        SequenceRegion("nested.chunk_body", (step_loop, finish_chunk)),
        (LoopCarrySpec("latent.initial", chunk_input, "chunk.output", final),),
    )
    program = DiffusionProgram(
        "nested.chunk_steps", "1", chunk_loop, (initial,), ("latent.final",)
    )

    def denoise_handler(context: OperationContext) -> OperationResult:
        return _result(context, (context.input("step.input").value + 1,))

    def finish_handler(context: OperationContext) -> OperationResult:
        return _result(context, (context.input("chunk.denoised").value + 100,))

    state = _state(
        program,
        {"latent.initial": 0},
        parameters={"request": {"num_chunks": 2, "num_steps": 3}},
    )
    ReferenceInterpreter(
        _compiler().compile(program),
        OperationHandlerRegistry(
            {
                ("model.test.denoise", "1"): denoise_handler,
                ("model.test.prepare", "1"): finish_handler,
            }
        ),
    ).execute(state)
    assert state.artifact("latent.final").value == 206
    assert "chunk.input" not in state.artifacts
    assert "step.input" not in state.artifacts
    assert "step.output" not in state.artifacts


def test_chunk_transaction_commits_before_durable_emit() -> None:
    program = _chunk_transaction()

    def canonical(context: OperationContext) -> OperationResult:
        return _result(context, (context.input("chunk.noisy").value + 1,))

    def no_outputs(context: OperationContext) -> OperationResult:
        return _result(context)

    interpreter = ReferenceInterpreter(
        _compiler().compile(program),
        OperationHandlerRegistry(
            {
                ("model.test.canonical", "1"): canonical,
                ("model.test.publish", "1"): no_outputs,
                ("model.test.emit", "1"): no_outputs,
            }
        ),
    )
    state = _state(
        program,
        {"chunk.noisy": 41},
        parameters={"request": {"unused": 0}},
    )
    interpreter.execute(state)
    assert state.artifact("chunk.clean").value == 42
    assert state.transaction_depth == 0
    completed_ops = [item.op_id for item in state.trace if item.op_id]
    assert next(
        index
        for index, op_id in enumerate(completed_ops)
        if op_id and "transaction.commit" in op_id
    ) < completed_ops.index("chunk.emit")


def test_abort_guard_is_request_local_and_skips_model_handler() -> None:
    program = _linear_program()
    called = False

    def fail_if_called(context: OperationContext) -> OperationResult:
        nonlocal called
        called = True
        return _result(context, (0,))

    interpreter = ReferenceInterpreter(
        _compiler().compile(program),
        OperationHandlerRegistry(
            {
                ("model.test.prepare", "1"): fail_if_called,
                ("model.test.denoise", "1"): fail_if_called,
                ("model.test.decode", "1"): fail_if_called,
            }
        ),
    )
    state = _state(
        program,
        {"condition": 1},
        parameters={"request": {"num_steps": 1}},
    )
    state.request_abort()
    cursor = interpreter.execute(state)
    assert cursor.status is CursorStatus.ABORTED
    assert state.terminal is TerminalDisposition.ABORTED
    assert state.transaction_depth == 0
    assert not called


def test_handler_failure_rolls_back_and_rng_is_not_committed() -> None:
    program = _rng_program()

    def broken(context: OperationContext) -> OperationResult:
        raise RuntimeError("handler exploded")

    state = _state(program, {"source": 1})
    interpreter = ReferenceInterpreter(
        _compiler().compile(program),
        OperationHandlerRegistry({("model.test.prepare", "1"): broken}),
    )
    with pytest.raises(InterpreterError, match="handler exploded"):
        interpreter.execute(state)
    assert state.terminal is TerminalDisposition.FAILED
    assert state.rng.counter("noise") == 0
    assert state.transaction_depth == 0


@pytest.mark.parametrize("changed", ["request", "program"])
def test_reference_handler_cannot_change_cursor_identity_before_commit(changed) -> None:
    program = _rng_program()
    state = _state(program, {"source": 1})
    def mutate(context):
        if changed == "request":
            state.request_generation = _generation("different")
        else:
            cursor.bound_program_digest = "0" * 64
        return _result(context, (2,))
    interpreter = ReferenceInterpreter(
        _compiler().compile(program),
        OperationHandlerRegistry({("model.test.prepare", "1"): mutate}),
    )
    cursor = interpreter.create_cursor(state)
    with pytest.raises(InterpreterError, match="cursor belongs to a different"):
        interpreter.execute(state, cursor=cursor)
    assert state.rng.counter("noise") == 0
    assert cursor.status is CursorStatus.FAILED


def test_handler_registry_rejects_system_or_missing_handler() -> None:
    with pytest.raises(InterpreterError, match=r"system\.\*"):
        OperationHandlerRegistry(
            {("system.terminal", "1"): lambda context: _result(context)}
        )

    program = _linear_program()
    state = _state(
        program,
        {"condition": 1},
        parameters={"request": {"num_steps": 1}},
    )
    interpreter = ReferenceInterpreter(
        _compiler().compile(program), OperationHandlerRegistry({})
    )
    with pytest.raises(InterpreterError, match="no handler"):
        interpreter.execute(state)


def test_operation_result_rejects_undeclared_effects_and_ports() -> None:
    program = _rng_program()

    def wrong_effect(context: OperationContext) -> OperationResult:
        return OperationResult(
            (ArtifactValue(context.operation.outputs[0], 1),),
            (EffectKind.SCRATCH_WRITE,),
        )

    state = _state(program, {"source": 1})
    interpreter = ReferenceInterpreter(
        _compiler().compile(program),
        OperationHandlerRegistry({("model.test.prepare", "1"): wrong_effect}),
    )
    with pytest.raises(InterpreterError, match="effects do not match"):
        interpreter.execute(state)

    def wrong_port(context: OperationContext) -> OperationResult:
        return OperationResult((ArtifactValue(_artifact("extra"), 1),), context.operation.effects)
    state = _state(program, {"source": 1})
    interpreter = ReferenceInterpreter(
        _compiler().compile(program),
        OperationHandlerRegistry({("model.test.prepare", "1"): wrong_port}),
    )
    before_rng = state.rng.snapshot()
    with pytest.raises(InterpreterError, match="ports mismatch"):
        interpreter.execute(state)
    assert "extra" not in state.artifacts
    assert state.rng.snapshot() == before_rng
