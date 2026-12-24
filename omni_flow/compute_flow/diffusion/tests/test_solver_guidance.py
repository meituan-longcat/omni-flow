from __future__ import annotations

import math

import pytest

from omni_flow.control_flow.sdk.protocol import RequestKey

from ..guidance import (
    BranchPrediction,
    GuidanceAccumulator,
    GuidanceContractError,
    GuidanceInterval,
    GuidanceMode,
    GuidancePlan,
    GuidanceReducer,
    GuidanceTerm,
    RenormMode,
    predictions_from_mapping,
)
from ..identity import BatchRowKey, RequestGeneration
from ..solvers.base import (
    PredictionType,
    ReferenceTensorAlgebra,
    SolverContractError,
    SolverRowState,
    initialize_row_state,
    solver_rng_stream,
)
from ..solvers.euler import EulerSolver, convert_prediction
from ..solvers.flow_match import (
    FlowMatchEulerSolver,
    build_explicit_flow_schedule,
    build_flow_match_schedule,
    exponential_time_shift,
    rational_time_shift,
)
from ..solvers.unipc import UniPCConfig, UniPCFlowSolver
from .test_program_ir_compiler import _linear_program
from .test_reference_interpreter import _state


def _row(name: str, *, output: str = "0", branch: str = "cond") -> BatchRowKey:
    generation = RequestGeneration(RequestKey(f"session-{name}", name), 0)
    return BatchRowKey(generation, output, branch)


def _run(solver, state: SolverRowState, outputs: tuple[object, ...]):
    for model_output in outputs:
        state = solver.step(state, model_output).state
    return state


def test_flow_schedule_shift_and_boundaries_follow_public_formula() -> None:
    assert rational_time_shift(0.5, 3.0) == pytest.approx(0.75)
    assert exponential_time_shift(0.5, mu=0.0) == pytest.approx(0.5)
    schedule = build_flow_match_schedule(4, shift=3.0)
    assert len(schedule.steps) == 4
    assert schedule.steps[0].sigma == 1.0
    assert schedule.steps[0].sigma_next == pytest.approx(0.9)
    assert schedule.steps[-1].sigma_next == 0.0
    assert schedule.prediction_type is PredictionType.FLOW
    assert schedule.accumulation_dtype == "float32"
    assert schedule.metadata["kind"] == "flow_match"

    with pytest.raises(SolverContractError, match="positive"):
        build_flow_match_schedule(0)
    with pytest.raises(SolverContractError, match="sigma range"):
        build_flow_match_schedule(2, sigma_start=0.5, sigma_end=0.5)


def test_flow_schedule_keeps_zero_endpoint_exact_for_35_steps() -> None:
    schedule = build_flow_match_schedule(35, sigma_start=0.999, sigma_end=0.0)
    assert schedule.steps[-1].sigma_next == 0.0
    assert all(step.sigma > step.sigma_next >= 0.0 for step in schedule.steps)


def test_explicit_schedule_and_phase_slice_preserve_semantics() -> None:
    schedule = build_explicit_flow_schedule((0.9, 0.5, 0.2))
    assert tuple(step.sigma for step in schedule.steps) == (0.9, 0.5, 0.2)
    assert schedule.steps[-1].sigma_next == 0.0
    assert schedule.metadata["kind"] == "flow_match_explicit"

    phase = schedule.slice(1)
    assert tuple(step.index for step in phase.steps) == (0, 1)
    assert phase.steps[0].sigma == 0.5
    assert phase.metadata["parent_schedule_digest"] == schedule.digest
    assert phase.metadata["parent_begin_index"] == 1
    with pytest.raises(SolverContractError, match="strictly decreasing"):
        build_explicit_flow_schedule((0.9, 0.9))
    with pytest.raises(SolverContractError, match="bounds"):
        schedule.slice(2, 2)


def test_euler_constant_flow_matches_closed_form_and_noise_interpolation() -> None:
    algebra = ReferenceTensorAlgebra()
    schedule = build_flow_match_schedule(4)
    solver = FlowMatchEulerSolver(schedule, algebra)
    state = initialize_row_state(_row("euler"), schedule, [1.0, -1.0])
    final = _run(solver, state, ([2.0, -4.0],) * 4)
    assert final.sample == pytest.approx([-1.0, 3.0])
    assert final.step_index == 4
    assert solver.add_noise([2.0, 4.0], [10.0, 20.0], sigma=0.25) == pytest.approx(
        [4.0, 8.0]
    )


def test_prediction_conversion_is_explicit_and_fail_closed() -> None:
    algebra = ReferenceTensorAlgebra()
    flow, x0 = convert_prediction(
        algebra,
        prediction_type=PredictionType.SAMPLE,
        sample=3.0,
        model_output=1.0,
        sigma=0.5,
    )
    assert flow == pytest.approx(4.0)
    assert x0 == pytest.approx(1.0)

    flow, x0 = convert_prediction(
        algebra,
        prediction_type=PredictionType.EPSILON,
        sample=2.0,
        model_output=3.0,
        sigma=0.25,
    )
    assert x0 == pytest.approx(5.0 / 3.0)
    assert flow == pytest.approx(4.0 / 3.0)
    with pytest.raises(SolverContractError, match="alpha=0"):
        convert_prediction(
            algebra,
            prediction_type=PredictionType.EPSILON,
            sample=1.0,
            model_output=1.0,
            sigma=1.0,
        )


def test_solver_state_is_row_local_and_batch_reorder_independent() -> None:
    algebra = ReferenceTensorAlgebra()
    schedule = build_flow_match_schedule(3)
    solver = EulerSolver(schedule, algebra)
    first = initialize_row_state(_row("first"), schedule, 1.0)
    second = initialize_row_state(_row("second"), schedule, 10.0)

    serial_first = _run(solver, first, (1.0, 2.0, 3.0))
    serial_second = _run(solver, second, (-1.0, -2.0, -3.0))
    for first_output, second_output in zip((1.0, 2.0, 3.0), (-1.0, -2.0, -3.0)):
        second = solver.step(second, second_output).state
        first = solver.step(first, first_output).state

    assert first == serial_first
    assert second == serial_second
    assert first.row_key != second.row_key


def test_request_state_advances_solver_rows_by_stable_identity() -> None:
    algebra = ReferenceTensorAlgebra()
    schedule = build_flow_match_schedule(2)
    request_state = _state(
        _linear_program(),
        {"condition": 1},
        request_name="solver-store",
        parameters={"request": {"num_steps": 2}},
    )
    row = BatchRowKey(request_state.request_generation, "0", "cond")
    solver_row = initialize_row_state(row, schedule, 1.0)
    request_state.initialize_solver_row(row, solver_row)
    advanced = EulerSolver(schedule, algebra).step(solver_row, 2.0).state
    request_state.advance_solver_row(row, advanced)
    assert request_state.solver_row(row) is advanced

    with pytest.raises(ValueError, match="advance exactly once"):
        request_state.advance_solver_row(row, advanced)
    wrong_row = _row("wrong-request")
    with pytest.raises(ValueError, match="different request"):
        request_state.initialize_solver_row(
            wrong_row, initialize_row_state(wrong_row, schedule, 0.0)
        )


def test_solver_named_rng_stream_is_stable_under_branch_reorder() -> None:
    program = _linear_program()
    first_state = _state(
        program,
        {"condition": 1},
        request_name="rng-order",
        parameters={"request": {"num_steps": 2}},
    )
    second_state = _state(
        program,
        {"condition": 1},
        request_name="rng-order",
        parameters={"request": {"num_steps": 2}},
    )
    cond = BatchRowKey(first_state.request_generation, "0", "cond")
    uncond = BatchRowKey(first_state.request_generation, "0", "uncond")
    cond_stream = solver_rng_stream(cond)
    uncond_stream = solver_rng_stream(uncond)
    serial = {
        cond_stream: first_state.rng.reserve(cond_stream, 4).values,
        uncond_stream: first_state.rng.reserve(uncond_stream, 4).values,
    }
    reordered = {
        uncond_stream: second_state.rng.reserve(uncond_stream, 4).values,
        cond_stream: second_state.rng.reserve(cond_stream, 4).values,
    }
    assert reordered == serial


def test_unipc_order_one_matches_constant_flow_euler() -> None:
    algebra = ReferenceTensorAlgebra()
    schedule = build_flow_match_schedule(4, sigma_start=0.9)
    unipc = UniPCFlowSolver(schedule, algebra, UniPCConfig(solver_order=1))
    euler = EulerSolver(schedule, algebra)
    unipc_state = initialize_row_state(_row("unipc-one"), schedule, 2.0)
    euler_state = initialize_row_state(_row("euler-one"), schedule, 2.0)
    outputs = (0.75,) * 4

    unipc_state = _run(unipc, unipc_state, outputs)
    euler_state = _run(euler, euler_state, outputs)
    assert unipc_state.sample == pytest.approx(euler_state.sample, abs=2e-5)
    assert unipc_state.sample == pytest.approx(2.0 - 0.9 * 0.75, abs=2e-5)


def test_unipc_history_resume_and_reorder_are_deterministic() -> None:
    algebra = ReferenceTensorAlgebra()
    schedule = build_flow_match_schedule(5, shift=1.5, sigma_start=0.95)
    solver = UniPCFlowSolver(schedule, algebra, UniPCConfig(solver_order=2))
    first = initialize_row_state(_row("unipc-a"), schedule, [1.0, 2.0])
    second = initialize_row_state(_row("unipc-b"), schedule, [-1.0, 3.0])
    first_outputs = ([0.2, -0.1], [0.1, -0.2], [0.0, -0.3], [-0.1, -0.4], [-0.2, -0.5])
    second_outputs = ([-0.3, 0.1], [-0.2, 0.0], [-0.1, -0.1], [0.0, -0.2], [0.1, -0.3])

    serial_first = _run(solver, first, first_outputs)
    serial_second = _run(solver, second, second_outputs)
    for first_output, second_output in zip(first_outputs[:2], second_outputs[:2]):
        second = solver.step(second, second_output).state
        first = solver.step(first, first_output).state
    resumed_first = first
    for first_output, second_output in zip(first_outputs[2:], second_outputs[2:]):
        first = solver.step(first, first_output).state
        second = solver.step(second, second_output).state

    assert resumed_first.step_index == 2
    assert len(resumed_first.model_history) == 2
    assert first == serial_first
    assert second == serial_second
    assert all(math.isfinite(value) for value in first.sample)


@pytest.mark.parametrize(
    ("order", "expected"),
    [
        (2, [[1.0391278266906738, 2.3241283893585205]]),
        (3, [[1.042759656906128, 2.3277604579925537]]),
    ],
)
def test_unipc_matches_fixed_flow_bh_reference_trace(order: int, expected) -> None:
    algebra = ReferenceTensorAlgebra()
    schedule = build_flow_match_schedule(5, sigma_start=0.95)
    solver = UniPCFlowSolver(
        schedule,
        algebra,
        UniPCConfig(solver_order=order),
    )
    state = initialize_row_state(_row(f"unipc-golden-{order}"), schedule, [[1.0, 2.0]])
    outputs = (
        [[0.2, -0.1]],
        [[0.1, -0.2]],
        [[0.0, -0.3]],
        [[-0.1, -0.4]],
        [[-0.2, -0.5]],
    )
    final = _run(solver, state, outputs)
    assert final.sample[0] == pytest.approx(expected[0], abs=2e-5)


def test_solver_rejects_schedule_identity_mismatch_and_steps_past_end() -> None:
    algebra = ReferenceTensorAlgebra()
    schedule = build_flow_match_schedule(1)
    solver = EulerSolver(schedule, algebra)
    state = initialize_row_state(_row("mismatch"), schedule, 0.0)
    finished = solver.step(state, 1.0).state
    with pytest.raises(SolverContractError, match="outside schedule"):
        solver.step(finished, 1.0)

    other = build_flow_match_schedule(2)
    with pytest.raises(SolverContractError, match="different schedule"):
        EulerSolver(other, algebra).step(state, 1.0)


def test_classical_cfg_scale_one_does_not_require_unconditional_row() -> None:
    algebra = ReferenceTensorAlgebra()
    row = _row("cfg-one")
    plan = GuidancePlan.classical(1.0)
    reducer = GuidanceReducer(plan, algebra)
    predictions = predictions_from_mapping(row, {"cond": [3.0, 4.0]})

    assert plan.required_branches(0.5) == ("cond",)
    result = reducer.reduce(predictions, progress=0.5)
    assert result.value == [3.0, 4.0]
    assert result.consumed_branches == ("cond",)


def test_classical_cfg_and_interval_match_reference_formula() -> None:
    algebra = ReferenceTensorAlgebra()
    row = _row("cfg")
    plan = GuidancePlan.classical(
        2.0,
        interval=GuidanceInterval(0.4, 1.0),
    )
    reducer = GuidanceReducer(plan, algebra)
    active = predictions_from_mapping(row, {"cond": 3.0, "uncond": 1.0})
    assert reducer.reduce(active, progress=0.5).value == pytest.approx(5.0)
    assert plan.required_branches(0.4) == ("cond",)
    inactive = predictions_from_mapping(row, {"cond": 3.0})
    assert reducer.reduce(inactive, progress=0.4).value == pytest.approx(3.0)


def test_three_branch_guidance_covers_lance_affine_formula() -> None:
    algebra = ReferenceTensorAlgebra()
    row = _row("three-way")
    plan = GuidancePlan(
        GuidanceMode.MULTI_BRANCH,
        output_branch="cond",
        anchor_branch="vision_uncond",
        terms=(
            GuidanceTerm("cond", "text_uncond", 4.0),
            GuidanceTerm("text_uncond", "vision_uncond", 1.5),
        ),
    )
    predictions = predictions_from_mapping(
        row,
        {"cond": 3.0, "text_uncond": 1.0, "vision_uncond": 0.0},
    )
    result = GuidanceReducer(plan, algebra).reduce(predictions, progress=0.5)
    assert result.value == pytest.approx(9.5)
    assert result.consumed_branches == ("cond", "text_uncond", "vision_uncond")


def test_guidance_global_and_channel_renorm_do_not_amplify_norm() -> None:
    algebra = ReferenceTensorAlgebra()
    row = _row("renorm")
    global_plan = GuidancePlan.classical(
        2.0,
        renorm_mode=RenormMode.GLOBAL,
    )
    predictions = predictions_from_mapping(
        row, {"cond": [3.0, 0.0], "uncond": [1.0, 0.0]}
    )
    global_value = (
        GuidanceReducer(global_plan, algebra).reduce(predictions, progress=0.5).value
    )
    assert global_value == pytest.approx([3.0, 0.0])

    channel_plan = GuidancePlan.classical(
        2.0,
        renorm_mode=RenormMode.CHANNEL,
    )
    channel_predictions = predictions_from_mapping(
        row,
        {
            "cond": [[3.0, 4.0], [0.0, 2.0]],
            "uncond": [[0.0, 0.0], [0.0, 0.0]],
        },
    )
    channel_value = (
        GuidanceReducer(channel_plan, algebra)
        .reduce(channel_predictions, progress=0.5)
        .value
    )
    assert channel_value[0] == pytest.approx([3.0, 4.0])
    assert channel_value[1] == pytest.approx([0.0, 2.0])


def test_distilled_guidance_and_row_identity_are_request_local() -> None:
    algebra = ReferenceTensorAlgebra()
    row = _row("distilled", output="image-2")
    plan = GuidancePlan(GuidanceMode.DISTILLED)
    result = GuidanceReducer(plan, algebra).reduce(
        predictions_from_mapping(row, {"cond": [1.0, 2.0]}),
        progress=0.1,
    )
    assert result.row_key.request_generation == row.request_generation
    assert result.row_key.output_id == "image-2"
    assert result.row_key.branch_id == "guided"
    assert result.value == [1.0, 2.0]


def test_cfg_wave_accumulator_is_order_independent_and_peer_abort_safe() -> None:
    algebra = ReferenceTensorAlgebra()
    plan = GuidancePlan.classical(2.0)
    row = _row("wave", output="0")
    peer = _row("wave", output="1")
    cond, uncond = predictions_from_mapping(row, {"cond": 3.0, "uncond": 1.0})
    peer_cond, peer_uncond = predictions_from_mapping(
        peer, {"cond": 10.0, "uncond": 4.0}
    )
    accumulator = GuidanceAccumulator(GuidanceReducer(plan, algebra))
    accumulator.add_wave((uncond, peer_uncond))
    assert not accumulator.ready(row, progress=0.5)
    accumulator.add_wave((peer_cond, cond))
    assert accumulator.ready(row, progress=0.5)
    assert accumulator.abort_output(peer) == ("cond", "uncond")
    assert accumulator.reduce(row, progress=0.5).value == pytest.approx(5.0)
    with pytest.raises(GuidanceContractError, match="not ready"):
        accumulator.reduce(peer, progress=0.5)


def test_cfg_wave_request_abort_uses_stable_typed_generation() -> None:
    algebra = ReferenceTensorAlgebra()
    row = _row("abort-wave", output="0")
    peer = _row("abort-wave", output="1")
    accumulator = GuidanceAccumulator(
        GuidanceReducer(GuidancePlan.classical(2.0), algebra)
    )
    accumulator.add_wave(
        (
            predictions_from_mapping(row, {"cond": 1.0})[0],
            predictions_from_mapping(peer, {"uncond": 0.0})[0],
        )
    )
    assert accumulator.abort_request(row.request_generation) == ("cond", "uncond")
    assert not accumulator.ready(row, progress=0.5)
    with pytest.raises(GuidanceContractError, match="typed RequestGeneration"):
        accumulator.abort_request(row.request_generation.digest)  # type: ignore[arg-type]


def test_guidance_modes_reject_ambiguous_branch_contracts() -> None:
    with pytest.raises(GuidanceContractError, match="anchor_branch=output_branch"):
        GuidancePlan(
            GuidanceMode.DISTILLED,
            output_branch="cond",
            anchor_branch="uncond",
        )
    with pytest.raises(GuidanceContractError, match="one output-minus-anchor"):
        GuidancePlan(
            GuidanceMode.CLASSICAL,
            output_branch="cond",
            anchor_branch="uncond",
            terms=(GuidanceTerm("other", "uncond", 2.0),),
        )


def test_guidance_rejects_missing_duplicate_and_cross_output_rows() -> None:
    algebra = ReferenceTensorAlgebra()
    row = _row("bad-guidance")
    reducer = GuidanceReducer(GuidancePlan.classical(2.0), algebra)
    with pytest.raises(GuidanceContractError, match="missing"):
        reducer.reduce(predictions_from_mapping(row, {"cond": 1.0}), progress=0.5)

    cond = BranchPrediction(row, 1.0)
    duplicate = BranchPrediction(row, 2.0)
    with pytest.raises(GuidanceContractError, match="duplicate"):
        GuidanceReducer(GuidancePlan(GuidanceMode.POSITIVE_ONLY), algebra).reduce(
            (cond, duplicate), progress=0.5
        )

    other = BranchPrediction(_row("bad-guidance", output="other"), 0.0)
    with pytest.raises(GuidanceContractError, match="share request"):
        reducer.reduce((cond, other), progress=0.5)
