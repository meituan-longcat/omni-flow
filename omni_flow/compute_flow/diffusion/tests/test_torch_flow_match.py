from __future__ import annotations

import pytest
import torch

from ..backends.torch.flow_match import (
    FlowMatchStepOutput,
    TorchFlowMatchSchedulerV2,
    batched_flow_euler_step,
)


def _hunyuan_reference_sigmas(steps: int, shift: float) -> torch.Tensor:
    raw = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64)
    return (shift * raw / (1.0 + (shift - 1.0) * raw)).float()


def test_hunyuan_schedule_matches_model_definition_point_for_point() -> None:
    scheduler = TorchFlowMatchSchedulerV2(50, shift=3.0)
    expected = _hunyuan_reference_sigmas(50, 3.0)

    torch.testing.assert_close(scheduler.sigmas, expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        scheduler.timesteps,
        expected[:-1] * 1_000,
        rtol=0.0,
        atol=0.0,
    )
    assert scheduler.timesteps[-1].item() > 50.0
    assert scheduler.sigmas[-1].item() == 0.0


def test_hunyuan_euler_step_uses_matching_adjacent_boundary() -> None:
    scheduler = TorchFlowMatchSchedulerV2(4, shift=3.0)
    sample = torch.tensor([1.0, -2.0], dtype=torch.bfloat16)
    prediction = torch.tensor([0.5, -0.25], dtype=torch.bfloat16)

    expected = sample.float()
    for index, timestep in enumerate(scheduler.timesteps):
        expected = expected + prediction.float() * (
            scheduler.sigmas[index + 1] - scheduler.sigmas[index]
        )
        result = scheduler.step(
            prediction,
            timestep,
            sample if index == 0 else result.prev_sample,
            return_dict=True,
        )
        assert isinstance(result, FlowMatchStepOutput)
        torch.testing.assert_close(result.prev_sample, expected)


def test_hunyuan_schedule_can_be_rebuilt_on_requested_device() -> None:
    scheduler = TorchFlowMatchSchedulerV2(2)
    scheduler.set_timesteps(3, device="cpu")

    assert scheduler.timesteps.shape == (3,)
    assert scheduler.sigmas.shape == (4,)
    assert scheduler.timesteps.device.type == "cpu"


def test_batched_flow_euler_step_supports_arbitrary_latent_rank() -> None:
    state = torch.ones((2, 3, 2, 2), dtype=torch.float32)
    velocity = torch.full_like(state, 2.0)
    updated = batched_flow_euler_step(state, velocity, [-0.5, -0.25])

    torch.testing.assert_close(updated[0], torch.zeros_like(updated[0]))
    torch.testing.assert_close(updated[1], torch.full_like(updated[1], 0.5))


def test_batched_flow_euler_step_rejects_empty_batches() -> None:
    empty = torch.empty((0, 3, 2, 2))
    with pytest.raises(ValueError, match="one finite value per row"):
        batched_flow_euler_step(empty, empty, [])
