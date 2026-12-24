# SPDX-License-Identifier: Apache-2.0
"""PyTorch facade for V2's explicit shifted flow-matching schedule."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from omni_flow.compute_flow.utils.flow_match import batched_flow_euler_step

from ...solvers.flow_match import (
    build_explicit_flow_schedule,
    rational_time_shift,
)


@dataclass(frozen=True, slots=True)
class FlowMatchStepOutput:
    prev_sample: torch.Tensor


class TorchFlowMatchSchedulerV2:
    """Request-local Euler scheduler with the legacy tensor call surface."""

    order = 1
    init_noise_sigma = 1.0

    def __init__(
        self,
        num_inference_steps: int = 50,
        *,
        num_train_timesteps: int = 1_000,
        shift: float = 3.0,
    ) -> None:
        self.num_train_timesteps = int(num_train_timesteps)
        self.shift = float(shift)
        self.schedule = None
        self.timesteps = torch.empty(0)
        self.sigmas = torch.empty(0)
        self.set_timesteps(num_inference_steps)

    def set_timesteps(
        self,
        num_inference_steps: int,
        device: str | torch.device | None = None,
    ) -> None:
        if num_inference_steps <= 0:
            raise ValueError("num_inference_steps must be positive")
        # Hunyuan's model scheduler defines N denoising evaluations from N+1
        # boundaries.  The zero boundary is used only as the last Euler target;
        # it is never sent to the model as a timestep.
        raw = torch.linspace(
            1.0,
            0.0,
            int(num_inference_steps) + 1,
            dtype=torch.float64,
        )
        shifted = tuple(
            rational_time_shift(float(value), self.shift) for value in raw
        )
        self.schedule = build_explicit_flow_schedule(
            shifted[:-1],
            final_sigma=shifted[-1],
            num_train_timesteps=self.num_train_timesteps,
        )
        self.sigmas = torch.tensor(shifted, dtype=torch.float32, device=device)
        self.timesteps = self.sigmas[:-1] * self.num_train_timesteps
        self._timesteps_cpu = tuple(float(item) for item in self.timesteps.tolist())
        self._sigmas_cpu = tuple(float(item) for item in shifted)

    def set_begin_index(self, begin_index: int = 0) -> None:
        if int(begin_index) != 0:
            raise ValueError("explicit flow schedule only begins at step zero")

    @staticmethod
    def scale_model_input(sample: torch.Tensor, *_args, **_kwargs) -> torch.Tensor:
        return sample

    def step(
        self,
        model_output: torch.Tensor,
        timestep: int | float | torch.Tensor,
        sample: torch.Tensor,
        *,
        return_dict: bool = False,
        **_unused,
    ):
        observed = (
            float(timestep.item())
            if isinstance(timestep, torch.Tensor)
            else float(timestep)
        )
        index = min(
            range(len(self._timesteps_cpu)),
            key=lambda idx: abs(self._timesteps_cpu[idx] - observed),
        )
        delta = self._sigmas_cpu[index + 1] - self._sigmas_cpu[index]
        previous = sample.float() + model_output.float() * delta
        if return_dict:
            return FlowMatchStepOutput(prev_sample=previous)
        return (previous,)


__all__ = (
    "FlowMatchStepOutput",
    "TorchFlowMatchSchedulerV2",
    "batched_flow_euler_step",
)
