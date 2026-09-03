# SPDX-License-Identifier: Apache-2.0
"""Request-local Cosmos3 facade over Diffusion V2's clean-room UniPC."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch

from omni_flow.compute_flow.diffusion_v2.backends.torch.algebra import (
    TorchTensorAlgebra,
)
from omni_flow.compute_flow.diffusion_v2.identity import BatchRowKey, RequestGeneration
from omni_flow.compute_flow.diffusion_v2.solvers.base import initialize_row_state
from omni_flow.compute_flow.diffusion_v2.solvers.flow_match import (
    build_explicit_flow_schedule,
    build_flow_match_schedule,
)
from omni_flow.compute_flow.diffusion_v2.solvers.unipc import (
    UniPCConfig,
    UniPCFlowSolver,
)
from omni_flow.control_flow.protocol.ids import RequestKey


class CosmosUniPCError(ValueError):
    """Raised when checkpoint and request solver settings are incompatible."""


def _karras_flow_sigmas(
    num_inference_steps: int,
    *,
    sigma_min: float,
    sigma_max: float,
    rho: float = 7.0,
) -> tuple[float, ...]:
    """Match Diffusers' Karras-to-flow schedule used by Cosmos3 checkpoints."""

    if num_inference_steps <= 0:
        raise CosmosUniPCError("num_inference_steps must be positive")
    if (
        not math.isfinite(sigma_min)
        or not math.isfinite(sigma_max)
        or not 0.0 < sigma_min < sigma_max
    ):
        raise CosmosUniPCError("Cosmos3 Karras sigma bounds are invalid")
    if not math.isfinite(rho) or rho <= 0.0:
        raise CosmosUniPCError("Cosmos3 Karras rho must be finite and positive")
    minimum = sigma_min ** (1.0 / rho)
    maximum = sigma_max ** (1.0 / rho)
    denominator = max(1, num_inference_steps - 1)
    edm_sigmas = tuple(
        (maximum + (index / denominator) * (minimum - maximum)) ** rho
        for index in range(num_inference_steps)
    )
    # UniPC's flow mode maps EDM/Karras sigmas to [0, 1]. The checkpoint's
    # flow_shift is not applied in this branch, matching the official pipeline.
    return tuple(value / (value + 1.0) for value in edm_sigmas)


def _flow_sigmas(
    num_inference_steps: int,
    *,
    shift: float,
    num_train_timesteps: int,
) -> tuple[float, ...]:
    """Match Diffusers' non-Karras flow schedule used by the Edge model card."""

    if num_inference_steps <= 0:
        raise CosmosUniPCError("num_inference_steps must be positive")
    if not math.isfinite(shift) or shift <= 0.0:
        raise CosmosUniPCError("Cosmos3 flow shift must be finite and positive")
    if num_train_timesteps <= 0:
        raise CosmosUniPCError("num_train_timesteps must be positive")
    # Diffusers uses linspace(1, 1 / N, steps + 1)[:-1], then applies the
    # rational flow shift.  Keep the first-sigma epsilon as well: UniPC's
    # first multistep update otherwise evaluates log(0).
    endpoint = 1.0 / num_train_timesteps
    raw = tuple(
        1.0 + (endpoint - 1.0) * index / num_inference_steps
        for index in range(num_inference_steps)
    )
    sigmas = tuple(
        shift * value / (1.0 + (shift - 1.0) * value) for value in raw
    )
    if abs(sigmas[0] - 1.0) < 1e-6:
        sigmas = (sigmas[0] - 1e-6, *sigmas[1:])
    return sigmas


class CosmosUniPCSchedulerV2:
    """Request-local facade whose numerical state lives in V2 values."""

    init_noise_sigma = 1.0

    def __init__(
        self,
        *,
        num_inference_steps: int,
        shift: float,
        device: torch.device | str,
        solver_order: int = 2,
        solver_type: str = "bh2",
        lower_order_final: bool = True,
        disable_corrector: tuple[int, ...] = (),
        num_train_timesteps: int = 1_000,
        explicit_sigmas: tuple[float, ...] | None = None,
    ) -> None:
        if explicit_sigmas is None:
            self.schedule = build_flow_match_schedule(
                num_inference_steps,
                shift=shift,
                # Non-Karras Cosmos checkpoints sample [1 - 1/N, 0] before
                # applying the per-request rational shift.
                sigma_start=1.0 - 1.0 / num_train_timesteps,
                num_train_timesteps=num_train_timesteps,
            )
        else:
            if len(explicit_sigmas) != num_inference_steps:
                raise CosmosUniPCError(
                    "explicit Cosmos3 sigma count must match inference steps"
                )
            self.schedule = build_explicit_flow_schedule(
                explicit_sigmas,
                final_sigma=0.0,
                num_train_timesteps=num_train_timesteps,
            )
        self.solver = UniPCFlowSolver(
            self.schedule,
            TorchTensorAlgebra(),
            UniPCConfig(
                solver_order=solver_order,
                solver_type=solver_type,
                lower_order_final=lower_order_final,
                disable_corrector=disable_corrector,
            ),
        )
        self.timesteps = torch.tensor(
            [step.timestep for step in self.schedule.steps],
            device=device,
            dtype=torch.int64,
        )
        self.sigmas = torch.tensor(
            [step.sigma for step in self.schedule.steps]
            + [self.schedule.steps[-1].sigma_next],
            dtype=torch.float32,
        )
        self._state = None

    @classmethod
    def from_model_root(
        cls,
        model_root: str | Path,
        *,
        num_inference_steps: int,
        shift: float,
        device: torch.device | str,
        use_karras_sigmas: bool | None = None,
    ) -> "CosmosUniPCSchedulerV2":
        path = Path(model_root) / "scheduler" / "scheduler_config.json"
        with path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        prediction = str(config.get("prediction_type", "flow_prediction"))
        if prediction != "flow_prediction":
            raise CosmosUniPCError(
                "Cosmos3 V2 UniPC requires flow_prediction checkpoint config"
            )
        if bool(config.get("use_dynamic_shifting", False)):
            raise CosmosUniPCError(
                "Cosmos3 fixed request shift cannot use dynamic shifting"
            )
        if bool(config.get("thresholding", False)):
            raise CosmosUniPCError(
                "Cosmos3 V2 UniPC thresholding profile is not implemented"
            )
        if not bool(config.get("predict_x0", True)):
            raise CosmosUniPCError("Cosmos3 V2 UniPC requires predict_x0")
        final_sigma = str(config.get("final_sigmas_type", "zero"))
        if final_sigma != "zero":
            raise CosmosUniPCError("Cosmos3 V2 UniPC requires final sigma zero")
        use_karras = (
            bool(config.get("use_karras_sigmas", False))
            if use_karras_sigmas is None
            else use_karras_sigmas
        )
        if not isinstance(use_karras, bool):
            raise CosmosUniPCError("use_karras_sigmas must be a boolean")
        if use_karras and not bool(config.get("use_flow_sigmas", False)):
            raise CosmosUniPCError(
                "Cosmos3 Karras UniPC requires use_flow_sigmas"
            )
        explicit_sigmas = None
        if use_karras:
            explicit_sigmas = _karras_flow_sigmas(
                num_inference_steps,
                sigma_min=float(config.get("sigma_min", 0.147)),
                sigma_max=float(config.get("sigma_max", 200.0)),
            )
        elif bool(config.get("use_flow_sigmas", False)):
            if config.get("shift_terminal") is not None:
                raise CosmosUniPCError(
                    "Cosmos3 non-Karras terminal schedule stretching is not implemented"
                )
            explicit_sigmas = _flow_sigmas(
                num_inference_steps,
                shift=shift,
                num_train_timesteps=int(config.get("num_train_timesteps", 1_000)),
            )
        return cls(
            num_inference_steps=num_inference_steps,
            shift=shift,
            device=device,
            solver_order=int(config.get("solver_order", 2)),
            solver_type=str(config.get("solver_type", "bh2")),
            lower_order_final=bool(config.get("lower_order_final", True)),
            disable_corrector=tuple(
                int(value) for value in config.get("disable_corrector", ())
            ),
            num_train_timesteps=int(config.get("num_train_timesteps", 1_000)),
            explicit_sigmas=explicit_sigmas,
        )

    def step(
        self,
        model_output: torch.Tensor,
        timestep: int | torch.Tensor,
        sample: torch.Tensor,
        *,
        return_dict: bool = False,
        **_unused: Any,
    ) -> tuple[torch.Tensor]:
        if return_dict:
            raise CosmosUniPCError("Cosmos V2 facade returns tuple output only")
        if self._state is None:
            generation = RequestGeneration(
                RequestKey("cosmos3-unipc", "request-local"), 0
            )
            self._state = initialize_row_state(
                BatchRowKey(generation, "output", "cond"),
                self.schedule,
                sample.to(dtype=torch.float32),
            )
        step = self.schedule.step(self._state.step_index)
        observed = float(torch.as_tensor(timestep).reshape(-1)[0].item())
        if abs(observed - step.timestep) > 1.0:
            raise CosmosUniPCError(
                f"timestep mismatch: observed={observed} expected={step.timestep}"
            )
        result = self.solver.step(
            self._state, model_output.to(device=sample.device, dtype=torch.float32)
        )
        self._state = result.state
        return (result.previous_sample.to(dtype=sample.dtype),)


__all__ = ("CosmosUniPCError", "CosmosUniPCSchedulerV2")
