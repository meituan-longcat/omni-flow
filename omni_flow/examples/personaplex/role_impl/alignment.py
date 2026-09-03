"""Moshi two-row history and Mimi acoustic delay alignment.

One live frame occupies one temporal/KV position.  User and model codes are
separate fields on that position; they are never concatenated into two token
positions.  Acoustic codebook 0 is synchronous while codebooks 1..7 are
delayed by one frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


def code_row(value: torch.Tensor, *, width: int = 8, name: str = "codes") -> torch.Tensor:
    # ``value`` may be backed by a transport/shared-memory slot which the
    # producer is free to reuse as soon as this graph call returns.  Both the
    # user-delay and agent-delay paths retain a row across graph calls, so an
    # ordinary ``cpu().contiguous()`` is insufficient when the input is
    # already a contiguous CPU tensor: it would keep aliasing that reusable
    # slot.  Take ownership at this state boundary unconditionally.
    value = torch.as_tensor(value, dtype=torch.long).detach().cpu()
    if value.numel() != width:
        raise ValueError(f"{name} must contain exactly {width} codes")
    return value.reshape(width).clone().contiguous()


def align_user(current: torch.Tensor, previous: torch.Tensor | None) -> torch.Tensor:
    """Return ``[U[n].cb0, U[n-1].cb1..7]``."""
    current = code_row(current, name="current user codes")
    if previous is None:
        previous = torch.zeros_like(current)
    else:
        previous = code_row(previous, name="previous user codes")
    return torch.cat((current[:1], previous[1:])).contiguous()


def align_agent(previous: torch.Tensor, successor: torch.Tensor) -> torch.Tensor:
    """Return decodable ``[A[n].cb0, A[n+1].cb1..7]``."""
    previous = code_row(previous, name="previous agent codes")
    successor = code_row(successor, name="successor agent codes")
    return torch.cat((previous[:1], successor[1:])).contiguous()


@dataclass
class AgentDelayState:
    """One-frame de-delay state owned by the session-affine Moshi role."""

    pending: torch.Tensor | None = None
    output_sequence_no: int = 0

    def push(self, raw_agent_codes: torch.Tensor) -> tuple[int, torch.Tensor] | None:
        current = code_row(raw_agent_codes, name="agent codes")
        previous, self.pending = self.pending, current
        if previous is None:
            return None
        sequence_no = self.output_sequence_no
        self.output_sequence_no += 1
        return sequence_no, align_agent(previous, current)

    def reset(self) -> None:
        self.pending = None
        self.output_sequence_no = 0


__all__ = ["AgentDelayState", "align_agent", "align_user", "code_row"]
