"""Node-level bridge from transport events to the pure runtime reducer."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Iterable

from ..protocol import ActivationOutcome, LeaseSealBatch, ProtocolEvent
from ..runtime import ActivationRequest, GroupSkipped, NodeRuntime

if TYPE_CHECKING:
    from .engine import GraphCallContext


class NodeExecutionCoordinator:
    """Bind one request/node pair to a shared reducer and execute its actions."""

    def __init__(
        self,
        context: "GraphCallContext",
        node_key: str,
        runtime: NodeRuntime,
    ) -> None:
        self.context = context
        self.node_key = node_key
        self.runtime = runtime

    async def receive(self, event: ProtocolEvent) -> None:
        if not self.context.allows_business:
            return
        if event.request != self.context.request:
            raise RuntimeError(
                f"request binding {self.context.request!r} received {event.request!r}"
            )
        self.context._started_coordinators.add(self.node_key)
        if isinstance(event, LeaseSealBatch):
            # Batch only the transport/replay/ACK envelope.  Preserve the
            # exact historical reducer boundary: each seal may activate a
            # bucket whose synchronous work tree must drain before the
            # next seal is observed (notably graph-call wait before finish).
            for seal in event.seals:
                actions = await self.runtime.handle(seal)
                await self._run_actions(actions)
            return
        actions = await self.runtime.handle(event)
        await self._run_actions(actions)

    async def complete(
        self,
        activation_id: str,
        outcome: ActivationOutcome,
        reason: str | None = None,
    ) -> None:
        actions = await self.runtime.complete_activation(
            activation_id,
            outcome,
            reason,
            expected_request=self.context.request,
        )
        await self._run_actions(actions)

    async def _run_actions(
        self, actions: Iterable[ActivationRequest | GroupSkipped]
    ) -> None:
        """Do not ACK the inbound event until its synchronous work tree drains."""

        pending: list[object] = []
        for action in actions:
            context = self.context.engine.context_for_request(action.request)
            # Teardown may remove the public context registry entry after this
            # handler was admitted but before its reducer command returns.
            # Keep using this request binding for that already-admitted tail;
            # admit_activation will reject new work once the context is fenced.
            if context is None and action.request == self.context.request:
                context = self.context
            if context is None:
                raise RuntimeError(
                    f"runtime emitted work for unknown request {action.request!r}"
                )
            if isinstance(action, ActivationRequest):
                if not await context.admit_activation(action):
                    continue
                coordinator = context.coordinators.get(action.node_key)
                if coordinator is None or coordinator.runtime is not self.runtime:
                    raise RuntimeError(
                        f"runtime action has no matching binding for "
                        f"{action.request!r}/{action.node_key!r}"
                    )
                task = context.schedule(action, coordinator)
                if task is not None:
                    pending.append(task)
            elif isinstance(action, GroupSkipped):
                pending.append(context.close_skipped(action))
        if pending:
            await asyncio.gather(*pending)

    async def fence(
        self,
        outcome: ActivationOutcome,
        reason: str,
    ) -> None:
        await self.runtime.fence_request(self.context.request, outcome, reason)

__all__ = ["NodeExecutionCoordinator"]
