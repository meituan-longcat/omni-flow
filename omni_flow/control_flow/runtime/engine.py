"""Small deterministic executor used by semantic and integration tests."""

from __future__ import annotations

import inspect
from typing import Any, Awaitable, Callable, Dict, Iterable, Mapping

from ..graph.compiler import CompiledGraph, DATA_FORWARD
from ..protocol import ActivationOutcome
from .forward import ForwardRoute, ForwardRunner
from .models import ActivationRequest, RuntimeAction
from .node import NodeRuntime
from .transport import DeterministicTransport


Handler = Callable[[Mapping[str, Any]], Any]


class DeterministicEngine:
    """Execute ActivationRequests through an in-memory, manually pumpable wire.

    The engine deliberately exposes ``transport.pending`` so tests can reverse,
    duplicate or selectively deliver messages before the sole NodeRuntime
    reducer observes them.
    """

    def __init__(self, plan: CompiledGraph, handlers: Mapping[str, Handler]) -> None:
        self.plan = plan
        self.handlers = dict(handlers)
        self.runtime = NodeRuntime(plan)
        self.transport = DeterministicTransport()
        self.actions: list[ActivationRequest] = []
        self.completed: list[ActivationRequest] = []

    async def start(self) -> None:
        await self.runtime.start()

    async def close(self) -> None:
        await self.runtime.close()

    async def receive(self, message: object) -> tuple[RuntimeAction, ...]:
        actions = await self.runtime.handle(message)  # type: ignore[arg-type]
        self.actions.extend(item for item in actions if isinstance(item, ActivationRequest))
        return actions

    async def execute(self, action: ActivationRequest) -> None:
        handler = self.handlers[action.node_key]
        result = handler(action.payload)
        routes = self.routes_from(action.node_key)
        runner = ForwardRunner(self.transport.send)
        run_result = await runner.run(
            request=action.request,
            activation_id=action.activation_id,
            source_node=action.node_key,
            base_path=action.base_path,
            routes=routes,
            forward_result=result,
        )
        outcome = ActivationOutcome.FAILED if run_result.error else ActivationOutcome.DONE
        if any(
            running.activation_id == action.activation_id
            for running in self.runtime.running_activations
        ):
            released = await self.runtime.complete_activation(action.activation_id, outcome)
            self.actions.extend(item for item in released if isinstance(item, ActivationRequest))
        self.completed.append(action)

    async def run_ready(self) -> None:
        while self.actions:
            action = self.actions.pop(0)
            await self.execute(action)

    def routes_from(self, source_node: str) -> tuple[ForwardRoute, ...]:
        edges = [
            edge for edge in self.plan.edges_out_of.get(source_node, ())
            if edge.signal_kind == DATA_FORWARD
        ]
        grouped: dict[tuple[str, str, str], list] = {}
        for edge in edges:
            target_plan = self.plan.group_plan(
                edge.target_port.node_key, edge.target_port.group_id
            )
            candidates = [
                slot for slot in target_plan.slots
                if slot.source_node == source_node and edge.field_mapping in slot.fields
            ]
            # External-only DIRECT ports have no compiled slot and are sources,
            # never routing targets.
            for slot in candidates:
                key = (
                    edge.target_port.node_key,
                    edge.target_port.group_id,
                    slot.slot_id,
                )
                grouped.setdefault(key, []).append(edge)
        routes: list[ForwardRoute] = []
        for (target, group, slot), route_edges in sorted(grouped.items()):
            route_id = "|".join(sorted(edge.edge_id for edge in route_edges))
            routes.append(
                ForwardRoute(
                    route_id=route_id,
                    target_node=target,
                    group_id=group,
                    slot_id=slot,
                    order_lane_id=f"{source_node}->{target}#{group}/{slot}",
                    field_mapping={
                        edge.field_mapping.source_field: edge.field_mapping.target_field
                        for edge in route_edges
                    },
                )
            )
        return tuple(routes)


__all__ = ["DeterministicEngine", "Handler"]
