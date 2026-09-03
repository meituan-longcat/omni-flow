"""Run one side of the legacy/current performance comparison.

This file is executed in a fresh interpreter with ``PYTHONPATH`` pointing at
exactly one git worktree.  Keeping the two implementations out of the same
process avoids Python module-cache aliasing after the one-stack cutover.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import gc
import io
import json
import logging
import statistics
import time
import tracemalloc


SOURCE = "entry.graph_call.send_request"
PAYLOAD = {"text": "x"}
CURRENT_OUTPUTS = {
    SOURCE: ("text",),
    "entry.interface.preprocess": ("a", "b"),
    "llm.interface.branch_x": ("x", "x_done"),
    "llm.interface.branch_y": ("y", "y_done"),
}


def _percentile(values: list[int], percentile: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * percentile))]


class _LegacyScenario:
    def __init__(self, fixture: str) -> None:
        from omni_flow.control_flow.graph.graph_parser import GraphParser
        from omni_flow.control_flow.graph import compile_graph
        from omni_flow.control_flow.runtime.activity import ActivityTracker
        from omni_flow.control_flow.runtime.gc_scheduler import GCScheduler
        from omni_flow.control_flow.runtime.transport import InMemoryTransport

        with contextlib.redirect_stdout(io.StringIO()):
            self.plan = compile_graph(
                GraphParser(fixture, cur_role=None).structured_graph
            )
        self.tracker = ActivityTracker()
        self.scheduler = GCScheduler()
        self.transport = InMemoryTransport()
        self.forwards = {}
        for node in self.plan.nodes:
            outputs = tuple(sorted(self.plan.node_output_fields(node)))

            async def forward(_outputs=outputs, **_inputs):
                yield {field: field for field in _outputs}

            self.forwards[node] = forward

    async def run(self, index: int) -> None:
        from omni_flow.control_flow.runtime.graph_call_api import graph_call

        results = []
        async for result in graph_call(
            plan=self.plan,
            transport=self.transport,
            activity_tracker=self.tracker,
            gc_scheduler=self.scheduler,
            forward_fns=self.forwards,
            source_node=SOURCE,
            name="send_request",
            session_id="relative-performance",
            input_params=PAYLOAD,
            gc_id=f"legacy-{index}",
            cancel_pre_call=False,
        ):
            results.append(result)
        if [result.kind for result in results] != ["wait", "finish"]:
            raise AssertionError([result.kind for result in results])
        if self.tracker.total_inflight() != 0:
            raise AssertionError("legacy activity did not drain")


class _CurrentScenario:
    def __init__(self, fixture: str) -> None:
        from omni_flow.control_flow.execution import ControlFlowEngine
        from omni_flow.control_flow.graph.compiler import compile_graph
        from omni_flow.control_flow.graph.graph_parser import GraphParser

        with contextlib.redirect_stdout(io.StringIO()):
            self.plan = compile_graph(
                GraphParser(fixture, cur_role=None).structured_graph
            )
        forwards = {}
        for node, outputs in CURRENT_OUTPUTS.items():

            async def forward(value, _outputs=outputs):
                yield {field: value.get(field, field) for field in _outputs}

            forwards[node] = forward
        self.engine = ControlFlowEngine(self.plan, forwards)

    async def run(self, index: int) -> None:
        from omni_flow.control_flow.protocol import RequestKey

        request = RequestKey("relative-performance", f"current-{index}")
        handle = await self.engine.start_graph_call(
            request, SOURCE, PAYLOAD, cancel_pre_call=False
        )
        results = await handle.wait()
        kinds = [getattr(result.kind, "value", result.kind) for result in results]
        if kinds != ["wait", "finish", "system_finish"]:
            raise AssertionError(kinds)
        if request in self.engine._contexts:
            raise AssertionError("current context did not drain")


async def _benchmark(args: argparse.Namespace) -> dict[str, object]:
    scenario = (
        _LegacyScenario(args.fixture)
        if args.mode == "legacy"
        else _CurrentScenario(args.fixture)
    )
    for index in range(args.warmup):
        await scenario.run(index)
    transport = scenario.transport if args.mode == "legacy" else scenario.engine.transport
    clear_history = getattr(transport, "clear_history", None)
    if clear_history is not None:
        clear_history()
    else:
        transport.history.clear()

    wall_samples: list[int] = []
    cpu_samples: list[int] = []
    for index in range(args.iterations):
        wall_started = time.perf_counter_ns()
        cpu_started = time.process_time_ns()
        await scenario.run(10_000 + index)
        cpu_samples.append(time.process_time_ns() - cpu_started)
        wall_samples.append(time.perf_counter_ns() - wall_started)

    history = transport.history
    if args.mode == "current":
        sent_messages = sum(
            1 for entry in history
            if isinstance(entry, tuple) and len(entry) == 3 and entry[2] == "attempt"
        )
    else:
        sent_messages = len(history)

    gc.collect()
    tracemalloc.start()
    baseline, _ = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    for index in range(args.memory_iterations):
        await scenario.run(20_000 + index)
    retained, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "mode": args.mode,
        "iterations": args.iterations,
        "p50_ms": statistics.median(wall_samples) / 1_000_000,
        "p95_ms": _percentile(wall_samples, 0.95) / 1_000_000,
        "cpu_ms_per_gc": statistics.mean(cpu_samples) / 1_000_000,
        "throughput_gc_s": args.iterations / (sum(wall_samples) / 1_000_000_000),
        "messages_per_gc": sent_messages / args.iterations,
        "peak_bytes": peak - baseline,
        "retained_bytes": retained - baseline,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("legacy", "current"), required=True)
    parser.add_argument("--fixture", required=True)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--memory-iterations", type=int, default=20)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    result = asyncio.run(_benchmark(args))
    print("OMNI_FLOW_RELATIVE_METRIC " + json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
