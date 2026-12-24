"""Synthetic admission benchmarks without external services.

Run as a module, or feed this script to Python on stdin from an older checkout
to measure that checkout's implementation.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time

from omni_flow.control_flow.execution import ControlFlowEngine
from omni_flow.control_flow.protocol import RequestKey
from omni_flow.control_flow.tests.test_execution_engine import (
    ROOT,
    dep,
    iface,
    make_plan,
    n,
)


def _engine(scenario: str) -> ControlFlowEngine:
    if scenario == "chain":
        plan = make_plan(
            iface("a", [dep(ROOT, "request", "request")]),
            iface("b", [dep(n("a"), "value", "value")]),
        )
        return ControlFlowEngine(plan, {
            n("a"): lambda value: {"value": value["request"]},
            n("b"): lambda _: None,
        })

    async def source(_):
        yield {"image": 1}
        yield {"audio": 1}

    async def image(_):
        await asyncio.sleep(0.02)

    async def audio(_):
        await asyncio.sleep(0.03)

    plan = make_plan(
        iface("source", [dep(ROOT, "request", "request")]),
        iface("image", [dep(n("source"), "image", "image")]),
        iface("audio", [dep(n("source"), "audio", "audio")]),
    )
    return ControlFlowEngine(plan, {
        n("source"): source,
        n("image"): image,
        n("audio"): audio,
    })


async def benchmark(scenario: str, requests: int, warmup: int) -> dict:
    # Exclude setup; reuse one engine for sequential calls.
    engine = _engine(scenario)
    session = "bench" if scenario == "chain" else "modal-bench"
    samples = []
    for index in range(requests + warmup):
        started = time.perf_counter()
        handle = await engine.start_graph_call(
            RequestKey(session, str(index)), ROOT, {"request": 1},
        )
        await handle.wait()
        # Include physical cleanup; the old revision has no public drain().
        await handle._context._finish_task
        elapsed_ms = (time.perf_counter() - started) * 1000
        if index >= warmup:
            samples.append(elapsed_ms)

    ordered = sorted(samples)
    return {
        "scenario": scenario,
        "requests": requests,
        "warmup": warmup,
        "total_ms": round(sum(samples), 3),
        "mean_ms": round(statistics.mean(samples), 3),
        "p50_ms": round(statistics.median(samples), 3),
        "p95_ms": round(ordered[int(0.95 * (len(ordered) - 1))], 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=("chain", "modal"))
    parser.add_argument("--requests", type=int)
    parser.add_argument("--warmup", type=int)
    args = parser.parse_args()
    default_requests, default_warmup = (1000, 20) if args.scenario == "chain" else (20, 3)
    requests = args.requests if args.requests is not None else default_requests
    warmup = args.warmup if args.warmup is not None else default_warmup
    if requests <= 0 or warmup < 0:
        parser.error("requests must be positive and warmup must be non-negative")
    print(json.dumps(asyncio.run(benchmark(args.scenario, requests, warmup)), sort_keys=True))


if __name__ == "__main__":
    main()
