"""Read-only profile of retained replay/terminal state across graph calls."""

from __future__ import annotations

import asyncio
import cProfile
import json
import pstats
import statistics
import time
from collections import Counter
from unittest.mock import patch

import pytest

import omni_flow.control_flow.transport.base as base_module
from omni_flow.control_flow.tests.performance.test_identity_fastpath_prototype import (
    _Scenario,
)


def _registry_sizes(registry, history_size):
    replay_keys = sum(len(keys) for keys in registry._replay_keys.values())
    handler_keys = sum(len(keys) for keys in registry._handler_keys.values())
    return {
        "terminal": len(registry._terminal),
        "replay": len(registry._replay),
        "replay_request_buckets": len(registry._replay_keys),
        "replay_index_keys": replay_keys,
        "admitted": len(registry._admitted),
        "handlers": len(registry._handlers),
        "handler_request_buckets": len(registry._handler_keys),
        "handler_index_keys": handler_keys,
        "graphs": len(registry._graphs),
        "generations": len(registry._generations),
        "bootstrapped": len(registry._bootstrapped),
        "bootstrap_flights": len(registry._bootstraps),
        "replay_flights": len(registry._replay_flights),
        "history": history_size,
    }


def _top_profile(profile, limit=15):
    stats = pstats.Stats(profile)
    rows = []
    for (filename, line, name), (_, calls, own, cumulative, _callers) in stats.stats.items():
        if "/control_flow/" not in filename:
            continue
        rows.append(
            {
                "function": f"{filename.rsplit('/control_flow/', 1)[-1]}:{line}:{name}",
                "calls": calls,
                "own_ms": own * 1000,
                "cumulative_ms": cumulative * 1000,
            }
        )
    return sorted(rows, key=lambda row: row["cumulative_ms"], reverse=True)[:limit]


@pytest.mark.performance_gate
def test_transport_replay_state_gc_1_10_20_100_profile():
    counters = Counter()
    scan_work = Counter()
    original_prune = base_module.HandlerRegistry._prune_terminal_locked
    original_cleanup = base_module.HandlerRegistry.cleanup_request
    original_fingerprint = base_module.transport_message_fingerprint

    def counted_prune(registry, now):
        before = len(registry._terminal)
        # OrderedDict pruning examines at most one live head plus every removed
        # expired head; this records real head work without altering the loop.
        result = original_prune(registry, now)
        removed = before - len(registry._terminal)
        counters["terminal_prune_calls"] += 1
        scan_work["terminal_head_checks"] += removed + bool(registry._terminal)
        scan_work["terminal_removed"] += removed
        return result

    def counted_cleanup(registry, request):
        counters["cleanup_calls"] += 1
        scan_work["cleanup_handler_entries_examined"] += len(registry._handlers)
        return original_cleanup(registry, request)

    def counted_fingerprint(message):
        started = time.perf_counter_ns()
        result = original_fingerprint(message)
        counters["fingerprint_calls"] += 1
        scan_work["fingerprint_ns"] += time.perf_counter_ns() - started
        return result

    async def run():
        scenario = _Scenario()
        registry = scenario.v2_engine.transport.handlers
        rows = []
        previous_counters = Counter()
        previous_scan = Counter()
        profiled_ordinals = (1, 10, 20, 100)
        for ordinal in range(1, 101):
            profile = cProfile.Profile() if ordinal in profiled_ordinals else None
            started_wall = time.perf_counter_ns()
            started_cpu = time.process_time_ns()
            if profile is not None:
                profile.enable()
            await scenario.v2(40_000 + ordinal, steady=True)
            request = base_module.RequestKey(
                "baseline", f"baseline-new-True-{40_000 + ordinal}"
            )
            # GraphCallHandle resolves before the retirement task has awaited
            # every reducer close.  Include that production cleanup in the GC
            # profile and only sample registry sizes at the lifecycle boundary.
            for _ in range(1_000):
                if request not in registry._handler_keys:
                    break
                await asyncio.sleep(0)
            assert request not in registry._handler_keys
            if profile is not None:
                profile.disable()
            row = {
                "gc": ordinal,
                "wall_ms": (time.perf_counter_ns() - started_wall) / 1_000_000,
                "cpu_ms": (time.process_time_ns() - started_cpu) / 1_000_000,
                "sizes": _registry_sizes(
                    registry, len(scenario.v2_engine.transport.history)
                ),
                "counter_delta": dict(counters - previous_counters),
                "scan_delta": dict(scan_work - previous_scan),
            }
            if profile is not None:
                row["top_profile"] = _top_profile(profile)
            rows.append(row)
            previous_counters = counters.copy()
            previous_scan = scan_work.copy()
        return rows

    with (
        patch.object(
            base_module.HandlerRegistry,
            "_prune_terminal_locked",
            counted_prune,
        ),
        patch.object(base_module.HandlerRegistry, "cleanup_request", counted_cleanup),
        patch.object(
            base_module, "transport_message_fingerprint", counted_fingerprint
        ),
    ):
        rows = asyncio.run(run())

    selected_ordinals = (1, 10, 20, 100)
    selected = [row for row in rows if row["gc"] in selected_ordinals]
    unprofiled = [row for row in rows if row["gc"] not in selected_ordinals]
    report = {
        "selected": selected,
        "unprofiled_cpu_p50_ms": statistics.median(
            row["cpu_ms"] for row in unprofiled
        ),
        "unprofiled_cpu_ranges_p50_ms": {
            "gc_2_19": statistics.median(
                row["cpu_ms"] for row in rows[1:19] if row["gc"] != 10
            ),
            "gc_21_50": statistics.median(row["cpu_ms"] for row in rows[20:50]),
            "gc_51_99": statistics.median(row["cpu_ms"] for row in rows[50:99]),
        },
    }
    print("TRANSPORT_REPLAY_SCALING " + json.dumps(report, sort_keys=True))

    assert len(rows) == 100
    assert all(row["sizes"]["handlers"] == 0 for row in rows)
    assert all(row["sizes"]["handler_index_keys"] == 0 for row in rows)
    assert all(row["sizes"]["handler_request_buckets"] == 0 for row in rows)
    assert all(row["sizes"]["graphs"] == 0 for row in rows)
    assert all(row["sizes"]["replay_flights"] == 0 for row in rows)
    assert all(row["sizes"]["terminal"] == row["gc"] for row in rows)
    assert all(row["sizes"]["replay"] == 17 * row["gc"] for row in rows)
    assert all(row["sizes"]["history"] == 34 * row["gc"] for row in rows)
    prune_calls = rows[0]["counter_delta"]["terminal_prune_calls"]
    assert all(
        row["counter_delta"]["terminal_prune_calls"] == prune_calls for row in rows
    )
    assert all(
        row["scan_delta"]["terminal_head_checks"] == prune_calls
        for row in rows[1:]
    )
