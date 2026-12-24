"""Explicit Rust SDK fixture exporter; no original-runtime imports."""
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from omni_flow.control_flow.sdk.timeline import Event, Span, SpanKey
from omni_flow.control_flow.sdk.timeline import RunningStat
from omni_flow.control_flow.sdk.timeline import Aggregator
from omni_flow.control_flow.sdk.timeline import GlobalReport
from omni_flow.control_flow.sdk.timeline import summarize_report

rng = random.Random(20261002)
stats = []
for values in [[], [5.0], [i / 7 for i in range(-200, 401)],
               [rng.expovariate(0.02) for _ in range(3000)]]:
    state = RunningStat()
    for value in values:
        state.add(value)
    quantiles = [[q, state.pct(q)] for q in [0, 0.01, 0.1, 0.5, 0.9, 0.99, 1]] if values else []
    stats.append({"values": values, "stat": state.to_dict(), "quantiles": quantiles})

spans = []
for cross in [None, -0.3, 0.2]:
    span = Span(SpanKey("gc", "llm", "llm.interface.generate", "act", "input_0", "session"),
                events=[Event("_start", 1, 0), Event("_activate", 2, 1),
                        Event("_iface_begin", 3, 2), Event("_yield", 5, 3, {"yield_idx": 1}),
                        Event("_send_begin", 6, 4, {"yield_idx": 0}),
                        Event("custom", 7, 5), Event("_yield", 8, 6, {"yield_idx": 0}),
                        Event("_send_done", 9, 7, {"yield_idx": 0}),
                        Event("_send_begin", 10, 8, {"yield_idx": 1}),
                        Event("_send_done", 11, 9, {"yield_idx": 1}),
                        Event("_iface_end", 12, 10), Event("_end", 13, 11)],
                remote_send_wall=None if cross is None else 100,
                arrive_wall=None if cross is None else 100 + cross,
                values=[("n_tokens", 3), ("n_tokens", 5)], closed=True)
    raw = {"span_key": span.span_key._asdict(), "events": [event.to_dict() for event in span.events],
           "remote_send_wall": span.remote_send_wall, "arrive_wall": span.arrive_wall,
           "values": span.values, "closed": span.closed}
    agg = Aggregator(windows=())
    agg.submit(span)
    agg.flush()
    report = GlobalReport()
    report.merge_role("llm", agg.snapshot())
    spans.append({"span": raw, "intervals": span.intervals(), "metrics": span.metric_intervals(),
                  "cross": span.cross_role_dt(), "total": span.total_dt(),
                  "snapshot": agg.snapshot().to_dict(), "report": report.to_dict(),
                  "text": report.render_text(windows=("cum",)),
                  "summary": summarize_report(report.to_dict(), budget_ms=1000)})

Path(__file__).with_name("observability.fixture").write_text(json.dumps({"stats": stats, "spans": spans}, ensure_ascii=False))
