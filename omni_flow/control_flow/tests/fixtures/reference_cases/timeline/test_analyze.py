from __future__ import annotations

from omni_flow.control_flow.timeline.analyze import summarize_report
from omni_flow.control_flow.timeline.aggregator import StatSnapshot
from omni_flow.control_flow.timeline.report import render_local
from omni_flow.control_flow.timeline.stats import RunningStat


def _raw(*values: float) -> dict:
    stat = RunningStat()
    for value in values:
        stat.add(value)
    return stat.to_dict()


def test_summary_separates_duration_and_value_units_and_flags_budget():
    report = {
        "llm": {
            "generate/input_0": {
                "total": {"cum": _raw(0.07, 0.09)},
                "forward": {"cum": _raw(0.06, 0.08)},
                "#batch_size": {"cum": _raw(1, 2)},
                "#queue_wait_ms": {"cum": _raw(3, 5)},
            }
        }
    }
    rendered = summarize_report(report, budget_ms=80)
    assert "budget=1.12x OVER" in rendered
    assert "#batch_size" in rendered and "avg=1.5" in rendered
    assert "#queue_wait_ms" in rendered and "avg=4.00ms" in rendered
    assert "forward" in rendered and "avg=70.00ms" in rendered


def test_text_report_does_not_format_recorded_values_as_seconds():
    snapshot = StatSnapshot({
        "generate/input_0/#batch_size": {
            "cum": RunningStat.from_dict(_raw(4)),
        },
        "generate/input_0/total": {
            "cum": RunningStat.from_dict(_raw(0.004)),
        },
    })
    rendered = render_local(snapshot, role="llm", windows=("cum",))
    value_line = next(line for line in rendered.splitlines() if "#batch_size" in line)
    duration_line = next(
        line for line in rendered.splitlines()
        if "generate/input_0/total" in line
    )
    assert "4.00ms" not in value_line
    assert "4.00" in value_line
    assert "4.00ms" in duration_line


def test_summary_calls_out_post_output_lifecycle_wait():
    report = {
        "parser": {
            "parse/input_0": {
                "total": {"cum": _raw(0.14)},
                "request_wrapped→iface_end": {"cum": _raw(0.13)},
                "downstream_dispatch_wait": {"cum": _raw(0.025)},
            }
        }
    }

    rendered = summarize_report(report)
    assert "Interface lifecycle spans:" in rendered
    assert "Post-output lifecycle waits (not pure user-code time):" in rendered
    assert "after request_wrapped" in rendered
    assert "lease/descendant completion wait" in rendered
