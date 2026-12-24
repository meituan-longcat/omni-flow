"""JUnit XML and Markdown summary reporting mixin for CI SuiteRunner."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET


def _xml_safe_text(value) -> str:
    from .runner import _xml_safe_text as _impl
    return _impl(value)


class SuiteReportMixin:
    """JUnit and Markdown report writers for SuiteRunner."""

    def _write_junit(self, summary: dict):
        suites = summary.get("suites", [])
        root = ET.Element("testsuite", name=self.manifest.name)
        total = failures = 0
        if summary.get("failure"):
            total += 1
            failures += 1
            case = ET.SubElement(
                root, "testcase", classname=self.manifest.name, name="harness"
            )
            failure = ET.SubElement(
                case, "failure", message=summary.get("failure_category") or "failed"
            )
            failure.text = _xml_safe_text(summary["failure"])
        for suite in suites:
            if suite.get("failure") and not suite.get("runs"):
                total += 1
                failures += 1
                case = ET.SubElement(
                    root, "testcase", classname=suite["suite_id"], name="deployment"
                )
                failure = ET.SubElement(case, "failure", message="deployment")
                failure.text = _xml_safe_text(suite["failure"])
            for run in suite.get("runs", []):
                total += 1
                case = ET.SubElement(
                    root,
                    "testcase",
                    classname=suite["suite_id"],
                    name=run["run_instance_id"],
                )
                if run["verdict"] == "failed":
                    failures += 1
                    failure = ET.SubElement(
                        case, "failure", message=run.get("failure_category") or "failed"
                    )
                    failure.text = _xml_safe_text(run.get("failure", "failed"))
            for gate_name, gate in (
                ("accuracy-regression", suite.get("accuracy_regression")),
                ("performance-regression", suite.get("performance_regression")),
            ):
                if gate is None:
                    continue
                total += 1
                case = ET.SubElement(
                    root, "testcase", classname=suite["suite_id"], name=gate_name
                )
                if gate.get("regressed"):
                    failures += 1
                    failure = ET.SubElement(case, "failure", message=gate_name)
                    failure.text = _xml_safe_text(
                        json.dumps(gate, ensure_ascii=False, sort_keys=True)
                    )
            if (
                suite.get("failure")
                and suite.get("runs")
                and not any(run.get("verdict") == "failed" for run in suite["runs"])
            ):
                # Lifecycle and suite-level gates can fail after every request
                # case passed.  Preserve that failure in JUnit as its own case.
                total += 1
                failures += 1
                case = ET.SubElement(
                    root, "testcase", classname=suite["suite_id"], name="suite-gate"
                )
                failure = ET.SubElement(case, "failure", message="suite")
                failure.text = _xml_safe_text(suite["failure"])
        root.set("tests", str(total))
        root.set("failures", str(failures))
        root.set("time", f"{summary.get('duration_ms', 0) / 1000:.6f}")
        ET.ElementTree(root).write(
            self.store.run_root / "junit.xml", encoding="utf-8", xml_declaration=True
        )

    def _write_summary_markdown(self, summary: dict) -> None:
        lines = [
            f"# Omni-Flow CI: {self.manifest.name}",
            "",
            f"- Verdict: **{summary.get('verdict', 'unknown')}**",
            f"- Run: `{summary.get('run_id')}`",
            f"- Variant / level: `{summary.get('variant')}` / `{summary.get('level')}`",
            f"- CI workflow duration: `{summary.get('duration_ms', 0):.1f} ms`",
            "- Managed Redis: `{}{}; {}`".format(
                summary.get("managed_redis", {}).get("host") or "n/a",
                (
                    f":{summary.get('managed_redis', {}).get('port')}"
                    if summary.get("managed_redis", {}).get("port")
                    else ""
                ),
                summary.get("managed_redis", {}).get("status", "not_required"),
            ),
            "- Owned shared memory: `{}; {}`".format(
                summary.get("owned_shm", {}).get("path") or "n/a",
                summary.get("owned_shm", {}).get("status", "not_required"),
            ),
            "- Generated media review: `{}` artifacts, `{}` pending; "
            "machine judges `{}` (see `manual-review.md`)".format(
                summary.get("manual_review", {}).get("artifact_count", 0),
                summary.get("manual_review", {}).get("manual_pending_count", 0),
                summary.get("manual_review", {}).get("judge_counts", {}),
            ),
            "",
        ]
        lines.extend(["Command durations include preparation and analysis. Model request latency and throughput come from the declared native measurement in each `metrics/performance.json`.", ""])
        if summary.get("failure"):
            lines.extend(["## Harness failure", "", str(summary["failure"]), ""])
        lines.extend(
            [
                "## Suites",
                "",
                "| Suite | Verdict | Runs | Failure |",
                "|---|---:|---:|---|",
            ]
        )
        for suite in summary.get("suites", []):
            failure = (
                str(suite.get("failure") or "").replace("|", "\\|").replace("\n", " ")
            )
            lines.append(
                f"| {suite['suite_id']} | {suite['verdict']} | {len(suite.get('runs', []))} | {failure} |"
            )
        lines.extend(
            [
                "",
                "## Cases",
                "",
                "| Suite | Case | Verdict | Duration (ms) |",
                "|---|---|---:|---:|",
            ]
        )
        for suite in summary.get("suites", []):
            for run in suite.get("runs", []):
                lines.append(
                    f"| {suite['suite_id']} | {run['run_instance_id']} | {run['verdict']} | "
                    f"{run.get('duration_ms', 0):.1f} |"
                )
        self.store.atomic_write_text(
            self.store.run_root / "summary.md", "\n".join(lines) + "\n"
        )

