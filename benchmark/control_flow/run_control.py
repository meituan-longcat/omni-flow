"""Graceful benchmark stopping and validation of completed run artifacts."""

from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
import signal
import subprocess


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


class StopAfterCurrentRun:
    """Keep the controller alive until its current child has fully finished."""

    def __init__(self, stop_file: str | Path):
        self.stop_file = Path(stop_file)
        self._requested = False
        self._handlers = {}

    @property
    def requested(self) -> bool:
        return self._requested or self.stop_file.exists()

    def _signal(self, signum, _frame) -> None:
        first = not self._requested
        self._requested = True
        try:
            self.stop_file.parent.mkdir(parents=True, exist_ok=True)
            self.stop_file.touch()
        except OSError as exc:
            print(f"Could not save stop request: {exc}; waiting for current run.", flush=True)
        if first:
            print(f"Received {signal.Signals(signum).name}; finishing the current run "
                  "and cleanup before stopping.", flush=True)

    def __enter__(self):
        for signum in (signal.SIGINT, signal.SIGTERM):
            self._handlers[signum] = signal.signal(signum, self._signal)
        return self

    def __exit__(self, *_exc):
        for signum, handler in self._handlers.items():
            signal.signal(signum, handler)


def run_logged(command, log_path: Path, *, cwd=None, stop=None) -> int:
    """Isolate the child from terminal group signals; wait through cleanup."""
    context = nullcontext(stop) if stop is not None else StopAfterCurrentRun(
        log_path.with_suffix(".stop")
    )
    with context, log_path.open("w") as log:
        with subprocess.Popen(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                              start_new_session=True) as process:
            return process.wait()


class IncompleteRunError(RuntimeError):
    def __init__(self, output: Path, *, missing=(), reason=None):
        self.details = {"output": str(output), "missing": list(missing), "reason": reason}
        detail = f"missing {', '.join(missing)}" if missing else reason
        super().__init__(f"Incomplete benchmark run {output}: {detail}")


def load_completed_run(output: Path) -> dict:
    """Reject incomplete measurements before aggregation, with a useful reason."""
    required = ("run-result.json", "requests.jsonl", "batches.json", "summary.json",
                "services-before.json", "services-after.json", "cleanup.json")
    missing = [name for name in required if not (output / name).is_file()]
    try:
        result = json.loads((output / "run-result.json").read_text()) if (
            output / "run-result.json"
        ).is_file() else None
    except (OSError, ValueError) as exc:
        raise IncompleteRunError(output, reason=f"invalid run-result.json: {exc}") from exc
    if missing:
        raise IncompleteRunError(output, missing=missing,
                                 reason=result.get("error") if isinstance(result, dict) else None)
    if not isinstance(result, dict) or not all(result.get(key) is True for key in (
        "success", "timed_complete", "drain_complete", "cleanup_complete"
    )):
        reason = result.get("error") if isinstance(result, dict) else None
        raise IncompleteRunError(output, reason=reason or "run or cleanup did not complete")
    try:
        batches = json.loads((output / "batches.json").read_text())
        summary = json.loads((output / "summary.json").read_text())
        rows = [json.loads(line) for line in (output / "requests.jsonl").read_text().splitlines()]
        if not batches or not summary or not rows:
            raise ValueError("no completed measurements")
        if any(row.get("error") for row in rows) or any(batch.get("errors") for batch in batches):
            raise ValueError("requests failed")
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise IncompleteRunError(output, reason=f"invalid measurement artifacts: {exc}") from exc
    return {"result": result, "batches": batches, "summary": summary, "rows": rows}
