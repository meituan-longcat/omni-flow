from __future__ import annotations

import json

from fastapi.testclient import TestClient

from omni_flow.deploy.webui import server


def _write_trace(path, *, trace_id: str, role: str, pid: int, dropped: int = 0) -> None:
    path.write_text(json.dumps({
        "traceEvents": [
            {
                "name": f"omni_flow/{role}.py:10::run",
                "cat": f"python,{role}",
                "ph": "X", "ts": 1000 + pid, "dur": 25,
                "pid": pid, "tid": 1,
                "args": {"role": role, "trace_id": trace_id, "function": "run"},
            },
            {
                "name": "process_name", "ph": "M", "pid": pid, "tid": 0,
                "args": {"name": f"omni-flow-{role}"},
            },
            {
                "name": "trace_metadata", "ph": "M", "pid": pid, "tid": 0,
                "args": {"trace_id": trace_id, "role": role, "dropped_events": dropped},
            },
        ],
        "displayTimeUnit": "ms",
    }), encoding="utf-8")


def test_function_trace_list_merge_and_download(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "FUNCTION_TRACE_DIR", tmp_path.resolve())
    _write_trace(tmp_path / "trace.one.entry.101.json", trace_id="trace.one", role="entry", pid=101)
    _write_trace(tmp_path / "trace.one.llm.202.json", trace_id="trace.one", role="llm", pid=202, dropped=3)
    (tmp_path / "broken.json").write_text("not json", encoding="utf-8")

    client = TestClient(server.app)
    listing = client.get("/api/function-traces")
    assert listing.status_code == 200
    body = listing.json()
    assert body["ok"] is True
    assert body["invalid_files"] == 1
    assert len(body["traces"]) == 1
    summary = body["traces"][0]
    assert summary["trace_id"] == "trace.one"
    assert summary["roles"] == ["entry", "llm"]
    assert summary["processes"] == 2
    assert summary["files"] == 2
    assert summary["event_count"] == 6
    assert summary["dropped_events"] == 3

    merged = client.get("/api/function-traces/trace.one")
    assert merged.status_code == 200
    assert merged.headers["x-omni-trace-sources"] == "2"
    events = merged.json()["traceEvents"]
    assert len(events) == 6
    assert {event.get("pid") for event in events} == {101, 202}

    download = client.get("/api/function-traces/trace.one?download=true")
    assert download.status_code == 200
    assert download.headers["content-disposition"] == 'attachment; filename="trace.one.merged.json"'


def test_function_trace_api_rejects_invalid_or_missing_id(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "FUNCTION_TRACE_DIR", tmp_path.resolve())
    client = TestClient(server.app)

    invalid = client.get("/api/function-traces/bad%20trace")
    assert invalid.status_code == 400
    assert invalid.json()["ok"] is False

    missing = client.get("/api/function-traces/missing")
    assert missing.status_code == 404


def test_function_trace_list_does_not_follow_symlink_outside_root(tmp_path, monkeypatch):
    trace_dir = tmp_path / "traces"
    trace_dir.mkdir()
    outside = tmp_path / "outside.json"
    _write_trace(outside, trace_id="outside", role="entry", pid=1)
    (trace_dir / "outside.entry.1.json").symlink_to(outside)
    monkeypatch.setattr(server, "FUNCTION_TRACE_DIR", trace_dir.resolve())

    response = TestClient(server.app).get("/api/function-traces")
    assert response.status_code == 200
    assert response.json()["traces"] == []


def test_function_trace_capture_target_uses_connect_base_and_fixed_path():
    assert server._function_trace_capture_target("http://10.0.0.8:8181") == (
        "http://10.0.0.8:8181/function-trace/capture"
    )
    assert server._function_trace_capture_target(
        "http://10.0.0.8:8181/function-trace/capture"
    ) == "http://10.0.0.8:8181/function-trace/capture"
