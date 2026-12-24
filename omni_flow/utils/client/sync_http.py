"""Interactive HTTP content adapter over the shared Rust transport owner.

Python prepares immutable input and renders protocol content. Rust owns sockets,
request deadlines, cancellation/drain and every event clock. The observer pipe
carries already measured records and never coordinates network progress.
"""
from __future__ import annotations

import base64
import io
import json
import os
import operator
from pathlib import Path
import subprocess
import tempfile
from urllib.parse import urlsplit, urlunsplit

from omni_flow.utils.client import batch as native_client


class NativeHTTPError(RuntimeError):
    """A drained non-success HTTP response, with bounded native diagnostics."""

    def __init__(self, row, url):
        self.row = row
        self.status = row["status"]
        metadata = row.get("protocol_metadata", {})
        self.body = base64.b64decode(metadata.get("http_error_body_base64", ""), validate=True)
        parts = urlsplit(url)
        safe_url = urlunsplit((parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path, "", ""))
        self.diagnostic = dict(status=self.status, url=safe_url,
            body=self.body.decode("utf-8", errors="replace"),
            body_truncated=metadata.get("http_error_body_truncated") == "true",
            response_body_bytes=int(metadata.get("response_body_bytes", len(self.body))),
            timing_identity=native_client.TIMING_IDENTITY)
        super().__init__(f"HTTP {self.status}: {row.get('error') or 'request failed'}")
        self.add_note("HTTP error response: " + json.dumps(self.diagnostic, ensure_ascii=False))


def _wire_event(event, framing):
    data = base64.b64decode(event["data_base64"], validate=True)
    return b"data: " + data + b"\n\n" if framing == "sse" else data


class NativeResponse(io.BytesIO):
    """Content view and immutable arrival evidence; no Python HTTP runtime."""

    def __init__(self, row, framing):
        self.row = row
        self.status = row.get("status")
        self.headers = row.get("response_headers", {})
        self.framing = framing
        self._process = None
        self._finished = False
        self._read1_pending = b""
        super().__init__(b"".join(_wire_event(event, framing) for event in row["events"]))

    @classmethod
    def launch(cls, spec, timeout):
        response = cls(dict(events=[]), spec["framing"])
        response._temporary = tempfile.TemporaryDirectory(prefix="omni-http-native-")
        response._directory = Path(response._temporary.name) / "request"
        response._log = None
        response._url = spec["url"]
        try:
            plan = native_client.prepare_batch_plan([spec], [], concurrency=1,
                warmup_concurrency=1, timeout_s=timeout, directory=response._directory)
            response._output = response._directory / "events.json"
            response._log = (response._directory / "native.log").open("wb")
            with native_client.private_plan_launch(plan,response._directory) as launch:
                response._process = subprocess.Popen([
                    native_client.executable(), "--plan", str(launch.plan_path), "--output", str(response._output),
                    "--events-stdout"], stdout=subprocess.PIPE, stderr=response._log,
                    env=launch.env,pass_fds=launch.pass_fds)
            record = response._next_record()
            if record is None or record["kind"] != "headers":
                response._finish()
                raise RuntimeError("Rust HTTP observer ended without headers")
            response.status = record["status"]
            response.headers = record["headers"]
            response.row.update(status=response.status, response_headers=response.headers,
                                start_ns=record["start_ns"], headers_ns=record["headers_ns"])
            if not 200 <= response.status < 300:
                # Failed responses never enter a success renderer. Rust owns
                # their EOF/drain and bounded plain-text diagnostic collection.
                for _ in response:
                    pass
            return response
        except BaseException:
            response._finish(interrupt=True)
            raise

    def _next_record(self):
        line = self._process.stdout.readline()
        if not line:
            self._finish()
            return None
        record = json.loads(line)
        if record.get("request_id") != "requests-0":
            raise RuntimeError("unexpected Rust HTTP observer request identity")
        return record

    def __iter__(self):
        if self._read1_pending:
            pending, self._read1_pending = self._read1_pending, b""
            yield pending
        if self._process is None:
            while line := super().readline():
                yield line
            return
        while not self._finished:
            record = self._next_record()
            if record is None:
                break
            if record["kind"] == "frame":
                event = record["event"]
                self.row["events"].append(event)
                yield _wire_event(event, self.framing)
            elif record["kind"] == "drained":
                self.row.update({key: record.get(key) for key in ("terminal_ns", "drained_ns", "error")})
                # Join the observer and validate the same raw native lifecycle
                # report after protocol content has reached physical drain.
                self._finish()
                break
            else:
                raise RuntimeError(f"unexpected Rust HTTP observer event: {record['kind']}")

    def read1(self, size=-1):
        """Return buffered bytes or at most one native arrival frame.

        A short read never waits for the rest of the response. This is only
        a view over the original Rust observer; close/EOF still join its IO.
        """
        if self.closed:
            raise ValueError("I/O operation on closed file")
        size = -1 if size is None else operator.index(size)
        if size == 0:
            return b""
        if self._process is None or self._finished:
            return super().read1(size)
        chunk = next(iter(self), b"")
        if size < 0 or len(chunk) <= size:
            return chunk
        self._read1_pending = chunk[size:]
        return chunk[:size]

    def iter_lines(self):
        """Project native byte frames into lines without owning IO or clocks."""
        pending = b""
        for chunk in self:
            pending += chunk
            while (end := pending.find(b"\n")) >= 0:
                yield pending[:end + 1]
                pending = pending[end + 1:]
        if pending:
            yield pending

    def read(self, size=-1):
        if self._process is not None and not self._finished:
            content = b"".join(self)
            super().write(content)
            super().seek(0)
        return super().read(size)

    def _finish(self, *, interrupt=False):
        if self._finished:
            return
        self._finished = True
        process = self._process
        try:
            if process is not None:
                if interrupt:
                    # Disconnect the observer before cancellation: a renderer
                    # may leave enough unread content to backpressure stdout.
                    process.stdout.close()
                    if process.poll() is None:
                        process.terminate()
                try:
                    process.wait()
                except BaseException:
                    process.stdout.close()
                    if process.poll() is None:
                        process.terminate()
                    process.wait()
                    raise
                if not interrupt:
                    if not self._output.is_file():
                        raise RuntimeError(f"Rust HTTP owner exited {process.returncode} without a report")
                    report = json.loads(self._output.read_text())
                    if report.get("timing_identity") != native_client.TIMING_IDENTITY:
                        raise RuntimeError("unexpected Rust HTTP timing contract")
                    if len(report.get("requests", [])) != 1:
                        raise RuntimeError("Rust HTTP owner completed without exactly one request record")
                    self.row = report["requests"][0]
                    if self.row.get("status") and not 200 <= self.row["status"] < 300:
                        raise NativeHTTPError(self.row, self._url)
                    if self.row.get("error"):
                        raise RuntimeError(f"HTTP {self.row.get('status')}: {self.row['error']}")
                    if process.returncode or not report["passed"]:
                        raise RuntimeError(f"Rust HTTP lifecycle failed: {report.get('errors', [])}")
        finally:
            if process is not None and process.stdout is not None:
                process.stdout.close()
            if getattr(self, "_log", None) is not None:
                self._log.close()
            if getattr(self, "_temporary", None) is not None:
                self._temporary.cleanup()

    def close(self):
        try:
            if getattr(self, "_process", None) is not None and not self._finished:
                self._finish(interrupt=True)
        finally:
            super().close()

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if self._process is not None and not self._finished:
                if exc_type is None:
                    # An early consumer return still joins the real IO fence.
                    for _ in self:
                        pass
                else:
                    self._finish(interrupt=True)
        finally:
            super().close()
        return False

    @property
    def elapsed_ms(self):
        return (self.row["drained_ns"]-self.row["start_ns"])/1e6

    @property
    def first_output_ms(self):
        for event in self.row["events"]:
            data = base64.b64decode(event["data_base64"], validate=True)
            if data == b"[DONE]":
                continue
            value = json.loads(data)
            for choice in value.get("choices") or []:
                delta = choice.get("delta") or choice.get("message") or {}
                content = delta.get("content")
                effective = isinstance(content, str) and bool(content)
                effective |= bool(delta.get("reasoning_content"))
                effective |= bool((delta.get("audio") or {}).get("data"))
                if isinstance(content, list):
                    effective |= any(
                        (part.get("type") == "text" and bool(part.get("text")))
                        or (part.get("type") in {"image_url", "video_url", "audio_url"}
                            and bool((part.get(part["type"]) or {}).get("url")))
                        or (part.get("type") == "action" and bool(part.get("action")))
                        or (part.get("type") == "omni_event" and part.get("name") == "audio"
                            and isinstance(part.get("data"), dict) and bool(part["data"].get("data")))
                        for part in content if isinstance(part, dict))
                if effective:
                    return (event["observed_ns"]-self.row["start_ns"])/1e6
        return None



def open_response(url: str, payload: dict | None = None, *, timeout: float = 3600,
                  framing: str | None = None, headers: dict | None = None,
                  method: str = "POST", output_json_pointers: tuple[str, ...] = ()) -> NativeResponse:
    """Submit one immutable request and observe live Rust response records."""
    framing = framing or ("sse" if payload and payload.get("stream") else "json")
    spec = dict(url=url, method=method,
                body=json.dumps(payload, ensure_ascii=False, allow_nan=False).encode() if payload is not None else b"",
                headers={"content-type": "application/json", **(headers or {})},
                framing=framing, terminal="[DONE]" if framing == "sse" else None,
                output_json_pointers=list(output_json_pointers))
    return NativeResponse.launch(spec, timeout)
