"""Configuration and statistics facade for the native CI FIFO owner.

Request admission, HTTP forwarding, backpressure, cancellation and transport
shutdown execute in Rust. Python only starts/joins that owner and reads JSON.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from omni_flow.utils.client.batch import executable
from omni_flow.utils.client.catalog import models_url


class CIRequestQueue:
    def __init__(self, upstream_url: str, *, concurrency: int, heartbeat_s: float = 5.0) -> None:
        if concurrency < 1:
            raise ValueError("request queue concurrency must be positive")
        if heartbeat_s <= 0:
            raise ValueError("request queue heartbeat must be positive")
        parsed = urlsplit(upstream_url)
        if parsed.scheme != "http" or not parsed.hostname:
            raise ValueError("native CI request queue requires an HTTP upstream; TLS is not configured")
        self.upstream_url = upstream_url
        self.concurrency = concurrency
        self.heartbeat_s = heartbeat_s
        self._parsed_upstream = parsed
        self._process: subprocess.Popen | None = None
        self._temporary: tempfile.TemporaryDirectory | None = None
        self._base_url: str | None = None
        self._stats = {
            "schema_version": "1.0", "runtime": "rust", "upstream_url": upstream_url,
            "concurrency": concurrency, **dict.fromkeys(("accepted", "completed", "failed",
                "cancelled", "active", "max_active", "queue_depth", "max_queue_depth"), 0),
        }

    @property
    def base_url(self) -> str:
        if self._base_url is None:
            raise RuntimeError("request queue is not started")
        return self._base_url

    @property
    def endpoint_url(self) -> str:
        path = self._parsed_upstream.path or "/v1/chat/completions"
        query = f"?{self._parsed_upstream.query}" if self._parsed_upstream.query else ""
        return f"{self.base_url}{path}{query}"

    @property
    def environment(self) -> dict[str, str]:
        return {"OMNI_CI_SERVICE_BASE_URL": self.base_url, "OMNI_CI_SERVICE_ENDPOINT": self.endpoint_url,
                "OMNI_CI_SERVICE_UPSTREAM_URL": self.upstream_url}

    def start(self) -> None:
        if self._process is not None:
            raise RuntimeError("request queue is already started")
        binary = executable()
        self._temporary = tempfile.TemporaryDirectory(prefix="omni-ci-native-queue-")
        directory = Path(self._temporary.name)
        config = directory / "config.json"
        config.write_text(json.dumps({"upstream_url": self.upstream_url,
            "catalog_url": models_url(self.upstream_url), "concurrency": self.concurrency,
            "heartbeat_s": self.heartbeat_s, "ready_file": str(directory / "ready.json"),
            "stats_file": str(directory / "stats.json")}))
        self._stderr = (directory / "stderr.log").open("wb")
        self._process = subprocess.Popen([binary, "--serve-queue", str(config), "--output",
            str(directory / "final.json")], stdout=subprocess.DEVNULL, stderr=self._stderr,
            env=dict(os.environ,OMNI_BENCHMARK_PARENT_PID=str(os.getpid())))
        try:
            deadline = time.monotonic() + 10
            while not (directory / "ready.json").exists():
                if self._process.poll() is not None or time.monotonic() >= deadline:
                    detail = (directory / "stderr.log").read_text(errors="replace")
                    raise RuntimeError(f"native CI queue failed to start: {detail}")
                time.sleep(0.005)
            ready = json.loads((directory / "ready.json").read_text())
            self._base_url = ready["base_url"]
        except BaseException:
            self.stop()
            raise

    def snapshot(self) -> dict[str, Any]:
        if self._temporary is not None:
            path = Path(self._temporary.name) / "stats.json"
            if path.exists():
                self._stats = json.loads(path.read_text())
        return dict(self._stats)

    def stop(self) -> dict[str, Any]:
        process = self._process
        if process is None:
            return self.snapshot()
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired as error:
            # Keep the process handle for a retry; never claim physical drain
            # after merely dropping the process or forcibly killing its owner.
            raise RuntimeError("native CI queue did not physically drain within 10s") from error
        self._stderr.close()
        stats = self.snapshot()
        directory = Path(self._temporary.name)
        if process.returncode != 0:
            detail = (directory / "stderr.log").read_text(errors="replace")
            raise RuntimeError(f"native CI queue exited {process.returncode}: {detail}")
        final = json.loads((directory / "final.json").read_text())
        final.pop("native_asset_preparation_ns", None)
        self._stats = final
        self._base_url = None
        self._process = None
        self._temporary.cleanup()
        self._temporary = None
        return dict(self._stats)


__all__ = ["CIRequestQueue"]
