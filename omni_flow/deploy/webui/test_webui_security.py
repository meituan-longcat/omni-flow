"""Security & developer-ergonomics regression tests for WebUI SSRF/Entry hardening."""
from __future__ import annotations

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from urllib.parse import urlsplit

from fastapi.testclient import TestClient
import pytest

from omni_flow.deploy.webui import server
from omni_flow.deploy.webui.catalog.entry_backend import EntryCatalogBackend
from omni_flow.deploy.webui.catalog.probe import ServiceStatusProbe
from omni_flow.deploy.webui.catalog.types import ModelDefinition, ServiceDefinition
from omni_flow.deploy.webui.security import (
    canonicalize_host,
    is_target_allowed,
    resolve_fixed_path_target,
    validate_origin_url,
)


@pytest.fixture
def internal_http_server():
    """Real loopback HTTP server simulating an internal-only service with secrets."""
    hits = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def _reply(self, status: int, body: bytes, mime: str = "application/json", headers=None):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def do_GET(self):
            path = urlsplit(self.path).path
            hits.append(("GET", self.path))
            if path == "/secret.json":
                self._reply(
                    200,
                    json.dumps(
                        {
                            "AccessKeyId": "ASIAINTERNALONLYDEMO",
                            "SecretAccessKey": "internal-only-sentinel-secret-3a2e00b6",
                        }
                    ).encode(),
                )
                return
            if path == "/webui/config":
                self._reply(
                    404,
                    b"<html><body>internal admin console - TOP_SECRET_BANNER</body></html>",
                    mime="text/html",
                )
                return
            if path == "/health":
                self._reply(
                    500,
                    b"INTERNAL_HEALTH_SECRET_TOKEN=xyz",
                    mime="text/plain",
                )
                return
            if path == "/timeline":
                self._reply(
                    404,
                    b"<html>INTERNAL_RAW_HTML_SECRET</html>",
                    mime="text/html",
                )
                return
            if path == "/redirect-evil":
                self._reply(
                    302,
                    b"",
                    headers={"Location": "http://169.254.169.254/latest/meta-data/"},
                )
                return
            self._reply(404, b"not found", mime="text/plain")

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            hits.append(("POST", self.path))
            self._reply(404, b"<html>INTERNAL_POST_SECRET</html>", mime="text/html")

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}", httpd.server_port, hits
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(5)


def test_poc_chain_blocked_end_to_end(monkeypatch, internal_http_server):
    """Reproduce the reported SSRF chain: /api/entry repoint + /api/timeline read + /webui/config echo."""
    internal_url, internal_port, hits = internal_http_server
    # Simulate startup allowlist pinned to entry-stub:8181 and loopback (excluding internal-svc).
    monkeypatch.setattr(
        server,
        "_PROXY_ALLOWED_HOSTS",
        ["127.0.0.1", "localhost", "::1", "entry-stub"],
    )
    monkeypatch.setattr(server, "_ENTRY_ALLOWED_HOSTS", None)
    monkeypatch.setattr(server, "_ALLOW_ENTRY_SWITCH", True)
    monkeypatch.setattr(server, "_AUTH_TOKEN", "")
    backend = EntryCatalogBackend(backend_url="http://entry-stub:8181")
    monkeypatch.setattr(server, "catalog_backend", backend)
    client = TestClient(server.app)

    # Step 1: initial /api/timeline against internal-svc is blocked.
    resp = client.get("/api/timeline", params={"url": "http://internal-svc:8182/secret.json"})
    assert resp.status_code == 403

    # Step 2: GET/POST/PUT /api/entry cannot repoint to disallowed host.
    assert client.get("/api/entry", params={"entry_url": "http://internal-svc:8182"}).status_code == 405
    assert client.post("/api/entry", json={"entry_url": "http://internal-svc:8182"}).status_code == 403
    assert client.put("/api/entry", json={"entry_url": "http://internal-svc:8182"}).status_code == 403
    assert backend.entry_url == "http://entry-stub:8181"

    # Step 3: Even against an allowlisted host (127.0.0.1), arbitrary paths like /secret.json are blocked!
    secret_resp = client.get("/api/timeline", params={"url": f"{internal_url}/secret.json"})
    assert secret_resp.status_code == 403
    assert hits == []

    # Step 4: Even when /api/entry targets an allowed host whose /webui/config returns 404 HTML,
    # the response body is NOT echoed in catalog.issues[].message.
    repoint = client.post("/api/entry", json={"entry_url": internal_url})
    assert repoint.status_code == 200
    issues = repoint.json()["catalog"]["issues"]
    assert issues
    for issue in issues:
        assert "TOP_SECRET_BANNER" not in issue["message"]
        assert "internal admin console" not in issue["message"]
        assert "http 404" in issue["message"]

    # Step 5: Fixed-path /api/timeline hitting a non-JSON 404 endpoint does NOT echo raw HTML body.
    tl_resp = client.get("/api/timeline", params={"url": f"{internal_url}/timeline"})
    assert tl_resp.status_code == 200
    tl_json = tl_resp.json()
    assert tl_json["ok"] is False
    assert "raw" not in tl_json["data"]
    assert "INTERNAL_RAW_HTML_SECRET" not in json.dumps(tl_json)

    # Step 6: /api/timeline/request and /api/timeline/profile also block arbitrary paths and raw echoes.
    assert (
        client.get("/api/timeline/request", params={"url": f"{internal_url}/secret.json"}).status_code
        == 403
    )
    assert (
        client.post(
            "/api/timeline/profile",
            json={"action": "start", "url": f"{internal_url}/secret.json"},
        ).status_code
        == 403
    )
    prof_resp = client.post(
        "/api/timeline/profile",
        json={"action": "start", "url": f"{internal_url}/timeline"},
    )
    assert prof_resp.status_code == 200
    assert "raw" not in prof_resp.json()["data"]
    assert "INTERNAL_POST_SECRET" not in json.dumps(prof_resp.json())
    assert all(path != "/secret.json" for _, path in hits)


def test_trust_anchor_is_immutable_even_if_runtime_entry_url_changes(monkeypatch):
    """Runtime catalog_backend.entry_url must never widen _is_proxy_target_allowed."""
    monkeypatch.setattr(server, "_PROXY_ALLOWED_HOSTS", ["127.0.0.1", "localhost"])
    backend = EntryCatalogBackend(backend_url="http://127.0.0.1:8181")
    backend._entry_url = "http://internal-svc:8182"
    monkeypatch.setattr(server, "catalog_backend", backend)

    assert server._is_proxy_target_allowed("http://internal-svc:8182/timeline") is False
    assert server._is_proxy_target_allowed("http://internal-svc:8182/resources/snapshot") is False
    assert server._is_proxy_target_allowed("http://127.0.0.1:8181/timeline") is True


def test_probe_and_entry_status_never_echo_upstream_error_body(internal_http_server):
    internal_url, _, _ = internal_http_server

    async def scenario():
        backend = EntryCatalogBackend(backend_url=internal_url)
        status = await backend.get_status(refresh_probe=True, force_reload=True)
        serialized = json.dumps(status)
        assert "TOP_SECRET_BANNER" not in serialized
        assert "INTERNAL_HEALTH_SECRET_TOKEN" not in serialized

        service = ServiceDefinition("entry", internal_url, "test")
        probe_rows = await ServiceStatusProbe(timeout_seconds=2.0).probe_services(
            {"entry": service}, {"entry": {"demo"}}
        )
        probe_json = json.dumps(probe_rows)
        assert "INTERNAL_HEALTH_SECRET_TOKEN" not in probe_json
        assert probe_rows["entry"]["health"]["error"] == "http 500"

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "bad_target",
    [
        "http://[::ffff:169.254.169.254]:80/latest/meta-data/",
        "http://169.254.169.254/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://[fe80::1]:8181/timeline",
        "http://[fd00:ec2::254]/latest/meta-data/",
        "http://0177.0.0.1:8181/timeline",
        "http://2130706433:8181/timeline",
        "http://127.1:8181/timeline",
        "http://0x7f000001:8181/timeline",
        "http://@127.0.0.1:8181/timeline",
        "http://user:pass@127.0.0.1:8181/timeline",
        "http://127.0.0.1:99999/timeline",
        "file:///etc/passwd",
        "gopher://127.0.0.1:6379/_INFO",
    ],
)
def test_wildcard_and_parser_differential_bypasses_blocked(bad_target):
    assert is_target_allowed(bad_target, ["*"]) is False
    assert is_target_allowed(bad_target, ["127.0.0.1", "localhost", "::1"]) is False


def test_dev_friendly_allowlist_patterns_cidr_hostport_and_suffix():
    rules = [
        "127.0.0.1:8181",
        "[::1]:8181",
        "10.20.0.0/16",
        "*.gpu.internal",
        "entry-stub:8181",
    ]
    assert is_target_allowed("http://127.0.0.1:8181/timeline", rules) is True
    assert is_target_allowed("http://127.0.0.1:8265/timeline", rules) is False
    assert is_target_allowed("http://[::1]:8181/timeline", rules) is True
    assert is_target_allowed("http://[::1]:9000/timeline", rules) is False
    assert is_target_allowed("http://10.20.5.12:8181/resources/snapshot", rules) is True
    assert is_target_allowed("http://10.21.5.12:8181/resources/snapshot", rules) is False
    assert is_target_allowed("http://node1.gpu.internal:8181/timeline", rules) is True
    assert is_target_allowed("http://evilgpu.internal:8181/timeline", rules) is False
    assert is_target_allowed("http://entry-stub:8181/timeline", rules) is True
    assert is_target_allowed("http://entry-stub:8182/timeline", rules) is False
    # CIDR 0.0.0.0/0 still blocks link-local cloud metadata.
    assert is_target_allowed("http://169.254.169.254/latest/meta-data/", ["0.0.0.0/0"]) is False
    # IPv4-mapped IPv6 unwraps to canonical IPv4.
    assert canonicalize_host("::ffff:127.0.0.1") == "127.0.0.1"
    assert is_target_allowed("http://[::ffff:127.0.0.1]:8181/timeline", ["127.0.0.1:8181"]) is True


def test_validate_origin_and_fixed_path_target_constraints():
    assert validate_origin_url("8182", allow_port_shorthand=True) == "http://127.0.0.1:8182"
    assert validate_origin_url(":8182", allow_port_shorthand=True) == "http://127.0.0.1:8182"
    assert validate_origin_url("http://[::1]:8182/", allow_port_shorthand=True) == "http://[::1]:8182"
    for bad in ("2130706433", "99999", "http://127.1:8181", "http://@127.0.0.1:8181", "http://127.0.0.1:8181/admin"):
        with pytest.raises(ValueError):
            validate_origin_url(bad, allow_port_shorthand=True)

    assert (
        resolve_fixed_path_target(
            "http://127.0.0.1:8181/timeline",
            entry_base="http://127.0.0.1:8181",
            endpoint_path="/timeline/request",
            accepted_paths=("/", "/timeline", "/timeline/request"),
        )
        == "http://127.0.0.1:8181/timeline/request"
    )
    for evil in (
        "http://127.0.0.1:8181/secret.json",
        "http://127.0.0.1:8181/timeline/../secret.json",
        "http://127.0.0.1:8181/timeline?foo=bar",
        "http://127.0.0.1:8181/timeline#frag",
        "/secret.json",
        "//evil.com/timeline",
    ):
        with pytest.raises(ValueError):
            resolve_fixed_path_target(
                evil,
                entry_base="http://127.0.0.1:8181",
                endpoint_path="/timeline",
                accepted_paths=("/", "/timeline"),
            )


def test_entry_switch_disable_and_narrow_entry_allowlist(monkeypatch):
    class FakeBackend:
        def __init__(self, url: str):
            self.entry_url = url

        async def set_entry_url(self, value: str):
            self.entry_url = value
            return value

        async def get_catalog(self, force_reload=False):
            return {"models": [{"id": "demo"}], "entry_url": self.entry_url}

    monkeypatch.setattr(server, "_PROXY_ALLOWED_HOSTS", ["127.0.0.1", "localhost", "10.20.0.0/16"])
    monkeypatch.setattr(server, "_ENTRY_ALLOWED_HOSTS", ["127.0.0.1:8181", "10.20.1.5:8181"])
    monkeypatch.setattr(server, "_ALLOW_ENTRY_SWITCH", True)
    monkeypatch.setattr(server, "_AUTH_TOKEN", "")
    backend = FakeBackend("http://127.0.0.1:8181")
    monkeypatch.setattr(server, "catalog_backend", backend)
    client = TestClient(server.app)

    # Narrow OMNI_WEBUI_ENTRY_ALLOWED_HOSTS blocks ports/IPs even if proxy allowlist allows them.
    assert client.post("/api/entry", json={"entry_url": "http://127.0.0.1:8265"}).status_code == 403
    assert client.post("/api/entry", json={"entry_url": "http://10.20.1.6:8181"}).status_code == 403
    assert client.post("/api/entry", json={"entry_url": "http://10.20.1.5:8181"}).status_code == 200
    assert backend.entry_url == "http://10.20.1.5:8181"

    # OMNI_WEBUI_ALLOW_ENTRY_SWITCH=0 blocks switching to a new URL, while idempotent reconnect works.
    monkeypatch.setattr(server, "_ALLOW_ENTRY_SWITCH", False)
    info = client.get("/api/entry").json()
    assert info["allow_entry_switch"] is False
    assert client.post("/api/entry", json={"entry_url": "http://127.0.0.1:8181"}).status_code == 403
    assert client.post("/api/entry", json={"entry_url": "http://10.20.1.5:8181"}).status_code == 200


def test_optional_auth_token_and_cross_site_csrf_guard(monkeypatch):
    class FakeBackend:
        entry_url = "http://127.0.0.1:8181"

        async def set_entry_url(self, value: str):
            self.entry_url = value
            return value

        async def get_catalog(self, force_reload=False):
            return {"models": [{"id": "demo"}], "entry_url": self.entry_url}

    monkeypatch.setattr(server, "_PROXY_ALLOWED_HOSTS", ["127.0.0.1", "localhost"])
    monkeypatch.setattr(server, "_ENTRY_ALLOWED_HOSTS", None)
    monkeypatch.setattr(server, "_ALLOW_ENTRY_SWITCH", True)
    monkeypatch.setattr(server, "catalog_backend", FakeBackend())
    monkeypatch.setattr(server, "_AUTH_TOKEN", "s3cr3t-dev-token")
    client = TestClient(server.app)

    # Read-only readiness probe stays accessible without token and advertises auth_required.
    probe = client.get("/api/entry")
    assert probe.status_code == 200
    assert probe.json()["auth_required"] is True
    health_unauth = client.get("/api/health")
    assert health_unauth.status_code == 200
    assert health_unauth.json() == {"ok": True, "auth_required": True}
    assert is_target_allowed("http://127.0.0.1:8181/timeline", ["127.0.0.1:notaport"]) is False

    # Protected endpoints require Bearer or X-Omni-WebUI-Token.
    assert client.post("/api/entry", json={"entry_url": "http://127.0.0.1:8182"}).status_code == 401
    assert client.get("/api/timeline").status_code == 401
    assert (
        client.post(
            "/api/entry",
            json={"entry_url": "http://127.0.0.1:8182"},
            headers={"Authorization": "Bearer wrong-token"},
        ).status_code
        == 401
    )
    ok = client.post(
        "/api/entry",
        json={"entry_url": "http://127.0.0.1:8182"},
        headers={"X-Omni-WebUI-Token": "s3cr3t-dev-token"},
    )
    assert ok.status_code == 200
    ok_bearer = client.post(
        "/api/entry",
        json={"entry_url": "http://127.0.0.1:8183"},
        headers={"Authorization": "Bearer s3cr3t-dev-token"},
    )
    assert ok_bearer.status_code == 200

    # Cross-site browser CSRF is blocked even without token.
    monkeypatch.setattr(server, "_AUTH_TOKEN", "")
    csrf = client.post(
        "/api/entry",
        json={"entry_url": "http://127.0.0.1:8184"},
        headers={"Sec-Fetch-Site": "cross-site"},
    )
    assert csrf.status_code == 403


def test_audio_url_redirect_to_disallowed_host_is_blocked(monkeypatch, internal_http_server):
    internal_url, _, _ = internal_http_server
    monkeypatch.setattr(server, "_PROXY_ALLOWED_HOSTS", ["127.0.0.1", "localhost"])
    payload = {
        "model": "asr-test",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "audio_url", "audio_url": {"url": f"{internal_url}/redirect-evil"}}
                ],
            }
        ],
    }
    with pytest.raises(ValueError, match="blocked by proxy allowlist"):
        asyncio.run(server._request_standard_transcription(f"{internal_url}/asr", payload))


def test_realtime_websocket_enforces_optional_auth_token(monkeypatch):
    class FakeWebSocket:
        def __init__(self, *, headers=None, query_params=None):
            self.headers = headers or {}
            self.query_params = query_params or {}
            self.sent = []
            self.closed = None

        async def accept(self):
            pass

        async def send_json(self, payload):
            self.sent.append(payload)

        async def close(self, code=1000, reason=""):
            self.closed = (code, reason)

    monkeypatch.setattr(server, "_AUTH_TOKEN", "ws-secret-token")

    unauth = FakeWebSocket(query_params={"model": "demo"})
    asyncio.run(server.api_realtime(unauth))
    assert unauth.closed == (1008, "authentication required")
    assert unauth.sent[-1]["fatal"] is True

    # With valid token via header (mixed case) or query param, auth passes and proceeds to parameter checks.
    authed_header = FakeWebSocket(headers={"Authorization": "Bearer ws-secret-token"}, query_params={})
    asyncio.run(server.api_realtime(authed_header))
    assert authed_header.closed == (1008, "model is required")

    authed_query = FakeWebSocket(query_params={"token": "ws-secret-token"})
    asyncio.run(server.api_realtime(authed_query))
    assert authed_query.closed == (1008, "model is required")
