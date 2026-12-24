from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

from omni_flow.deploy.webui import server


class _FakeResponse:
    def __init__(self, status: int, body: dict):
        self.status = status
        self._body = body

    async def json(self, content_type=None):
        return self._body

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _FakeSession:
    def __init__(self, calls, response):
        self._calls = calls
        self._response = response

    def get(self, url, **kwargs):
        self._calls.append(("GET", url, kwargs))
        return self._response

    def post(self, url, **kwargs):
        self._calls.append(("POST", url, kwargs))
        return self._response

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


def test_resources_snapshot_and_convert_proxy_any_entry_url():
    calls = []
    snapshot_body = {
        "success": True,
        "schema": "resources/v1",
        "sampled_at": 100.0,
        "roles": [],
        "edges": [],
        "capabilities": {"conversion": True, "full_resource_release": True},
    }
    convert_body = {"success": True, "operation_id": "conv-abc", "full_resource_release": True}
    client = TestClient(server.app)

    with patch.object(server, "_is_proxy_target_allowed", return_value=True):
        with patch.object(
            server.native_http,
            "ClientSession",
            side_effect=[
                _FakeSession(calls, _FakeResponse(200, snapshot_body)),
                _FakeSession(calls, _FakeResponse(202, convert_body)),
            ],
        ):
            resp = client.get("/api/resources", params={"entry_url": "http://10.0.0.5:8080/"})
            assert resp.status_code == 200
            assert resp.json()["entry_url"] == "http://10.0.0.5:8080"
            assert resp.json()["data"]["capabilities"]["conversion"] is True

            conv = client.post(
                "/api/resources/convert",
                json={
                    "entry_url": "http://10.0.0.6:8080",
                    "target_counts": {"prefill": 0, "decode": 2},
                    "quiet_period_seconds": 30,
                },
            )
            assert conv.status_code == 202
            assert conv.json()["ok"] is True
            assert conv.json()["entry_url"] == "http://10.0.0.6:8080"
            assert conv.json()["data"]["operation_id"] == "conv-abc"

    assert calls[0][0:2] == ("GET", "http://10.0.0.5:8080/resources/snapshot")
    assert calls[1][0:2] == ("POST", "http://10.0.0.6:8080/resources/convert")
    assert "entry_url" not in calls[1][2]["json"]


def test_resources_proxy_unquotes_double_encoded_entry_url_and_rejects_bad_scheme():
    calls = []
    snapshot_body = {
        "success": True,
        "schema": "resources/v1",
        "sampled_at": 100.0,
        "roles": [],
        "edges": [],
        "capabilities": {"conversion": True, "full_resource_release": True},
    }
    client = TestClient(server.app)
    with patch.object(server, "_is_proxy_target_allowed", side_effect=lambda url: url.startswith("http://10.0.0.5:8080/")):
        with patch.object(
            server.native_http,
            "ClientSession",
            return_value=_FakeSession(calls, _FakeResponse(200, snapshot_body)),
        ):
            resp = client.get(
                "/api/resources?entry_url=http%253A%252F%252F10.0.0.5%253A8080"
            )
            assert resp.status_code == 200
            assert resp.json()["entry_url"] == "http://10.0.0.5:8080"

        blocked = client.get("/api/resources", params={"entry_url": "Qwen4 · Vision Chat"})
        assert blocked.status_code == 403

    assert calls[0][0:2] == ("GET", "http://10.0.0.5:8080/resources/snapshot")


def test_resources_scheduling_get_and_post_proxy():
    calls = []
    sched_body = {
        "success": True,
        "scheduling": {
            "enabled": True,
            "balance": {"strategy": "weighted", "affinity_weight": 0.7, "load_weight": 0.3},
            "cache_affinity": {"max_load_skew": 3, "max_busy_ratio": 0.85},
        },
    }
    client = TestClient(server.app)
    with patch.object(server, "_is_proxy_target_allowed", return_value=True):
        with patch.object(
            server.native_http,
            "ClientSession",
            side_effect=[
                _FakeSession(calls, _FakeResponse(200, sched_body)),
                _FakeSession(calls, _FakeResponse(200, sched_body)),
            ],
        ):
            r_get = client.get("/api/resources/scheduling", params={"entry_url": "http://10.0.0.5:8080/"})
            assert r_get.status_code == 200
            assert r_get.json()["data"]["scheduling"]["balance"]["strategy"] == "weighted"

            r_post = client.post(
                "/api/resources/scheduling",
                json={
                    "entry_url": "http://10.0.0.5:8080",
                    "scheduling": {
                        "balance": {"strategy": "load_first"},
                        "secondary_dispatch": {
                            "enabled": True,
                            "max_primary_uncached_tokens": 512,
                            "min_primary_hit_ratio": 0.7,
                            "max_primary_busy_ratio": 0.9,
                            "pin_evaluated_target": True,
                            "transfer_downstream_route_to_selected": False,
                        },
                    },
                },
            )
            assert r_post.status_code == 200
            assert r_post.json()["ok"] is True

    assert calls[0][0:2] == ("GET", "http://10.0.0.5:8080/resources/scheduling")
    assert calls[1][0:2] == ("POST", "http://10.0.0.5:8080/resources/scheduling")
    assert "entry_url" not in calls[1][2]["json"]
    assert calls[1][2]["json"]["scheduling"]["secondary_dispatch"]["max_primary_uncached_tokens"] == 512


def test_resources_scheduling_forwards_interface_overrides():
    calls = []
    sched_body = {
        "success": True,
        "scheduling": {
            "enabled": True,
            "interface_overrides": {
                "encoder.interface.encode": {"strategy": "load_only", "max_load_skew": 3},
            },
        },
    }
    client = TestClient(server.app)
    with patch.object(server, "_is_proxy_target_allowed", return_value=True):
        with patch.object(
            server.native_http,
            "ClientSession",
            return_value=_FakeSession(calls, _FakeResponse(200, sched_body)),
        ):
            resp = client.post(
                "/api/resources/scheduling",
                json={
                    "entry_url": "http://10.0.0.5:8080",
                    "scheduling": {
                        "interface_overrides": {
                            "encoder.interface.encode": {
                                "strategy": "load_only",
                                "max_load_skew": 3,
                            },
                        },
                    },
                },
            )
            assert resp.status_code == 200
            assert resp.json()["ok"] is True
    assert calls[0][0:2] == ("POST", "http://10.0.0.5:8080/resources/scheduling")
    assert calls[0][2]["json"]["scheduling"]["interface_overrides"]["encoder.interface.encode"]["strategy"] == "load_only"


def test_resources_operations_control_proxy():
    calls = []
    ctrl_body = {
        "success": True,
        "operation_id": "conv-xyz",
        "control": {"operation_id": "conv-xyz", "action": "force_teardown"},
    }
    client = TestClient(server.app)
    with patch.object(server, "_is_proxy_target_allowed", return_value=True):
        with patch.object(
            server.native_http,
            "ClientSession",
            return_value=_FakeSession(calls, _FakeResponse(200, ctrl_body)),
        ):
            resp = client.post(
                "/api/resources/operations/control",
                json={
                    "entry_url": "http://10.0.0.5:8080",
                    "operation_id": "conv-xyz",
                    "action": "force_teardown",
                },
            )
            assert resp.status_code == 200
            assert resp.json()["ok"] is True
            assert resp.json()["data"]["control"]["action"] == "force_teardown"
    assert calls[0][0:2] == ("POST", "http://10.0.0.5:8080/resources/operations")
    assert calls[0][2]["json"] == {"operation_id": "conv-xyz", "action": "force_teardown"}


def test_resources_cluster_policy_get_and_post_proxy():
    calls = []
    policy_body = {
        "success": True,
        "namespace": "default",
        "policy": {
            "mode": "ratio_auto",
            "node_evict_grace_seconds": 30,
            "reconcile_cooldown_seconds": 5,
            "groups": [],
        },
    }
    client = TestClient(server.app)
    with patch.object(server, "_is_proxy_target_allowed", return_value=True):
        with patch.object(
            server.native_http,
            "ClientSession",
            side_effect=[
                _FakeSession(calls, _FakeResponse(200, policy_body)),
                _FakeSession(calls, _FakeResponse(200, policy_body)),
            ],
        ):
            r_get = client.get("/api/resources/cluster-policy", params={"entry_url": "http://10.0.0.5:8080/"})
            assert r_get.status_code == 200
            assert r_get.json()["ok"] is True
            assert r_get.json()["data"]["policy"]["mode"] == "ratio_auto"

            r_post = client.post(
                "/api/resources/cluster-policy",
                json={
                    "entry_url": "http://10.0.0.5:8080",
                    "mode": "ratio_auto",
                    "node_evict_grace_seconds": 20,
                },
            )
            assert r_post.status_code == 200
            assert r_post.json()["ok"] is True
    assert calls[0][0:2] == ("GET", "http://10.0.0.5:8080/resources/cluster_policy")
    assert calls[1][0:2] == ("POST", "http://10.0.0.5:8080/resources/cluster_policy")
    assert "entry_url" not in calls[1][2]["json"]


def test_profiler_routes_are_registered_and_reachable():
    route_paths = {getattr(r, "path", "") for r in server.app.routes}
    assert "/api/profiler/traces" in route_paths
    assert "/api/profiler/control" in route_paths


def test_asr_file_url_blocks_reads_outside_upload_dir(tmp_path, monkeypatch):
    import asyncio
    import pytest

    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    allowed = upload_dir / "sample.wav"
    allowed.write_bytes(b"RIFF")
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret")

    monkeypatch.setattr(server, "UPLOAD_DIR", upload_dir)

    def _make_payload(url: str):
        return {
            "model": "asr-test",
            "messages": [{"role": "user", "content": [{"type": "audio_url", "audio_url": {"url": url}}]}],
        }

    with pytest.raises(ValueError, match="under WebUI uploads"):
        asyncio.run(server._request_standard_transcription("http://127.0.0.1:9/asr", _make_payload(f"file://{outside}")))
    with pytest.raises(ValueError, match="under WebUI uploads"):
        asyncio.run(
            server._request_standard_transcription(
                "http://127.0.0.1:9/asr",
                _make_payload(f"file://{upload_dir}/../secret.txt"),
            )
        )
    calls = []
    with patch.object(
        server.native_http,
        "ClientSession",
        side_effect=[_FakeSession(calls, _FakeResponse(200, {"text": "ok"}))],
    ):
        status, body = asyncio.run(
            server._request_standard_transcription("http://127.0.0.1:9/asr", _make_payload(f"file://{allowed}"))
        )
    assert status == 200
    assert body["text"] == "ok"


def test_api_interrupt_cancels_inflight_chat_stream_and_cleans_up():
    import asyncio

    started = asyncio.Event()
    closed = asyncio.Event()

    async def _slow_stream():
        started.set()
        try:
            yield b"data: chunk-1\n\n"
            await asyncio.sleep(30)
            yield b"data: should-not-arrive\n\n"
        finally:
            closed.set()

    async def _scenario():
        token = await server._register_session_cancel("sess-int-1", "client-a")
        assert token is not None
        chunks = []

        async def _consume():
            async for chunk in server._cancelable_stream(_slow_stream(), token):
                chunks.append(chunk)

        consumer = asyncio.create_task(_consume())
        await asyncio.wait_for(started.wait(), timeout=2.0)
        await asyncio.sleep(0.05)
        cancelled = await server._trigger_session_cancels("sess-int-1", "client-a")
        assert cancelled == 1
        await asyncio.wait_for(consumer, timeout=2.0)
        assert chunks == [b"data: chunk-1\n\n"]
        assert closed.is_set()
        assert server._ACTIVE_SESSION_CANCELS == {}

    asyncio.run(_scenario())


def test_timeline_default_uses_dynamic_entry_base(monkeypatch):
    monkeypatch.setattr(server, "_resolve_entry_base", lambda: "http://10.0.0.9:18181")
    client = TestClient(server.app)
    resp = client.get("/api/timeline/default")
    assert resp.status_code == 200
    assert resp.json()["url"] == "http://10.0.0.9:18181/timeline"


def test_set_entry_url_enforces_proxy_allowlist(monkeypatch):
    monkeypatch.setattr(server, "_PROXY_ALLOWED_HOSTS", ["127.0.0.1", "localhost"])
    original_url = server.catalog_backend.entry_url
    client = TestClient(server.app)
    get_resp = client.get("/api/entry", params={"entry_url": "http://169.254.169.254:80"})
    assert get_resp.status_code == 405
    resp = client.post("/api/entry", json={"entry_url": "http://169.254.169.254:80"})
    assert resp.status_code == 403
    assert server.catalog_backend.entry_url == original_url


def test_profiler_control_accepts_npu_activity(monkeypatch):
    calls = []
    client = TestClient(server.app)
    with patch.object(server, "_is_proxy_target_allowed", return_value=True):
        with patch.object(
            server.native_http,
            "ClientSession",
            side_effect=[_FakeSession(calls, _FakeResponse(200, {"success": True, "participants": []}))],
        ):
            resp = client.post(
                "/api/profiler/control",
                json={
                    "action": "start",
                    "url": "http://10.0.0.5:8181",
                    "session": "npu-test",
                    "duration_s": 5,
                    "activities": ["CPU", "NPU"],
                },
            )
            assert resp.status_code == 200
            assert resp.json()["ok"] is True
    assert calls[0][2]["json"]["activities"] == ["CPU", "NPU"]


def test_proxy_allowlist_wildcard_still_blocks_non_http_and_credentials(monkeypatch):
    monkeypatch.setattr(server, "_PROXY_ALLOWED_HOSTS", ["*"])
    assert server._is_proxy_target_allowed("http://10.0.0.5:8080/resources/snapshot") is True
    assert server._is_proxy_target_allowed("file:///etc/passwd") is False
    assert server._is_proxy_target_allowed("http://user:pass@10.0.0.5:8080/resources/snapshot") is False
    assert server._is_proxy_target_allowed("ftp://10.0.0.5/file") is False


def test_resources_proxy_blocks_entry_url_path_query_and_fragment_injection(monkeypatch):
    monkeypatch.setattr(server, "_PROXY_ALLOWED_HOSTS", ["*"])
    client = TestClient(server.app)
    for evil in (
        "http://10.0.0.5:8080/admin",
        "http://10.0.0.5:8080?redirect=1",
        "http://10.0.0.5:8080#frag",
        "http://user:pass@10.0.0.5:8080",
    ):
        resp = client.get("/api/resources", params={"entry_url": evil})
        assert resp.status_code == 403, f"expected 403 for {evil!r}, got {resp.status_code}"
        post_resp = client.post("/api/resources/convert", json={"entry_url": evil})
        assert post_resp.status_code == 403, f"expected 403 for POST {evil!r}, got {post_resp.status_code}"
