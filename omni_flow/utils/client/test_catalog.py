import asyncio
import json
from pathlib import Path

import pytest

from omni_flow.utils.client.catalog import first_model_id, models_url


@pytest.mark.parametrize("suffix", [
    "", "/", "/v1", "/v1/", "/v1/models", "/v1/chat/completions",
    "/v1/audio/transcriptions?ignored=1#fragment",
])
@pytest.mark.parametrize("prefix", ["", "/proxy/service"])
def test_models_url_preserves_mount(prefix, suffix):
    assert models_url("http://localhost:8181" + prefix + suffix) == (
        "http://localhost:8181" + prefix + "/v1/models"
    )


@pytest.mark.parametrize("payload", [
    None, [], {}, {"data": []}, {"data": {}}, {"data": [None]},
    {"data": [{"id": ""}]}, {"data": [{"id": 4}]},
    {"data": [{"id": "  "}]}, {"data": [{"id": "valid"}, {}]},
])
def test_invalid_catalog_is_explicit(payload):
    with pytest.raises(ValueError):
        first_model_id(payload)


def test_declared_order_and_id_are_preserved():
    assert first_model_id({"data": [{"id": "first"}, {"id": "second"}]}) == "first"


def test_entry_without_metadata_is_unavailable():
    from omni_flow.compute_flow.entry import EntryImpl
    entry = EntryImpl.__new__(EntryImpl)
    entry.webui_config = {}
    response = asyncio.run(entry._handle_models_request(None))
    assert response.status == 503
    assert json.loads(response.text)["error"]["code"] == "model_catalog_unavailable"


def test_explicit_entry_ids_work_without_webui():
    from omni_flow.compute_flow.entry import EntryImpl
    entry = EntryImpl.__new__(EntryImpl)
    entry.webui_config = {}
    entry.MODEL_IDS = ("declared-model",)
    response = asyncio.run(entry._handle_models_request(None))
    assert response.status == 200
    assert first_model_id(json.loads(response.text)) == "declared-model"


@pytest.mark.parametrize("example", ["minimax_h3_pipeline", "bagel_pipeline", "qwen3_vl"])
def test_declared_example_catalog_is_available(example):
    from omni_flow.compute_flow.entry import EntryImpl
    entry = EntryImpl.__new__(EntryImpl)
    entry.WEBUI_CONFIG_PATH = str(
        Path(__file__).resolve().parents[2] / "examples" / example / "webui/model.yaml"
    )
    entry.webui_config = entry._load_webui_config()
    response = asyncio.run(entry._handle_models_request(None))
    assert response.status == 200
    assert first_model_id(json.loads(response.text)) == entry.webui_config["models"][0]["id"]


def test_clients_discover_through_prefixed_queue():
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from omni_flow.ci.request_queue import CIRequestQueue
    from omni_flow.utils.client.openai import discover_model
    from omni_flow.utils.client.batch import discover_model as discover_served_model

    observed = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            observed.append(self.path)
            body = b'{"object":"list","data":[{"id":"fixture"}]}'
            self.send_response(200 if self.path == "/proxy/v1/models" else 404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    queue = CIRequestQueue(
        f"http://127.0.0.1:{server.server_port}/proxy/v1/chat/completions",
        concurrency=1,
    )
    queue.start()
    try:
        endpoint = queue.base_url + "/proxy/v1/chat/completions"
        assert discover_model(endpoint) == "fixture"
        assert discover_served_model(endpoint) == "fixture"
        assert observed == ["/proxy/v1/models"] * 2
        assert queue.snapshot()["accepted"] == 0
    finally:
        queue.stop()
        server.shutdown()
        server.server_close()
        thread.join()
