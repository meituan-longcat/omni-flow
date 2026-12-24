import re
import shutil
import subprocess
from pathlib import Path

import yaml

from omni_flow.deploy.webui.catalog.entry_backend import EntryCatalogBackend
from omni_flow.deploy.webui.catalog.types import ServiceDefinition
from omni_flow.deploy.webui.server import _is_graph_service, _is_vla_service


def test_qwen3_vl_catalog_selects_openai_chat() -> None:
    service = ServiceDefinition(
        service_id="qwen3-vl-local",
        base_url="http://127.0.0.1:8181",
        source="http://127.0.0.1:8181/webui/config",
        extra={"_entry_managed": True, "_entry_api": "openai_chat"},
    )
    assert _is_graph_service(service)

    repo_root = Path(__file__).resolve().parents[3]
    path = repo_root / "omni_flow/examples/qwen3_vl/webui/model.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["_entry"] = {"api": "openai_chat"}
    backend = EntryCatalogBackend(backend_url="http://127.0.0.1:8181")
    snapshot, fingerprint = backend._snapshot_from_payload(
        payload, "http://127.0.0.1:8181/webui/config"
    )

    assert fingerprint
    assert [model.model_id for model in snapshot.models] == ["qwen3-vl"]
    assert snapshot.models[0].capabilities == {
        "input_modalities": ["text", "image", "video"],
        "output_modalities": ["text"],
        "streaming": True,
        "interrupt": True,
        "multi_turn": True,
    }
    assert all(_is_graph_service(item) for item in snapshot.services.values())


def test_all_vla_webui_manifests_select_openai_chat() -> None:
    examples = Path(__file__).resolve().parents[2] / "examples"
    paths = [
        examples / "smolvla" / "webui" / "model.yaml",
        examples / "openvla" / "webui" / "model.yaml",
        examples / "openvla" / "webui" / "model_oft.yaml",
    ]
    backend = EntryCatalogBackend(backend_url="http://127.0.0.1:8181")
    for path in paths:
        payload = yaml.safe_load(path.read_text())
        payload["_entry"] = {"api": "openai_chat"}
        snapshot, _ = backend._snapshot_from_payload(payload, str(path))
        service = next(iter(snapshot.services.values()))
        assert _is_vla_service(service)
        assert snapshot.models[0].extra["vla"]["state_dim"] > 0


def test_webui_edit_chaining_contract_and_javascript_syntax() -> None:
    path = Path(__file__).with_name("static") / "app.js"
    source = path.read_text(encoding="utf-8")
    for contract in (
        "function latestEditArtifact()",
        'model.taskId !== "editing"',
        "conversation.model !== model.id",
        "conversation.sessionId !== state.sessionId",
        "state.attachments.some",
        "attachmentCounts(forSend)",
        "const chained = latestEditArtifact()",
        "omni_artifact_id: chained.artifactId",
        "artifactId: String(part.omni_artifact_id",
    ):
        assert contract in source
    node = shutil.which("node")
    if node is not None:
        subprocess.run([node, "--check", str(path)], check=True)


def test_webui_static_dom_references_are_declared_once() -> None:
    static = Path(__file__).with_name("static")
    html = (static / "index.html").read_text(encoding="utf-8")
    script = (static / "app.js").read_text(encoding="utf-8")
    referenced_ids = set(re.findall(r'\$\("([^"]+)"\)', script))
    declared_ids = re.findall(r'id="([^"]+)"', html)
    assert referenced_ids <= set(declared_ids)
    assert len(declared_ids) == len(set(declared_ids))
