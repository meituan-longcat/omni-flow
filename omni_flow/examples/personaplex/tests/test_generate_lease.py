"""Persona policy startup binding contract (no Python runtime generate hooks)."""
import hashlib
import json
from types import SimpleNamespace


def test_personaplex_has_only_startup_binding():
    from omni_flow.examples.personaplex.role_impl.moshi import PersonaPlexMoshiRole
    for name in ("generate", "cancel_generate", "_generate_admitted", "_assemble_generate_input",
                 "_embedding_lookup", "_finalize_pending_frame", "_decode_text_tokens"):
        assert name not in PersonaPlexMoshiRole.__dict__
    assert "_native_business_hook" in PersonaPlexMoshiRole.__dict__


def test_startup_binds_original_resources_and_history_without_embedding_rpc(monkeypatch):
    import torch
    import omni_personaplex_generate_native as native
    from omni_flow.examples.personaplex.role_impl import moshi
    from unittest.mock import Mock
    role = object.__new__(moshi.PersonaPlexMoshiRole)
    role.server_args = SimpleNamespace(model_path="checkpoint")
    role.config = {"session_hold": True}
    role.sequence_input_ids_key = "ids"
    role.sequence_hash_ids_key = "hashes"
    role.input_embs_key = "embs"
    role._engine_hidden_output_layout = (torch.bfloat16, 4)
    role._serving_binding = SimpleNamespace(request=17, epoch=3)
    resources = SimpleNamespace(export_output_service=Mock(return_value="output"))
    role.memory_manager = SimpleNamespace(_resources=resources, _native_client="client")
    monkeypatch.setattr(
        moshi,
        "load_sentencepiece",
        lambda _: SimpleNamespace(
            get_piece_size=lambda: 2,
            id_to_piece=lambda i: "<0xE5>" if i else "▁x",
            is_byte=lambda i: bool(i),
            serialized_model_proto=lambda: b"actual-startup-model",
        ),
    )
    monkeypatch.setattr(moshi, "has_voice_assets", lambda _: True)
    monkeypatch.setattr(moshi, "voice_row_counts", lambda _: {"NATF2.pt": 5})
    captured = []
    monkeypatch.setattr(native, "business_service", lambda *args: captured.append(args) or "business")
    assert role._native_business_hook() == "business"
    config = json.loads(captured[0][0])
    assert config["embedding_dtype"] == "bf16"
    assert config["pieces"] == [[32, 120], [229]]
    assert config["voice_conditioning"] is True
    assert config["voice_lengths"] == {"NATF2.pt": 5}
    assert config["tokenizer_sha256"] == hashlib.sha256(b"actual-startup-model").hexdigest()
    assert captured[0][1:] == ("output", None, b"actual-startup-model")
