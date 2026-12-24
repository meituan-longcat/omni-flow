"""Model computation consumes native-prepared IDs, without tokenizer IO."""
import pytest
from omni_flow.examples.personaplex.role_impl import conditioning


@pytest.mark.parametrize("ids", [[], [10, 11], [0, 2**32 - 1]])
def test_prepared_prompt_padding_is_exact_and_empty_is_authoritative(ids, monkeypatch):
    monkeypatch.setattr(conditioning, "load_sentencepiece", lambda *_: pytest.fail("request tokenizer load"))
    assert conditioning.prefill_token_ids(ids) == [3] * 6 + ids + [3] * 6


@pytest.mark.parametrize("ids", [None, "hello", [True], [-1], [2**32], ["3"]])
def test_unprepared_or_invalid_prompt_is_rejected(ids):
    with pytest.raises(ValueError, match="prepared uint32"):
        conditioning.prefill_token_ids(ids)


def test_voice_placeholder_extent_uses_prepared_ids_and_moshiko_stays_one_tick(tmp_path, monkeypatch):
    monkeypatch.setattr(conditioning, "has_voice_assets", lambda *_: True)
    monkeypatch.setattr(conditioning, "optional_voice_embeddings", lambda *_: None)
    assert conditioning.prefill_placeholder_ids(str(tmp_path), "voice", []) == [3] * 13
    assert conditioning.prefill_placeholder_ids(str(tmp_path), "voice", [10, 11]) == [3] * 15
    monkeypatch.setattr(conditioning, "has_voice_assets", lambda *_: False)
    assert conditioning.prefill_placeholder_ids(str(tmp_path), "voice", []) == [3]
