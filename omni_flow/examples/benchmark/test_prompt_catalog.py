from __future__ import annotations

from pathlib import Path

import pytest

from omni_flow.examples.benchmark.prompt_catalog import (
    select_prompt,
    select_reference,
    write_prompt_record,
    write_reference_record,
)


def test_select_prompt_uses_stress_request_id(monkeypatch, tmp_path: Path) -> None:
    catalog = tmp_path / "prompts.txt"
    catalog.write_text("zero\none\ntwo\n", encoding="utf-8")
    monkeypatch.setenv("OMNI_STRESS_REQUEST_ID", "1")
    assert select_prompt(catalog) == "one"


@pytest.mark.parametrize("contents", ["", "zero\n\ntwo\n", "same\nsame\n"])
def test_select_prompt_rejects_ambiguous_catalogs(
    monkeypatch, tmp_path: Path, contents: str
) -> None:
    catalog = tmp_path / "prompts.txt"
    catalog.write_text(contents, encoding="utf-8")
    monkeypatch.setenv("OMNI_STRESS_REQUEST_ID", "0")
    with pytest.raises(ValueError):
        select_prompt(catalog)


def test_select_prompt_rejects_out_of_range_request(monkeypatch, tmp_path: Path) -> None:
    catalog = tmp_path / "prompts.txt"
    catalog.write_text("zero\n", encoding="utf-8")
    monkeypatch.setenv("OMNI_STRESS_REQUEST_ID", "1")
    with pytest.raises(ValueError, match="has 1 entries"):
        select_prompt(catalog)


def test_select_reference_allows_equal_transcripts(tmp_path: Path) -> None:
    catalog = tmp_path / "references.txt"
    catalog.write_text("same transcript\nsame transcript\n", encoding="utf-8")
    assert select_reference(catalog, request_id="1") == "same transcript"


def test_write_prompt_record_is_adjacent_to_media(tmp_path: Path) -> None:
    record = write_prompt_record(tmp_path / "request-000001" / "reply.wav", " hello ")
    assert record == tmp_path / "request-000001" / "prompt.txt"
    assert record.read_text(encoding="utf-8") == "hello\n"


def test_prompt_and_reference_records_are_distinct(tmp_path: Path) -> None:
    media = tmp_path / "request-000001" / "reply.wav"
    prompt = write_prompt_record(media, "generation instruction")
    reference = write_reference_record(media, "spoken transcript")
    assert prompt.read_text(encoding="utf-8") == "generation instruction\n"
    assert reference.read_text(encoding="utf-8") == "spoken transcript\n"
