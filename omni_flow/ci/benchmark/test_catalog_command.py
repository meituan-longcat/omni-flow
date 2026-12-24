from pathlib import Path

import pytest

from omni_flow.ci.benchmark.catalog_command import (
    CatalogCommandError,
    render_command,
)


def test_render_command_selects_matching_prompt_and_reference(tmp_path: Path) -> None:
    prompts = tmp_path / "prompts.txt"
    references = tmp_path / "references.txt"
    prompts.write_text("first prompt\nsecond prompt\n", encoding="utf-8")
    references.write_text("first words\nsecond words\n", encoding="utf-8")
    request_dir = tmp_path / "request-1"

    command = render_command(
        command=["client", "--prompt", "{prompt}", "--expected", "{reference}"],
        prompt_catalog=prompts,
        reference_catalog=references,
        media_catalog=None,
        request_id=1,
        request_dir=request_dir,
    )

    assert command == [
        "client",
        "--prompt",
        "second prompt",
        "--expected",
        "second words",
    ]
    assert (request_dir / "prompt.txt").read_text() == "second prompt\n"
    assert (request_dir / "reference.txt").read_text() == "second words\n"


def test_render_command_can_record_judge_identity_separately(tmp_path: Path) -> None:
    prompts = tmp_path / "prompts.txt"
    references = tmp_path / "references.txt"
    visual = tmp_path / "visual.txt"
    prompts.write_text("full prompt one\nfull prompt two\n", encoding="utf-8")
    references.write_text("speech one\nspeech two\n", encoding="utf-8")
    visual.write_text("visual one\nvisual two\n", encoding="utf-8")
    request_dir = tmp_path / "request-1"

    command = render_command(
        command=["client", "--prompt", "{prompt}", "--expected", "{reference}"],
        prompt_catalog=prompts,
        reference_catalog=references,
        prompt_record_catalog=visual,
        reference_record_catalog=visual,
        media_catalog=None,
        request_id=1,
        request_dir=request_dir,
    )

    assert command == [
        "client",
        "--prompt",
        "full prompt two",
        "--expected",
        "speech two",
    ]
    assert (request_dir / "prompt.txt").read_text() == "visual two\n"
    assert (request_dir / "reference.txt").read_text() == "visual two\n"


def test_render_command_rejects_duplicate_or_misaligned_catalogs(
    tmp_path: Path,
) -> None:
    prompts = tmp_path / "prompts.txt"
    references = tmp_path / "references.txt"
    prompts.write_text("same\nsame\n", encoding="utf-8")
    references.write_text("one\n", encoding="utf-8")
    with pytest.raises(CatalogCommandError, match="distinct"):
        render_command(
            command=["client"],
            prompt_catalog=prompts,
            reference_catalog=references,
            media_catalog=None,
            request_id=0,
            request_dir=tmp_path / "request",
        )


def test_render_command_selects_and_records_existing_media(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts = tmp_path / "prompts.txt"
    media_catalog = tmp_path / "media.txt"
    media_root = tmp_path / "model"
    media_root.mkdir()
    first = media_root / "first.png"
    second = media_root / "second.jpg"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    prompts.write_text("first prompt\nsecond prompt\n", encoding="utf-8")
    media_catalog.write_text(
        "$CATALOG_TEST_MEDIA_ROOT/first.png\n"
        "$CATALOG_TEST_MEDIA_ROOT/second.jpg\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CATALOG_TEST_MEDIA_ROOT", str(media_root))
    request_dir = tmp_path / "request-1"

    command = render_command(
        command=["client", "--media", "{media}", "--prompt", "{prompt}"],
        prompt_catalog=prompts,
        reference_catalog=None,
        media_catalog=media_catalog,
        request_id=1,
        request_dir=request_dir,
    )

    assert command == [
        "client",
        "--media",
        str(second),
        "--prompt",
        "second prompt",
    ]
    assert (request_dir / "media.txt").read_text() == f"{second}\n"


def test_retained_conditioning_is_the_exact_input_used_by_client(tmp_path):
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("prompt\n")
    original = tmp_path / "source.png"
    original.write_bytes(b"original pixels")
    catalog = tmp_path / "media.txt"
    catalog.write_text(str(original) + "\n")
    request = tmp_path / "request-0"
    command = render_command(
        command=["client", "{media}"], prompt_catalog=prompts,
        reference_catalog=None, media_catalog=catalog, request_id=0,
        request_dir=request, retain_conditioning_media=True,
    )
    retained = request / (request / "conditioning.txt").read_text().strip()
    assert Path(command[1]) == retained.resolve()
    original.write_bytes(b"later changed asset")
    assert retained.read_bytes() == b"original pixels"
