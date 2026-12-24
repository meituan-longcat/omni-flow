from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
import zipfile
from pathlib import Path

import pytest
import yaml


BENCHMARK_DIR = Path(__file__).resolve().parent


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, BENCHMARK_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


manager = load_module("benchmark_dataset_manager", "dataset_manager.py")
inventory = load_module("benchmark_inventory_for_manager", "inventory.py")
dataset_utils = load_module(
    "benchmark_dataset_utils_for_manager", "utils/dataset_utils.py"
)
answer_utils = load_module(
    "benchmark_answer_utils_for_manager", "utils/answer_utils.py"
)
gsm8k = dataset_utils.load_dataset("gsm8k")


def test_source_registry_is_pinned_and_covers_planned_modalities():
    registry = manager.load_registry(BENCHMARK_DIR / "sources.yaml")
    sources = registry["sources"]
    assert set(sources) == {
        "realworldqa",
        "mathvision",
        "mmmu",
        "mmbench_dev_en",
        "odinw13",
        "videomme",
        "gsm8k",
        "longbench_v2",
        "longwriter",
        "t2i_compbench",
        "parti_prompts",
        "vbench_prompts",
        "daily_omni",
        "cosmos_humaneval_v1",
        "gedit_bench",
        "gebench",
        "librispeech_asr",
        "seed_tts_eval",
        "geneval2",
        "mmlu_pro",
        "omnibench",
        "voicebench",
        "full_duplex_bench",
        "fleurs_en_zh",
        "audiobench_subset",
        "omnimm",
        "libero",
        "vlabench",
        "pie_bench_pp",
        "tokenbench_240p",
        "bagel_benchmark_prompts",
        "lance_benchmark_prompts",
    }
    assert all(
        manager.PINNED_REVISION.fullmatch(source["download"]["revision"])
        for source in sources.values()
    )
    assert sources["librispeech_asr"]["evaluation"] == {
        "status": "ready",
        "plugin": "librispeech_asr",
        "method": "fixed_subset_corpus_wer_and_cer",
        "note": (
            "The tracked speaker-balanced fixed100 selection pins row, transcript, audio, and shard "
            "digests; both normalized corpus WER and CER are emitted for blocking CI gates."
        ),
    }
    assert sources["geneval2"]["evaluation"]["status"] == "planned"
    assert sources["geneval2"]["evaluation"]["method"] == "soft_tifa_vqa"
    assert sources["videomme"]["download"]["repo_id"] == "lmms-lab/Video-MME"
    assert sources["cosmos_humaneval_v1"]["evaluation"]["status"] == "planned"
    assert sources["cosmos_humaneval_v1"]["license"] == {
        "name": "OpenMDW-1.1",
        "url": "https://openmdw.ai/",
        "review_required": True,
    }
    assert sources["longbench_v2"]["evaluation"]["status"] == "planned"
    assert sources["longwriter"]["evaluation"]["method"] == (
        "length_ruler_and_six_dimension_judge"
    )
    assert sources["t2i_compbench"]["license"]["name"] == "MIT"
    assert sources["vbench_prompts"]["evaluation"]["method"] == (
        "sixteen_dimension_video_quality"
    )
    assert sources["mmlu_pro"]["license"]["name"] == "MIT"
    assert sources["voicebench"]["license"]["name"] == "Apache-2.0"
    assert sources["full_duplex_bench"]["download"]["type"] == (
        "google_drive_files"
    )
    assert len(sources["full_duplex_bench"]["download"]["files"]) == 9
    assert "contains 98 complete samples" in sources["full_duplex_bench"][
        "evaluation"
    ]["note"]
    assert sources["fleurs_en_zh"]["license"]["name"] == "CC-BY-4.0"
    assert sources["omnimm"]["evaluation"]["method"] == (
        "interactive_multimodal_accuracy"
    )
    assert sources["libero"]["evaluation"]["method"] == (
        "action_parity_and_rollout_success_rate"
    )
    assert sources["vlabench"]["license"]["review_required"] is True
    assert sources["pie_bench_pp"]["license"]["name"] == "CC-BY-SA-4.0"
    assert sources["tokenbench_240p"]["evaluation"]["status"] == "planned"


def test_vllm_omni_sources_use_official_immutable_payloads():
    registry = manager.load_registry(BENCHMARK_DIR / "sources.yaml")
    sources = registry["sources"]

    daily = sources["daily_omni"]
    assert daily["download"] == {
        "type": "huggingface_snapshot",
        "repo_id": "liarliar/Daily-Omni",
        "revision": "bf5a6ee4c829510b7a14869e3104efeafc330b07",
        "allow_patterns": [".gitattributes", "README.md", "qa.json", "Videos.tar"],
    }
    assert daily["required_globs"] == ["qa.json", "Videos.tar"]
    assert daily["license"]["name"] == "CC-BY-NC-SA-4.0"
    assert daily["evaluation"]["status"] == "planned"

    # Do not infer the dataset size from a model report's evaluated subset:
    # the Hub dataset server reports 1,212 rows, while pinned state.json proves
    # only that the save_to_disk payload is an unsplit fullset (_split: null).
    gedit = sources["gedit_bench"]
    assert gedit["download"]["repo_id"] == "stepfun-ai/GEdit-Bench"
    assert gedit["download"]["revision"] == "50766778e2a737474c7e9bdf84cdce82c3ea3f4f"
    assert gedit["required_globs"] == [
        "data-*.arrow",
        "dataset_info.json",
        "state.json",
    ]
    assert gedit["license"]["name"] == "MIT"
    assert gedit["evaluation"]["status"] == "planned"

    gebench = sources["gebench"]
    assert gebench["download"]["repo_id"] == "stepfun-ai/GEBench"
    assert gebench["download"]["revision"] == "063ea6ff286b8916fed97b45d8a43dfb4364f116"
    assert "02_mutli_step/**/*" in gebench["required_globs"]
    assert gebench["license"]["name"] == "Apache-2.0"
    assert gebench["evaluation"]["status"] == "planned"

    # The official archive itself is content-pinned. Project-local CI use was
    # explicitly approved without granting redistribution rights.
    seed = sources["seed_tts_eval"]
    assert seed["download"]["revision"] == "752f4297f090c46bb1a55a1f7439e5944ddefe8d"
    assert seed["download"]["files"][0]["sha256"] == (
        "65b49df7a5f4714042f9849fa216326f0d77dfe37496878b9b2240a0d2a2f4f9"
    )
    assert seed["license"]["review_required"] is False
    assert seed["license"]["project_use_approval"]["status"] == "approved"
    assert seed["evaluation"]["status"] == "ready"


def test_verify_reports_legacy_data_without_claiming_a_receipt(tmp_path: Path):
    registry = manager.load_registry(BENCHMARK_DIR / "sources.yaml")
    source = registry["sources"]["gsm8k"]
    data = tmp_path / "GSM8K" / "main"
    data.mkdir(parents=True)
    (data / "test-fixture.parquet").write_bytes(b"fixture")
    (data / "train-fixture.parquet").write_bytes(b"fixture")

    normal = manager.verify_sources(registry, tmp_path, ["gsm8k"])
    strict = manager.verify_sources(registry, tmp_path, ["gsm8k"], require_receipt=True)

    assert normal["passed"] is True
    assert normal["datasets"]["gsm8k"]["receipt_status"] == "missing"
    assert strict["passed"] is False
    assert strict["unreceipted"] == ["gsm8k"]


def test_ci_inventory_surfaces_and_can_gate_source_receipts(tmp_path: Path):
    registry = manager.load_registry(BENCHMARK_DIR / "sources.yaml")
    data = tmp_path / "GSM8K" / "main"
    data.mkdir(parents=True)
    (data / "test-fixture.parquet").write_bytes(b"fixture")
    manifest = {
        "datasets": {
            "gsm8k": {
                "data_subdir": "GSM8K",
                "required_globs": ["main/test-*.parquet"],
            }
        }
    }

    report = inventory.scan_datasets(tmp_path, manifest, registry)
    strict = inventory.scan_datasets(
        tmp_path, manifest, registry, require_source_receipt=True
    )

    assert report["all_available"] is True
    assert report["datasets"]["gsm8k"]["source"]["receipt_status"] == "missing"
    assert report["unreceipted_sources"] == ["gsm8k"]
    assert strict["all_available"] is False


def test_download_refuses_to_overwrite_an_incomplete_target(tmp_path: Path):
    registry_path = BENCHMARK_DIR / "sources.yaml"
    registry = manager.load_registry(registry_path)
    target = tmp_path / "GSM8K"
    target.mkdir()
    (target / "user-file.txt").write_text("preserve me", encoding="utf-8")

    with pytest.raises(manager.DatasetManagerError, match="refusing to overwrite"):
        manager.download_source(
            "gsm8k",
            registry["sources"]["gsm8k"],
            tmp_path,
            registry_path,
            allow_large=False,
            minimum_free_gib=0,
            max_workers=1,
        )
    assert (target / "user-file.txt").read_text(encoding="utf-8") == "preserve me"


def test_large_download_requires_separate_confirmation(tmp_path: Path):
    registry_path = BENCHMARK_DIR / "sources.yaml"
    registry = manager.load_registry(registry_path)
    with pytest.raises(manager.DatasetManagerError, match="--allow-large"):
        manager.download_source(
            "librispeech_asr",
            registry["sources"]["librispeech_asr"],
            tmp_path,
            registry_path,
            allow_large=False,
            minimum_free_gib=0,
            max_workers=1,
        )


def test_direct_download_uses_checksum_atomic_publish_and_receipt(
    tmp_path: Path, monkeypatch
):
    content = b'{"prompt":"a red square"}\n'
    digest = hashlib.sha256(content).hexdigest()
    registry_path = tmp_path / "sources.yaml"
    registry_payload = {
        "schema_version": 1,
        "catalog": "test",
        "data_root": {"environment": "TEST_ROOT", "local_default": str(tmp_path)},
        "sources": {
            "tiny": {
                "data_subdir": "Tiny",
                "required_globs": ["data.jsonl"],
                "size_class": "small",
                "estimated_download_bytes": len(content),
                "license": {
                    "name": "MIT",
                    "url": "https://example.test/license",
                    "review_required": False,
                },
                "evaluation": {"status": "planned", "method": "judge", "plugin": None},
                "download": {
                    "type": "direct_files",
                    "revision": "a" * 40,
                    "allowed_hosts": ["example.test"],
                    "files": [
                        {
                            "path": "data.jsonl",
                            "url": "https://example.test/data.jsonl",
                            "sha256": digest,
                            "bytes": len(content),
                        }
                    ],
                },
            }
        },
    }
    registry_path.write_text(yaml.safe_dump(registry_payload), encoding="utf-8")
    registry = manager.load_registry(registry_path)

    class Response:
        status = 200

        def __enter__(self):
            from io import BytesIO

            self.stream = BytesIO(content)
            return self

        def __exit__(self, *args):
            self.stream.close()

        def read(self, size=-1):
            return self.stream.read(size)

        def geturl(self):
            return "https://example.test/data.jsonl"

    monkeypatch.setattr(
        manager.urllib.request, "urlopen", lambda *args, **kwargs: Response()
    )
    result = manager.download_source(
        "tiny",
        registry["sources"]["tiny"],
        tmp_path,
        registry_path,
        allow_large=False,
        minimum_free_gib=0,
        max_workers=1,
    )

    assert result["status"] == "downloaded"
    target = tmp_path / "Tiny"
    assert (target / "data.jsonl").read_bytes() == content
    receipt = json.loads((target / manager.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert receipt["contract_version"] == 2
    assert receipt["source_revision"] == "a" * 40
    assert receipt["content"] == {
        "algorithm": "sha256",
        "file_count": 1,
        "total_bytes": len(content),
        "files": [
            {
                "path": "data.jsonl",
                "bytes": len(content),
                "sha256": digest,
            }
        ],
    }
    assert not (tmp_path / ".omni-flow-downloads" / "tiny.partial").exists()


def test_legacy_receipt_requires_explicit_content_hash_upgrade(tmp_path: Path):
    payload = b"official pinned payload\n"
    source = {
        "data_subdir": "Pinned",
        "required_globs": ["data.bin"],
        "size_class": "small",
        "estimated_download_bytes": len(payload),
        "license": {"name": "MIT", "review_required": False},
        "evaluation": {"status": "ready", "plugin": "fixture"},
        "download": {
            "type": "huggingface_snapshot",
            "repo_id": "fixture/pinned",
            "revision": "b" * 40,
            "allow_patterns": ["data.bin"],
        },
    }
    target = tmp_path / "Pinned"
    target.mkdir()
    data_path = target / "data.bin"
    data_path.write_bytes(payload)
    legacy_receipt = {
        "contract_version": 1,
        "dataset": "pinned",
        "acquired_at_utc": "2026-01-01T00:00:00+00:00",
        "source_type": "huggingface_snapshot",
        "source_revision": "b" * 40,
        "source_identity": {"repo_id": "fixture/pinned"},
    }
    (target / manager.RECEIPT_NAME).write_text(
        json.dumps(legacy_receipt), encoding="utf-8"
    )
    registry_path = tmp_path / "sources.yaml"
    registry_path.write_text("schema_version: 1\n", encoding="utf-8")
    registry = {"sources": {"pinned": source}}

    normal = manager.verify_sources(registry, tmp_path, ["pinned"])
    strict = manager.verify_sources(
        registry, tmp_path, ["pinned"], require_receipt=True
    )

    assert normal["passed"] is True
    assert normal["datasets"]["pinned"]["receipt_status"] == "legacy_unhashed"
    assert strict["passed"] is False
    assert strict["unreceipted"] == ["pinned"]

    before = data_path.read_bytes()
    upgraded = manager.upgrade_receipt("pinned", source, tmp_path, registry_path)

    assert upgraded["status"] == "upgraded"
    assert data_path.read_bytes() == before
    receipt = json.loads((target / manager.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert receipt["contract_version"] == 2
    assert receipt["upgraded_from_contract_version"] == 1
    assert receipt["acquired_at_utc"] == legacy_receipt["acquired_at_utc"]
    assert receipt["content"]["files"] == [
        {
            "path": "data.bin",
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    ]
    assert (
        manager.verify_sources(registry, tmp_path, ["pinned"], require_receipt=True)[
            "passed"
        ]
        is True
    )

    altered = bytearray(payload)
    altered[0] ^= 1
    data_path.write_bytes(altered)
    tampered = manager.verify_sources(
        registry, tmp_path, ["pinned"], require_receipt=True
    )
    assert tampered["passed"] is False
    assert tampered["datasets"]["pinned"]["receipt_status"] == "content_mismatch"
    assert tampered["datasets"]["pinned"]["receipt_integrity_errors"]


def test_missing_direct_file_receipt_can_only_adopt_exact_declared_content(
    tmp_path: Path,
):
    payload = b"official content-pinned archive\n"
    source = {
        "data_subdir": "Direct",
        "required_globs": ["archive.bin"],
        "size_class": "small",
        "estimated_download_bytes": len(payload),
        "license": {"name": "upstream-not-specified", "review_required": True},
        "evaluation": {"status": "planned", "plugin": None},
        "download": {
            "type": "direct_files",
            "revision": "c" * 40,
            "allowed_hosts": ["example.test"],
            "files": [
                {
                    "path": "archive.bin",
                    "url": "https://example.test/archive.bin",
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "bytes": len(payload),
                }
            ],
        },
    }
    target = tmp_path / "Direct"
    target.mkdir()
    data_path = target / "archive.bin"
    data_path.write_bytes(payload)
    registry_path = tmp_path / "sources.yaml"
    registry_path.write_text("schema_version: 1\n", encoding="utf-8")

    adopted = manager.upgrade_receipt("direct", source, tmp_path, registry_path)

    assert adopted["status"] == "adopted_content_pinned_direct_files"
    receipt = json.loads((target / manager.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert receipt["adopted_content_pinned_direct_files"] is True
    assert (
        receipt["content"]["files"][0]["sha256"] == hashlib.sha256(payload).hexdigest()
    )

    (target / manager.RECEIPT_NAME).unlink()
    data_path.write_bytes(payload + b"tampered")
    with pytest.raises(manager.DatasetManagerError, match="incomplete dataset"):
        manager.upgrade_receipt("direct", source, tmp_path, registry_path)


def test_google_drive_download_is_content_pinned_and_safely_extracts(
    tmp_path: Path, monkeypatch
):
    fixture = tmp_path / "fixture.zip"
    with zipfile.ZipFile(fixture, "w") as archive:
        archive.writestr("category/1/input.wav", b"wave")
        archive.writestr("__MACOSX/category/._input.wav", b"metadata")
    payload = fixture.read_bytes()
    stage = tmp_path / "stage"
    stage.mkdir()

    def fake_download(*, id, output, quiet, resume):
        assert id == "drive_file_1"
        assert quiet is False
        assert resume is True
        Path(output).write_bytes(payload)
        return output

    monkeypatch.setitem(
        sys.modules, "gdown", types.SimpleNamespace(download=fake_download)
    )
    source = {
        "download": {
            "type": "google_drive_files",
            "folder_id": "drive_folder_1",
            "extract": "zip",
            "files": [
                {
                    "path": "v1.0/category.zip",
                    "file_id": "drive_file_1",
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "bytes": len(payload),
                }
            ],
        }
    }

    manager._download_google_drive(source, stage)

    assert (stage / "v1.0/category.zip").read_bytes() == payload
    assert (stage / "v1.0/category/1/input.wav").read_bytes() == b"wave"
    assert not (stage / "v1.0/__MACOSX").exists()


def test_gsm8k_extracts_and_scores_official_final_answer():
    assert gsm8k.reference_answer("work shown\n#### 1,234") == "1,234"
    sample = dataset_utils.Sample("0", "question", [], "1,234")
    parsed, correct = gsm8k.evaluate(sample, "The final answer is $1,234.")
    assert parsed == "1,234"
    assert correct is True


def test_gsm8k_prediction_prefers_marker_and_handles_chat_wrappers():
    assert gsm8k.prediction_answer("work\n#### 1,234") == "1,234"
    assert (
        gsm8k.prediction_answer("Final answer: Cynthia spends $16.00 after 60 days.")
        == "16.00"
    )
    assert gsm8k.prediction_answer("Kylar pays 16 * $2.20 = $35.20.") == "35.20"


def test_gsm8k_does_not_rescore_decimal_fragments_as_final_answers():
    sample = dataset_utils.Sample("0", "question", [], "5")
    assert gsm8k.evaluate(sample, "#### 2.5") == ("2.5", False)
    sample.reference = "2.5"
    assert gsm8k.evaluate(sample, "#### 2.50") == ("2.50", True)
    assert gsm8k.evaluate(sample, "#### -2.5") == ("-2.5", False)


def test_choice_parser_accepts_explicit_chinese_option_sentence():
    prediction = (
        "用户现在需要解决的问题是确定狗的朝向。看图片里的狗，狗的头部方向，"
        "从画面看狗是面向左边的。所以选项B是正确的。"
    )

    assert answer_utils.extract_choice(prediction, []) == "B"


def test_gsm8k_deepseek_base_prompt_is_fixed_eight_shot():
    demos = [(f"demo {index}", f"work {index}\n#### {index}") for index in range(8)]
    prompt = gsm8k._few_shot_prompt("target", demos)

    assert prompt.count("Question:") == 9
    assert prompt.count("Answer:") == 9
    assert prompt.startswith("Question: demo 0\nAnswer: work 0\n#### 0")
    assert prompt.endswith("Question: target\nAnswer:")


def test_benchmark_tree_contains_no_registered_dataset_payloads():
    forbidden_suffixes = {".parquet", ".zip", ".tar", ".gz", ".flac", ".mp4"}
    payloads = [
        path.relative_to(BENCHMARK_DIR).as_posix()
        for path in BENCHMARK_DIR.rglob("*")
        if path.is_file()
        and (
            path.suffix.casefold() in forbidden_suffixes
            or path.name == manager.RECEIPT_NAME
            or path.name.endswith(".part")
        )
    ]
    assert payloads == []
    ignore_rules = (BENCHMARK_DIR / ".gitignore").read_text(encoding="utf-8")
    assert "**/*.parquet" in ignore_rules
    assert ".omni-flow-downloads/" in ignore_rules
    assert "**/.omni-flow-source-receipt.json" in ignore_rules
