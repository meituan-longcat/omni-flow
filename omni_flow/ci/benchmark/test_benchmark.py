from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

BENCHMARK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCHMARK_DIR))


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, BENCHMARK_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


accuracy = load_module("benchmark_runner", "runner.py")
comparison = load_module("benchmark_compare", "utils/compare.py")
gate = load_module("benchmark_gate", "utils/gate.py")
manifests = load_module("benchmark_manifests", "validate_manifests.py")
inventory = load_module("benchmark_inventory", "inventory.py")
answers = load_module("benchmark_answers", "utils/answer_utils.py")
datasets = load_module("benchmark_datasets", "utils/dataset_utils.py")
odinw13 = datasets.load_dataset("odinw13")


def test_dataset_plugins_own_their_configuration_and_behavior():
    expected = {
        "realworldqa": ("test", 64),
        "mathvision": ("testmini", 1024),
        "mmmu": ("validation", 256),
        "odinw13": ("test", 2048),
        "videomme": ("test", 64),
        "gsm8k": ("test", 128),
        "mmlu_pro": ("test", 2048),
        "librispeech_asr": ("test-clean", 256),
        "fleurs_en_zh": ("test-en-zh", 256),
        "voicebench": ("mmsu", 64),
        "fixtures": ("functional", 128),
    }
    for name, defaults in expected.items():
        plugin = datasets.load_dataset(name)
        assert (plugin.DEFAULT_SPLIT, plugin.DEFAULT_MAX_TOKENS) == defaults
        assert callable(plugin.iter_samples)
        assert callable(plugin.evaluate)
    assert callable(plugin.summarize)


def test_benchmark_diagnostics_stay_off_ndjson_stdout(capsys, tmp_path: Path):
    report = {
        "dataset": "realworldqa",
        "sample_count": 2,
        "success_count": 2,
        "completion_count": 2,
        "metric": "rule_accuracy",
        "score": 0.5,
    }
    output = tmp_path / "records.jsonl"
    summary = tmp_path / "summary.json"
    output.write_text(
        '\n'.join(
            [
                json.dumps({"ok": False, "prediction": "failed output"}),
                json.dumps({"ok": True, "prediction": "measured answer"}),
            ]
        )
        + '\n',
        encoding="utf-8",
    )

    accuracy.log("[progress] completed=2")
    accuracy.emit_finish(report, output, summary)

    captured = capsys.readouterr()
    assert captured.err == "[progress] completed=2\n"
    frame = json.loads(captured.out)
    assert frame["kind"] == "finish"
    assert frame["data"]["full_output_text"] == "measured answer"
    assert frame["data"]["benchmark"] == {
        "dataset": "realworldqa",
        "sample_count": 2,
        "success_count": 2,
        "completion_count": 2,
        "metric": "rule_accuracy",
        "score": 0.5,
        "prediction_file": str(output),
        "summary_file": str(summary),
    }


def test_benchmark_finish_has_no_text_when_no_successful_prediction(
    capsys, tmp_path: Path
):
    output = tmp_path / "records.jsonl"
    output.write_text(
        json.dumps({"ok": False, "prediction": "failed output"}) + "\n",
        encoding="utf-8",
    )
    report = {
        "dataset": "realworldqa",
        "sample_count": 1,
        "success_count": 0,
        "completion_count": 1,
        "metric": "rule_accuracy",
        "score": 0.0,
    }

    accuracy.emit_finish(report, output, tmp_path / "summary.json")

    assert json.loads(capsys.readouterr().out)["data"]["full_output_text"] == ""


def test_upstream_reference_catalog_keeps_external_perf_reference_only():
    catalog = yaml.safe_load(
        (BENCHMARK_DIR / "upstream_references.yaml").read_text(encoding="utf-8")
    )
    assert catalog["schema_version"] == 1
    assert catalog["policy"] == {
        "published_accuracy_values_are_reference_only": True,
        "performance_values_are_reference_only": True,
        "promoted_baseline_source": "omniflow_protected_run",
    }
    assert set(catalog["models"]) == {
        "bagel",
        "hunyuan_image3",
        "lance",
        "minicpmo_4_5",
        "personaplex",
        "qwen3_omni",
    }
    assert (
        catalog["models"]["qwen3_omni"]["published_accuracy"][
            "voicebench_mmsu"
        ]["score"]
        == 68.1
    )
    assert (
        catalog["models"]["minicpmo_4_5"]["vllm_omni_performance"]
        ["three_stage_batching"]["throughput_requests_s"]
        == 1.97
    )
    assert (
        catalog["models"]["personaplex"]["vllm_omni_performance"]
        ["eager_latency_ms_per_tick"]
        == {"minimum": 70, "maximum": 74}
    )
    assert (
        catalog["models"]["bagel"]["vllm_omni_performance"]["workloads"][0][
            "steps"
        ]
        == 20
    )
    assert (
        catalog["models"]["hunyuan_image3"]["vllm_omni_performance"][
            "workloads"
        ][0]["width"]
        == 1024
    )
    assert catalog["models"]["lance"]["upstream_workloads"]["common"]["steps"] == 30


def test_mmlu_pro_selection_is_category_balanced_and_deterministic(
    tmp_path, monkeypatch
):
    plugin = datasets.load_dataset("mmlu_pro")
    rows = [
        {
            "question_id": index,
            "question": f"question {index}",
            "options": ["zero", "one"],
            "answer": "A",
            "category": category,
            "src": "fixture",
        }
        for index, category in enumerate(["math"] * 4 + ["law"] * 4 + ["health"] * 4)
    ]
    data = tmp_path / "MMLU-Pro" / "data"
    data.mkdir(parents=True)
    (data / "test-fixture.parquet").write_bytes(b"fixture")
    monkeypatch.setattr(plugin, "parquet_rows", lambda files: iter(rows))

    first = list(plugin.iter_samples(tmp_path, "test", 0, 6))
    second = list(plugin.iter_samples(tmp_path, "test", 0, 6))

    assert [sample.sample_id for sample in first] == [
        sample.sample_id for sample in second
    ]
    assert {sample.metadata["category"] for sample in first[:3]} == {
        "health",
        "law",
        "math",
    }
    parsed, correct = plugin.evaluate(first[0], "Final answer: A")
    assert (parsed, correct) == ("A", True)


def test_fixture_model_profile_filters_capability_cases():
    plugin = datasets.load_dataset("fixtures")
    plugin.configure(model_profile="longcat_next")
    samples = list(plugin.iter_samples(Path("."), "functional", 0, None))
    assert [sample.sample_id for sample in samples] == [
        "text-exact",
        "image-question",
        "two-image-question",
        "audio-smoke",
        "image-audio",
    ]
    assert all("video" not in sample.metadata["input_modalities"] for sample in samples)


def test_fixture_model_profile_rejects_unknown_profile():
    plugin = datasets.load_dataset("fixtures")
    with __import__("pytest").raises(ValueError, match="unknown fixture model profile"):
        plugin.configure(model_profile="missing-model")


def test_voicebench_qwen3_omni_selects_chat_graph():
    plugin = datasets.load_dataset("voicebench")
    sample = datasets.Sample(
        "voice-1",
        "Answer with one option letter.",
        [datasets.Media("audio", b"RIFFfixture", "audio/wav")],
        "A",
    )
    args = SimpleNamespace(
        backend="openai",
        model=None,
        max_new_tokens=64,
        timeout=600,
        dataset_plugin=plugin,
        model_profile="qwen3_omni",
    )

    payload = accuracy.make_payload(args, sample)

    assert payload["graph_name"] == "chat"
    assert payload["modalities"] == ["text"]


def test_extract_choice_recovers_terminal_letter_after_incidental_answer_word():
    choices = ["medical institutions", "drug incidence", "biological products", "serious reports"]
    prediction = "Thus, A is the best and correct answer.\nA"
    assert answers.extract_choice(prediction, choices) == "A"
    assert answers.extract_choice("This is the correct answer.\n(D)", choices) == "D"
    assert answers.extract_choice("This is the correct answer.\nE", choices) is None
    assert answers.extract_choice("There is no final answer.", choices) is None
    # Existing explicit-marker precedence is intentionally unchanged.
    assert answers.extract_choice("Final answer: B\nA", choices) == "B"


@pytest.mark.parametrize("prediction", [
    "**Final answer: C**",
    "Final answer: **C**",
    "**Final answer:** C",
    "__Final answer: C__",
    "**C**",
])
def test_extract_choice_accepts_paired_markdown_emphasis(prediction):
    assert answers.extract_choice(prediction, ["red", "green", "blue"]) == "C"


def test_extract_choice_markdown_preserves_boundaries_and_precedence():
    choices = ["red", "green", "blue"]
    assert answers.extract_choice("Final answer: **Blueberry**", choices) is None
    assert answers.extract_choice("Final answer: **D**", choices) is None
    assert answers.extract_choice("<think>**Answer: A**</think>\n**Answer: C**", choices) == "C"
    prediction = "**Answer: B**\n**Final answer: C**"
    assert answers.extract_choice(prediction, choices) == "C"
    assert answers.extract_choice(prediction, choices, prefer_first_explicit=True) == "B"
    assert answers.extract_choice(
        "Option A.\n**Final answer: C**", choices, prefer_first_explicit=True
    ) == "A"
    # Neither a tentative answer nor an explicitly rejected option is a choice.
    assert answers.extract_choice(
        "Perhaps the **best answer** is **B**.\nOption C is false, but ...",
        choices,
    ) is None


def test_extract_choice_prefers_explicit_final_answer():
    choices = ["red", "green", "blue"]
    assert answers.extract_choice("The object looks red. Answer: B", choices) == "B"
    assert (
        answers.extract_choice("Reasoning mentions A. Final answer: C. blue", choices)
        == "C"
    )
    assert (
        answers.extract_choice(
            "<think>Answer: A</think> Final answer is (B), green", choices
        )
        == "B"
    )
    assert answers.extract_choice("green", choices) == "B"


def test_rule_scoring_handles_choices_and_numbers():
    choice = datasets.Sample("1", "", [], "C", ["1", "2", "3"])
    assert answers.evaluate_answer(choice, "C") == ("C", True)
    assert answers.answers_equal("\\boxed{1/2}", "0.5")
    assert answers.answers_equal(r"\boxed{\frac{1}{2}}", "0.5")
    assert answers.answers_equal("50%", "0.5")


def test_rule_scoring_extracts_terminal_short_answers_without_substring_matching():
    open_answer = datasets.Sample("open", "", [], "Green")
    assert answers.evaluate_answer(
        open_answer,
        "The illuminated signal is green. Green",
    ) == ("Green", True)
    assert answers.evaluate_answer(
        datasets.Sample("yes-no", "", [], "No"),
        "Final answer: No, the turn is prohibited.",
    ) == ("No", True)
    assert answers.evaluate_answer(open_answer, "The light is not green")[-1] is False


def test_realworldqa_loads_embedded_options_for_content_scoring(tmp_path, monkeypatch):
    plugin = datasets.load_dataset("realworldqa")
    data = tmp_path / "RealWorldQA" / "data"
    data.mkdir(parents=True)
    (data / "test-fixture.parquet").write_bytes(b"fixture")
    monkeypatch.setattr(
        plugin,
        "selected_rows",
        lambda _files, _offset, _limit: iter(
            [
                (
                    0,
                    {
                        "question": "How many cars?\nA. 2\nB 1\nC. 0\n",
                        "answer": "C",
                        "image": b"image",
                    },
                )
            ]
        ),
    )
    monkeypatch.setattr(plugin, "image_bytes", lambda _value, _root: b"image")

    sample = next(plugin.iter_samples(tmp_path, "test", 0, 1))

    assert sample.choices == ["2", "1", "0"]
    assert plugin.evaluate(sample, "0") == ("C", True)
    assert plugin.evaluate(sample, "The answer is C. 0") == ("C", True)


def test_visual_qa_prompts_require_answer_only_output():
    realworldqa = datasets.load_dataset("realworldqa")
    mmmu = datasets.load_dataset("mmmu")

    realworld_instruction = realworldqa._answer_instruction()
    assert "only the final answer and nothing else" in realworld_instruction
    assert "exactly one uppercase option letter" in realworld_instruction
    assert "no other characters" in realworld_instruction

    choice_instruction = mmmu._answer_instruction(multiple_choice=True)
    assert "exactly one uppercase option letter" in choice_instruction
    assert "no other characters" in choice_instruction
    assert "Do not include reasoning" in choice_instruction

    open_instruction = mmmu._answer_instruction(multiple_choice=False)
    assert "only the shortest final answer text and nothing else" in open_instruction
    assert "Do not include reasoning" in open_instruction


def test_mmmu_lance_profile_enforces_checkpoint_local_direct_decoding():
    plugin = datasets.load_dataset("mmmu")
    plugin.configure(model_profile="lance_single_image")
    payload = {"max_tokens": 256}
    choice = datasets.Sample("choice", "question", [], "A", ["x", "y"])

    adapted = plugin.adapt_payload(
        payload,
        backend="openai",
        model_profile="lance_single_image",
        sample=choice,
    )

    request = adapted
    assert request["max_tokens"] == 1
    assert "Never describe the image" in request["system_prompt"]

    open_answer = datasets.Sample("open", "question", [], "1464")
    plugin.adapt_payload(
        payload,
        backend="openai",
        model_profile="lance_single_image",
        sample=open_answer,
    )
    assert request["max_tokens"] == 16


def test_cosmos_reasoner_profiles_disable_thinking_and_prepend_direct_system_prompt():
    for dataset_name, sample in (
        ("realworldqa", datasets.Sample("rwqa", "question", [], "green")),
        ("mmmu", datasets.Sample("mmmu", "question", [], "A", ["x", "y"])),
    ):
        plugin = datasets.load_dataset(dataset_name)
        plugin.configure(model_profile="cosmos_reasoner_direct")
        payload = {
            "messages": [{"role": "user", "content": "question"}],
            "max_tokens": 256,
        }

        adapted = plugin.adapt_payload(
            payload,
            backend="openai",
            model_profile="cosmos_reasoner_direct",
            sample=sample,
        )

        request = adapted
        assert request["enable_thinking"] is False
        assert request["messages"][0]["role"] == "system"
        assert "reasoning" in request["messages"][0]["content"].lower()
        expected_tokens = 32 if dataset_name == "realworldqa" else 1
        assert request["max_tokens"] == expected_tokens


def test_mmmu_mixed_profile_is_fixed_and_contains_one_two_three_images(
    tmp_path, monkeypatch
):
    plugin = datasets.load_dataset("mmmu")
    data = tmp_path / "MMMU" / "subject"
    data.mkdir(parents=True)
    (data / "validation-fixture.parquet").write_bytes(b"fixture")

    rows = []
    for image_count, count in ((1, 300), (2, 24), (3, 5), (4, 3)):
        for index in range(count):
            row = {
                "id": f"validation_fixture_{image_count}_{index}",
                "question": f"question {image_count}-{index}",
                "options": ["yes", "no"],
                "answer": "A",
            }
            row.update(
                {
                    f"image_{image_index}": b"\x89PNGfixture"
                    for image_index in range(1, image_count + 1)
                }
            )
            rows.append(row)

    plugin.configure(model_profile="mixed_1_2_3_images")
    monkeypatch.setattr(plugin, "parquet_rows", lambda files: iter(rows))
    accuracy = list(plugin.iter_samples(tmp_path, "validation", 0, 128))
    performance = list(plugin.iter_samples(tmp_path, "validation", 0, 256))

    monkeypatch.setattr(plugin, "parquet_rows", lambda files: iter(reversed(rows)))
    reordered = list(plugin.iter_samples(tmp_path, "validation", 0, 128))

    assert [sample.sample_id for sample in accuracy] == [
        sample.sample_id for sample in reordered
    ]
    assert [sample.sample_id for sample in accuracy] == [
        sample.sample_id for sample in performance[:128]
    ]
    assert {
        count: sum(sample.metadata["image_count"] == count for sample in accuracy)
        for count in (1, 2, 3)
    } == {1: 99, 2: 24, 3: 5}
    assert {
        count: sum(sample.metadata["image_count"] == count for sample in performance)
        for count in (1, 2, 3)
    } == {1: 227, 2: 24, 3: 5}

def test_detection_parser_accepts_json_fence_and_python_literal():
    expected = [{"bbox_2d": [1.0, 2.0, 3.0, 4.0], "label": "cat"}]
    assert (
        odinw13.evaluate(
            None,  # type: ignore[arg-type]
            '```json\n[{"bbox_2d": [1, 2, 3, 4], "label": "cat"}]\n```',
        )[0]
        == expected
    )
    assert (
        odinw13.evaluate(None, "[{'bbox_2d': [1,2,3,4], 'label': 'cat'}]")[0]  # type: ignore[arg-type]
        == expected
    )


def test_openai_payload_contains_multimodal_messages():
    sample = datasets.Sample(
        "1", "prompt", [datasets.Media("image", b"\xff\xd8\xfftest", "image/jpeg")], "A"
    )
    common = {"timeout": 5, "max_new_tokens": 16, "model": "model"}
    openai = accuracy.make_payload(SimpleNamespace(backend="openai", **common), sample)
    assert openai["messages"] == accuracy.make_messages(sample)
    assert "top_k" not in openai


def test_deepseek_gsm8k_profile_stops_after_the_measured_answer():
    plugin = datasets.load_dataset("gsm8k")
    payload = {"max_tokens": 512}

    adapted = plugin.adapt_payload(
        payload,
        backend="openai",
        model_profile="deepseek_v2_base_8shot",
        sample=datasets.Sample("0", "prompt", [], "18"),
    )

    assert adapted["raw_text"] is True
    assert adapted["stop"] == ["\n\nQuestion:"]


def test_openai_graph_extensions_are_configurable():
    sample = datasets.Sample(
        "1", "describe", [datasets.Media("image", b"image", "image/png")], "A"
    )
    common = {
        "backend": "openai",
        "model": None,
        "timeout": 5,
        "max_new_tokens": 16,
    }
    nested = accuracy.make_payload(
        SimpleNamespace(
            graph_name="understand",
            task="understand",
            mode="img2text",
            output_modalities=["text"],
            request_layout="input_request",
            **common,
        ),
        sample,
    )
    assert nested["graph_name"] == "understand"
    assert nested["task"] == "understand"
    assert nested["mode"] == "img2text"
    assert nested["modalities"] == ["text"]

    direct = accuracy.make_payload(
        SimpleNamespace(
            graph_name="send_request",
            task="understand",
            request_layout="direct",
            **common,
        ),
        sample,
    )
    assert direct["task"] == "understand"
    assert "input_params" not in direct

def test_librispeech_payload_matches_checked_in_asr_clients():
    plugin = datasets.load_dataset("librispeech_asr")
    sample = datasets.Sample(
        "1284-1180-0015",
        "",
        [datasets.Media("audio", b"fLaCfixture", "audio/flac")],
        "REFERENCE",
    )
    common = {
        "backend": "openai-audio",
        "model": None,
        "timeout": 5,
        "max_new_tokens": 256,
        "dataset_plugin": plugin,
    }

    qwen = accuracy.make_payload(
        SimpleNamespace(model_profile="qwen3_asr", **common), sample
    )
    whisper = accuracy.make_payload(
        SimpleNamespace(model_profile="whisper_asr", **common), sample
    )
    llama = accuracy.make_payload(
        SimpleNamespace(model_profile="llama_moe_asr", **common), sample
    )

    dense_llama = accuracy.make_payload(
        SimpleNamespace(model_profile="llama_asr", **common), sample
    )
    assert dense_llama == llama
    for payload in (qwen, whisper, llama, dense_llama):
        content = payload["messages"][0]["content"]
        assert [item["type"] for item in content] == ["audio_url"]
        assert content[0]["audio_url"]["url"].startswith("data:audio/flac;base64,")
    assert qwen["language"] == "en"
    assert whisper["language"] == "en"
    assert whisper["task"] == "transcribe"
    assert "language" not in llama



def test_benchmark_exposes_only_openai_wire_backends():
    assert accuracy.backends.BACKENDS == ("openai", "openai-audio")


def test_librispeech_corpus_wer_and_cer_are_deterministic():
    plugin = datasets.load_dataset("librispeech_asr")
    records = [
        {"ok": True, "reference": "HELLO WORLD", "prediction": "hello brave world"},
        {"ok": True, "reference": "ONE TWO", "prediction": "one two"},
    ]

    summary = plugin.summarize(records)

    assert summary["word_error_count"] == 1
    assert summary["reference_word_count"] == 4
    assert summary["wer"] == 0.25
    assert summary["wer_score"] == 0.75
    assert summary["cer"] == 0.3125
    assert summary["cer_score"] == 0.6875
    assert summary["score"] == summary["wer_score"]


def test_librispeech_adapter_uses_pinned_selection_order(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    plugin = datasets.load_dataset("librispeech_asr")
    monkeypatch.setattr(plugin, "_flac_duration_seconds", lambda _payload: 1.0)
    dataset_root = tmp_path / "LibriSpeech-ASR"
    parquet_path = dataset_root / "clean" / "test" / "0000.parquet"
    parquet_path.parent.mkdir(parents=True)
    rows = [
        {
            "id": "2-20-0002",
            "text": "SECOND ROW",
            "speaker_id": 2,
            "chapter_id": 20,
            "audio": {"bytes": b"fLaC-second", "path": "ignored.flac"},
        },
        {
            "id": "1-10-0001",
            "text": "FIRST ROW",
            "speaker_id": 1,
            "chapter_id": 10,
            "audio": {"bytes": b"fLaC-first", "path": "../../ignored.flac"},
        },
    ]
    pq.write_table(pa.Table.from_pylist(rows), parquet_path)

    selected = [rows[1], rows[0]]
    contracts = []
    for row in selected:
        audio = row["audio"]["bytes"]
        contracts.append(
            {
                "id": row["id"],
                "speaker_id": row["speaker_id"],
                "chapter_id": row["chapter_id"],
                "transcript_sha256": hashlib.sha256(row["text"].encode()).hexdigest(),
                "audio_sha256": hashlib.sha256(audio).hexdigest(),
                "audio_bytes": len(audio),
            }
        )
    selection = {
        "contract_version": 1,
        "selection_id": "fixture",
        "source_repo_id": "openslr/librispeech_asr",
        "source_revision": "a" * 40,
        "dataset_file": "clean/test/0000.parquet",
        "dataset_file_bytes": parquet_path.stat().st_size,
        "dataset_file_sha256": hashlib.sha256(parquet_path.read_bytes()).hexdigest(),
        "selection_policy": "fixture",
        "sample_ids_sha256": hashlib.sha256(
            "\n".join(row["id"] for row in selected).encode()
        ).hexdigest(),
        "samples": contracts,
    }
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps(selection), encoding="utf-8")
    (dataset_root / ".omni-flow-source-receipt.json").write_text(
        json.dumps(
            {
                "contract_version": 2,
                "dataset": "librispeech_asr",
                "source_type": "huggingface_snapshot",
                "source_revision": "a" * 40,
                "source_identity": {"repo_id": "openslr/librispeech_asr"},
                "content": {
                    "algorithm": "sha256",
                    "file_count": 1,
                    "total_bytes": parquet_path.stat().st_size,
                    "files": [
                        {
                            "path": "clean/test/0000.parquet",
                            "bytes": parquet_path.stat().st_size,
                            "sha256": hashlib.sha256(
                                parquet_path.read_bytes()
                            ).hexdigest(),
                        }
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(plugin, "SELECTION_PATH", selection_path)

    samples = list(plugin.iter_samples(tmp_path, "test-clean", 0, None))

    assert [sample.sample_id for sample in samples] == ["1-10-0001", "2-20-0002"]
    assert [sample.reference for sample in samples] == ["FIRST ROW", "SECOND ROW"]
    assert [sample.media[0].data for sample in samples] == [
        b"fLaC-first",
        b"fLaC-second",
    ]


def _infer_args() -> SimpleNamespace:
    return SimpleNamespace(
        backend="openai",
        model=None,
        timeout=5,
        max_new_tokens=16,
        url="http://127.0.0.1:8181/v1/chat/completions",
    )















def test_compare_uses_paired_sample_ids(tmp_path: Path):
    base = {
        "dataset": "realworldqa",
        "sample_count": 2,
        "score": 0.5,
        "e2e_ms": {"p50": 10.0},
    }
    results = tmp_path / "results"
    results.mkdir()
    for service in ("service_a", "service_b"):
        (results / f"{service}_realworldqa_c8_summary.json").write_text(
            json.dumps(base)
        )
    service_a = [
        {"sample_id": "a", "parsed_prediction": "A"},
        {"sample_id": "b", "parsed_prediction": "B"},
    ]
    service_b = [
        {"sample_id": "a", "parsed_prediction": "A"},
        {"sample_id": "b", "parsed_prediction": "C"},
    ]
    for service, rows in (("service_a", service_a), ("service_b", service_b)):
        (results / f"{service}_realworldqa_c8.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
    report = comparison.compare(
        results, "realworldqa", "service_a", "service_b", concurrency=8
    )
    assert "| realworldqa | 2 | 50.00 | 50.00 | +0.00 | 50.00 |" in report


def test_latest_records_keeps_last_attempt():
    rows = [
        {"sample_id": "a", "ok": False},
        {"sample_id": "b", "ok": True},
        {"sample_id": "a", "ok": True},
    ]
    latest = accuracy.latest_records(rows)
    assert len(latest) == 2
    assert {row["sample_id"]: row["ok"] for row in latest} == {"a": True, "b": True}


def test_nonstream_asr_summary_has_no_synthetic_stream_metrics():
    args = SimpleNamespace(
        service="asr", backend="openai-audio", dataset="librispeech_asr",
        split="test-clean", model="asr", output="predictions.jsonl",
    )
    records = [
        {"ok": True, "parsed_prediction": "hello", "prediction": "hello",
         "e2e_ms": 500.0, "audio_rtf": 0.25, "ttft_ms": None},
        {"ok": False, "completed": True, "parsed_prediction": None,
         "prediction": "", "e2e_ms": 600.0},
    ]
    summary = accuracy.summarize(
        args, SimpleNamespace(summarize=lambda rows: {}), records, wall_s=2.0,
    )
    assert summary["performance_contract"] == "nonstream_asr_v1"
    assert summary["contract_version"] == 3
    assert "ttft_ms" not in summary and "tpot_ms" not in summary
    assert "output_tokens" not in summary
    assert summary["output_token_throughput_tps"] is None
    assert summary["output_text_characters"]["p50"] == 5
    assert summary["request_throughput_rps"] == 0.5
    assert summary["e2e_ms"]["p50"] == 500
    assert summary["audio_rtf"]["p50"] == 0.25
    assert summary["success_rate"] == 0.5
    assert summary["audio_rtf_coverage"] == 0.5
    resumed = accuracy.summarize(
        args, SimpleNamespace(summarize=lambda rows: {}), records, wall_s=2.0,
        run_records=records[1:],
    )
    assert resumed["request_throughput_rps"] == 0.0




def test_summary_includes_ttft_and_tpot():
    args = SimpleNamespace(
        service="test_service",
        backend="sglang-omni",
        protocol="openai",
        dataset="realworldqa",
        split="test",
        model="model",
        output="predictions.jsonl",
    )
    records = [
        {
            "ok": True,
            "parsed_prediction": "A",
            "correct": True,
            "ttft_ms": 100.0,
            "tpot_ms": 10.0,
            "e2e_ms": 200.0,
            "output_tokens": 4,
            "audio_rtf": 0.25,
        },
        {
            "ok": True,
            "parsed_prediction": "B",
            "correct": False,
            "ttft_ms": 300.0,
            "tpot_ms": 30.0,
            "e2e_ms": 400.0,
            "output_tokens": 2,
            "audio_rtf": 0.5,
        },
        {
            "ok": False,
            "completed": True,
            "parsed_prediction": None,
            "correct": None,
            "ttft_ms": 0.0,
            "tpot_ms": 0.0,
            "e2e_ms": 350.0,
            "output_tokens": 0,
        },
    ]

    summary = accuracy.summarize(
        args, datasets.load_dataset("realworldqa"), records, wall_s=1.0
    )

    assert summary["ttft_ms"] == {
        "count": 2,
        "avg": 200.0,
        "p50": 200.0,
        "p95": 290.0,
        "p99": 298.0,
        "min": 100.0,
        "max": 300.0,
    }
    assert summary["tpot_ms"] == {
        "count": 2,
        "avg": 20.0,
        "p50": 20.0,
        "p95": 29.0,
        "p99": 29.8,
        "min": 10.0,
        "max": 30.0,
    }
    assert summary["output_tokens"]["p50"] == 3.0
    assert summary["audio_rtf"]["p50"] == 0.375
    assert summary["success_count"] == 2
    assert summary["completion_count"] == 3
    assert summary["completion_rate"] == 1.0
    assert summary["request_throughput_rps"] == 3.0


def test_record_derives_audio_rtf_from_pinned_sample_duration():
    sample = datasets.Sample(
        "audio",
        "",
        [datasets.Media("audio", b"fixture", "audio/flac")],
        "hello",
        metadata={"audio_duration_s": 2.0},
    )
    result = accuracy.InferenceResult(
        ok=True,
        prediction="hello",
        status=200,
        e2e_ms=500.0,
        output_tokens=1,
    )

    record = accuracy.record_for(
        "service",
        "librispeech_asr",
        "qwen3_asr",
        SimpleNamespace(evaluate=lambda _sample, prediction: (prediction, True)),
        sample,
        result,
    )

    assert record["audio_duration_s"] == 2.0
    assert record["audio_rtf"] == 0.25


def test_librispeech_flac_streaminfo_exposes_exact_duration():
    plugin = datasets.load_dataset("librispeech_asr")
    packed_streaminfo = (16000 << 44) | 32000
    streaminfo = b"\0" * 10 + packed_streaminfo.to_bytes(8, "big") + b"\0" * 16
    payload = b"fLaC" + b"\0" + len(streaminfo).to_bytes(3, "big") + streaminfo

    assert plugin._flac_duration_seconds(payload) == 2.0














def test_catalogs_include_all_modalities_and_valid_tolerances():
    report = manifests.validate_catalogs()
    assert report == {
        "contract_version": 1,
        "valid": True,
        "dataset_count": 12,
        "case_count": 7,
        "model_profile_count": 3,
        "source_count": 32,
        "planned_source_count": 20,
        "errors": [],
    }
    cases = yaml.safe_load((BENCHMARK_DIR / "cases.yaml").read_text())
    synthetic = [case for case in cases["cases"] if case["synthetic"]]
    assert synthetic
    assert all(case["accuracy_eligible"] is False for case in synthetic)
    assert {"image", "audio", "video", "text"} == set(
        next(case for case in synthetic if case["id"] == "synthetic-all-inputs")[
            "input_modalities"
        ]
    )


def test_gate_supports_accuracy_and_performance_tolerances():
    baseline = {
        "dataset": "realworldqa",
        "service": "master",
        "success_rate": 1.0,
        "score": 0.50,
        "request_throughput_rps": 10.0,
        "e2e_ms": {"p50": 100.0, "p95": 200.0, "p99": 300.0},
    }
    candidate = {
        **baseline,
        "service": "candidate",
        "score": 0.495,
        "request_throughput_rps": 9.1,
        "e2e_ms": {"p50": 112.0, "p95": 230.0, "p99": 360.0},
    }
    config = yaml.safe_load((BENCHMARK_DIR / "datasets.yaml").read_text())
    tolerances = gate.resolve_tolerances(
        config, dataset="realworldqa", model_profile="qwen3_vl"
    )
    verdict = gate.evaluate_gate(candidate, baseline, tolerances)
    assert verdict["passed"] is True
    assert {check["id"] for check in verdict["checks"]} >= {
        "accuracy_absolute_floor",
        "accuracy_absolute_drop_pp",
        "accuracy_relative_regression",
        "performance_throughput_drop",
        "performance_e2e_p50",
        "performance_e2e_p95",
        "performance_e2e_p99",
    }

    candidate["score"] = 0.47
    candidate["request_throughput_rps"] = 8.0
    failed = gate.evaluate_gate(candidate, baseline, tolerances)
    assert failed["passed"] is False
    assert failed["failure_count"] >= 2


def test_artifacts_and_judge_samples_are_deterministic(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CI_ARTIFACT_DIR", str(tmp_path))
    assert accuracy.default_result_dir("mmmu") == tmp_path / "benchmark" / "mmmu"
    records = [
        {"sample_id": "c", "ok": True},
        {"sample_id": "a", "ok": False},
        {"sample_id": "b", "ok": True},
    ]
    selected = accuracy.select_judge_samples(records, 10)
    assert {record["sample_id"] for record in selected} == {"b", "c"}
    assert selected == accuracy.select_judge_samples(reversed(records), 10)


def test_all_modalities_are_encoded_into_one_request():
    sample = datasets.Sample(
        "mixed",
        "acknowledge all inputs",
        [
            datasets.Media("image", b"image", "image/png"),
            datasets.Media("audio", b"audio", "audio/wav"),
            datasets.Media("video", b"video", "video/mp4"),
        ],
        None,
    )
    messages = accuracy.make_messages(sample)
    content = messages[0]["content"]
    assert [item["type"] for item in content] == [
        "image_url",
        "audio_url",
        "video_url",
        "text",
    ]


def test_dataset_inventory_checks_every_required_glob(tmp_path: Path):
    root = tmp_path / "Dataset" / "data"
    root.mkdir(parents=True)
    (root / "test-000.parquet").write_bytes(b"fixture")
    manifest = {
        "datasets": {
            "ready": {
                "data_subdir": "Dataset",
                "required_globs": ["data/test-*.parquet"],
            },
            "fixtures": {"data_subdir": None, "required_globs": []},
        }
    }
    report = inventory.scan_datasets(tmp_path, manifest)
    assert report["all_available"] is True
    assert report["datasets"]["ready"]["requirements"] == [
        {
            "pattern": "data/test-*.parquet",
            "file_count": 1,
            "bytes": 7,
            "available": True,
        }
    ]








@pytest.mark.parametrize("prediction", ["A. amber", "A) amber", "A: amber", "A, amber"])
def test_extract_choice_complete_labeled_option(prediction):
    assert answers.extract_choice(prediction, ["amber", "blue"]) == "A"
    assert answers.extract_choice(prediction, []) == "A"


@pytest.mark.parametrize("prediction", [
    "C. cyan", "A. amber B. blue", "A. amber\nB. blue",
    "Maybe A. amber", "Aardvark", "A.\nambiguous explanation",
])
def test_extract_choice_does_not_infer_from_option_lists(prediction):
    assert answers.extract_choice(prediction, ["first option", "second option"]) is None


def test_labeled_option_keeps_explicit_answer_precedence():
    assert answers.extract_choice("A. amber; Final answer: B", ["amber", "blue"]) == "B"


@pytest.mark.parametrize("prediction", [
    "Looking at option C: this is plausible.\nBut let us calculate the area",
    "Option C is false, but ...",
    "We have not selected an answer.\nThe diagram contains point C",
    "Perhaps the final answer is B.\nI still need to check the calculation",
])
def test_choice_parser_rejects_unfinished_option_discussion(prediction):
    assert answers.extract_choice(prediction, ["red", "green", "blue"]) is None


@pytest.mark.parametrize("prediction", [
    "Option C.", "Option C is correct.", "Therefore, the answer is C.",
    "选项C是正确的。", "所以选项C是正确的。", "因此答案是C。",
    "安装后的高度应一致，因此正确答案是：C",
    "选项C是to the left of the yellow pole，所以选C。 C. The motorcycle is to the left of the yellow pole.",
    "So the answer is yes. C. Yes",
    "The speed bump is the reason the car would be breaking. C",
    "### Final Answer: C", "✅ Final answer: C", "- **Answer:** C",
])
def test_choice_parser_accepts_explicit_selection_statements(prediction):
    assert answers.extract_choice(prediction, ["red", "green", "blue"]) == "C"


@pytest.mark.parametrize("warmup,expected", [
    ([], (0, 0)),
    ([{"ok": False, "error": "role is not accepting graph work"}], (0, 1)),
    ([{"ok": True}, {"ok": False}], (1, 1)),
    ([{"ok": True}, {"ok": True}], (2, 0)),
])
def test_summary_counts_observed_warmup_results_not_requested_count(warmup, expected):
    args = SimpleNamespace(service="text", backend="openai", dataset="gsm8k",
                           split="test", model="model", output="predictions.jsonl",
                           prewarmup=2, warmup_records=warmup)
    summary = accuracy.summarize(args, SimpleNamespace(summarize=lambda rows: {}), [], wall_s=0.0)
    assert (summary["warmup_success_count"], summary["warmup_failure_count"]) == expected
    assert summary["warmup_records"] == warmup
    assert summary["sample_count"] == summary["measured_request_count"] == 0


def test_summary_clamps_warmup_concurrency_and_guards_empty_token_throughput():
    args = SimpleNamespace(
        service="text",
        backend="openai",
        dataset="gsm8k",
        split="test",
        model="model",
        output="predictions.jsonl",
        concurrency=4,
        prewarmup=8,
        warmup_concurrency=8,
        warmup_records=[],
    )
    summary = accuracy.summarize(
        args,
        SimpleNamespace(summarize=lambda rows: {}),
        [{"ok": False, "completed": False, "e2e_ms": 100.0}],
        wall_s=1.0,
    )
    assert summary["warmup_concurrency"] == 4
    assert summary["output_token_throughput_tps"] is None


def test_select_samples_excludes_and_backfills_to_limit(tmp_path: Path):
    recorded_calls = []

    class _Plugin:
        def iter_samples(self, data_root, split, offset, limit):
            recorded_calls.append((data_root, split, offset, limit))
            items = [datasets.Sample(str(index), "", [], "A") for index in range(10)]
            stop = None if limit is None else offset + limit
            yield from items[offset:stop]

    plugin = _Plugin()
    plain = [
        sample.sample_id
        for sample in accuracy.select_samples(plugin, tmp_path, "test", 1, 4)
    ]
    assert plain == ["1", "2", "3", "4"]
    assert recorded_calls[-1] == (tmp_path, "test", 1, 4)

    filtered = [
        sample.sample_id
        for sample in accuracy.select_samples(
            plugin, tmp_path, "test", 1, 4, exclude_samples=("2", "4")
        )
    ]
    assert filtered == ["1", "3", "5", "6"]
    assert recorded_calls[-1] == (tmp_path, "test", 1, None)


def test_openai_payload_forwards_chat_template_kwargs_and_parse_args_validates_json(monkeypatch):
    sample = datasets.Sample("s1", "hello", [], "A")
    payload = accuracy.make_payload(
        SimpleNamespace(
            backend="openai",
            model="served-model",
            max_new_tokens=32,
            timeout=10.0,
            chat_template_kwargs={"enable_thinking": False},
            dataset_plugin=None,
        ),
        sample,
    )
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}

    monkeypatch.setattr(
        sys,
        "argv",
        ["runner.py", "--backend", "openai", "--dataset", "gsm8k", "--chat-template-kwargs-json", '{"enable_thinking": false}'],
    )
    parsed = accuracy.parse_args()
    assert parsed.chat_template_kwargs == {"enable_thinking": False}

    monkeypatch.setattr(
        sys,
        "argv",
        ["runner.py", "--backend", "openai", "--dataset", "gsm8k", "--chat-template-kwargs-json", "[1, 2]"],
    )
    with pytest.raises(SystemExit):
        accuracy.parse_args()
