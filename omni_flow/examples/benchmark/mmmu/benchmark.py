"""MMMU loading, prompting and deterministic scoring."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

try:
    from omni_flow.examples.benchmark.utils.answer_utils import (
        accuracy_summary,
        evaluate_answer,
    )
    from omni_flow.examples.benchmark.utils.dataset_utils import (
        Sample,
        format_options,
        image_bytes,
        image_media,
        parquet_rows,
        parse_options,
    )
except ModuleNotFoundError:  # Direct execution from benchmark/.
    from utils.answer_utils import accuracy_summary, evaluate_answer
    from utils.dataset_utils import (
        Sample,
        format_options,
        image_bytes,
        image_media,
        parquet_rows,
        parse_options,
    )

DEFAULT_SPLIT = "validation"
DEFAULT_MAX_TOKENS = 256
DATA_DIR = "MMMU"
_ALLOWED_IMAGE_COUNTS: frozenset[int] | None = None
_MODEL_PROFILE: str | None = None
_SELECTION_PROTOCOL = "parquet_order_v1"
_LANCE_SINGLE_IMAGE_PROFILE = "lance_single_image"
_COSMOS_REASONER_DIRECT_PROFILE = "cosmos_reasoner_direct"


def configure(*, model_profile: str | None = None) -> None:
    """Select a cardinality-stable MMMU slice for strict request contracts."""

    global _ALLOWED_IMAGE_COUNTS, _MODEL_PROFILE, _SELECTION_PROTOCOL
    profiles = {
        None: None,
        "single_image": frozenset({1}),
        _LANCE_SINGLE_IMAGE_PROFILE: frozenset({1}),
        _COSMOS_REASONER_DIRECT_PROFILE: frozenset({1}),
        "two_image": frozenset({2}),
        "mixed_1_2_3_images": frozenset({1, 2, 3}),
    }
    if model_profile not in profiles:
        raise ValueError(f"unknown MMMU model profile {model_profile!r}")
    _MODEL_PROFILE = model_profile
    _ALLOWED_IMAGE_COUNTS = profiles[model_profile]
    if model_profile == "mixed_1_2_3_images":
        _SELECTION_PROTOCOL = "fixed_99_single_24_double_5_triple_sha256_v1"
    elif model_profile is not None:
        _SELECTION_PROTOCOL = "sha256_sample_id_v1"
    else:
        _SELECTION_PROTOCOL = "parquet_order_v1"


def adapt_payload(payload, *, backend: str, model_profile: str | None, sample):
    """Keep Lance's direct-answer MMMU contract out of captioning mode.

    Lance's released understanding checkpoint is trained with a general
    visual-answer system prompt.  On short-answer benchmarks that default can
    override the user's exact-output instruction and continue into a caption
    or explanation.  The profile is explicit and checkpoint-local: multiple
    choice receives one generation token, while open questions retain enough
    room for a short numeric/text answer.
    """

    if backend != "omniflow" or model_profile not in {
        _LANCE_SINGLE_IMAGE_PROFILE,
        _COSMOS_REASONER_DIRECT_PROFILE,
    }:
        return payload
    request = payload["input_params"]["input_request"]
    direct_prompt = (
        "Answer the visual question directly and obey the user's output "
        "format exactly. Never describe the image, explain, or show reasoning."
    )
    if model_profile == _LANCE_SINGLE_IMAGE_PROFILE:
        request["system_prompt"] = direct_prompt
    else:
        request["messages"] = [
            {"role": "system", "content": direct_prompt},
            *request["messages"],
        ]
        request["enable_thinking"] = False
    sampling = request["sampling_params"]
    sampling["max_new_tokens"] = (
        1
        if sample.choices
        else 16 if model_profile == _LANCE_SINGLE_IMAGE_PROFILE else 32
    )
    return payload


def _stable_row_key(row: dict, source_index: int) -> tuple[str, str, int]:
    """Order profiled subsets independently of mutable Parquet row ordering."""

    sample_id = str(row.get("id", source_index))
    digest = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()
    return digest, sample_id, source_index


def _answer_instruction(*, multiple_choice: bool) -> str:
    if multiple_choice:
        return (
            "Output exactly one uppercase option letter (for example, A) and "
            "no other characters. Do not include reasoning, an explanation, "
            "or an answer label."
        )
    return (
        "Output only the shortest final answer text and nothing else. Do not "
        "include reasoning, an explanation, an answer label, or extra "
        "punctuation."
    )


def iter_samples(data_root: Path, split: str, offset: int, limit: int | None):
    root = data_root / DATA_DIR
    files = sorted(root.glob(f"*/{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no {split!r} Parquet files found under {root}")
    candidates = []
    for source_index, row in enumerate(parquet_rows(files)):
        available_images = [
            row.get(f"image_{image_index}")
            for image_index in range(1, 8)
            if row.get(f"image_{image_index}") is not None
        ]
        image_count = len(available_images)
        if (
            _ALLOWED_IMAGE_COUNTS is not None
            and image_count not in _ALLOWED_IMAGE_COUNTS
        ):
            continue
        candidates.append(
            (_stable_row_key(row, source_index), source_index, row, image_count)
        )

    if _MODEL_PROFILE == "mixed_1_2_3_images":
        single = sorted(
            (item for item in candidates if item[3] == 1), key=lambda item: item[0]
        )
        multi = sorted(
            (item for item in candidates if item[3] in {2, 3}),
            key=lambda item: item[0],
        )
        counts = {
            image_count: sum(item[3] == image_count for item in multi)
            for image_count in (2, 3)
        }
        if counts != {2: 24, 3: 5}:
            raise ValueError(
                "mixed_1_2_3_images requires the pinned MMMU validation "
                f"distribution {{2: 24, 3: 5}}, found {counts}"
            )
        if len(single) < 99:
            raise ValueError(
                "mixed_1_2_3_images requires at least 99 single-image samples"
            )
        accuracy_prefix = sorted(single[:99] + multi, key=lambda item: item[0])
        candidates = accuracy_prefix + single[99:]
    elif _ALLOWED_IMAGE_COUNTS is not None:
        candidates.sort(key=lambda item: item[0])
    stop = None if limit is None else offset + limit
    for selection_rank, (_, index, row, expected_image_count) in enumerate(
        candidates[offset:stop], start=offset
    ):
        options = parse_options(row.get("options"))
        option_block = f"\nOptions:\n{format_options(options)}" if options else ""
        prompt = (
            f"Question: {row['question']}{option_block}\n"
            f"{_answer_instruction(multiple_choice=bool(options))}"
        )
        images = []
        for image_index in range(1, 8):
            value = row.get(f"image_{image_index}")
            if value is not None:
                try:
                    images.append(image_media(image_bytes(value, root)))
                except ValueError:
                    pass
        if not images:
            raise ValueError(f"MMMU sample {row.get('id', index)} has no image")
        if len(images) != expected_image_count:
            raise ValueError(
                f"MMMU sample {row.get('id', index)} decoded {len(images)} of "
                f"{expected_image_count} declared images"
            )
        sample_id = str(row.get("id", index))
        subject_match = re.match(r"^(?:dev|validation|test)_(.+)_\d+$", sample_id)
        yield Sample(
            sample_id,
            prompt,
            images,
            row["answer"],
            options,
            {
                "subject": subject_match.group(1) if subject_match else None,
                "question_type": row.get("question_type"),
                "subfield": row.get("subfield"),
                "image_count": len(images),
                "selection_rank": selection_rank,
                "selection_protocol": _SELECTION_PROTOCOL,
            },
        )


def evaluate(sample: Sample, prediction: str):
    return evaluate_answer(sample, prediction)


def summarize(records: list[dict]):
    summary = accuracy_summary(records)
    sample_ids = sorted(str(record["sample_id"]) for record in records)
    summary.update(
        {
            "selection_protocol": _SELECTION_PROTOCOL,
            "selection_digest_sha256": hashlib.sha256(
                "\n".join(sample_ids).encode("utf-8")
            ).hexdigest(),
            "selected_sample_count": len(sample_ids),
            "image_count_distribution": {
                str(image_count): sum(
                    int((record.get("metadata") or {}).get("image_count", 0))
                    == image_count
                    for record in records
                )
                for image_count in (1, 2, 3)
            },
        }
    )
    return summary
