"""RealWorldQA loading, prompting and deterministic scoring."""

from __future__ import annotations

import re
from pathlib import Path

try:
    from omni_flow.examples.benchmark.utils.answer_utils import accuracy_summary, evaluate_answer
    from omni_flow.examples.benchmark.utils.dataset_utils import (
        Sample,
        image_bytes,
        image_media,
        selected_rows,
    )
except ModuleNotFoundError:  # Direct execution from benchmark/.
    from utils.answer_utils import accuracy_summary, evaluate_answer
    from utils.dataset_utils import Sample, image_bytes, image_media, selected_rows

DEFAULT_SPLIT = "test"
DEFAULT_MAX_TOKENS = 64
DATA_DIR = "RealWorldQA"
_MODEL_PROFILE: str | None = None
_HUNYUAN_REASONING_RETRY_PROFILE = "hunyuan_image3_reasoning_retry"
_COSMOS_REASONER_DIRECT_PROFILE = "cosmos_reasoner_direct"


def configure(*, model_profile: str | None = None) -> None:
    """Select checkpoint-specific recovery without changing the base fixture."""

    global _MODEL_PROFILE
    if model_profile not in (
        None,
        _HUNYUAN_REASONING_RETRY_PROFILE,
        _COSMOS_REASONER_DIRECT_PROFILE,
    ):
        raise ValueError(
            f"unsupported RealWorldQA model profile: {model_profile!r}"
        )
    _MODEL_PROFILE = model_profile


def adapt_retry_sample(
    sample: Sample,
    *,
    attempt: int,
    backend: str,
    model_profile: str | None,
    previous_result,
) -> Sample:
    """Recover Hunyuan's deterministic empty ``</answer>, EOS`` response.

    The released checkpoint sometimes closes its answer span immediately when
    RealWorldQA's source question and the benchmark both demand a direct-only
    answer.  A fresh session with the duplicated source instruction removed
    and an explicit reasoning cue produces a real answer.  Restrict this to
    Hunyuan's opted-in profile so other checkpoints retain the canonical
    prompt on every attempt.
    """

    if (
        attempt < 1
        or backend != "omniflow"
        or model_profile != _HUNYUAN_REASONING_RETRY_PROFILE
        or getattr(previous_result, "error", "") != "no generated text received"
    ):
        return sample
    prompt_lines = [
        line
        for line in sample.prompt.splitlines()
        if not line.startswith("Please answer directly")
        and not line.startswith("Output only the final answer")
    ]
    prompt = "\n".join(prompt_lines).rstrip()
    prompt += "\nThink carefully about the image, then give a concise final answer."
    metadata = dict(sample.metadata)
    metadata["hunyuan_reasoning_retry"] = True
    return Sample(
        sample.sample_id,
        prompt,
        sample.media,
        sample.reference,
        list(sample.choices),
        metadata,
    )


def adapt_payload(payload, *, backend: str, model_profile: str | None, sample):
    """Apply checkpoint-local reasoning/direct-answer request controls."""

    if backend == "omniflow" and model_profile == _COSMOS_REASONER_DIRECT_PROFILE:
        request = payload["input_params"]["input_request"]
        request["messages"] = [
            {
                "role": "system",
                "content": (
                    "Answer the visual question directly. Output only the "
                    "shortest final answer requested by the user, with no "
                    "reasoning or explanation."
                ),
            },
            *request["messages"],
        ]
        request["enable_thinking"] = False
        request["sampling_params"]["max_new_tokens"] = 32
        return payload

    if (
        backend == "omniflow"
        and model_profile == _HUNYUAN_REASONING_RETRY_PROFILE
        and sample.metadata.get("hunyuan_reasoning_retry")
    ):
        input_params = payload.get("input_params") or {}
        sampling_params = input_params.get("sampling_params") or {}
        sampling_params["max_new_tokens"] = max(
            512, int(sampling_params.get("max_new_tokens") or 0)
        )
        input_params["sampling_params"] = sampling_params
        payload["input_params"] = input_params
    return payload


def _answer_instruction() -> str:
    return (
        "Output only the final answer and nothing else. Do not include "
        "reasoning, explanations, an answer label, or extra punctuation. "
        "If this is multiple choice, output exactly one uppercase option "
        "letter (for example, A) and no other characters."
    )


def iter_samples(data_root: Path, split: str, offset: int, limit: int | None):
    root = data_root / DATA_DIR
    files = sorted((root / "data").glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no {split!r} Parquet files found under {root}")
    for index, row in selected_rows(files, offset, limit):
        options = re.findall(
            r"^([A-Z])(?:\.\s*|\s+)(.+?)\s*$",
            str(row["question"]),
            flags=re.MULTILINE,
        )
        choices = [value for letter, value in options]
        if options and [letter for letter, _ in options] != [
            chr(65 + position) for position in range(len(options))
        ]:
            raise ValueError(f"non-contiguous options in RealWorldQA row {index}")
        prompt = (
            f"Question: {row['question']}\n"
            f"{_answer_instruction()}"
        )
        yield Sample(
            str(index),
            prompt,
            [image_media(image_bytes(row["image"], root))],
            row["answer"],
            choices,
        )


def evaluate(sample: Sample, prediction: str):
    return evaluate_answer(sample, prediction)


def summarize(records: list[dict]):
    return accuracy_summary(records)
