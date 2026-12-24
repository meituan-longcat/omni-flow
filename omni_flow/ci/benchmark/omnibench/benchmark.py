"""OmniBench raw image/audio loading, prompting and deterministic scoring.

The default speech subset selects human speech in source row order. The
-image/-audio suffixes select single-modality ablations on the same questions.
Captions and transcripts are excluded from model inputs. The optional train
selection includes all audio types; speech is never reported as the full set.
"""

from __future__ import annotations

from pathlib import Path

from omni_flow.ci.benchmark.utils.answer_utils import (
    accuracy_summary,
    evaluate_answer,
)
from omni_flow.ci.benchmark.utils.dataset_utils import (
    Media,
    Sample,
    format_options,
    image_bytes,
    image_media,
    parquet_rows,
)

DEFAULT_SPLIT = "speech"
DEFAULT_MAX_TOKENS = 32
DATA_DIR = "OmniBench"
SPLITS = ("speech", "train", "speech-image", "speech-audio", "train-image", "train-audio")


def iter_samples(data_root: Path, split: str, offset: int, limit: int | None):
    if split not in SPLITS:
        raise ValueError(f"OmniBench split must be one of {', '.join(SPLITS)}")
    root = data_root / DATA_DIR
    files = sorted((root / "data").glob("train-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No OmniBench Parquet files under {root}")
    include_image = not split.endswith("-audio")
    include_audio = not split.endswith("-image")
    context = "image and audio" if include_image and include_audio else (
        "image" if include_image else "audio"
    )
    selected = 0
    for row in parquet_rows(files):
        if split.startswith("speech") and row["audio type"] != "speech":
            continue
        selected += 1
        if selected <= offset:
            continue
        if limit is not None and selected > offset + limit:
            break
        choices = list(row["options"])
        if row["answer"] not in choices:
            raise ValueError(f"Answer missing from options for {row['index']}")
        media = []
        if include_image:
            media.append(image_media(image_bytes(row["image"], root)))
        if include_audio:
            audio = image_bytes(row["audio"], root)
            if audio.startswith(b"RIFF"):
                mime = "audio/wav"
            elif audio.startswith(b"fLaC"):
                mime = "audio/flac"
            else:
                mime = "audio/mpeg"
            media.append(Media("audio", audio, mime))
        yield Sample(
            sample_id=str(row["index"]),
            prompt=(
                f"Use the {context} to answer the question.\n"
                f"Question: {row['question']}\n{format_options(choices)}\n"
                "Answer with only the letter of the correct option."
            ),
            media=media,
            reference=chr(65 + choices.index(row["answer"])),
            choices=choices,
            metadata={
                "task_type": row["task type"],
                "audio_type": row["audio type"],
                "input_modalities": [item.kind for item in media] + ["text"],
                "split": split,
                "image_path": row["image_path"],
                "audio_path": row["audio_path"],
            },
        )


def evaluate(sample: Sample, prediction: str):
    return evaluate_answer(sample, prediction)


def summarize(records: list[dict]):
    return accuracy_summary(records)
