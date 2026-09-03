"""Quality oracles with explicit optional-dependency handling."""

from __future__ import annotations
import re
import wave
from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image
from .manifest import QualityMetricSpec


class QualityMetricError(RuntimeError):
    pass


def evaluate_quality(
    specs: list[QualityMetricSpec],
    *,
    text: str,
    images: list[dict],
    audio: list[dict],
    case_dir: Path,
) -> dict[str, Any]:
    results = []
    for spec in specs:
        try:
            if spec.name == "wer":
                score = word_error_rate(
                    Path(_required(spec.reference)).read_text(encoding="utf-8"), text
                )
                passed = score <= spec.threshold
            elif spec.name == "ssim":
                score = image_ssim(
                    _first_path(images, case_dir), Path(_required(spec.reference))
                )
                passed = score >= spec.threshold
            elif spec.name == "clip":
                score = clip_similarity(
                    _first_path(images, case_dir), _required(spec.prompt)
                )
                passed = score >= spec.threshold
            else:
                score = speaker_similarity(
                    _first_path(audio, case_dir), Path(_required(spec.reference))
                )
                passed = score >= spec.threshold
            result = {
                "name": spec.name,
                "score": score,
                "threshold": spec.threshold,
                "blocking": spec.blocking,
                "passed": passed,
            }
        except Exception as error:
            result = {
                "name": spec.name,
                "score": None,
                "threshold": spec.threshold,
                "blocking": spec.blocking,
                "passed": False,
                "error": str(error),
            }
        results.append(result)
    failed = [item for item in results if item["blocking"] and not item["passed"]]
    return {"schema_version": "1.0", "metrics": results, "passed": not failed}


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref = _words(reference)
    hyp = _words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    row = list(range(len(hyp) + 1))
    for i, expected in enumerate(ref, 1):
        previous, row = row, [i] + [0] * len(hyp)
        for j, actual in enumerate(hyp, 1):
            row[j] = min(
                previous[j] + 1, row[j - 1] + 1, previous[j - 1] + (expected != actual)
            )
    return row[-1] / len(ref)


def character_error_rate(reference: str, hypothesis: str) -> float:
    ref = list("".join(reference.casefold().split()))
    hyp = list("".join(hypothesis.casefold().split()))
    if not ref:
        return 0.0 if not hyp else 1.0
    row = list(range(len(hyp) + 1))
    for index, expected in enumerate(ref, 1):
        previous, row = row, [index] + [0] * len(hyp)
        for column, actual in enumerate(hyp, 1):
            row[column] = min(
                previous[column] + 1,
                row[column - 1] + 1,
                previous[column - 1] + (expected != actual),
            )
    return row[-1] / len(ref)


def image_ssim(actual: Path, reference: Path) -> float:
    left = np.asarray(Image.open(actual).convert("L"), dtype=np.float64)
    right_image = (
        Image.open(reference).convert("L").resize((left.shape[1], left.shape[0]))
    )
    right = np.asarray(right_image, dtype=np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mx, my, vx, vy = left.mean(), right.mean(), left.var(), right.var()
    covariance = ((left - mx) * (right - my)).mean()
    return float(
        ((2 * mx * my + c1) * (2 * covariance + c2))
        / ((mx * mx + my * my + c1) * (vx + vy + c2))
    )


def clip_similarity(image: Path, prompt: str) -> float:
    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as error:
        raise QualityMetricError("CLIP requires torch and transformers") from error
    model_name = "openai/clip-vit-base-patch32"
    processor = CLIPProcessor.from_pretrained(model_name, local_files_only=True)
    model = CLIPModel.from_pretrained(model_name, local_files_only=True)
    inputs = processor(
        text=[prompt],
        images=Image.open(image).convert("RGB"),
        return_tensors="pt",
        padding=True,
    )
    with torch.no_grad():
        image_features = model.get_image_features(pixel_values=inputs["pixel_values"])
        text_features = model.get_text_features(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
        )
    image_features /= image_features.norm(dim=-1, keepdim=True)
    text_features /= text_features.norm(dim=-1, keepdim=True)
    return float((image_features @ text_features.T).item())


def speaker_similarity(actual: Path, reference: Path) -> float:
    left, left_rate = _wav(actual)
    right, right_rate = _wav(reference)
    if left_rate != right_rate:
        raise QualityMetricError("speaker audio sample rates differ")
    size = min(left.size, right.size)
    if not size:
        return 0.0
    left, right = left[:size], right[:size]
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.dot(left, right) / denominator) if denominator else 0.0


def _wav(path: Path):
    with wave.open(str(path), "rb") as stream:
        width, rate = stream.getsampwidth(), stream.getframerate()
        dtype = {1: np.uint8, 2: np.int16, 4: np.int32}.get(width)
        if dtype is None:
            raise QualityMetricError(f"unsupported sample width: {width}")
        return (
            np.frombuffer(stream.readframes(stream.getnframes()), dtype=dtype).astype(
                np.float64
            ),
            rate,
        )


def _words(text: str):
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def _required(value: str | None):
    if not value:
        raise QualityMetricError("required quality reference/prompt is missing")
    return value


def _first_path(records: list[dict], case_dir: Path):
    if not records:
        raise QualityMetricError("quality metric has no canonical artifact")
    relative = Path(records[0]["path"])
    for parent in (case_dir, *case_dir.parents):
        candidate = parent / relative
        if candidate.is_file():
            return candidate
    raise QualityMetricError(f"canonical artifact not found: {relative}")
