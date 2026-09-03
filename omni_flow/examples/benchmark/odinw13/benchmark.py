"""ODinW-13 loading, detection parsing and macro COCO mAP scoring."""

from __future__ import annotations

import ast
import io
import json
import statistics
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

try:
    from omni_flow.examples.benchmark.utils.answer_utils import strip_reasoning
    from omni_flow.examples.benchmark.utils.dataset_utils import (
        Sample,
        image_bytes,
        image_media,
        selected_rows,
    )
except ModuleNotFoundError:  # Direct execution from benchmark/.
    from utils.answer_utils import strip_reasoning
    from utils.dataset_utils import Sample, image_bytes, image_media, selected_rows

DEFAULT_SPLIT = "test"
DEFAULT_MAX_TOKENS = 2048
DATA_DIR = "ODinW-13"


def image_size(data: bytes) -> tuple[int, int]:
    try:
        from PIL import Image
    except ImportError as error:
        raise RuntimeError("ODinW-13 scoring requires Pillow") from error
    with Image.open(io.BytesIO(data)) as image:
        return image.size


def iter_samples(data_root: Path, split: str, offset: int, limit: int | None):
    root = data_root / DATA_DIR
    files = sorted((root / "data").glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no {split!r} Parquet files found under {root}")
    for index, row in selected_rows(files, offset, limit):
        categories = [str(value) for value in (row.get("categories") or [])]
        data = image_bytes(row["image"], root)
        width, height = image_size(data)
        prompt = (
            "Locate every instance that belongs to the following categories: "
            f"{categories}. Return only a JSON list. Each item must be "
            '{"bbox_2d": [x1, y1, x2, y2], "label": "category"}. '
            "Use coordinates normalized to the range 0 to 1000."
        )
        gt_boxes = [
            {"bbox": [float(x) for x in bbox], "label": str(label)}
            for bbox, label in zip(row.get("bboxes") or [], row.get("labels") or [])
        ]
        dataset_name = str(row.get("dataset_name") or "unknown")
        yield Sample(
            f"{dataset_name}:{index}",
            prompt,
            [image_media(data)],
            None,
            metadata={
                "dataset_name": dataset_name,
                "width": width,
                "height": height,
                "categories": categories,
                "gt_boxes": gt_boxes,
            },
        )


def evaluate(_sample: Sample, prediction: str):
    cleaned = strip_reasoning(prediction)
    start, end = cleaned.find("["), cleaned.rfind("]")
    if start >= 0 and end >= start:
        cleaned = cleaned[start : end + 1]
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        try:
            value = ast.literal_eval(cleaned)
        except (SyntaxError, ValueError):
            return None, None
    if not isinstance(value, list):
        return None, None
    parsed = []
    for item in value:
        if not isinstance(item, dict):
            continue
        bbox = item.get("bbox_2d", item.get("bbox"))
        label = item.get("label")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4 and label is not None:
            try:
                parsed.append({"bbox_2d": [float(x) for x in bbox], "label": str(label)})
            except (TypeError, ValueError):
                continue
    return parsed, None


def detection_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        return {"error": "pycocotools is required to calculate ODinW-13 mAP"}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(str(record["metadata"]["dataset_name"]), []).append(record)
    details = {}
    for name, group in sorted(grouped.items()):
        all_categories = sorted(
            {label for record in group for label in record["metadata"]["categories"]}
        )
        category_ids = {label.casefold(): i + 1 for i, label in enumerate(all_categories)}
        dataset = {
            "info": {}, "licenses": [], "images": [],
            "categories": [{"id": i + 1, "name": label} for i, label in enumerate(all_categories)],
            "annotations": [],
        }
        predictions = []
        annotation_id = 1
        for image_id, record in enumerate(group, 1):
            metadata = record["metadata"]
            width, height = metadata["width"], metadata["height"]
            dataset["images"].append({"id": image_id, "width": width, "height": height})
            for gt in metadata["gt_boxes"]:
                x1, y1, x2, y2 = gt["bbox"]
                box_width, box_height = max(0.0, x2 - x1), max(0.0, y2 - y1)
                category_id = category_ids.get(gt["label"].casefold())
                if category_id is None:
                    continue
                dataset["annotations"].append({
                    "id": annotation_id, "image_id": image_id,
                    "category_id": category_id,
                    "bbox": [x1, y1, box_width, box_height],
                    "area": box_width * box_height, "iscrowd": 0,
                })
                annotation_id += 1
            for predicted in record.get("parsed_prediction") or []:
                category_id = category_ids.get(predicted["label"].casefold())
                if category_id is None:
                    continue
                x1, y1, x2, y2 = predicted["bbox_2d"]
                x1, x2 = x1 * width / 1000, x2 * width / 1000
                y1, y2 = y1 * height / 1000, y2 * height / 1000
                predictions.append({
                    "image_id": image_id, "category_id": category_id,
                    "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                    "score": 1.0,
                })
        coco_gt = COCO()
        coco_gt.dataset = dataset
        with redirect_stdout(io.StringIO()):
            coco_gt.createIndex()
        if predictions:
            with redirect_stdout(io.StringIO()):
                coco_dt = coco_gt.loadRes(predictions)
                evaluator = COCOeval(coco_gt, coco_dt, "bbox")
                evaluator.evaluate(); evaluator.accumulate(); evaluator.summarize()
            details[name] = {"map": float(evaluator.stats[0]), "map50": float(evaluator.stats[1])}
        else:
            details[name] = {"map": 0.0, "map50": 0.0}
    return {
        "map": statistics.fmean(v["map"] for v in details.values()) if details else 0.0,
        "map50": statistics.fmean(v["map50"] for v in details.values()) if details else 0.0,
        "subsets": details,
    }


def summarize(records: list[dict]):
    metrics = detection_metrics(records)
    return {
        "metric": "macro_coco_map",
        "score_protocol": "coco_map_v1",
        "score": metrics.get("map"),
        "detection": metrics,
    }
