import json
from pathlib import Path

import pytest

from omni_flow.examples.hunyuan_image3_pipeline.ci.tools.heterogeneous_generation_command import (
    HeterogeneousGenerationError,
    build_environment,
    load_cases,
)


ROOT = Path(__file__).parents[1]


def test_checked_in_c4_covers_zero_through_three_conditioning_images(tmp_path):
    cases = load_cases(ROOT / "ci/cases/diffusion_v2_heterogeneous_cases.json", ROOT)
    assert [case["request_case"] for case in cases] == [
        "t2i", "ti2i", "ti2i_fridge", "ti2i_pets",
    ]
    assert [len(case["images"]) for case in cases] == [0, 1, 2, 3]
    environment = build_environment(
        cases[3], request_dir=tmp_path, steps=8, height=512, width=512,
        session_prefix="test",
    )
    assert environment["IMG_PATH_1"].endswith("input_2_0.png")
    assert environment["IMG_PATH_3"].endswith("input_2_2.png")
    assert "DISABLE_CACHE_ACCELERATION" not in environment
    assert environment["REQUEST_TIMEOUT_S"] == "1800"
    assert (tmp_path / "task.txt").read_text().strip() == "three-image-composition"

    exact_environment = build_environment(
        cases[3], request_dir=tmp_path / "exact", steps=50, height=512,
        width=512, session_prefix="test-exact", request_timeout_s=7200,
    )
    assert "DISABLE_CACHE_ACCELERATION" not in exact_environment
    assert exact_environment["REQUEST_TIMEOUT_S"] == "7200"


def test_case_catalog_rejects_wrong_image_cardinality(tmp_path):
    source = json.loads(
        (ROOT / "ci/cases/diffusion_v2_heterogeneous_cases.json").read_text()
    )
    source["cases"][1]["images"] = []
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(source))
    with pytest.raises(HeterogeneousGenerationError, match="requires 1"):
        load_cases(path, ROOT)
