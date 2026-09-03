"""Tests for the reusable diffusion generation hook."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
import unittest


MODULE_PATH = Path(__file__).with_name("tensor_generate.py")
SPEC = importlib.util.spec_from_file_location("tensor_generate_under_test", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)
TensorDiffusionGenerateMixin = MODULE.TensorDiffusionGenerateMixin


class _Backend(TensorDiffusionGenerateMixin):
    def _run_tensor_generate(self, meta, input_params):
        del meta
        return {
            "normalized_actions": input_params["value"],
            "inference_metadata": {"steps": 10},
        }


class TensorGenerateTests(unittest.TestCase):
    def test_mapping_hook_is_one_generation_frame(self):
        async def collect():
            return [frame async for frame in _Backend().generate(None, {"value": 3})]

        self.assertEqual(
            asyncio.run(collect()),
            [{"normalized_actions": 3, "inference_metadata": {"steps": 10}}],
        )


if __name__ == "__main__":
    unittest.main()
