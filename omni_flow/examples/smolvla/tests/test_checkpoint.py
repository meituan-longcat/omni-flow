from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from omni_flow.examples.smolvla.checkpoint import load_smolvla_checkpoint
from omni_flow.compute_flow.llm.vla.contracts import VLAContractError


class SmolVLACheckpointTests(unittest.TestCase):
    def _checkpoint(self, root: Path):
        (root / "config.json").write_text(
            '{"type":"smolvla","chunk_size":4,"max_action_dim":8,'
            '"input_features":{"observation.state":{"shape":[2]},'
            '"observation.images.front":{"shape":[3,16,16]}},'
            '"output_features":{"action":{"shape":[2]}}}',
            encoding="utf-8",
        )
        save_file({"weight": torch.ones(1)}, root / "model.safetensors")
        tensors = {
            "robot.buffer.action.mean": torch.tensor([1.0, 2.0]),
            "robot.buffer.action.std": torch.tensor([3.0, 4.0]),
        }
        save_file(tensors, root / "policy_preprocessor_step_5_normalizer_processor.safetensors")
        save_file(tensors, root / "policy_postprocessor_step_0_unnormalizer_processor.safetensors")

    def test_loads_shape_and_processor_stats(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._checkpoint(root)
            checkpoint = load_smolvla_checkpoint(root)
            self.assertEqual(checkpoint.camera_names, ("front",))
            self.assertEqual(checkpoint.state_dim, 2)
            self.assertEqual(checkpoint.action_dim, 2)
            key, stats = checkpoint.select_action_stats(None)
            self.assertEqual(key, "robot")
            self.assertEqual(stats["std"], (3.0, 4.0))

    def test_requires_key_for_multi_embodiment_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._checkpoint(root)
            extra = {
                "a.buffer.action.mean": torch.ones(2),
                "a.buffer.action.std": torch.ones(2),
                "b.buffer.action.mean": torch.ones(2),
                "b.buffer.action.std": torch.ones(2),
            }
            save_file(extra, root / "policy_postprocessor_step_0_unnormalizer_processor.safetensors")
            with self.assertRaises(VLAContractError):
                load_smolvla_checkpoint(root).select_action_stats(None)


if __name__ == "__main__":
    unittest.main()
