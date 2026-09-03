from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from omni_flow.examples.openvla.checkpoint_oft import (
    OpenVLAOFTCheckpoint,
    load_openvla_oft_checkpoint,
)


class OpenVLAOFTCheckpointTests(unittest.TestCase):
    def test_metadata_can_be_validated_while_model_shards_download(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(
                json.dumps({"architectures": ["OpenVLAForActionPrediction"]})
            )
            (root / "dataset_statistics.json").write_text(
                json.dumps({"robot": {"action": {"q01": [0], "q99": [1]}}})
            )
            torch.save({"weight": torch.ones(1)}, root / "action_head--1_checkpoint.pt")
            checkpoint = load_openvla_oft_checkpoint(
                root, require_model_weights=False
            )
            key, stats = checkpoint.select_stats(None)
            self.assertEqual(key, "robot")
            self.assertIn("action", stats)

    def test_loader_contract_has_no_adapter_side_channel(self):
        fields = set(OpenVLAOFTCheckpoint.__dataclass_fields__)
        self.assertEqual(
            fields,
            {
                "root",
                "config",
                "dataset_stats",
                "action_head_path",
                "proprio_projector_path",
            },
        )


if __name__ == "__main__":
    unittest.main()
