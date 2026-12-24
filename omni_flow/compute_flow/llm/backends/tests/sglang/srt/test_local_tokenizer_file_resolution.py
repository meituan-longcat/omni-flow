"""Local optional tokenizer files never become Hub repository IDs."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sglang.srt.hf_transformers.common import _resolve_local_or_cached_file
from sglang.srt.hf_transformers.tokenizer import _load_tokenizer_by_declared_class


class LocalTokenizerResolutionTest(unittest.TestCase):
    def test_optional_local_file_missing_and_present(self):
        with tempfile.TemporaryDirectory() as root:
            with patch("huggingface_hub.hf_hub_download", side_effect=AssertionError("unexpected Hub lookup")):
                with self.assertRaises(FileNotFoundError):
                    _resolve_local_or_cached_file(root, "tokenizer_config.json")
                self.assertIsNone(_load_tokenizer_by_declared_class(root))
                config = Path(root) / "tokenizer_config.json"
                config.write_text("{}")
                self.assertEqual(_resolve_local_or_cached_file(root, config.name), str(config))

    def test_repository_still_uses_offline_cache_and_revision(self):
        with patch("huggingface_hub.hf_hub_download", return_value="/cached/config.json") as hub:
            self.assertEqual(_resolve_local_or_cached_file("org/model", "config.json", "rev"), "/cached/config.json")
            hub.assert_called_once_with("org/model", "config.json", revision="rev", local_files_only=True)


if __name__ == "__main__":
    unittest.main()
