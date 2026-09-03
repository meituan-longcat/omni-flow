"""Static VLA graph ABI checks that do not require GPU serving dependencies."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]


def _calls(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    result = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        owner = node.func.value
        if isinstance(owner, ast.Name):
            result.append(f"{owner.id}.{node.func.attr}")
    return result


class GraphContractTests(unittest.TestCase):
    def test_smolvla_expands_llm_diffusion_and_decoder(self):
        calls = _calls(ROOT / "smolvla" / "graph.py")
        self.assertIn("llm.parse_request", calls)
        self.assertIn("vision_encoder.encode", calls)
        self.assertIn("llm.join_input", calls)
        self.assertIn("llm.generate", calls)
        self.assertIn("diffusion.generate", calls)
        self.assertIn("action_decoder.decode", calls)

    def test_all_vla_graphs_join_without_embedding_lookup_node(self):
        for path in (
            ROOT / "smolvla" / "graph.py",
            ROOT / "openvla" / "graph.py",
            ROOT / "openvla" / "graph_oft.py",
        ):
            calls = _calls(path)
            self.assertIn("llm.join_input", calls, path.name)
            self.assertNotIn("llm.embedding_lookup", calls, path.name)
            self.assertIn("action_decoder.decode", calls, path.name)

    def test_oft_l1_has_no_diffusion(self):
        calls = _calls(ROOT / "openvla" / "graph_oft.py")
        self.assertIn("llm.generate", calls)
        self.assertIn("action_decoder.decode", calls)
        self.assertNotIn("diffusion.generate", calls)

    def test_removed_model_specific_graph_interfaces(self):
        forbidden = {
            "processor.prepare",
            "processor.finalize",
            "policy.predict",
            "llm.prefill",
            "llm.extract_action_features",
            "diffusion.generate_actions",
        }
        graph_paths = [
            ROOT / "smolvla" / "graph.py",
            ROOT / "openvla" / "graph_oft.py",
        ]
        for path in graph_paths:
            self.assertTrue(forbidden.isdisjoint(_calls(path)), path.name)

    def test_control_ticks_do_not_bind_conversation_history(self):
        graph_paths = [
            ROOT / "smolvla" / "graph.py",
            ROOT / "openvla" / "graph_oft.py",
        ]
        for path in graph_paths:
            source = path.read_text(encoding="utf-8")
            self.assertNotIn("history_info", source, path.name)

    def test_smolvla_prefix_kv_uses_global_parameter_not_graph_tensor(self):
        source = (ROOT / "smolvla" / "graph.py").read_text(encoding="utf-8")
        self.assertIn(
            "kv_cache = GlobalParameters(recomputable=False)", source,
        )
        self.assertIn("global_parameters=[kv_cache]", source)
        self.assertNotIn("packed_prefix_kv", source)


if __name__ == "__main__":
    unittest.main()
