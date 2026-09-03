from __future__ import annotations

from pathlib import Path

import yaml

from omni_flow.examples.qwen3_asr.role_impl.audio_encoder import (
    Qwen3ASRAudioEncoderHook,
    _checkpoint_audio_shards,
    qwen3_asr_audio_token_lengths,
)


def test_audio_length_math_matches_100_frame_windows():
    lengths = qwen3_asr_audio_token_lengths([1, 8, 100, 101, 200])
    assert lengths.tolist() == [1, 1, 13, 14, 26]


def test_hook_class_is_model_owned():
    assert Qwen3ASRAudioEncoderHook.__module__.startswith(
        "omni_flow.examples.qwen3_asr"
    )


def test_checkpoint_shards_only_include_audio_weights(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text(
        """{
          "weight_map": {
            "thinker.audio_tower.layers.0.fc1.weight": "audio.safetensors",
            "thinker.model.layers.0.mlp.weight": "text.safetensors"
          }
        }""",
        encoding="utf-8",
    )

    assert _checkpoint_audio_shards(tmp_path) == [tmp_path / "audio.safetensors"]


def test_graph_enables_framework_dynamic_batching():
    graph_path = Path(__file__).parents[1] / "graph.py"
    source = graph_path.read_text(encoding="utf-8")
    assert "audio_encoder.encode" in source
    assert "BatchingStrategy.DynamicBatching" in source


def test_variable_length_sdpa_transformer_stays_eager():
    config_path = Path(__file__).parents[1] / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    audio = config["audio_encoder"]

    assert audio["dynamic_batching"]["encode"]["max_batch_size"] == 16
    assert audio["backend_params"]["compile"]["enabled"] is False
