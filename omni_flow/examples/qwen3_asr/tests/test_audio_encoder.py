from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
import pytest
from transformers import WhisperFeatureExtractor

from omni_flow.compute_flow.encoder.output import declared_output_device
from omni_flow.examples.qwen3_asr.role_impl.audio_encoder import (
    Qwen3ASRAudioEncoderHook,
    _checkpoint_audio_shards,
    qwen3_asr_audio_token_lengths,
    qwen3_asr_num_audio_tokens,
)


def test_audio_length_math_matches_100_frame_windows():
    lengths = qwen3_asr_audio_token_lengths([1, 8, 100, 101, 200])
    assert lengths.tolist() == [1, 1, 13, 14, 26]


@pytest.mark.parametrize("duration_s", [1, 32])
def test_prepare_preserves_audio_beyond_default_window(monkeypatch, duration_s):
    hook = object.__new__(Qwen3ASRAudioEncoderHook)
    hook.sample_rate = 16000
    hook.feature_extractor = WhisperFeatureExtractor(feature_size=128)
    waveform = np.zeros(duration_s * hook.sample_rate, dtype=np.float32)
    # Put a signal in the tail so this covers content, not just padded shape.
    waveform[-16000:] = np.sin(np.arange(16000) * 0.1)
    monkeypatch.setattr(
        "omni_flow.examples.qwen3_asr.role_impl.audio_encoder.load_audio",
        lambda payload, sample_rate: waveform,
    )
    prepared = hook.prepare("unused", {})
    assert prepared["input_features"].shape == (128, duration_s * 100)
    assert prepared["attention_mask"].sum().item() == duration_s * 100
    assert not prepared["input_features"][:, -50:].equal(
        prepared["input_features"][:, :50]
    )


def test_hook_class_is_model_owned():
    assert Qwen3ASRAudioEncoderHook.__module__.startswith(
        "omni_flow.examples.qwen3_asr"
    )


def test_request_media_is_materialized_before_audio_prepare():
    import asyncio
    import io
    import soundfile as sf
    from omni_flow.compute_flow.encoder.role import BatchedEncoderRoleBase

    hook = object.__new__(Qwen3ASRAudioEncoderHook)
    hook.sample_rate = 16000
    hook.feature_extractor = WhisperFeatureExtractor(feature_size=128)
    waveform = np.sin(np.arange(16000) * 0.1).astype(np.float32)
    output = io.BytesIO()
    sf.write(output, waveform, 16000, format="WAV", subtype="FLOAT")
    uri = "omniflow-media://v2/request-owned-audio"
    reads = []

    async def read(payload, *, request, session_id):
        reads.append((payload, request, session_id))
        return output.getvalue()

    owner = SimpleNamespace(hook=hook, _media_store=SimpleNamespace(
        materialize_encoder_payload_async=read))
    meta = SimpleNamespace(gc_id="audio-request", session_id="audio-session")

    async def run():
        payload = await BatchedEncoderRoleBase._materialize_encoder_payload(owner, uri, meta)
        return hook.prepare(payload, {})

    prepared = asyncio.run(run())
    assert reads == [(uri, meta.gc_id, meta.session_id)]
    np.testing.assert_array_equal(prepared["alignment_audio"].numpy(), waveform)
    assert prepared["attention_mask"].sum().item() == 100


def test_split_declares_audio_embedding_on_encoder_device():
    hook = object.__new__(Qwen3ASRAudioEncoderHook)
    batch = SimpleNamespace(
        lengths=torch.tensor([100, 200]),
        metadata={"alignment_audio": [torch.zeros(160), torch.ones(320)]},
    )
    output = torch.ones(39, 8)

    results = hook.split(output, batch)

    assert [result.token_count for result in results] == [13, 26]
    assert [result.auxiliary["alignment_audio"].numel() for result in results] == [160, 320]
    assert all(
        declared_output_device(result.embedding) == str(output.device)
        for result in results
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


def test_encoder_phase_diagnostics_preserve_forward(monkeypatch):
    from omni_flow.examples.qwen3_asr.role_impl.modeling.audio_encoder import Qwen3ASRAudioEncoder

    config = SimpleNamespace(
        d_model=16, downsample_hidden_size=4, n_window=50, n_window_infer=800,
        conv_chunksize=500, max_source_positions=1500, encoder_layers=1,
        encoder_attention_heads=2, encoder_ffn_dim=32, num_mel_bins=16,
        output_dim=16, activation_function="gelu",
    )
    torch.manual_seed(17)
    model = Qwen3ASRAudioEncoder(config, device="cpu", dtype=torch.float32).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.uniform_(-0.1, 0.1)
        features = torch.randn(16, 101)
        lengths = torch.tensor([101])
        monkeypatch.delenv("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS", raising=False)
        expected = model(features, feature_lens=lengths).last_hidden_state
        monkeypatch.setenv("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS", "1")
        actual = model(features, feature_lens=lengths).last_hidden_state
    assert actual.shape == (14, 16)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
