from __future__ import annotations

from types import SimpleNamespace

import torch
from PIL import Image

from omni_flow.examples.minicpmo_4_5.role_impl import encoders
from omni_flow.examples.minicpmo_4_5.role_impl.encoders import (
    _WhisperAttentionCompat,
)
from omni_flow.examples.minicpmo_4_5.role_impl.modeling.encoders import (
    _expand_sincos_2d,
    _sincos_2d,
)


class _Transformers5Attention(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.received_cache = None

    def forward(self, hidden_states, past_key_values=None, **kwargs):
        del kwargs
        self.received_cache = past_key_values
        return hidden_states + 1, None


class _LegacyAttention(torch.nn.Module):
    def forward(self, hidden_states, past_key_value=None, **kwargs):
        del kwargs
        return hidden_states + 1, None, past_key_value


def test_whisper_attention_compat_adapts_transformers5_contract():
    attention = _Transformers5Attention()
    adapter = _WhisperAttentionCompat(attention)
    cache = object()
    hidden, weights, returned_cache = adapter(
        torch.tensor([1]), past_key_value=cache
    )
    assert hidden.tolist() == [2]
    assert weights is None
    assert attention.received_cache is cache
    assert returned_cache is cache


def test_whisper_attention_compat_preserves_legacy_contract():
    adapter = _WhisperAttentionCompat(_LegacyAttention())
    cache = object()
    hidden, weights, returned_cache = adapter(
        torch.tensor([1]), past_key_value=cache
    )
    assert hidden.tolist() == [2]
    assert weights is None
    assert returned_cache is cache


def test_video_loader_delegates_bounded_sampling_to_shared_decoder(monkeypatch):
    decoded = [Image.new("RGB", (index + 1, 2)) for index in range(6)]
    seen = []

    def _decode(payload, **kwargs):
        seen.append((payload, kwargs))
        return [decoded[0], decoded[2], decoded[-1]]

    monkeypatch.setattr(encoders, "load_video_frames", _decode)
    frames = encoders._load_video_frames("encoded-video", max_frames=3)

    assert seen == [
        (
            "encoded-video",
            {"max_frames": 3, "min_frames": 1, "frame_factor": 1},
        )
    ]
    assert len(frames) == 3
    assert frames[0] is decoded[0]
    assert frames[-1] is decoded[-1]


def test_resampler_position_cache_expands_for_large_aspect_ratios():
    original = _sincos_2d(16, 2, 3).to(torch.bfloat16)

    expanded = _expand_sincos_2d(original, 16, 4, 5)

    assert expanded.shape == (4, 5, 16)
    assert expanded.dtype == original.dtype
    assert expanded.device == original.device
    torch.testing.assert_close(expanded[:2, :3], original)


def test_resampler_position_cache_reuses_sufficient_table():
    original = _sincos_2d(16, 4, 5)

    assert _expand_sincos_2d(original, 16, 3, 5) is original


def test_audio_compile_warmup_reuses_real_encoder_layout_and_batches():
    from omni_flow.compute_flow.encoder.audio_encoder.role import BatchedAudioEncoderRole
    from omni_flow.examples.minicpmo_4_5.role_impl.modeling.encoders import MiniCPMWhisperEncoder

    config = SimpleNamespace(
        d_model=8, num_mel_bins=4, max_source_positions=64, encoder_layers=1,
        encoder_attention_heads=2, encoder_ffn_dim=16, activation_function="gelu",
    )
    tower = MiniCPMWhisperEncoder(config, device="cpu", dtype=torch.float32).eval()
    for parameter in tower.parameters():
        torch.nn.init.normal_(parameter, std=0.03)
    tower.requires_grad_(False)
    hook = SimpleNamespace(apm=tower, audio_config=config, config={"compile_transformer_tokens": 11})
    graphs = []

    def backend(graph, _inputs):
        graphs.append(graph)
        return graph.forward

    role = SimpleNamespace(
        device=torch.device("cpu"),
        hook=SimpleNamespace(compile_specs=lambda: encoders.MiniCPMO45AudioEncoderHook.compile_specs(hook)),
    )
    eager = tower.forward_transformer
    with torch.enable_grad():
        BatchedAudioEncoderRole._initialize_compile_runtime(
            role, {"enabled": True, "backend": backend, "dynamic": True, "fallback_to_eager": False}, {},
        )
    warmed_graphs = len(graphs)
    assert warmed_graphs > 0
    with torch.inference_mode():
        for batch, feature_frames in ((1, 21), (2, 21), (3, 25)):
            features = torch.randn(batch, 4, feature_frames)
            tokens = (feature_frames + 1) // 2
            mask = torch.zeros(batch, 1, tokens, tokens)
            actual = tower(features, mask)
            compiled = tower._transformer
            tower.install_transformer(eager)
            expected = tower(features, mask)
            tower.install_transformer(compiled)
            torch.testing.assert_close(actual, expected)
            assert len(graphs) == warmed_graphs, "first request recompiled after startup warmup"
