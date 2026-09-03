from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import pytest

from omni_flow.compute_flow.encoder.audio_encoder.base import (
    AudioEncoderBatch,
    AudioEncoderHook,
)
from omni_flow.examples.llama_moe_asr.encoder.adaptor import LongCatSAdaptor
from omni_flow.examples.llama_moe_asr.encoder.encoder import (
    AudioDFSMNConfig,
    AudioDFSMNEncoder,
    AudioEncoderModelOutput,
    AudioTransformerConfig,
    AudioTransformerEncoder,
    AudioVGGTFConfig,
    VGGTFEncoder,
)
from omni_flow.examples.llama_moe_asr.encoder.fbank import DFSMNFeatureProcessor
from omni_flow.examples.llama_moe_asr.role_impl.audio_encoder import (
    LlamaMoEASRAudioEncoderHook,
    _normalize_prompt_ids,
)


def test_dfsmn_preserves_batch_and_valid_mask():
    model = AudioDFSMNEncoder(
        AudioDFSMNConfig(
            input_size=4,
            hidden_size=8,
            proj_size=4,
            nlayer=1,
            ndnn=0,
            left_order=1,
            num_right_layers=0,
            dropout=0.0,
        )
    ).eval()
    features = torch.randn(2, 5, 4)
    mask = torch.tensor(
        [[True, True, True, True, True], [True, True, True, False, False]]
    )

    output = model(features, mask)

    assert isinstance(output, AudioEncoderModelOutput)
    assert output.last_hidden_state.shape == (2, 5, 4)
    assert torch.equal(output.attention_mask, mask)
    torch.testing.assert_close(output.last_hidden_state[1, 3:], torch.zeros(2, 4))


def test_feature_processor_runs_variable_length_waveforms_as_one_batch():
    processor = DFSMNFeatureProcessor(
        fbank={
            "dither": 0.0,
            "frame_length": 25,
            "frame_shift": 10,
            "preemphasis": 0.97,
            "freq": 16000,
            "high_freq": -200,
            "low_freq": 40,
            "num_mel_bins": 8,
        },
        delta={"delta_order": 0, "window_size": 2},
        cmvn={"global_cmvn": ""},
        splice={
            "left": 0,
            "right": 0,
            "stride": 1,
            "random_start": False,
            "seed": 0,
        },
    ).eval()
    lengths = torch.tensor([3200, 2400, 1600], dtype=torch.int32)
    waveforms = torch.randn(3, 3200)

    features, feature_lengths = processor(waveforms, lengths)

    assert features.shape[0] == 3
    assert feature_lengths.shape == (3,)
    assert feature_lengths.tolist() == sorted(feature_lengths.tolist(), reverse=True)


def test_transformer_preserves_batch_and_valid_mask():
    model = AudioTransformerEncoder(
        AudioTransformerConfig(
            input_size=4,
            hidden_size=8,
            ffn_hidden_size=16,
            num_attention_heads=2,
            num_query_groups=1,
            nlayer=1,
        )
    ).eval()
    features = torch.randn(2, 5, 4)
    mask = torch.tensor(
        [[True, True, True, True, True], [True, True, True, False, False]]
    )

    output = model(features, mask)

    assert output.last_hidden_state.shape == (2, 5, 8)
    assert torch.equal(output.attention_mask, mask)


def test_vggtf_accepts_common_attention_mask_contract():
    model = VGGTFEncoder(
        AudioVGGTFConfig(
            feat_dim=8,
            nhead=2,
            d_model=8,
            dim_feedforward=16,
            num_encoder_layers=1,
            num_conv_layers=2,
            conv2d_stride="2,2",
            dropout=0.0,
        )
    ).eval()
    features = torch.randn(2, 12, 8)
    mask = torch.tensor(
        [
            [True] * 12,
            [True] * 8 + [False] * 4,
        ]
    )

    output = model(features, attention_mask=mask)

    assert output.last_hidden_state.shape[0] == 2
    assert output.last_hidden_state.shape[2] == 8
    assert output.attention_mask.shape == output.last_hidden_state.shape[:2]


class _FakeBatchEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.calls = 0

    def forward(self, features, attention_mask):
        self.calls += 1
        return AudioEncoderModelOutput(features, attention_mask)


class _CountingProjector(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, values):
        self.calls += 1
        return values


def test_adaptor_runs_encoder_and_projector_once_for_whole_batch():
    adaptor = LongCatSAdaptor.__new__(LongCatSAdaptor)
    nn.Module.__init__(adaptor)
    adaptor.audio_encoder = _FakeBatchEncoder()
    adaptor.audio_encoder_projector = _CountingProjector()
    adaptor.emb_mult = 1.0

    features = torch.arange(24, dtype=torch.float32).reshape(3, 4, 2)
    mask = torch.tensor(
        [
            [True, True, True, True],
            [True, True, True, False],
            [True, True, False, False],
        ]
    )

    output = adaptor(features, mask)

    assert adaptor.audio_encoder.calls == 1
    assert adaptor.audio_encoder_projector.calls == 1
    assert output.last_hidden_state.shape == (3, 4, 2)
    assert torch.equal(output.attention_mask, mask)


class _CountingFeatureProcessor(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, waveforms, lengths):
        self.calls += 1
        return waveforms.unsqueeze(-1), lengths


class _CountingAdaptor(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, features, attention_mask):
        self.calls += 1
        return AudioEncoderModelOutput(features, attention_mask)


def test_hook_collate_and_forward_do_not_loop_over_requests():
    hook = LlamaMoEASRAudioEncoderHook.__new__(LlamaMoEASRAudioEncoderHook)
    AudioEncoderHook.__init__(
        hook,
        "unused",
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    hook.feature_device = torch.device("cpu")
    hook.feature_buckets = []
    hook.audio_processor = _CountingFeatureProcessor()
    hook.audio_adaptor = _CountingAdaptor()
    prepared = [
        {"waveform": torch.arange(length, dtype=torch.float32), "prompt_ids": []}
        for length in (5, 3, 4)
    ]

    batch = hook.collate(prepared)
    output = hook.forward(batch)

    assert hook.audio_processor.calls == 1
    assert hook.audio_adaptor.calls == 1
    assert output[0].shape == (3, 5, 1)


def _cpu_hook_without_checkpoint() -> LlamaMoEASRAudioEncoderHook:
    hook = LlamaMoEASRAudioEncoderHook.__new__(LlamaMoEASRAudioEncoderHook)
    AudioEncoderHook.__init__(
        hook,
        "unused",
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    hook.embed_table = torch.arange(32, dtype=torch.float32).reshape(16, 2)
    hook.t_user = 1
    hook.t_audio_start = 2
    hook.t_audio_end = 3
    hook.t_assistant = 4
    hook.capture_batch_sizes = {1, 2, 4}
    hook.feature_buckets = [8, 16]
    return hook


def test_hook_split_restores_boundaries_before_adding_prompt_tokens():
    hook = _cpu_hook_without_checkpoint()
    embeddings = torch.tensor(
        [
            [[10.0, 11.0], [12.0, 13.0], [99.0, 99.0]],
            [[20.0, 21.0], [98.0, 98.0], [97.0, 97.0]],
        ]
    )
    output_mask = torch.tensor([[True, True, False], [True, False, False]])
    batch = AudioEncoderBatch(
        tensors={},
        lengths=torch.tensor([2, 1]),
        metadata={"prompt_ids": [[5], []]},
    )

    results = hook.split((embeddings, output_mask), batch)

    assert [result.token_count for result in results] == [7, 5]
    assert [result.metadata["acoustic_token_count"] for result in results] == [
        2,
        1,
    ]
    torch.testing.assert_close(results[0].embedding[3:5], embeddings[0, :2])
    torch.testing.assert_close(results[1].embedding[2:3], embeddings[1, :1])


def test_prompt_ids_accept_tensor_and_json_list():
    assert _normalize_prompt_ids(torch.tensor([1, 2])) == [1, 2]
    assert _normalize_prompt_ids("[3, 4]") == [3, 4]
    with pytest.raises(ValueError):
        _normalize_prompt_ids("not-json")


def test_graph_and_config_enable_shared_dynamic_batching_hook():
    root = Path(__file__).parents[1]
    for graph_name in ("graph.py", "graph_history.py"):
        source = (root / graph_name).read_text(encoding="utf-8")
        assert "BatchingStrategy.DynamicBatching" in source
    for config_name in (
        "config.yaml",
        "config_history.yaml",
        "config_npu.yaml",
    ):
        source = (root / config_name).read_text(encoding="utf-8")
        assert "LlamaMoEASRAudioEncoderHook" in source
        assert "dynamic_batching:" in source
        assert "use_sglang_hash_ids" not in source
        assert '"history_input_ids,int32,1"' in source
