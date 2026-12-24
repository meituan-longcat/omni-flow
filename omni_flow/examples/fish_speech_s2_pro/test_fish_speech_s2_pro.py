import contextlib
import io
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from omni_flow.compute_flow.decoder.audio_decoder import CodecChunk, StreamKey
from omni_flow.compute_flow.llm.tts.test_support import (
    complete_tts_request_cache_config,
)
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.graph import compile_graph
from omni_flow.examples.fish_speech_s2_pro.role_impl.decoder_hook import (
    FishSpeechS2ProAudioDecoderHook,
)
from omni_flow.examples.fish_speech_s2_pro.role_impl.reference_encoder_hook import (
    FishSpeechReferenceEncoderHook,
)
from omni_flow.examples.fish_speech_s2_pro.runtime.fish_speech.models.dac.modded_dac import (
    ModelArgs,
    WindowLimitedTransformer,
)
from omni_flow.examples.fish_speech_s2_pro.runtime.fish_speech.models.text2semantic.configuration import (
    FishQwen3Config,
    FishQwen3OmniConfig,
)


class _DecoderCodec:
    frame_length = 2
    sample_rate = 44100

    def from_indices(self, codes):
        return codes[:, :1].repeat_interleave(self.frame_length, dim=-1).float()


def test_fish_dac_uses_shared_rmsnorm_for_channels_first_input():
    config = ModelArgs(
        block_size=16,
        n_layer=1,
        n_head=2,
        dim=8,
        intermediate_size=16,
        n_local_heads=2,
        head_dim=4,
        dropout_rate=0.0,
        attn_dropout_rate=0.0,
        channels_first=True,
    )
    transformer = (
        WindowLimitedTransformer(
            config,
            input_dim=8,
            window_size=4,
            causal=True,
        )
        .eval()
        .to(dtype=torch.float32)
    )
    assert tuple(transformer.layers[0].attention_norm.state_dict()) == ("weight",)
    assert tuple(transformer.layers[0].ffn_norm.state_dict()) == ("weight",)
    assert tuple(transformer.norm.state_dict()) == ("weight",)
    seen_input_layouts = []

    def record_input_layout(_module, args):
        hidden_states = args[0]
        seen_input_layouts.append(
            (
                tuple(hidden_states.shape),
                hidden_states.stride(-1),
                hidden_states.is_contiguous(),
            )
        )

    hook = transformer.input_proj.register_forward_pre_hook(record_input_layout)
    try:
        output = transformer(torch.randn(2, 8, 5, dtype=torch.float32))
    finally:
        hook.remove()

    assert output.shape == (2, 8, 5)
    assert output.dtype == torch.float32
    assert seen_input_layouts == [((2, 5, 8), 1, True)]


def test_talker_request_cache_yaml_is_self_contained():
    config = yaml.safe_load(
        Path(__file__).with_name("config.yaml").read_text(encoding="utf-8")
    )

    assert config["talker"]["backend_params"]["request_cache_config"] == (
        complete_tts_request_cache_config(
            hidden_size=2560, audio_code_width=11, prefill_cuda_graph=True
        )
    )


def test_fish_decoder_retains_overlap():
    hook = FishSpeechS2ProAudioDecoderHook(
        "/unused",
        device=torch.device("cpu"),
        dtype=torch.float32,
        config={
            "num_codebooks": 2,
            "stream_overlap_tokens": 1,
            "stream_crossfade_samples": 0,
            "cuda_graph_frame_buckets": [4],
        },
        codec=_DecoderCodec(),
    )
    key = StreamKey("s", "r", "g", "fish", "e")
    state = hook.create_state({})
    chunk = CodecChunk(key, 0, torch.tensor([[100, 101], [1, 2], [3, 4]]))
    batch = hook.collate([chunk], [state])
    result = hook.split(hook.decode_batch(batch), batch)[0]
    hook.apply_result(state, chunk, result)
    assert state.total_tokens == 2
    assert state.retained_codes[0].shape == (2, 1)


def test_fish_decoder_eager_path_does_not_pad_to_graph_bucket():
    hook = FishSpeechS2ProAudioDecoderHook(
        "/unused",
        device=torch.device("cpu"),
        dtype=torch.float32,
        config={
            "num_codebooks": 2,
            "stream_overlap_tokens": 1,
            "cuda_graph_frame_buckets": [4, 8],
            "enable_cuda_graph": False,
        },
        codec=_DecoderCodec(),
    )
    key = StreamKey("s", "r", "g", "fish", "e")
    state = hook.create_state({})
    chunk = CodecChunk(
        key,
        0,
        torch.tensor([[100, 101, 102], [1, 2, 3], [4, 5, 6]]),
    )

    batch = hook.collate([chunk], [state])

    assert batch.tensors["codes"].shape == (1, 2, 3)
    assert batch.metadata["frames"] == 3
    assert hook.graph_key(batch) is None


def test_fish_decoder_graph_key_uses_exact_runtime_shape():
    hook = FishSpeechS2ProAudioDecoderHook(
        "/unused",
        device=torch.device("cpu"),
        dtype=torch.float32,
        config={"num_codebooks": 2, "enable_cuda_graph": True},
        codec=_DecoderCodec(),
    )
    key = StreamKey("s", "r", "g", "fish", "e")
    state = hook.create_state({})
    codes = torch.zeros(40, 3, dtype=torch.long)
    batch = hook.collate([CodecChunk(key, 0, codes)], [state])

    assert hook.graph_key(batch) == hook._graph_key(1, 40, torch.long)


class _EncoderCodec:
    frame_length = 2
    sample_rate = 16000

    def __init__(self):
        self.calls = 0

    def encode(self, waveforms, lengths):
        self.calls += 1
        frames = waveforms.shape[-1] // 2
        return torch.zeros(waveforms.shape[0], 2, frames, dtype=torch.long), None


def test_fish_reference_encoder_batches_once():
    codec = _EncoderCodec()
    hook = FishSpeechReferenceEncoderHook(
        "/model",
        device=torch.device("cpu"),
        dtype=torch.float32,
        config={"model_revision": "r1"},
        codec=codec,
    )
    prepared = [
        hook.prepare(torch.arange(5).numpy().astype("float32"), {"ref_text": "a"}),
        hook.prepare(torch.arange(8).numpy().astype("float32"), {"ref_text": "b"}),
    ]
    batch = hook.collate(prepared)
    artifacts = hook.split(hook.forward(batch), batch)
    assert codec.calls == 1
    assert [item.frame_count for item in artifacts] == [3, 4]
    assert artifacts[0].cache_key != artifacts[1].cache_key


def test_fish_graph_builds():
    graph = Path(__file__).with_name("graph.py")
    with contextlib.redirect_stdout(io.StringIO()):
        plan = compile_graph(
            GraphParser(str(graph), cur_role=None).structured_graph
        )
    assert len(plan.nodes) == 4
    assert "entry.interface.parse_request" in plan.nodes
    assert "talker.interface.prepare_conditioning" not in plan.nodes
    assert "talker.interface.embedding_lookup" not in plan.nodes
    assert "talker.interface.join_input" not in plan.nodes
    assert "talker.interface.generate" in plan.nodes


def test_fish_text_config_exposes_native_sglang_aliases():
    config = FishQwen3Config(
        dim=2560,
        n_layer=36,
        n_head=32,
        n_local_heads=8,
        max_seq_len=32768,
        norm_eps=1e-6,
        rope_base=1_000_000,
    )

    assert config.hidden_size == 2560
    assert config.num_hidden_layers == 36
    assert config.num_attention_heads == 32
    assert config.num_key_value_heads == 8
    assert config.max_position_embeddings == 32768
    assert config.rms_norm_eps == 1e-6
    assert config.rope_theta == 1_000_000
    root_config = FishQwen3OmniConfig(text_config=config)
    assert root_config.architectures == ["S2ProSGLangTextModel"]


def test_fish_decode_feedback_uses_native_hidden_size(monkeypatch):
    from omni_flow.examples.fish_speech_s2_pro.role_impl import modeling

    model = modeling.S2ProSGLangTextModel.__new__(modeling.S2ProSGLangTextModel)
    torch.nn.Module.__init__(model)
    model.hidden_size = 2560
    assert not hasattr(model, "config")

    monkeypatch.setattr(
        modeling.S2ProSGLangTextModel,
        "_load_control_buffers",
        lambda self, forward_batch: None,
    )
    observed = {}

    def resolve_feedback(input_ids, forward_batch, *, hidden_size, input_embeds=None):
        observed["hidden_size"] = hidden_size
        return torch.zeros(input_ids.numel(), hidden_size)

    monkeypatch.setattr(
        modeling, "resolve_decode_feedback_embeddings", resolve_feedback
    )
    monkeypatch.setattr(
        modeling._BaseFishModel,
        "forward",
        lambda self, input_ids, positions, forward_batch, input_embeds=None: (
            input_embeds
        ),
    )
    forward_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_extend=lambda: False,
            is_decode=lambda: True,
        )
    )

    output = model.forward(torch.tensor([1, 2]), torch.tensor([0, 1]), forward_batch)

    assert observed["hidden_size"] == 2560
    assert output.shape == (2, 2560)
