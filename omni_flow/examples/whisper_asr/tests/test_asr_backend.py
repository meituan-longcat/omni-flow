from __future__ import annotations

import asyncio
import contextlib
import io
import inspect
import json
from array import array
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from omni_flow.compute_flow.utils.modeling import (
    PackedAttentionBackend,
    materialize_packed_sequence_metadata,
    register_attention_backend,
)
from omni_flow.compute_flow.llm.llm_backend import SglangBackend
from omni_flow.examples.whisper_asr.role_impl.asr_backend import (
    WhisperSglangBackend,
)
from omni_flow.examples.whisper_asr.role_impl.audio_encoder import (
    WhisperAudioEncoderHook,
    _load_whisper_encoder,
)
from omni_flow.examples.whisper_asr.role_impl.modeling.processor import (
    WhisperPrecomputedEncoderProcessor,
)
from omni_flow.examples.whisper_asr.role_impl.modeling.audio_encoder import (
    ParallelWhisperEncoder,
)
from omni_flow.examples.whisper_asr.role_impl.modeling.whisper import (
    WhisperForConditionalGeneration,
)


class _Tokenizer:
    def get_vocab(self):
        return {
            "<|en|>": 1,
            "<|zh|>": 2,
            "<|transcribe|>": 3,
            "<|translate|>": 4,
            "<|notimestamps|>": 5,
            "<|0.00|>": 6,
        }
    def convert_tokens_to_ids(self, token):
        return self.get_vocab()[token]


class _Memory:
    @staticmethod
    def get_real_tensor(value):
        return value

    @staticmethod
    async def get_real_tensor_async(value):
        return value

    @staticmethod
    def wrap_output_for_return(value):
        return value

    @staticmethod
    async def wrap_output_for_return_async(value):
        return value


def test_split_adapters_are_model_owned():
    assert WhisperSglangBackend.__module__.startswith("omni_flow.examples.whisper_asr")
    assert WhisperAudioEncoderHook.__module__.startswith(
        "omni_flow.examples.whisper_asr"
    )
    assert WhisperForConditionalGeneration.__module__.endswith("modeling.whisper")
    assert "generate" not in WhisperSglangBackend.__dict__


def test_graph_has_batched_encoder_and_native_streaming_decoder():
    source = (Path(__file__).parents[1] / "graph.py").read_text(encoding="utf-8")
    assert "audio_encoder.encode" in source
    assert "BatchingStrategy.DynamicBatching" in source
    assert "decoder.generate" in source
    assert 'GlobalParameters(equivalent="kv_cache")' in source
    assert "global_parameters=[kv_cache]" in source
    assert "asr.transcribe" not in source

    from omni_flow.control_flow.sdk.graph import GraphParser
    from omni_flow.control_flow.sdk.graph import compile_graph

    with contextlib.redirect_stdout(io.StringIO()):
        plan = compile_graph(
            GraphParser(
                str(Path(__file__).parents[1] / "graph.py"), cur_role=None
            ).structured_graph
        )
    assert len(plan.nodes) == 4


def test_decoder_model_skips_encoder_and_uses_external_states():
    source = inspect.getsource(WhisperForConditionalGeneration.forward)
    assert "self.encoder(" not in source
    assert "self.decoder(" in source
    assert "encoder_hidden_states" in source
    assert "forward_mode.is_decode()" in source


def test_whisper_native_cache_padding_uses_feature_hash():
    model = WhisperForConditionalGeneration.__new__(
        WhisperForConditionalGeneration
    )
    model.config = SimpleNamespace(max_source_positions=3)

    class _Item:
        feature = torch.zeros(3, 4)
        precomputed_embeddings = None
        pad_value = None

        def set_pad_value(self):
            self.pad_value = 987654

    mm_inputs = SimpleNamespace(mm_items=[_Item()])
    from sglang.srt.managers.mm_utils import duplicate_pad_mm_input_ids

    original = array("q", [10, 20])
    padded = duplicate_pad_mm_input_ids(original, mm_inputs, model.pad_input_ids)
    assert padded == array("q", [987654] * 3 + [10, 20])
    assert original == array("q", [10, 20])
    assert mm_inputs.num_image_tokens == 3


def test_whisper_expanded_layout_skips_second_padding():
    model = WhisperForConditionalGeneration.__new__(WhisperForConditionalGeneration)
    model.config = SimpleNamespace(max_source_positions=3)

    class _Item:
        feature = torch.zeros(3, 4)
        precomputed_embeddings = None
        pad_value = None
        kv_layout_expanded = True

        def set_pad_value(self):
            self.pad_value = 987654

    mm_inputs = SimpleNamespace(mm_items=[_Item()])
    from sglang.srt.managers.mm_utils import duplicate_pad_mm_input_ids

    expanded = array("q", [0, 0, 0, 10, 20])
    padded = duplicate_pad_mm_input_ids(expanded, mm_inputs, model.pad_input_ids)
    assert padded == expanded
    assert padded is not expanded
    assert mm_inputs.num_image_tokens == 3


# Prefix expansion, content hashing and complete encoder KV reuse are tested
# against the production Rust adapter in whisper_asr/native/lib.rs.


def test_encoder_loader_never_constructs_full_seq2seq_model():
    source = inspect.getsource(_load_whisper_encoder)
    assert "WhisperEncoder" in source
    assert "AutoModelForSpeechSeq2Seq" not in source
    assert 'prefix = "model.encoder."' in source


def test_whisper_collate_materializes_fixed_encoder_metadata():
    hook = object.__new__(WhisperAudioEncoderHook)
    hook.device = torch.device("cpu")
    hook.dtype = torch.float32
    prepared = [
        {
            "input_features": torch.randn(3, 8),
            "attention_mask": torch.ones(8, dtype=torch.long),
        },
        {
            "input_features": torch.randn(3, 8),
            "attention_mask": torch.ones(8, dtype=torch.long),
        },
    ]

    batch = hook.collate(prepared)

    assert batch.metadata["fixed_encoder_tokens"] == 4
    assert batch.metadata["sequence_lengths"] == (4, 4)
    assert batch.tensors["__packed_sequence_starts"].tolist() == [0, 4]
    assert batch.tensors["__packed_sequence_lengths"].tolist() == [4, 4]
    assert batch.tensors["__packed_sequence_cu_seqlens"].tolist() == [0, 4, 8]

    observed = []

    class Encoder:
        def __call__(self, *, input_features, sequence_metadata):
            observed.append(sequence_metadata)
            return SimpleNamespace(last_hidden_state=input_features)

    hook.encoder = Encoder()
    hook.capture_batch_sizes = {2}
    hook.graph_key(batch)
    hook.graph_forward(batch.tensors)
    assert len(observed) == 1
    metadata = observed[0]
    assert metadata.sequence_lengths == (4, 4)
    assert metadata.starts is batch.tensors["__packed_sequence_starts"]
    assert metadata.lengths is batch.tensors["__packed_sequence_lengths"]
    assert metadata.cu_seqlens is batch.tensors["__packed_sequence_cu_seqlens"]


def test_parallel_whisper_encoder_reuses_precomputed_metadata_across_layers():
    observed_metadata = []

    class CaptureBackend(PackedAttentionBackend):
        name = "test_whisper_metadata"

        def forward(self, query, key, value, sequence_lengths, *, causal, scale):
            del key, value, causal, scale
            observed_metadata.append(sequence_lengths)
            return query

    register_attention_backend(
        "test_whisper_metadata", CaptureBackend, replace=True
    )
    config = SimpleNamespace(
        d_model=8,
        encoder_attention_heads=2,
        encoder_ffn_dim=16,
        activation_function="gelu",
        max_source_positions=4,
        num_mel_bins=3,
        encoder_layers=2,
    )
    encoder = ParallelWhisperEncoder(
        config,
        attention_backend="test_whisper_metadata",
        device=torch.device("cpu"),
        dtype=torch.float32,
    ).eval()
    features = torch.randn(2, 3, 8)
    metadata = materialize_packed_sequence_metadata(
        (4, 4), token_count=8, device=features.device
    )

    output = encoder(features, sequence_metadata=metadata)

    assert output.last_hidden_state.shape == (2, 4, 8)
    assert observed_metadata == [metadata, metadata]

    legacy_output = encoder(features)
    assert legacy_output.last_hidden_state.shape == (2, 4, 8)
    assert len(observed_metadata) == 4
    assert observed_metadata[2] is observed_metadata[3]


def test_parse_request_extracts_audio_and_serializes_controls():
    from omni_flow.examples.whisper_asr.role_impl.asr_backend_request import WhisperRequestParser

    role = WhisperRequestParser(
        SimpleNamespace(memory_manager=_Memory()), {},
        tokenizer=_Tokenizer(), model_config={"decoder_start_token_id": 10},
    )
    # This decoder-prefix fixture tests protocol fields, not native encoding.
    role._get_tokenizer = lambda: role.tokenizer
    request = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "audio_url",
                        "audio_url": {"url": "file:///tmp/example.wav"},
                    }
                ],
            }
        ],
        "language": "zh",
        "task": "translate",
        "sampling_params": {"max_new_tokens": 32, "temperature": 0.0},
    }
    from omni_flow.control_flow import native
    from omni_flow.compute_flow.entry.transforms import transform
    name, config = role.native_graph_config()
    assert name == "whisper.parse_request"
    frame = asyncio.run(transform(
        native().RustImplementation("whisper.prepare_request", config),
        {"input_request": json.dumps(request)},
    ))
    assert frame["audio"] == {"url": "file:///tmp/example.wav"}
    assert frame["input_ids"] == [10, 2, 4, 5]
    controls = json.loads(frame["sampling_params"])
    assert controls["language"] == "zh"
    assert controls["task"] == "translate"
    assert controls["max_new_tokens"] == 32
    assert controls["stream_interval"] == 1


def test_precomputed_processor_builds_whisper_decoder_prefix():
    processor = WhisperPrecomputedEncoderProcessor.__new__(
        WhisperPrecomputedEncoderProcessor
    )
    processor._tokenizer = _Tokenizer()
    processor.hf_config = SimpleNamespace(decoder_start_token_id=10)
    request = SimpleNamespace(sampling_params={"language": "en", "task": "translate"})
    output = asyncio.run(
        processor.process_mm_data_async(
            image_data=None,
            audio_data=[
                {
                    "format": "precomputed_embedding",
                    "feature": torch.zeros(8, 16),
                }
            ],
            input_text="",
            request_obj=request,
        )
    )
    assert output.input_ids == [10, 1, 4, 5]
    assert output.mm_items[0].feature.shape == (8, 16)
    assert "language" not in request.sampling_params
    assert "task" not in request.sampling_params


def test_precomputed_processor_preserves_expanded_global_kv_layout():
    processor = WhisperPrecomputedEncoderProcessor.__new__(WhisperPrecomputedEncoderProcessor)
    processor._tokenizer = _Tokenizer()
    processor.hf_config = SimpleNamespace(decoder_start_token_id=10)
    request = SimpleNamespace(sampling_params={"language": "en", "task": "translate"})
    expanded_ids = [0] * 8 + [10, 1, 4, 5]
    output = asyncio.run(
        processor.process_mm_data_async(
            image_data=None,
            audio_data=[{
                "format": "precomputed_embedding",
                "feature": torch.zeros(8, 16),
                "kv_layout_expanded": True,
                "encoder_pad_token_id": 0,
            }],
            input_text=expanded_ids,
            request_obj=request,
        )
    )
    assert output.input_ids == expanded_ids
    assert output.mm_items[0].kv_layout_expanded is True


def test_encoder_states_use_the_shared_generate_path():
    assert 'generate' not in vars(WhisperSglangBackend)
    assert '_generate_with_inputs' not in vars(WhisperSglangBackend)
    assert '_native_business_hook' in vars(WhisperSglangBackend)
    source = inspect.getsource(WhisperSglangBackend._install_native_generate)
    assert 'scheduler_multimodal_inputs' in source
    assert 'encoder_hidden_states' in source
    assert 'precomputed_embedding' not in source


def test_whisper_backend_reenables_sglang_multimodal_metadata():
    role = WhisperSglangBackend.__new__(WhisperSglangBackend)
    role.server_args = SimpleNamespace(
        enable_multimodal=False,
        disable_radix_cache=True,
        model_config=object(),
    )
    role._configure_server_args_before_model_metadata()
    assert role.server_args.enable_multimodal is True
    assert role.server_args.disable_radix_cache is False
    assert not hasattr(role.server_args, "model_config")


def test_whisper_decoder_prefill_keeps_each_encoder_range_atomic():
    config_path = Path(__file__).resolve().parents[1] / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    decoder = config["decoder"]["backend_params"]
    max_running = decoder["max_running_requests"]
    assert max_running >= 4
    assert config["entry"]["max_running_requests"] >= max_running
    # Whisper's native scheduler subtracts the complete encoder range from
    # every admitted request. A smaller chunk would truncate a request before
    # that subtraction and make extend_num_tokens negative.
    encoder_tokens = 1500
    decoder_prefix_tokens = 4
    assert decoder["chunked_prefill_size"] >= max_running * (
        encoder_tokens + decoder_prefix_tokens
    )
