import asyncio
from types import SimpleNamespace

import pytest
import torch

from omni_flow.examples.qwen3_asr.role_impl.ctc import (
    Qwen3ForcedAligner, Qwen3TimestampProcessor, fix_timestamps,
)
from omni_flow.examples.qwen3_asr.role_impl.ctc_request import (
    timestamp_request_fields, encode_timestamps, decode_timestamps,
)
from omni_flow.examples.qwen3_asr.role_impl.forced_aligner_runtime import runtime_params


@pytest.mark.parametrize("source,expected", [
    ([], []),
    ([0, 80, 160, 80, 240, 320], [0, 80, 160, 160, 240, 320]),
    ([0, 80, 160, 999, 998, 240, 320], [0, 80, 160, 160, 240, 240, 320]),
    ([0, 100, 200, 900, 800, 700, 300, 400, 500, 600],
     [0, 100, 200, 225, 250, 275, 300, 400, 500, 600]),
    ([900, 800, 0, 80, 160, 40], [0, 0, 0, 80, 160, 160]),
    ([80, 80, 160], [80, 80, 160]),
])
def test_timestamp_repair(source, expected):
    assert fix_timestamps(source) == expected


def test_units_are_words_and_cjk_characters_not_bpe():
    processor = Qwen3TimestampProcessor()
    words, prompt = processor.encode("language Chinese<asr_text>你好world, don't a-b!<|im_end|>", "zh")
    assert words == ["你", "好", "world", "don't", "ab"]
    assert prompt.count("<timestamp>") == 10
    assert prompt.startswith("<|audio_start|><|audio_pad|><|audio_end|>你<timestamp><timestamp>")


def fake_aligner(classes=(1, 2, 3, 4), segment=80):
    calls = []
    def predict(prompt, waveform, expected_slots, *, resource_context):
        calls.append((prompt, waveform, expected_slots))
        return torch.tensor(classes)
    config = SimpleNamespace(
        timestamp_token_id=151705, timestamp_segment_time=segment,
        thinker_config=SimpleNamespace(model_type="qwen3_forced_aligner", classify_num=5000),
    )
    return Qwen3ForcedAligner(SimpleNamespace(config=config, predict=predict)), calls


@pytest.mark.parametrize("segment", [20, 80])
def test_time_classes_follow_checkpoint_resolution(segment):
    aligner, calls = fake_aligner(segment=segment)
    result = aligner.align(torch.zeros(16000), "Hello world!", "en")
    assert result == [
        {"text": "Hello", "start_time": segment / 1000, "end_time": segment * 2 / 1000},
        {"text": "world", "start_time": segment * 3 / 1000, "end_time": segment * 4 / 1000},
    ]
    assert len(calls) == 1 and calls[0][2] == 4
    assert calls[0][1].shape == (16000,)


def test_empty_transcript_skips_model_and_invalid_inputs_fail():
    aligner, calls = fake_aligner()
    assert aligner.align(torch.zeros(160), "...", "en") == []
    assert calls == []
    for audio, text, language in [
        (torch.zeros(0), "x", "en"),
        (torch.zeros(1, 160), "x", "en"),
        (torch.tensor([float("nan")]), "x", "en"),
        (torch.zeros(300 * 16000 + 1), "x", "en"),
        (torch.zeros(160), "x", "Arabic"),
    ]:
        with pytest.raises(ValueError):
            aligner.align(audio, text, language)


@pytest.mark.parametrize("classes", [(0,), (0, 5000), (0.5, 1.0)])
def test_invalid_class_predictions_fail(classes):
    aligner, _ = fake_aligner(classes)
    with pytest.raises(ValueError):
        aligner.align(torch.zeros(160), "Hello", "en")


def test_timestamp_request_aliases_and_scalar_transport():
    assert timestamp_request_fields({"language": "zh", "return_time_stamps": True}) == {
        "return_timestamps": True, "alignment_language": "Chinese",
    }
    with pytest.raises((TypeError, ValueError)):
        timestamp_request_fields({"return_timestamps": "true"})
    with pytest.raises(ValueError):
        timestamp_request_fields({"return_timestamps": True, "return_time_stamps": False})
    values = [{"content": "你好", "start_time": 80, "end_time": 160}]
    assert decode_timestamps(encode_timestamps(values)) == values


def test_runtime_cannot_accidentally_enable_diffusion_attention():
    raw = {"thinker_config": {"text_config": {"hidden_size": 1024}}}
    params = runtime_params("/models/aligner", raw, torch.device("cuda:0"), torch.bfloat16)
    assert params["chunked_prefill_size"] > 0
    assert params["disable_cuda_graph"]
    assert params["enable_request_cache"] == 1
    assert params["enable_omni_kv_cache"] == 0
    assert params["json_model_override_args"]["omni_architectures"] == ["Qwen3ForcedAlignerForClassification"]
    with pytest.raises(ValueError, match="causal"):
        runtime_params("/models/aligner", raw, torch.device("cuda:0"), torch.bfloat16, {"chunked_prefill_size": -1})


def test_sglang_model_reads_same_position_and_overlays_audio(monkeypatch):
    from omni_flow.examples.qwen3_asr.role_impl.modeling.qwen3_forced_aligner import Qwen3ForcedAlignerForClassification
    from sglang.srt.models.qwen3 import Qwen3ForCausalLM

    assert issubclass(Qwen3ForcedAlignerForClassification, Qwen3ForCausalLM)
    model = object.__new__(Qwen3ForcedAlignerForClassification)
    torch.nn.Module.__init__(model)
    model.timestamp_token_id = 5
    model.audio_token_id = 4
    class Backbone(torch.nn.Module):
        def embed_tokens(self, ids):
            return torch.zeros(len(ids), 3)
        def forward(self, ids, positions, batch, embeddings):
            assert torch.equal(embeddings[ids == 4], torch.tensor([[7., 8., 9.]]))
            # Non-slot neighbours deliberately have different predictions.
            return torch.tensor([[8., 0., 0.], [0., 0., 9.], [0., 9., 0.], [9., 0., 0.], [0., 0., 9.]])
    model.model = Backbone()
    model.lm_head = torch.nn.Identity()
    ids = torch.tensor([4, 3, 5, 3, 5])
    batch = SimpleNamespace(extra={"alignment_audio_embeds": torch.tensor([[7., 8., 9.]])})
    result = model(ids, torch.arange(5), batch)
    assert result.next_token_logits is None
    assert result.hidden_states.tolist() == [[1], [2]]


def test_split_preserves_individual_waveforms():
    from omni_flow.examples.qwen3_asr.role_impl.audio_encoder import Qwen3ASRAudioEncoderHook
    hook = object.__new__(Qwen3ASRAudioEncoderHook)
    hook.device, hook.dtype = torch.device("cpu"), torch.float32
    prepared = [
        {"input_features": torch.zeros(128, n), "attention_mask": torch.ones(n), "alignment_audio": torch.arange(n * 160)}
        for n in (100, 200)
    ]
    batch = hook.collate(prepared)
    results = hook.split(torch.zeros(39, 16), batch)
    assert [r.auxiliary["alignment_audio"].numel() for r in results] == [16000, 32000]
    assert [r.token_count for r in results] == [13, 26]


def test_disabled_alignment_does_not_require_model():
    from omni_flow.examples.qwen3_asr.role_impl.audio_encoder import Qwen3ASRAudioEncoderHook
    hook = object.__new__(Qwen3ASRAudioEncoderHook)
    assert asyncio.run(hook.align_async({"return_timestamps": [False]}, resource_context=None)) == {"timestamps": None}
    hook.forced_aligner = None
    with pytest.raises(ValueError, match="enabled=true"):
        asyncio.run(hook.align_async({"return_timestamps": True}, resource_context=None))
