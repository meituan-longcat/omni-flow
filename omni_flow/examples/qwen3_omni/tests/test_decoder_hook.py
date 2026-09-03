from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.decoder.audio_decoder.types import CodecChunk, StreamKey
from omni_flow.examples.qwen3_omni.role_impl.decoder_hook import (
    Qwen3OmniCode2WavHook,
    _Code2WavState,
)


class _FakeCode2Wav(torch.nn.Module):
    total_upsample = 3

    def forward(self, codes):
        batch, _, frames = codes.shape
        rows = torch.arange(
            batch * frames * self.total_upsample, dtype=torch.float32
        )
        return rows.reshape(batch, 1, frames * self.total_upsample)


def _chunk(sequence_no, frames, *, final=False, metadata=None):
    return CodecChunk(
        stream_key=StreamKey("s", "r", "g", "decoder", "epoch"),
        sequence_no=sequence_no,
        codes=torch.arange(16 * frames).reshape(16, frames),
        is_final=final,
        frame_count=frames,
        metadata=metadata or {},
    )


def _hook():
    hook = Qwen3OmniCode2WavHook.__new__(Qwen3OmniCode2WavHook)
    hook.model_family = "qwen3_omni"
    hook.num_codebooks = 16
    hook.sample_rate = 24000
    hook.left_context_frames = 2
    hook.compile_batch_size = 1
    hook.compile_window_frames = 5
    hook.graph_batch_sizes = (1, 2)
    hook.graph_window_frames = (3, 5)
    hook.device = torch.device("cpu")
    hook.dtype = torch.float32
    hook.model = _FakeCode2Wav()
    hook.total_upsample = 3
    return hook


def test_code2wav_keeps_context_but_emits_only_new_samples():
    hook = _hook()
    state = _Code2WavState(left_context_frames=2)
    first = _chunk(0, 4)
    batch = hook.collate([first], [state])
    result = hook.split(hook.decode_batch(batch), batch)[0]
    assert result.pcm.numel() == 12
    hook.apply_result(state, first, result)
    assert state.retained.shape == (16, 2)

    second = _chunk(1, 3, final=True)
    batch = hook.collate([second], [state])
    assert batch.tensors["codes"].shape == (1, 16, 5)
    result = hook.split(hook.decode_batch(batch), batch)[0]
    assert result.pcm.numel() == 9
    assert result.metadata["context_frames"] == 2


def test_code2wav_preserves_talker_alignment_metadata():
    hook = _hook()
    state = _Code2WavState(left_context_frames=2)
    chunk = _chunk(
        0,
        3,
        metadata={
            "alignment_kind": "qwen_talker_text_feedback_v1",
            "text_token_end": 3,
        },
    )
    batch = hook.collate([chunk], [state])
    result = hook.split(hook.decode_batch(batch), batch)[0]

    assert result.metadata["alignment_kind"] == "qwen_talker_text_feedback_v1"
    assert result.metadata["text_token_end"] == 3
    assert result.metadata["codec_frames"] == 3


def test_code2wav_batch_key_separates_unequal_windows():
    hook = _hook()
    cold = _Code2WavState(left_context_frames=2)
    warm = _Code2WavState(
        retained=torch.zeros(16, 2, dtype=torch.long), left_context_frames=2
    )
    assert hook.batch_key(_chunk(0, 3), cold) != hook.batch_key(
        _chunk(0, 3), warm
    )


def test_code2wav_declares_tensor_only_compile_region():
    hook = _hook()
    spec = hook.compile_specs()[0]
    assert spec.name == "qwen3_omni.code2wav.forward"
    assert spec.example_args[0].shape == (1, 16, 5)
    assert spec.example_args[0].dtype == torch.long
    assert not spec.mutable_module_state

    replacement = lambda codes: torch.ones(codes.shape[0], 1, codes.shape[2])
    spec.install(replacement)
    compiled_output = hook.model(torch.zeros(1, 16, 5, dtype=torch.long))
    assert compiled_output.shape == (1, 1, 5)
    assert torch.all(compiled_output == 1)

    eager_output = hook.model(torch.zeros(2, 16, 7, dtype=torch.long))
    assert eager_output.shape == (2, 1, 21)
    assert not torch.all(eager_output == 1)


def test_code2wav_declares_common_static_graph_buckets():
    if not torch.cuda.is_available():
        pytest.skip("CUDA graph specs require CUDA tensors")
    hook = _hook()
    hook.device = torch.device("cuda")
    specs = hook.graph_capture_specs(max_batch_size=1)

    assert len(specs) == 2
    assert [tuple(spec.tensors["codes"].shape) for spec in specs] == [
        (1, 16, 3),
        (1, 16, 5),
    ]
    assert all(spec.key.family == "qwen3_omni" for spec in specs)
    assert all(spec.key.task == "audio_codec" for spec in specs)
