import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.decoder.audio_decoder import (
    OfflineAudioDecoderOutput,
    OfflineAudioDecoderRole,
)
from omni_flow.examples.longcat_next.role_impl.audio_decoder_role import (
    LongcatNextAudioDecoderRole,
)


def test_longcat_audio_decoder_uses_common_offline_role():
    assert issubclass(LongcatNextAudioDecoderRole, OfflineAudioDecoderRole)


def test_audio_decoder_builds_absolute_output_in_configured_dir(tmp_path):
    role = LongcatNextAudioDecoderRole.__new__(LongcatNextAudioDecoderRole)
    role.output_dir = str(tmp_path)
    decoded = []
    role._do_decode_audio = lambda tokens, stem: decoded.append((tokens, stem))
    meta = SimpleNamespace(session_id="session", gc_id="send_request-result123")
    tokens = torch.ones((2, 8), dtype=torch.long)

    result = role._decode_to_output(
        meta,
        {
            "mm_infos": json.dumps({"gen_audio": True}),
            "audio_tokens": tokens,
        },
    )

    expected_stem = str((tmp_path / "result123").resolve())
    assert decoded == [(tokens, expected_stem)]
    assert result == OfflineAudioDecoderOutput(path=f"{expected_stem}.wav")


def test_longcat_runtime_has_no_dedicated_actor_environment():
    root = Path(__file__).parents[1]
    for name in (
        "resource.yaml",
        "resource_multi_llm.yaml",
        "start.sh",
        "start_multi_llm.sh",
    ):
        source = (root / name).read_text()
        assert "OMNI_FLOW_LONGCAT_ENV" not in source
        assert "OMNI_FLOW_LONGCAT_SITE_PACKAGES" not in source
        assert "create_env_longcat" not in source
    assert not (root / "create_env_longcat.sh").exists()


def test_longcat_batch_uses_one_tokenizer_and_one_vocoder_forward():
    class Tokenizer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))
            self.calls = []

        def decode(self, values, bridge_length):
            self.calls.append((values.clone(), bridge_length.clone()))
            return SimpleNamespace(
                flow_matching_mel=torch.zeros(2, 4, 80),
                flow_matching_mel_lengths=torch.tensor([2, 3]),
            )

    class Vocoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))
            self.calls = []

        def decode(self, mel, device):
            self.calls.append((mel.shape, device))
            return torch.stack(
                [torch.arange(1920), torch.arange(1920) + 10000]
            ).float()

    role = LongcatNextAudioDecoderRole.__new__(LongcatNextAudioDecoderRole)
    role.audio_tokenizer = Tokenizer()
    role.vocoder = Vocoder()
    role.hf_config = SimpleNamespace(
        audio_config=SimpleNamespace(
            vq_config=SimpleNamespace(
                codebook_sizes=[8192, 4096, 2048, 1024, 1024, 1024, 1024, 1024]
            )
        )
    )
    metas = [
        SimpleNamespace(session_id="s0", gc_id="request-a"),
        SimpleNamespace(session_id="s1", gc_id="request-b"),
    ]
    params = [
        {"mm_infos": '{"gen_audio": true}', "audio_tokens": torch.ones(2, 8)},
        {"mm_infos": {"gen_audio": True}, "audio_tokens": torch.ones(3, 8) * 2},
    ]

    outputs = role._decode_batch_to_outputs(metas, params)

    assert len(role.audio_tokenizer.calls) == 1
    assert role.audio_tokenizer.calls[0][0].shape == (5, 8)
    assert role.audio_tokenizer.calls[0][1].tolist() == [2, 3]
    assert len(role.vocoder.calls) == 1
    assert role.vocoder.calls[0][0] == (2, 80, 4)
    assert outputs[0].waveform.shape == (1, 960)
    assert outputs[1].waveform.shape == (1, 1440)
    assert outputs[0].filename == "a.wav"
    assert outputs[1].filename == "b.wav"


def test_longcat_batch_removes_terminal_rows_before_vq_decode():
    sizes = [8, 4]
    values = torch.tensor(
        [
            [1, 2],
            [2, 3],
            [8, 4],
            [7, 3],
        ]
    )

    segments = LongcatNextAudioDecoderRole._token_segments(values, sizes)

    assert len(segments) == 1
    assert segments[0].tolist() == [[1, 2], [2, 3]]


def test_longcat_batch_rejects_nonterminal_out_of_range_vq_token():
    with pytest.raises(ValueError, match="outside its VQ codebook"):
        LongcatNextAudioDecoderRole._token_segments(
            torch.tensor([[1, 4]]), [8, 4]
        )
