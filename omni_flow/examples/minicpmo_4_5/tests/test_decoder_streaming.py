from __future__ import annotations

import threading

import pytest
import torch

from omni_flow.compute_flow.decoder.audio_decoder import (
    AudioDecoderBatch,
    CodecChunk,
    StreamKey,
)
from omni_flow.examples.minicpmo_4_5.role_impl.decoder import (
    MiniCPMO45AudioDecoderHook,
    _DecoderState,
)


class _Token2Wav:
    def __init__(self) -> None:
        self.cache = "outside-prompt"
        self.stream_cache = "outside-stream"
        self.hift_cache_dict = "outside-hift"
        self.calls = []

    def stream(
        self,
        tokens,
        prompt_wav,
        *,
        last_chunk=False,
        return_waveform=False,
    ):
        assert return_waveform
        self.calls.append(
            {
                "tokens": list(tokens),
                "prompt_wav": prompt_wav,
                "last_chunk": last_chunk,
                "prompt_cache": self.cache,
            }
        )
        return torch.tensor([[float(len(tokens))]])


def _initializing_hook():
    class Runtime:
        def __init__(self):
            self.cache = "outside-prompt"
            self.stream_cache = "outside-stream"
            self.hift_cache_dict = "outside-hift"
            self.scratch = torch.zeros(1, 3)
            self.calls = []
            self.fail = False

        def set_stream_cache(self, path):
            self.calls.append(path)
            value = 1 if path == "default.wav" else 2
            self.cache = (torch.full((1, 2), value),)
            self.scratch.fill_(value)
            if self.fail:
                raise RuntimeError("prompt initialization failed")
            return {"estimator_att_cache": self.scratch}, {"mel": torch.zeros(1, 2, 0)}

    hook = object.__new__(MiniCPMO45AudioDecoderHook)
    hook.token2wav = Runtime()
    hook._runtime_lock = threading.RLock()
    hook._default_conditioning = None
    hook.default_prompt = "default.wav"
    hook.prompt_sample_rate = 16000
    hook.max_prompt_seconds = 10
    hook.pre_lookahead = 3
    hook.silence_token_id = 4218
    return hook


def test_initial_decoder_caches_are_owned_and_default_conditioning_is_reused(monkeypatch):
    from pathlib import Path
    from omni_flow.examples.minicpmo_4_5.role_impl import decoder as module

    monkeypatch.setattr(module, "load_audio", lambda *args, **kwargs: torch.zeros(160))
    monkeypatch.setattr(module.sf, "write", lambda *args, **kwargs: None)
    hook = _initializing_hook()
    first = hook.create_state({})
    custom = hook.create_state({"reference_audio": "custom.wav"})
    try:
        # The vendor returns a view into one shared scratch buffer. A later
        # initialization must not overwrite an earlier request's initial state.
        assert first.stream_cache["estimator_att_cache"].eq(1).all()
        hook.token2wav.scratch.fill_(99)
        assert custom.stream_cache["estimator_att_cache"].eq(2).all()
        second = hook.create_state({})
        first.stream_cache["estimator_att_cache"].fill_(7)
        first.prompt_cache[0].fill_(7)
        first.token_buffer.append(5)
        third = hook.create_state({})
        for state in [second, third]:
            assert state.stream_cache["estimator_att_cache"].eq(1).all()
            assert state.prompt_cache[0].eq(1).all()
            assert state.token_buffer == [4218] * 3
        assert len(hook.token2wav.calls) == 2
        assert hook.token2wav.cache == "outside-prompt"
        assert hook.token2wav.stream_cache == "outside-stream"
        assert hook.token2wav.hift_cache_dict == "outside-hift"
    finally:
        directory = Path(custom.temporary_dir.name)
        hook.abort(custom)
        assert not directory.exists()


def test_failed_default_initialization_restores_runtime_without_caching():
    hook = _initializing_hook()
    hook.token2wav.fail = True
    with pytest.raises(RuntimeError, match="prompt initialization failed"):
        hook.create_state({})
    assert hook._default_conditioning is None
    assert hook.token2wav.cache == "outside-prompt"
    assert hook.token2wav.stream_cache == "outside-stream"
    assert hook.token2wav.hift_cache_dict == "outside-hift"
    hook.token2wav.fail = False
    state = hook.create_state({})
    assert state.stream_cache["estimator_att_cache"].eq(1).all()
    assert len(hook.token2wav.calls) == 2


def test_failed_reference_initialization_removes_temporary_audio(monkeypatch):
    from pathlib import Path
    from omni_flow.examples.minicpmo_4_5.role_impl import decoder as module

    written = []
    monkeypatch.setattr(module, "load_audio", lambda *args, **kwargs: torch.zeros(160))
    monkeypatch.setattr(module.sf, "write", lambda path, *args, **kwargs: written.append(Path(path)))
    hook = _initializing_hook()
    hook.token2wav.fail = True
    with pytest.raises(RuntimeError, match="prompt initialization failed"):
        hook.create_state({"reference_audio": "custom.wav"})
    assert len(written) == 1
    assert not written[0].parent.exists()
    assert hook.token2wav.cache == "outside-prompt"


@pytest.mark.parametrize("failure_point", ["load", "write"])
def test_reference_preparation_failure_cleans_temp_even_with_retained_traceback(
    monkeypatch, failure_point,
):
    from pathlib import Path
    from omni_flow.examples.minicpmo_4_5.role_impl import decoder as module

    directories = []
    temporary_directory = module.tempfile.TemporaryDirectory

    def create_directory(**kwargs):
        directory = temporary_directory(**kwargs)
        directories.append(directory)
        return directory

    def fail(*args, **kwargs):
        raise OSError("reference preparation failed")

    monkeypatch.setattr(module.tempfile, "TemporaryDirectory", create_directory)
    monkeypatch.setattr(module, "load_audio", fail if failure_point == "load"
                        else lambda *args, **kwargs: torch.zeros(160))
    monkeypatch.setattr(module.sf, "write", fail)
    hook = _initializing_hook()
    try:
        # Scheduler futures retain exceptions and their local variables. Cleanup
        # must not depend on garbage collection of the TemporaryDirectory.
        with pytest.raises(OSError, match="reference preparation failed") as error:
            hook.create_state({"reference_audio": "custom.wav"})
        assert error.value.__traceback__ is not None
        assert len(directories) == 1
        assert not Path(directories[0].name).exists()
        assert not hook.token2wav.calls
    finally:
        for directory in directories:
            directory.cleanup()


def _chunk(sequence_no: int, codes, *, final: bool) -> CodecChunk:
    return CodecChunk(
        StreamKey("session", "request", "generation", "minicpmo", "epoch"),
        sequence_no,
        torch.tensor(codes),
        is_final=final,
    )


def _batch(chunk: CodecChunk, state: _DecoderState) -> AudioDecoderBatch:
    return AudioDecoderBatch(
        tensors={"lengths": torch.tensor([chunk.codes.numel()])},
        size=1,
        metadata={"chunks": [chunk], "states": [state]},
    )


def test_decoder_matches_official_25_plus_3_lookahead_and_final_flush():
    hook = object.__new__(MiniCPMO45AudioDecoderHook)
    hook.token2wav = _Token2Wav()
    hook._runtime_lock = threading.RLock()
    hook.chunk_size = 25
    hook.pre_lookahead = 3
    hook.silence_token_id = 4218
    state = _DecoderState(
        prompt_cache="request-prompt",
        stream_cache="request-stream",
        hift_cache_dict="request-hift",
        prompt_path="unused.wav",
        token_buffer=[4218, 4218, 4218],
    )

    first = hook.decode_batch(
        _batch(_chunk(0, range(25), final=False), state)
    )[0]
    assert first.tolist() == [28.0]
    assert state.token_buffer == [22, 23, 24]

    final = hook.decode_batch(
        _batch(_chunk(1, range(25, 50), final=True), state)
    )[0]
    assert final.tolist() == [28.0, 3.0]
    assert state.token_buffer == []

    assert [call["tokens"] for call in hook.token2wav.calls] == [
        [4218, 4218, 4218, *range(25)],
        [*range(22, 50)],
        [47, 48, 49],
    ]
    assert [call["last_chunk"] for call in hook.token2wav.calls] == [
        False,
        False,
        True,
    ]
    assert all(call["prompt_wav"] is None for call in hook.token2wav.calls)
    assert all(
        call["prompt_cache"] == "request-prompt"
        for call in hook.token2wav.calls
    )
    assert hook.token2wav.cache == "outside-prompt"
    assert hook.token2wav.stream_cache == "outside-stream"
    assert hook.token2wav.hift_cache_dict == "outside-hift"


def test_cache_merge_split_round_trip_preserves_request_rows():
    hook = object.__new__(MiniCPMO45AudioDecoderHook)

    def cache(seed):
        return {
            "conformer_cnn_cache": torch.full((1, 2, 3), seed),
            "conformer_att_cache": torch.full((2, 1, 1, 4, 3), seed + 1),
            "estimator_cnn_cache": torch.stack(
                [torch.full((1, 1, 3, 2), seed + i) for i in range(2)], dim=2
            ),
            "estimator_att_cache": torch.stack(
                [torch.full((1, 1, 1, 4, 3), seed + i) for i in range(2)], dim=2
            ),
        }

    inputs = [cache(10), cache(20)]
    merged = hook._merge_stream_caches(inputs)

    # CFG cache order is [cond(requests...), uncond(requests...)].
    assert merged["estimator_cnn_cache"][0, 0, :, 0, 0].tolist() == [10, 20, 11, 21]
    outputs = hook._split_stream_cache(merged, 2)
    for actual, expected in zip(outputs, inputs):
        for name in expected:
            assert torch.equal(actual[name], expected[name])
    # Splitting must keep live requests independent of both the batch scratch
    # and their neighbours even without a redundant clone after torch.cat.
    snapshots = {name: value.clone() for name, value in merged.items()}
    for value in outputs[0].values():
        value.fill_(-1)
    for name, value in merged.items():
        assert torch.equal(value, snapshots[name])
        assert torch.equal(outputs[1][name], inputs[1][name])


def test_decode_batch_invokes_one_window_forward_for_two_requests():
    hook = object.__new__(MiniCPMO45AudioDecoderHook)
    hook.initialize_device(torch.device("cpu"))
    hook._runtime_lock = threading.RLock()
    hook.chunk_size = 25
    hook.pre_lookahead = 3
    hook.silence_token_id = 4218
    calls = []

    def decode_windows(windows, states, *, last_chunk):
        calls.append((len(windows), [list(value) for value in windows], last_chunk))
        return [torch.tensor([float(index)]) for index in range(len(states))]

    hook._decode_window_batch = decode_windows
    states = [
        _DecoderState("p0", "s0", "h0", "unused", [4218] * 3),
        _DecoderState("p1", "s1", "h1", "unused", [4218] * 3),
    ]
    chunks = [
        _chunk(0, range(25), final=False),
        _chunk(0, range(100, 125), final=False),
    ]
    batch = hook.collate(chunks, states)

    output = hook.decode_batch(batch)

    assert len(calls) == 1
    assert calls[0][0] == 2
    assert calls[0][1][0] == [4218] * 3 + list(range(25))
    assert calls[0][1][1] == [4218] * 3 + list(range(100, 125))
    assert [value.tolist() for value in output] == [[0.0], [1.0]]
    assert [state.token_buffer for state in states] == [
        [22, 23, 24],
        [122, 123, 124],
    ]


def test_batched_token2wav_calls_flow_and_hift_once_for_two_cache_rows():
    class Estimator:
        def __init__(self):
            self.cnn_cache_buffer = torch.zeros(1, 2, 3, 1)
            self.att_cache_buffer = torch.zeros(1, 2, 1, 10, 2)
            self.calls = []

        def forward_chunk(self, *, x, mu, t, spks, cond, cnn_cache, att_cache):
            del mu, spks, cond, cnn_cache, att_cache
            self.calls.append(t.clone())
            self.cnn_cache_buffer.fill_(7)
            self.att_cache_buffer.fill_(11)
            return (
                torch.zeros_like(x),
                self.cnn_cache_buffer,
                self.att_cache_buffer[..., : x.shape[2], :],
            )

    class Decoder:
        def __init__(self):
            self.estimator = Estimator()
            self.rand_noise = torch.zeros(1, 80, 100)
            self.cnn_cache_buffer = torch.zeros(2, 1, 2, 3, 1)
            self.att_cache_buffer = torch.zeros(2, 1, 2, 1, 10, 2)
            self.inference_cfg_rate = 0.7

        def solve_euler_chunk(self, *args, **kwargs):
            raise AssertionError("the fake flow does not enter the Euler loop")

    class Flow:
        def __init__(self):
            self.decoder = Decoder()
            self.calls = []

        def inference_chunk(self, *, token, spk, cache, last_chunk, n_timesteps):
            self.calls.append((token.clone(), spk.clone(), last_chunk, n_timesteps))
            return torch.ones(token.shape[0], 80, 2), cache

    class Hift:
        def __init__(self):
            self.calls = []

        def __call__(self, mel, source):
            self.calls.append((mel.clone(), source.clone()))
            batch_size = mel.shape[0]
            speech = torch.arange(batch_size).view(-1, 1).float().expand(-1, 4)
            return speech, torch.zeros(batch_size, 1, 4)

    def stream_cache(seed):
        return {
            "conformer_cnn_cache": torch.full((1, 1, 1), seed),
            "conformer_att_cache": torch.full((1, 1, 1, 1, 1), seed),
            "estimator_cnn_cache": torch.full((1, 1, 2, 1, 1), seed),
            "estimator_att_cache": torch.full((1, 1, 2, 1, 1, 1), seed),
        }

    flow = Flow()
    hift = Hift()
    runtime = type("Runtime", (), {})()
    runtime.flow = flow
    runtime.hift = hift
    runtime.float16 = False
    runtime.n_timesteps = 10
    runtime.mel_cache_len = 1
    runtime.source_cache_len = 2
    hook = object.__new__(MiniCPMO45AudioDecoderHook)
    hook.initialize_device(torch.device("cpu"))
    hook.token2wav = runtime
    prompt = lambda value: (
        None,
        None,
        torch.tensor([[value, value + 1.0]]),
        torch.zeros(1, 3, 80),
        None,
    )
    states = [
        _DecoderState(
            prompt(1.0),
            stream_cache(10),
            {
                "mel": torch.zeros(1, 80, 0),
                "source": torch.zeros(1, 1, 0),
                "speech": torch.zeros(1, 0),
            },
            "unused",
            [],
        ),
        _DecoderState(
            prompt(3.0),
            stream_cache(20),
            {
                "mel": torch.zeros(1, 80, 0),
                "source": torch.zeros(1, 1, 0),
                "speech": torch.zeros(1, 0),
            },
            "unused",
            [],
        ),
    ]

    pcm = hook._decode_window_batch(
        [list(range(28)), list(range(100, 128))],
        states,
        last_chunk=False,
    )

    assert len(flow.calls) == 1
    assert flow.calls[0][0].shape == (2, 28)
    assert flow.calls[0][1].tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert len(hift.calls) == 1
    assert hift.calls[0][0].shape == (2, 80, 2)
    assert [value.tolist() for value in pcm] == [[0.0, 0.0], [1.0, 1.0]]
    assert states[0].stream_cache["conformer_cnn_cache"].unique().item() == 10
    assert states[1].stream_cache["conformer_cnn_cache"].unique().item() == 20

    # StepAudio2's upstream solver creates only two scalar timesteps (B=1).
    # The installed batch solver must provide one timestep per CFG row.
    scratch = (flow.decoder.cnn_cache_buffer, flow.decoder.att_cache_buffer,
               flow.decoder.estimator.cnn_cache_buffer, flow.decoder.estimator.att_cache_buffer)
    with hook._batch_flow_buffers(2):
        _, cnn, att = flow.decoder.solve_euler_chunk(
            x=torch.zeros(2, 80, 1),
            t_span=torch.tensor([0.0, 1.0]),
            mu=torch.zeros(2, 80, 1),
            spks=torch.zeros(2, 2),
            cond=torch.zeros(2, 80, 1),
        )
        # Only one actual Euler step and one actual frame are returned; every
        # element must be initialized by forward, including all four CFG rows.
        assert cnn.shape == (1, 1, 4, 3, 1)
        assert att.shape == (1, 1, 4, 1, 1, 2)
        assert cnn.eq(7).all() and att.eq(11).all()
    assert all(a is b for a, b in zip(scratch, (
        flow.decoder.cnn_cache_buffer, flow.decoder.att_cache_buffer,
        flow.decoder.estimator.cnn_cache_buffer, flow.decoder.estimator.att_cache_buffer,
    )))
    assert flow.decoder.estimator.calls[-1].shape == (4,)
