# SPDX-License-Identifier: Apache-2.0

import asyncio
import concurrent.futures
import os
import threading
import wave
from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.decoder.audio_decoder.offline_role import (
    OfflineAudioDecoderOutput,
    OfflineAudioDecoderRole,
    save_audio,
)
from omni_flow.compute_flow.decoder.audio_decoder.scheduler import ScheduledItem


class _MemoryManager:
    def __init__(self):
        self.real_tensor_calls = 0
        self.wrap_calls = 0

    async def get_real_tensor_async(self, value):
        self.real_tensor_calls += 1
        return value

    async def wrap_output_for_return_async(self, value):
        self.wrap_calls += 1
        return {"wrapped": value}


class _TestOfflineRole(OfflineAudioDecoderRole):
    def _initialize_decoder(self) -> None:
        pass

    def _decode_to_output(self, meta, input_params):
        self.decode_thread = threading.current_thread().name
        self.decoded_params = input_params
        return self.decode_result


class _BatchedTestOfflineRole(_TestOfflineRole):
    def _decode_batch_to_outputs(self, metas, input_params):
        self.batch_calls.append((list(metas), list(input_params)))
        return [
            OfflineAudioDecoderOutput(waveform=torch.tensor([float(params["value"])]))
            for params in input_params
        ]


def _role(tmp_path, result=None):
    from omni_flow.compute_flow.utils.compute_executor import ComputeExecutor
    role = _TestOfflineRole.__new__(_TestOfflineRole)
    role.memory_manager = _MemoryManager()
    role.output_name = "audio_file"
    role.output_dir = str(tmp_path)
    role.decode_result = result
    role._forward_executor = ComputeExecutor(1)
    return role


def _meta():
    return SimpleNamespace(session_id="session", gc_id="send_request-123456789")


def test_save_audio_writes_channel_first_pcm_wav(tmp_path):
    output = tmp_path / "nested" / "stereo.wav"
    waveform = torch.tensor(
        [[-1.0, 0.0, 1.0], [0.5, -0.5, 0.25]], dtype=torch.float32
    )

    save_audio(waveform, str(output), 16000)

    with wave.open(str(output), "rb") as stream:
        assert stream.getnchannels() == 2
        assert stream.getsampwidth() == 2
        assert stream.getframerate() == 16000
        assert stream.getnframes() == 3
        samples = torch.frombuffer(bytearray(stream.readframes(3)), dtype=torch.int16)
    assert samples.tolist() == [-32767, 16384, 0, -16384, 32767, 8192]


@pytest.mark.parametrize(
    ("waveform", "sample_rate", "message"),
    [
        (torch.zeros(1), 0, "sample_rate"),
        (torch.zeros(1, 1, 1), 24000, "decoded audio"),
    ],
)
def test_save_audio_rejects_invalid_contract(waveform, sample_rate, message, tmp_path):
    with pytest.raises(ValueError, match=message):
        save_audio(waveform, str(tmp_path / "invalid.wav"), sample_rate)


def test_offline_role_resolves_default_and_explicit_output_paths(tmp_path):
    role = _role(tmp_path)
    try:
        default_path = role._resolve_output_path(
            _meta(), OfflineAudioDecoderOutput(waveform=torch.zeros(1))
        )
        named_path = role._resolve_output_path(
            _meta(), OfflineAudioDecoderOutput(filename="chosen")
        )
        explicit = role._resolve_output_path(
            _meta(), OfflineAudioDecoderOutput(path=str(tmp_path / "existing.wav"))
        )
    finally:
        asyncio.run(role._forward_executor.close())

    assert default_path == str((tmp_path / "session_23456789.wav").resolve())
    assert named_path == str((tmp_path / "chosen.wav").resolve())
    assert explicit == str((tmp_path / "existing.wav").resolve())


def test_offline_role_decode_runs_in_executor_and_publishes_waveform(tmp_path):
    role = _role(
        tmp_path,
        OfflineAudioDecoderOutput(
            waveform=torch.tensor([0.0, 0.5, -0.5]),
            sample_rate=24000,
            filename="decoded.wav",
        ),
    )
    params = {"audio_tokens": torch.ones(2, 8)}
    try:
        output = asyncio.run(role.decode(_meta(), params))
    finally:
        asyncio.run(role._forward_executor.close())

    path = str((tmp_path / "decoded.wav").resolve())
    assert output == {"audio_file": path}
    assert os.path.isfile(path)
    assert role.decoded_params is params
    assert role.decode_thread != threading.current_thread().name
    assert role.memory_manager.real_tensor_calls == 1
    assert role.memory_manager.wrap_calls == 0


def test_offline_role_publishes_existing_path_and_custom_output_name(tmp_path):
    existing = tmp_path / "ready.wav"
    existing.write_bytes(b"already-decoded")
    role = _role(tmp_path)
    try:
        output = asyncio.run(role._publish_result(
            _meta(),
            OfflineAudioDecoderOutput(
                path=str(existing), output_name="generated_audio"
            ),
        ))
    finally:
        asyncio.run(role._forward_executor.close())

    assert output == {"generated_audio": str(existing.resolve())}


def test_offline_role_rejects_missing_output(tmp_path):
    role = _role(tmp_path)
    try:
        with pytest.raises(ValueError, match="waveform or path"):
            asyncio.run(role._publish_result(_meta(), OfflineAudioDecoderOutput(filename="none")))
        with pytest.raises(FileNotFoundError, match="did not create"):
            asyncio.run(role._publish_result(
                _meta(), OfflineAudioDecoderOutput(path=str(tmp_path / "missing.wav"))
            ))
        with pytest.raises(TypeError, match="OfflineAudioDecoderOutput"):
            asyncio.run(role._publish_result(_meta(), {"path": "wrong-type"}))
    finally:
        asyncio.run(role._forward_executor.close())


def test_offline_protocol_calls_one_batch_method_for_all_ready_requests(tmp_path):
    role = _BatchedTestOfflineRole.__new__(_BatchedTestOfflineRole)
    role.device_adapter = SimpleNamespace(activate=lambda: None)
    role.batch_calls = []
    metas = [
        SimpleNamespace(session_id="s0", gc_id="r0"),
        SimpleNamespace(session_id="s1", gc_id="r1"),
    ]
    items = [
        SimpleNamespace(stream_key=object(), batch_key="same-shape", payload=(metas[0], {"value": 3})),
        SimpleNamespace(stream_key=object(), batch_key="same-shape", payload=(metas[1], {"value": 7})),
    ]

    outputs = role._process_offline_batch(items)

    assert len(role.batch_calls) == 1
    assert len(role.batch_calls[0][0]) == 2
    assert [output.waveform.item() for output in outputs] == [3.0, 7.0]


def test_cancel_publication_waits_for_persistence_before_releasing_owner(tmp_path):
    role = _role(tmp_path)
    entered, release = threading.Event(), threading.Event()

    def persist(meta, result):
        entered.set()
        assert release.wait(5), "test did not release persistence"
        return {"audio_file": "saved.wav"}

    role._persist_result = persist

    async def exercise():
        task = asyncio.create_task(role._publish_result(_meta(), None))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            task.cancel()
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert not task.done()
            assert role.memory_manager.wrap_calls == 0
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert role.memory_manager.wrap_calls == 0
        finally:
            release.set()
            if not task.done():
                await asyncio.gather(task, return_exceptions=True)

    try:
        asyncio.run(exercise())
    finally:
        release.set()
        asyncio.run(role._forward_executor.close())
