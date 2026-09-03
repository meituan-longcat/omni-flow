from __future__ import annotations

import torch

from omni_flow.compute_flow.encoder.audio_encoder.compile import (
    AudioEncoderCompileRunner,
    AudioEncoderCompileSpec,
)


def test_audio_encoder_compile_supports_keyword_only_tensor_example(monkeypatch):
    installed = []
    calls = []

    def target(*, input_features):
        calls.append(input_features.clone())
        return input_features + 1

    def fake_compile(value, **_kwargs):
        return value

    monkeypatch.setattr(torch, "compile", fake_compile)
    spec = AudioEncoderCompileSpec(
        name="audio.keyword_only",
        target=target,
        example_args=(),
        example_kwargs={"input_features": torch.zeros(1, 4)},
        install=installed.append,
    )
    runner = AudioEncoderCompileRunner("cpu", {"enabled": True})

    assert runner.compile(spec) is True
    assert len(calls) == 1
    assert installed == [target]


def test_audio_encoder_compile_disabled_installs_eager(monkeypatch):
    installed = []
    target = lambda value: value
    monkeypatch.setattr(
        torch,
        "compile",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("disabled runner must not compile")
        ),
    )
    spec = AudioEncoderCompileSpec(
        name="audio.disabled",
        target=target,
        example_args=(torch.zeros(1),),
        install=installed.append,
    )

    assert AudioEncoderCompileRunner("cpu", False).compile(spec) is False
    assert installed == [target]
