from __future__ import annotations

from types import SimpleNamespace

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


def test_audio_startup_warmup_reuses_graph_in_inference():
    from omni_flow.compute_flow.encoder.audio_encoder.role import BatchedAudioEncoderRole

    graphs = []
    installed = []

    def backend(graph, _inputs):
        graphs.append(graph)
        return graph.forward

    tower = torch.nn.Linear(4, 4).eval()
    features = torch.randn(1, 4)
    spec = AudioEncoderCompileSpec(
        name="audio.inference_mode",
        target=tower.forward,
        example_args=(features,),
        additional_example_args=((torch.randn(2, 4),),),
        install=installed.append,
    )
    role = SimpleNamespace(
        device=torch.device("cpu"),
        hook=SimpleNamespace(compile_specs=lambda: (spec,)),
    )
    with torch.enable_grad():
        BatchedAudioEncoderRole._initialize_compile_runtime(
            role, {"enabled": True, "backend": backend, "dynamic": True}, {}
        )
        assert torch.is_grad_enabled()
    assert len(graphs) == 2
    # Collation creates ordinary tensors before _run_hook_batch enters
    # inference mode; creating inference tensors here changes another guard.
    requests = (features, torch.randn(2, 4), torch.randn(3, 4))
    with torch.inference_mode():
        for value in requests:
            torch.testing.assert_close(installed[0](value), tower(value))
    assert len(graphs) == 2
