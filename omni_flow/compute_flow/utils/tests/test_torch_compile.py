from __future__ import annotations

import torch
import pytest

from omni_flow.compute_flow.utils.torch_compile import (
    DecoderCompileConfig,
    DecoderCompileRunner,
    DecoderCompileSpec,
)


def _spec(*, install, reset=None, name="region"):
    return DecoderCompileSpec(
        name=name,
        target=lambda value: value + 1,
        example_args=(torch.zeros(1),),
        install=install,
        reset_after_warmup=reset,
    )


def test_compile_config_rejects_unknown_settings() -> None:
    with pytest.raises(ValueError, match="unknown decoder compile settings"):
        DecoderCompileConfig.from_mapping({"enabled": True, "typo": 1})


def test_disabled_runner_installs_eager_without_warmup(monkeypatch) -> None:
    installed = []
    monkeypatch.setattr(
        torch,
        "compile",
        lambda *_args, **_kwargs: pytest.fail("compile should remain disabled"),
    )
    spec = _spec(install=installed.append)
    runner = DecoderCompileRunner("cpu", False)

    assert runner.compile(spec) is False
    assert installed == [spec.target]
    assert runner.results[0].compiled is False


def test_runner_warms_resets_and_installs_compiled_callable(monkeypatch) -> None:
    events = []

    def fake_compile(target, **kwargs):
        events.append(("compile", target, kwargs))

        def compiled(value):
            events.append(("warmup", value.clone()))
            return target(value)

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)
    spec = _spec(
        install=lambda value: events.append(("install", value)),
        reset=lambda: events.append(("reset",)),
    )
    runner = DecoderCompileRunner(
        "cpu",
        {"enabled": True, "fullgraph": True, "dynamic": False},
    )

    assert runner.compile(spec) is True
    assert [event[0] for event in events] == [
        "compile",
        "warmup",
        "reset",
        "install",
    ]
    assert runner.results[0].compiled is True


def test_compile_failure_resets_and_installs_eager(monkeypatch) -> None:
    events = []

    def fail_compile(*_args, **_kwargs):
        raise RuntimeError("compile failed")

    monkeypatch.setattr(torch, "compile", fail_compile)
    spec = _spec(
        install=lambda value: events.append(("install", value)),
        reset=lambda: events.append(("reset",)),
    )
    runner = DecoderCompileRunner("cpu", {"enabled": True})

    assert runner.compile(spec) is False
    assert events == [("reset",), ("install", spec.target)]
    assert "compile failed" in runner.results[0].error


def test_strict_compile_failure_is_raised_after_eager_restore(monkeypatch) -> None:
    installed = []
    monkeypatch.setattr(
        torch,
        "compile",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("strict")),
    )
    spec = _spec(install=installed.append)
    runner = DecoderCompileRunner(
        "cpu", {"enabled": True, "fallback_to_eager": False}
    )

    with pytest.raises(RuntimeError, match="strict"):
        runner.compile(spec)
    assert installed == [spec.target]


def test_device_graph_rejects_incompatible_compiled_region() -> None:
    runner = DecoderCompileRunner(
        "cpu", {"enabled": True}, device_graph_enabled=True
    )
    with pytest.raises(ValueError, match="incompatible with device graph"):
        runner.compile(_spec(install=lambda _value: None))


def test_duplicate_compile_spec_name_is_rejected() -> None:
    runner = DecoderCompileRunner("cpu", False)
    runner.compile(_spec(install=lambda _value: None))
    with pytest.raises(ValueError, match="duplicate decoder compile spec"):
        runner.compile(_spec(install=lambda _value: None))


def test_additional_warmup_failure_restores_eager_and_resets(monkeypatch):
    installed = []
    resets = []
    eager = lambda value: value + 1

    def compiled(value):
        if value.shape[0] > 1:
            raise RuntimeError("batched warmup failed")
        return eager(value)

    monkeypatch.setattr(torch, "compile", lambda *_args, **_kwargs: compiled)
    spec = DecoderCompileSpec(
        name="batched",
        target=eager,
        example_args=(torch.zeros(1),),
        additional_example_args=((torch.zeros(2),),),
        install=installed.append,
        reset_after_warmup=lambda: resets.append(True),
    )
    runner = DecoderCompileRunner("cpu", {"enabled": True})
    assert runner.compile(spec) is False
    assert installed == [eager]
    assert resets == [True]
    assert "batched warmup failed" in runner.results[0].error


def test_additional_warmup_device_is_validated():
    spec = DecoderCompileSpec(
        name="wrong_device",
        target=lambda value: value,
        example_args=(torch.zeros(1),),
        additional_example_args=((torch.empty(2, device="meta"),),),
        install=lambda _value: None,
    )
    with pytest.raises(ValueError, match="expected cpu"):
        DecoderCompileRunner("cpu", {"enabled": True}).compile(spec)


def test_non_cpu_compile_resolves_device_backend_and_synchronizes(monkeypatch) -> None:
    from omni_flow.compute_flow.utils import torch_compile as module

    synced = []
    compiled_kwargs = {}
    installed = []

    class FakeBackend:
        def default_compile_backend(self) -> str:
            return "inductor"

        def synchronize(self, device) -> None:
            synced.append(device)

    def fake_compile(target, **kwargs):
        compiled_kwargs.update(kwargs)
        return lambda value: target(value)

    monkeypatch.setattr(module, "get_device_backend", lambda _dev: FakeBackend())
    monkeypatch.setattr(torch, "compile", fake_compile)
    spec = DecoderCompileSpec(
        name="accelerator_region",
        target=lambda value: value,
        example_args=(torch.empty(1, device="meta"),),
        install=installed.append,
    )
    runner = DecoderCompileRunner("meta", {"enabled": True, "dynamic": True})

    assert runner.compile(spec) is True
    assert len(installed) == 1
    assert synced == [torch.device("meta")]
    assert compiled_kwargs["options"]["emulate_precision_casts"] is True
