import threading

from ._loader import load_launch_module


launch = load_launch_module()


def test_python_role_classes_are_resolved_serially_before_batch_launch(monkeypatch):
    calls = []

    def fake_resolve(path):
        calls.append((path, threading.current_thread().name))
        return type(path.rsplit(".", 1)[-1], (), {})

    monkeypatch.setattr(launch, "_resolve_role_class", fake_resolve)
    batch = [
        {"name": "llm", "role_class": "example.roles.Llm"},
        {"name": "diffusion", "role_class": "example.roles.Diffusion"},
        {"name": "script", "role_class": "example/start.sh"},
    ]

    resolved = launch._resolve_role_batch_classes(batch)

    assert list(resolved) == ["llm", "diffusion"]
    assert [item[0] for item in calls] == [
        "example.roles.Llm",
        "example.roles.Diffusion",
    ]
    assert {item[1] for item in calls} == {threading.current_thread().name}
