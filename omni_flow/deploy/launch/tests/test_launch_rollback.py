from types import SimpleNamespace

import pytest

from ._loader import load_launch_module


launch = load_launch_module()


@pytest.mark.parametrize("failure_type", [RuntimeError, KeyboardInterrupt])
def test_partial_launch_rolls_back_tracked_resources_and_reraises(monkeypatch, failure_type):
    events = []
    role_actor = object()
    placement_group = object()

    def stop_monitor(*, timeout):
        assert timeout == 35.0
        events.append("monitor")
        return True

    mm_actor = SimpleNamespace(shutdown=lambda: (_ for _ in ()).throw(
        AssertionError("Python MM shutdown must not precede native capture")
    ))

    def terminate(actors):
        assert len(actors) == 1
        actor = actors[0]
        assert actor is role_actor or actor is mm_actor
        events.append("role_exit" if actor is role_actor else "mm_exit")

    failure = failure_type("interrupted partial startup")
    placement_groups = [placement_group]

    def partial_launch(*args, _resource_tracker, **kwargs):
        assert args == ("config",)
        assert kwargs == {"test_option": True}
        _resource_tracker.update({
            "monitors": [SimpleNamespace(stop=stop_monitor)],
            "roles": {},
            "starting_roles": [role_actor],
            "mm_actors": [mm_actor],
            "placement_groups": placement_groups,
        })
        raise failure

    monkeypatch.setattr(launch, "_launch_impl", partial_launch)
    monkeypatch.setattr(launch, "terminate_actors", terminate)
    with pytest.raises(failure_type) as caught:
        launch.launch("config", test_option=True)
    assert caught.value is failure
    assert events == ["monitor", "role_exit", "mm_exit"]
    assert placement_groups == []
