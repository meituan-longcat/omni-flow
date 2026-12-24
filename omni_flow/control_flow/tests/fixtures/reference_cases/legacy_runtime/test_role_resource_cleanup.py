from __future__ import annotations

import asyncio

from omni_flow.control_flow.roles import RoleImpl

from ._harness import ROOT, dependency, interface, make_plan, node, run


class _Reachability:
    def get_reachable_nodes_for_graph_call(self, role, name):
        assert role == "worker"
        assert name == "run"
        return ["kv_cache"], []


class _Memory:
    def __init__(self):
        self.lifecycle = []
        self.tmp_releases = []

    async def session_global_params_lifecycle_async(self, **kwargs):
        self.lifecycle.append(dict(kwargs))
        return True

    async def release_tmp_cache_async(self, gc_id, session_id):
        self.tmp_releases.append((gc_id, session_id))

    def get_real_tensor(self, value):
        return value

    def global_params_final_handle(self):
        return None


async def _role_cleanup_all_terminal_paths() -> None:
    step = interface("step", [dependency(ROOT, "mode", "mode")])
    plan = make_plan(
        step,
        input_fields=("mode",),
        waits=([dependency(node("step"), "answer", "answer")],),
    )
    entered = asyncio.Event()

    class Worker(RoleImpl):
        async def step(self, meta, inputs):
            if inputs["mode"] == "error":
                raise RuntimeError("resource failure")
            if inputs["mode"] == "cancel":
                entered.set()
                await asyncio.Event().wait()
            return {"answer": inputs["mode"]}

    memory = _Memory()
    role = Worker(
        "worker",
        "",
        _compiled_plans={"run": plan},
        memory_manager=memory,
        _test_mode=True,
    )
    role.graph_parsers = {"run": _Reachability()}

    normal = await role.start_graph_call(
        "run", "session", {"mode": "normal"}, gc_id="normal"
    )
    assert (await normal.wait())[-1].success
    await normal._drain_internal()

    failed = await role.start_graph_call(
        "run", "session", {"mode": "error"}, gc_id="failed"
    )
    failed_results = await failed.wait()
    assert not failed_results[-1].success
    assert "resource failure" in (failed_results[-1].error or "")
    await failed._drain_internal()

    cancelled = await role.start_graph_call(
        "run", "session", {"mode": "cancel"}, gc_id="cancelled"
    )
    await entered.wait()
    await cancelled.cancel("resource cancel")
    cancelled_results = await cancelled.wait()
    assert not cancelled_results[-1].success
    await cancelled._drain_internal()

    actions = [item["action"] for item in memory.lifecycle]
    assert actions == [
        "acquire", "release",
        "acquire", "release",
        "acquire", "release",
    ]
    assert [item["owner_id"] for item in memory.lifecycle[::2]] == [
        "normal", "failed", "cancelled"
    ]
    assert memory.tmp_releases == [
        ("normal", "session"),
        ("failed", "session"),
        ("cancelled", "session"),
    ]
    assert role.request_limiter.active_request_count == 0
    assert all(engine.context_count == 0 for engine in role._engines.values())
    await role.stop_async()


def test_real_role_releases_global_lease_and_tmp_cache_on_every_terminal_path():
    run(_role_cleanup_all_terminal_paths())
