import asyncio

import pytest

from omni_flow.ci.pd.actors import (
    CLEANUP_COUNTERS, TOP_COUNTERS, PhasePlacement, Probe, lifecycle_issues,
    observe_placement, placement_issues,
)


def idle(role):
    return dict(name=role, namespace='owned', role=role,
        snapshot=dict.fromkeys(TOP_COUNTERS, 0) | dict(
            cleanup_indexes=dict.fromkeys(CLEANUP_COUNTERS, 0),
            native_engines={'graph': {'active_activations': 0}}))


def test_physical_drain_contract_accepts_arbitrary_role_labels():
    rows = [idle('vision-producer'), idle('audio-consumer')]
    assert not lifecycle_issues(rows)
    del rows[1]['snapshot']['physical_resource_releases']
    assert 'audio-consumer:physical_resource_releases=None' in lifecycle_issues(rows)


def test_placement_uses_declared_roles_and_more_than_two_hosts():
    phases = [PhasePlacement('producer', 3, 3, 1), PhasePlacement('consumer', 3, 3, 1)]
    rows = [dict(role=role, node_id=str(node), devices=[device])
            for role, device in [('producer', '0'), ('consumer', '1')] for node in range(3)]
    assert not placement_issues(rows, phases)
    rows[-1]['devices'] = ['0']
    assert any('overlaps' in error for error in placement_issues(rows, phases))


def test_phase_cancellation_exclusion_is_explicit():
    async def run():
        rows = [idle('producer'), idle('consumer')]
        for row in rows:
            row['snapshot']['native_engines']['graph']['active_activations'] = 1
        observer = Probe([], timeout_s=.02, poll_s=.001)

        async def snapshot():
            return rows

        observer.snapshot = snapshot
        request = asyncio.create_task(asyncio.sleep(5))
        try:
            with pytest.raises(RuntimeError, match='no actual producer activity'):
                await observer.phase_active('producer', request, exclude_roles=('consumer',))
            rows[1]['snapshot']['native_engines']['graph']['active_activations'] = 0
            assert await observer.phase_active('producer', request, exclude_roles=('consumer',)) == rows[:1]
        finally:
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)
    asyncio.run(run())


def test_probe_supports_native_fetch_snapshot_handles_and_placement():
    class FakeNativeHandle:
        def __init__(self, snapshot):
            self._snapshot = snapshot

        def fetch_snapshot(self):
            return self._snapshot

    row = idle('llm')
    actors = [
        dict(
            name='group_g_grp_replica_0_role_llm_ip_10.0.0.2_port_1000',
            namespace='native',
            role='llm',
            handle=FakeNativeHandle(row['snapshot']),
            placement=dict(name='llm-0', role='llm', pid=123, node_id='n-decode', devices=['0', '1']),
        )
    ]
    assert observe_placement(actors) == [actors[0]['placement']]
    observer = Probe(actors, timeout_s=1.0, poll_s=0.01)
    rows = asyncio.run(observer.drained())
    assert len(rows) == 1 and rows[0]['role'] == 'llm'
