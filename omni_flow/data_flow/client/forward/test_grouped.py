from concurrent.futures import Future

import pytest

from omni_flow.data_flow.client.forward.grouped import NativeObserverSet


def test_failure_waits_for_every_physical_completion():
    failed, pending = Future(), Future()
    failed.set_exception(ValueError("first group failed"))
    group = NativeObserverSet((failed, pending))
    assert not group.done()
    with pytest.raises(RuntimeError, match="not physically completed"):
        group.result()
    pending.set_result("drained")
    assert group.done()
    with pytest.raises(ValueError, match="first group failed"):
        group.result()


def test_submission_failure_does_not_hide_other_completion_failures():
    completion = Future()
    group = NativeObserverSet((completion,), (ValueError("submission"),))
    assert not group.done()
    completion.set_exception(RuntimeError("physical drain"))
    with pytest.raises(ExceptionGroup) as caught:
        group.result()
    assert [str(error) for error in caught.value.exceptions] == ["submission", "physical drain"]


def test_success_only_after_all_members_complete():
    first, second = Future(), Future()
    group = NativeObserverSet((first, second))
    first.set_result(1)
    assert not group.done()
    second.set_result(2)
    assert group.result() == (1, 2)


def test_private_retirement_submission_failure_still_drains_other_groups():
    from omni_flow.data_flow.client.forward.grouped import GroupedWorkerGuards

    pending = Future()
    calls = []

    class Guard:
        def __init__(self, fail):
            self.fail = fail

        def submit_finish_private(self):
            calls.append(self.fail)
            if self.fail:
                raise ValueError('retirement submit failed')
            return pending

    result = GroupedWorkerGuards((Guard(True), Guard(False))).submit_finish_private()
    assert calls == [True, False]
    assert not result.done()
    pending.set_result(None)
    assert result.done()
    with pytest.raises(ValueError, match='retirement submit failed'):
        result.result()


def test_single_guard_pd_delegation_does_not_aggregate_transfer_authority():
    from types import SimpleNamespace
    from .grouped import GroupedWorkerGuards
    calls = []
    member = SimpleNamespace(submit_prepare_frozen_source=lambda *args: calls.append(args) or 'original-future',
        submit_frozen_landing=lambda *args: calls.append(args) or 'original-landing')
    grouped = GroupedWorkerGuards([member])
    assert grouped.submit_prepare_frozen_source([1,2],7,1) == 'original-future'
    assert grouped.submit_frozen_landing('{}',7,1) == 'original-landing'
    assert calls == [([1,2],7,1),('{}',7,1)]
    import pytest
    with pytest.raises(ValueError, match='multi-group'):
        GroupedWorkerGuards([member,SimpleNamespace()]).submit_prepare_frozen_source([1],7,1)
    assert len(calls) == 2


def test_single_guard_distributed_child_preserves_native_observers():
    from types import SimpleNamespace
    from .grouped import GroupedWorkerGuards
    child, completion = object(), object()
    calls = []
    member = SimpleNamespace(publication_delegate=True,producer=object(),
        submit_prepare_frozen_children=lambda *args: calls.append(args) or child,
        submit_complete_frozen_children=lambda *args: calls.append(args) or completion)
    guards = GroupedWorkerGuards([member])
    assert guards.pd_publication_owner
    assert guards.submit_prepare_frozen_children([4], 7, 1) is child
    assert guards.submit_complete_frozen_children('native-descriptor') is completion
    assert calls == [([4], 7, 1), ('native-descriptor',)]
    member.publication_delegate = False
    assert member.producer is not None
    assert not guards.pd_publication_owner
    with pytest.raises(ValueError, match='multi-group'):
        GroupedWorkerGuards([member, SimpleNamespace()]).submit_complete_frozen_children('native-descriptor')
    assert len(calls) == 2


def test_retained_pd_single_group_forwards_original_owned_future():
    from types import SimpleNamespace
    import pytest
    from .grouped import GroupedWorkerGuards
    calls=[];future=object()
    def prepare(*args):calls.append(args);return future
    guard=SimpleNamespace(submit_prepare_pd_children=prepare,submit_prepare_pd_source=prepare)
    grouped=GroupedWorkerGuards([guard])
    assert grouped.submit_prepare_pd_children([0],[3],7,1) is future
    assert grouped.submit_prepare_pd_source([0],[3],7,1) is future
    assert calls==[([0],[3],7,1)]*2
    multi=GroupedWorkerGuards([guard,object()])
    with pytest.raises(ValueError,match='multi-group'):
        multi.submit_prepare_pd_children([0],[3],7,1)
    with pytest.raises(ValueError,match='multi-group'):
        multi.submit_prepare_pd_source([0],[3],7,1)
    assert len(calls)==2
