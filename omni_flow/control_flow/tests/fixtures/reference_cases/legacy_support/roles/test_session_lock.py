from omni_flow.control_flow.protocol import RequestKey
from omni_flow.control_flow.support.session_lock import SessionLockManager


class _Data:
    def __init__(self):
        self.value = 0


def test_distinct_session_job_pairs_do_not_collide():
    manager = SessionLockManager()

    with manager.get_session_lock("a", "b_c", cls=_Data) as first:
        first.value = 111
    with manager.get_session_lock("a_b", "c", cls=_Data) as second:
        assert second.value == 0
        second.value = 222
    with manager.get_session_lock("a", "b_c", cls=_Data) as first_again:
        assert first_again.value == 111


def test_request_scoped_locks_isolate_two_gcs_in_one_session():
    manager = SessionLockManager()
    first_key = RequestKey("session", "gc-1")
    second_key = RequestKey("session", "gc-2")

    with manager.get_request_lock(first_key, "decode", cls=_Data) as first:
        first.value = 7
    with manager.get_request_lock(second_key, "decode", cls=_Data) as second:
        assert second.value == 0
    with manager.get_request_lock(first_key, "decode", cls=_Data) as first_again:
        assert first_again.value == 7
