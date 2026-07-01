from omni_flow.control_flow.roles.session_lock import SessionLockManager


class _Data:
    def __init__(self):
        self.value = 0


def test_distinct_session_job_pairs_do_not_collide():
    """两个逻辑不同的 (session_id, job_name) 不能映射到同一把锁/同一份 data。

    回归：旧实现用 f"{session_id}_{job_name}" 拼接，("a", "b_c") 与
    ("a_b", "c") 都得到 "a_b_c"，于是共享锁与持久化对象，互斥与状态被串扰。
    """
    mgr = SessionLockManager()

    with mgr.get_session_lock("a", "b_c", cls=_Data) as obj1:
        obj1.value = 111

    with mgr.get_session_lock("a_b", "c", cls=_Data) as obj2:
        # 若发生碰撞，obj2 会复用 ("a","b_c") 创建的同一对象，value 已是 111。
        assert obj2.value == 0, "distinct (session, job) pairs leaked shared state"
        obj2.value = 222

    with mgr.get_session_lock("a", "b_c", cls=_Data) as obj1_again:
        assert obj1_again.value == 111, "first pair's state was overwritten by collision"
