from typing import Dict, List, Optional, Any, Tuple
import threading
import time

from omni_flow.control_flow.protocol.ids import RequestKey
from omni_flow.utils import logging
logger = logging.getLogger(__name__)

class SessionJobLock:
    """Session + Job 锁的上下文管理器。

    与 :class:`SessionLockManager` 配合使用。每次进入 ``with`` 块时获取锁，
    退出时释放锁。与旧版不同：**data 对象在 SessionLockManager 中持久化**，
    不再每次 ``cls()`` 重新创建，从而支持跨 ``with`` 块共享状态。
    """
    def __init__(self, backend, session_job_key: tuple, instance, lock: threading.RLock) -> None:
        self.backend = backend
        self.session_job_key = session_job_key
        self.instance = instance   # 持久化的 data 对象，由 SessionLockManager 维护
        self.lock = lock

    def __enter__(self):
        """进入上下文时获取锁，返回持久化的 data 实例。"""
        self.lock.acquire()
        return self.instance

    def __exit__(self, exc_type, exc_val, exc_tb):
        """退出上下文时释放锁。"""
        self.lock.release()
        return False  # 不抑制异常


class SessionLockManager:
    def __init__(self) -> None:

        # 初始化 session_job 锁管理（key 为 (session_id, job_name) 元组）
        # Keys are tagged tuples.  ("session", session_id, job) preserves the
        # public session-wide lock; ("request", session_id, gc_id, job) is the
        # request-scoped form prevents two GCs in one session sharing
        # lock-owned data by accident.
        self.session_job_locks: Dict[tuple, threading.RLock] = {}
        self.session_job_data: Dict[tuple, Any] = {}
        self.session_job_last_access: Dict[tuple, float] = {}
        self.session_job_lock_meta_lock = threading.RLock()        # 保护上面三个字典的锁
        self.session_job_cleaner_thread = None
        self.session_job_cleaner_stop_event = threading.Event()
        self.session_job_clear_period_sec = 600  # 默认清理周期

    def get_session_lock(self, session_id, job_name="", cls=None, *, gc_id=None):
        """获取按照 session_id + job_name 组合加锁的上下文管理器。

        同一个 session_id + job_name 的组合会被锁住阻塞，直到上一个 with 块完成。
        支持定期清理无用的锁。

        **持久化语义**：若 ``cls`` 不为 None，则对应的 data 对象在首次创建后会一直
        保留在 :attr:`session_job_data` 字典中，后续对同一 ``session_job_key`` 的调用
        会复用同一个对象，从而支持跨 ``with`` 块读写共享状态。

        Args:
            session_id:  会话 ID
            job_name:    任务名称（默认为空字符串）
            cls:         持久化 data 对象的类型；None 时每次返回一个新的空对象

        Returns:
            SessionJobLock 上下文管理器，可用于 with 语句

        Example::

            class MyClass:
                def __init__(self):
                    self.a = 0

            # 第一次：创建 MyClass() 实例并持久化
            with self.get_session_lock("sess", "job", MyClass) as obj:
                obj.a = 124

            # 第二次：复用同一 MyClass() 实例，obj.a == 124
            with self.get_session_lock("sess", "job", MyClass) as obj:
                print(obj.a)  # 124
        """
        # 用 tuple 作 key 而非 f"{session_id}_{job_name}" 拼接：后者会让
        # ("a", "b_c") 与 ("a_b", "c") 都映射到 "a_b_c"，导致逻辑不同的
        # session/job 共享同一把锁与持久化对象（互斥失效 + 状态串扰）。
        if gc_id is None:
            session_job_key = ("session", str(session_id), str(job_name))
        else:
            session_job_key = (
                "request", str(session_id), str(gc_id), str(job_name)
            )

        return self._get_lock(session_job_key, cls)

    def get_request_lock(self, request_key: RequestKey, job_name="", cls=None):
        """Return a lock whose identity includes both session and GC.

        New runtime integrations should use this method.  ``get_session_lock``
        remains available for deliberately session-wide business state.
        """
        if not isinstance(request_key, RequestKey):
            raise TypeError("request_key must be RequestKey")
        key = (
            "request", request_key.session_id, request_key.gc_id, str(job_name)
        )
        return self._get_lock(key, cls)

    def _get_lock(self, session_job_key: tuple, cls=None):

        with self.session_job_lock_meta_lock:
            # 创建或复用 RLock
            if session_job_key not in self.session_job_locks:
                self.session_job_locks[session_job_key] = threading.RLock()
            lock = self.session_job_locks[session_job_key]

            # 创建或复用持久化 data 对象
            if cls is None:
                instance = object()
            elif session_job_key not in self.session_job_data:
                instance = cls()
                self.session_job_data[session_job_key] = instance
            else:
                instance = self.session_job_data[session_job_key]

            # 更新最后访问时间
            self.session_job_last_access[session_job_key] = time.time()

        return SessionJobLock(self, session_job_key, instance, lock)

    def _start_session_job_cleaner(self):
        """启动后台清理线程"""
        if self.session_job_cleaner_thread is None or not self.session_job_cleaner_thread.is_alive():
            self.session_job_cleaner_stop_event.clear()
            self.session_job_cleaner_thread = threading.Thread(
                target=self._session_job_cleaner_loop,
                daemon=True,
                name=f"session-job-cleaner"
            )
            self.session_job_cleaner_thread.start()
            logger.info(f"Started session_job cleaner thread for role")

    def _stop_session_job_cleaner(self):
        """停止后台清理线程"""
        if not hasattr(self, 'session_job_cleaner_thread'):
            return
        if self.session_job_cleaner_thread and self.session_job_cleaner_thread.is_alive():
            self.session_job_cleaner_stop_event.set()
            self.session_job_cleaner_thread.join(timeout=5)
            logger.info(f"Stopped session_job cleaner thread for role")

    def _session_job_cleaner_loop(self):
        """
        后台清理线程的主循环

        定期扫描并清理超过 clear_period_sec 没有访问的 session_job_key
        """
        while not self.session_job_cleaner_stop_event.is_set():
            try:
                # 每次检查间隔为清理周期的一半，确保及时清理
                check_interval = max(1, self.session_job_clear_period_sec // 2)
                if self.session_job_cleaner_stop_event.wait(timeout=check_interval):
                    # 收到停止信号
                    break

                current_time = time.time()
                keys_to_delete = []

                # 检查并标记过期的键
                with self.session_job_lock_meta_lock:
                    for session_job_key, last_access_time in list(self.session_job_last_access.items()):
                        elapsed_time = current_time - last_access_time
                        if elapsed_time > self.session_job_clear_period_sec:
                            # 检查对应的锁是否未被持有（尝试非阻塞获取）
                            lock = self.session_job_locks.get(session_job_key)
                            if lock and lock.acquire(blocking=False):
                                try:
                                    # 成功获取锁，说明没有线程在使用，可以删除
                                    keys_to_delete.append(session_job_key)
                                finally:
                                    lock.release()

                    # 删除过期的键（同时清理 data 持久化对象）
                    for key in keys_to_delete:
                        del self.session_job_locks[key]
                        self.session_job_data.pop(key, None)
                        del self.session_job_last_access[key]
                        logger.debug(f"Cleaned up session_job_key: {key}")

                if keys_to_delete:
                    logger.debug(f"Session job cleaner: removed {len(keys_to_delete)} expired keys")

                # 钩子：worker 端按 gc_id 懒建的 GraphCallContext 的 idle 清理
                # （子类 RoleImpl 覆写）。默认 no-op。复用本清理线程，避免再起线程。
                try:
                    self._cleanup_idle_gc_contexts()
                except Exception as e:
                    logger.error(f"_cleanup_idle_gc_contexts error: {e}", exc_info=True)

            except Exception as e:
                logger.error(f"Error in session_job_cleaner_loop: {str(e)}", exc_info=True)

    def _cleanup_idle_gc_contexts(self) -> None:
        """worker 端 GC idle 清理钩子。SessionLockManager 默认 no-op；RoleImpl 覆写。"""
        return
