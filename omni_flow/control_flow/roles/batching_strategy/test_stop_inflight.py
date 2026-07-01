"""验证子代理报告 #2：DynamicBatchingManager.stop() 是否会丢弃已进入
_process_batch 处理中的批次，导致调用方 Future 永久挂起。

stop() 的 docstring 声称"已经进入 _process_batch 处理中的批次不受影响，其
Future 会正常回填"。本测试构造：forward 阻塞在 batching loop 内的
asyncio.Event 上（模拟慢推理，如 50 步扩散），请求已被 _batching_loop 取出
进 _process_batch（in-flight），此时调用 stop()。

后台线程模式下 stop() 会 call_soon(loop.stop)。loop 停止后，仍挂起在
forward await 上的 _process_batch task 被直接销毁（"Task was destroyed but it
is pending!"），其 Future 永不回填 → 调用方永久挂起。

断言：stop() 后放行 forward，in-flight 的 forward 应能跑完并回填 Future。
"""

import asyncio
import threading
import unittest
from typing import Any, Dict, Tuple

from omni_flow.control_flow.roles.batching_strategy.dynamic_batching import (
    DynamicBatchingManager,
)


class _Meta:
    def __init__(self):
        self.meta = {}


class TestStopDoesNotAbandonInflightBatch(unittest.TestCase):

    def test_inflight_forward_completes_after_stop(self):
        entered = threading.Event()
        proceed = {"ev": None}
        finished = {"done": False}

        async def slow_forward(batch: Dict[str, Tuple[Any, Dict]]):
            proceed["ev"] = asyncio.Event()  # 绑定 batching loop
            entered.set()
            await proceed["ev"].wait()        # 挂起在 batching loop 上
            finished["done"] = True
            return {rid: {"output": "done"} for rid in batch}

        mgr = DynamicBatchingManager(
            interface_name="test.generate",
            forward_fn=slow_forward,
            max_batch_size=16,
            max_wait_ms=20.0,
            loop=None,  # 独立后台线程模式
        )

        caller_loop = asyncio.new_event_loop()
        threading.Thread(target=caller_loop.run_forever, daemon=True).start()

        fut_box = {}

        def _do_enqueue():
            fut_box["fut"] = mgr.enqueue(
                rid="r1", session_id="s", meta=_Meta(),
                input_params={"text": "x"}, caller_loop=caller_loop,
            )
        caller_loop.call_soon_threadsafe(_do_enqueue)

        self.assertTrue(entered.wait(timeout=5.0),
                        "forward never entered _process_batch")

        # 批次 in-flight，挂起在 batching loop 的 asyncio.Event 上。stop()。
        mgr.stop()

        # 放行 forward。若 batching loop 已被 stop() 杀掉，该 callback 不执行、
        # forward 不会跑完、Future 不回填。
        def _release():
            if proceed["ev"] is not None:
                proceed["ev"].set()
        mgr._loop.call_soon_threadsafe(_release)

        # in-flight 的 forward 应能跑完。
        self.assertTrue(
            _wait_flag(finished, "done", timeout=3.0),
            "in-flight forward was abandoned on stop() — loop.stop() killed a "
            "suspended _process_batch task; caller Future hangs forever",
        )

        # 等后台线程干净退出（drainer await 完 in-flight task 后 call_soon(stop)），
        # 避免 daemon loop 被 mid-drain 抛弃产生 "Task was destroyed" 噪声。
        if mgr._loop_thread is not None:
            mgr._loop_thread.join(timeout=3.0)


def _wait_flag(box, key, timeout):
    import time
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if box.get(key):
            return True
        time.sleep(0.02)
    return box.get(key, False)


if __name__ == "__main__":
    unittest.main()
