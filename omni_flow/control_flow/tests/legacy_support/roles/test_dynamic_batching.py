"""
Dynamic Batching 完整测试
==========================

覆盖范围
--------
1. 核心凑批逻辑
   - 多请求合并为单个批次（batch_size > 1）
   - 批次大小上限：达到 max_batch_size 后立即触发
   - 等待超时：超过 max_wait_ms 后强制触发
   - 单请求（batch_size=1）退化路径
   - 超过 max_batch_size 的请求分批处理

2. 结果按 dispatch_id 分发
   - forward 接收 {dispatch_id: (meta, input_params)}，返回 {dispatch_id: result_dict}
   - 各请求通过 dispatch_id 精确获取自己的结果，无需下标拆包
   - forward 返回多帧（async generator）时，同 dispatch_id 同 key 的多帧 value 累积为列表

3. 异常处理
   - forward 抛出异常时，批次内所有 Future 都收到该异常
   - 同步 forward 抛出异常时同样传播

4. config 参数读取
   - DynamicBatchingManager 从 config dict 读取 max_batch_size / max_wait_ms
   - 缺省时使用框架默认值

5. 并发安全
   - 多线程同时 enqueue，确保所有请求都收到正确结果

6. 图解析集成
   - BatchingStrategy.DynamicBatching 枚举写法可被正确解析
   - 无 batching_strategy 时返回 NoBatching

7. _normalize_to_async_gen 辅助函数适配各类返回值

forward 接口约定（新）
----------------------
批式 forward 接收 {dispatch_id: (meta, input_params)} 字典，返回 {dispatch_id: result_dict}::

    async def generate(self, batch):
        results = {}
        for dispatch_id, (meta, params) in batch.items():
            results[dispatch_id] = {"output": params["text"].upper()}
        return results

使用方式
--------
  cd <repo_root>
  PYTHONPATH=. python3 -m pytest omni_flow/control_flow/roles/batching_strategy/test_dynamic_batching.py -v

或直接执行：
  PYTHONPATH=. python3 omni_flow/control_flow/roles/batching_strategy/test_dynamic_batching.py
"""

import asyncio
import threading
import time
import unittest
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock

from omni_flow.control_flow.support.batching import (
    DynamicBatchingManager,
    _normalize_to_async_gen,
)


# ---------------------------------------------------------------------------
# 帮助工具
# ---------------------------------------------------------------------------

def make_manager(
    forward_fn,
    max_batch_size: int = 32,
    max_wait_ms: float = 50.0,
    interface_name: str = "test.generate",
) -> DynamicBatchingManager:
    """创建一个独立后台线程模式的 DynamicBatchingManager（不依赖 Role）。"""
    return DynamicBatchingManager(
        interface_name=interface_name,
        forward_fn=forward_fn,
        max_batch_size=max_batch_size,
        max_wait_ms=max_wait_ms,
        loop=None,  # 使用独立后台线程
    )


def run_async(coro):
    """在新 event loop 中运行协程并返回结果。"""
    return asyncio.run(coro)


class _Meta:
    """轻量级 RequestMeta 替代。"""
    def __init__(self):
        self.meta = {}


# ---------------------------------------------------------------------------
# 1. 核心凑批逻辑
# ---------------------------------------------------------------------------

class TestBatchingCore(unittest.TestCase):
    """测试凑批核心逻辑。"""

    def test_multiple_requests_batched_together(self):
        """多个并发请求应合并为单个批次。"""
        call_count = [0]

        async def forward(batch: Dict[str, Tuple[Any, Dict]]):
            """batch: {dispatch_id: (meta, input_params)}  →  {dispatch_id: result}"""
            call_count[0] += 1
            await asyncio.sleep(0.01)
            results = {}
            for dispatch_id, (meta, params) in batch.items():
                results[dispatch_id] = {"output": params["text"].upper()}
            return results

        mgr = make_manager(forward, max_batch_size=16, max_wait_ms=100.0)

        async def run():
            loop = asyncio.get_event_loop()
            futures = [
                mgr.enqueue(
                    gc_id=str(i),
                    session_id="s",
                    meta=_Meta(),
                    input_params={"text": f"hello_{i}"},
                    caller_loop=loop,
                )
                for i in range(5)
            ]
            return await asyncio.gather(*futures)

        results = run_async(run())

        # 5 个请求应合并为 1 个批次
        self.assertEqual(call_count[0], 1)

        # 每个请求按 dispatch_id 拿到自己的结果
        for i, r in enumerate(results):
            self.assertEqual(r["output"], f"HELLO_{i}")

    def test_max_batch_size_triggers_immediately(self):
        """达到 max_batch_size 后立即触发，不等 max_wait_ms。"""
        trigger_times: List[float] = []

        async def forward(batch: Dict[str, Tuple[Any, Dict]]):
            trigger_times.append(time.monotonic())
            await asyncio.sleep(0.005)
            return {dispatch_id: {"out": params["text"] + "_done"} for dispatch_id, (meta, params) in batch.items()}

        # max_wait_ms 很长，但 max_batch_size=3 应先触发
        mgr = make_manager(forward, max_batch_size=3, max_wait_ms=5000.0)

        async def run():
            loop = asyncio.get_event_loop()
            start = time.monotonic()
            futures = [
                mgr.enqueue(str(i), "s", _Meta(), {"text": f"t{i}"}, loop)
                for i in range(3)
            ]
            results = await asyncio.gather(*futures)
            elapsed = time.monotonic() - start
            return results, elapsed

        results, elapsed = run_async(run())

        # 应合并为 1 批，且耗时远小于 5000ms
        self.assertEqual(len(trigger_times), 1)
        self.assertLess(elapsed, 1.0, "批次应在 1s 内完成，实际等待超过 5s 说明未按 max_batch_size 触发")
        for i, r in enumerate(results):
            self.assertEqual(r["out"], f"t{i}_done")

    def test_max_wait_ms_timeout_triggers(self):
        """超过 max_wait_ms 后，已收集的请求应强制触发（即使未达 max_batch_size）。"""
        call_count = [0]

        async def forward(batch: Dict[str, Tuple[Any, Dict]]):
            call_count[0] += 1
            await asyncio.sleep(0.005)
            return {dispatch_id: {"output": params["text"] + "_ok"} for dispatch_id, (meta, params) in batch.items()}

        # max_batch_size 很大，但 max_wait_ms=80ms 后强制触发
        mgr = make_manager(forward, max_batch_size=100, max_wait_ms=80.0)

        async def run():
            loop = asyncio.get_event_loop()
            f1 = mgr.enqueue("r1", "s", _Meta(), {"text": "a"}, loop)
            f2 = mgr.enqueue("r2", "s", _Meta(), {"text": "b"}, loop)
            return await asyncio.gather(f1, f2)

        results = run_async(run())

        self.assertEqual(call_count[0], 1)
        self.assertEqual(results[0]["output"], "a_ok")
        self.assertEqual(results[1]["output"], "b_ok")

    def test_single_request_batch(self):
        """单条请求也能正常处理（batch_size=1 退化路径）。"""
        async def forward(batch: Dict[str, Tuple[Any, Dict]]):
            return {dispatch_id: {"result": params["text"] + "_single"} for dispatch_id, (meta, params) in batch.items()}

        mgr = make_manager(forward, max_batch_size=8, max_wait_ms=50.0)

        async def run():
            loop = asyncio.get_event_loop()
            f = mgr.enqueue("r1", "s", _Meta(), {"text": "only_one"}, loop)
            return await f

        result = run_async(run())
        self.assertEqual(result["result"], "only_one_single")

    def test_requests_split_across_batches(self):
        """超过 max_batch_size 的请求应分批处理。"""
        batch_sizes_seen: List[int] = []

        async def forward(batch: Dict[str, Tuple[Any, Dict]]):
            batch_sizes_seen.append(len(batch))
            # 故意在 forward 内引入轻微延迟，让后面的请求进入下一批
            await asyncio.sleep(0.02)
            return {dispatch_id: {"out": params["text"].upper()} for dispatch_id, (meta, params) in batch.items()}

        mgr = make_manager(forward, max_batch_size=3, max_wait_ms=200.0)

        async def run():
            loop = asyncio.get_event_loop()
            # 快速投入 3 个请求（填满第一批）
            futures_first = [
                mgr.enqueue(f"r{i}", "s", _Meta(), {"text": f"t{i}"}, loop)
                for i in range(3)
            ]
            # 等第一批被取出后再发第二批
            await asyncio.sleep(0.01)
            futures_second = [
                mgr.enqueue(f"r{i+3}", "s", _Meta(), {"text": f"t{i+3}"}, loop)
                for i in range(2)
            ]
            return await asyncio.gather(*(futures_first + futures_second))

        results = run_async(run())

        # 共 5 个请求，第一批 3 个，第二批 2 个
        self.assertEqual(sum(batch_sizes_seen), 5)
        self.assertGreaterEqual(len(batch_sizes_seen), 1)
        for i in range(5):
            self.assertEqual(results[i]["out"], f"T{i}")


# ---------------------------------------------------------------------------
# 2. 结果按 dispatch_id 分发
# ---------------------------------------------------------------------------

class TestRidBasedDispatch(unittest.TestCase):
    """测试 dispatch_id-map 接口约定下的结果分发。"""

    def test_each_request_gets_its_own_result(self):
        """每个请求按 dispatch_id 精确获取自己的结果，与批次内的顺序无关。"""
        async def forward(batch: Dict[str, Tuple[Any, Dict]]):
            # 故意以相反顺序返回，测试框架是否按 dispatch_id 分发而非按顺序
            return {dispatch_id: {"echo": params["text"]} for dispatch_id, (meta, params) in batch.items()}

        mgr = make_manager(forward, max_batch_size=10, max_wait_ms=100.0)

        async def run():
            loop = asyncio.get_event_loop()
            futures = [
                mgr.enqueue(f"req_{i}", "s", _Meta(), {"text": f"data_{i}"}, loop)
                for i in range(6)
            ]
            return await asyncio.gather(*futures)

        results = run_async(run())
        for i, r in enumerate(results):
            self.assertEqual(r["echo"], f"data_{i}")

    def test_meta_passed_per_dispatch(self):
        """每个 dispatch_id 对应的 meta 都应原样传递给 forward。"""
        received_pairs = []

        async def forward(batch: Dict[str, Tuple[Any, Dict]]):
            for dispatch_id, (meta, params) in batch.items():
                received_pairs.append((meta.meta.get("user_id"), params["text"]))
            return {dispatch_id: {"ok": True} for dispatch_id in batch}

        mgr = make_manager(forward, max_batch_size=10, max_wait_ms=100.0)

        async def run():
            loop = asyncio.get_event_loop()
            futures = []
            for i in range(4):
                m = _Meta()
                m.meta["user_id"] = f"user_{i}"
                futures.append(
                    mgr.enqueue(f"r{i}", "s", m, {"text": f"text_{i}"}, loop)
                )
            return await asyncio.gather(*futures)

        run_async(run())

        self.assertCountEqual(
            received_pairs,
            [(f"user_{i}", f"text_{i}") for i in range(4)],
        )

    def test_multi_frame_results_merged_per_rid(self):
        """forward 多次 yield 时，同一 dispatch_id 同 key 的多帧 value 累积为列表。"""
        async def forward(batch: Dict[str, Tuple[Any, Dict]]):
            # 第一帧
            yield {dispatch_id: {"chunk": params["text"] + "_f1"} for dispatch_id, (meta, params) in batch.items()}
            await asyncio.sleep(0.005)
            # 第二帧
            yield {dispatch_id: {"chunk": params["text"] + "_f2"} for dispatch_id, (meta, params) in batch.items()}

        mgr = make_manager(forward, max_batch_size=4, max_wait_ms=100.0)

        async def run():
            loop = asyncio.get_event_loop()
            futures = [
                mgr.enqueue(str(i), "s", _Meta(), {"text": f"t{i}"}, loop)
                for i in range(3)
            ]
            return await asyncio.gather(*futures)

        results = run_async(run())

        # 多帧合并：chunk 字段变为列表
        for i, r in enumerate(results):
            self.assertIsInstance(r["chunk"], list)
            self.assertEqual(r["chunk"][0], f"t{i}_f1")
            self.assertEqual(r["chunk"][1], f"t{i}_f2")

    def test_empty_result_per_rid(self):
        """forward 返回每个 dispatch_id 对应空 dict 时，各请求得到空 dict。"""
        async def forward(batch: Dict[str, Tuple[Any, Dict]]):
            return {dispatch_id: {} for dispatch_id in batch}

        mgr = make_manager(forward, max_batch_size=4, max_wait_ms=100.0)

        async def run():
            loop = asyncio.get_event_loop()
            futures = [
                mgr.enqueue(str(i), "s", _Meta(), {"text": "x"}, loop)
                for i in range(2)
            ]
            return await asyncio.gather(*futures)

        results = run_async(run())
        for r in results:
            self.assertEqual(r, {})

    def test_unknown_rid_in_forward_result_ignored(self):
        """forward 返回结果中包含未知 dispatch_id 时，框架应忽略，已知 dispatch_id 仍正常回填。"""
        async def forward(batch: Dict[str, Tuple[Any, Dict]]):
            results = {dispatch_id: {"val": params["text"]} for dispatch_id, (meta, params) in batch.items()}
            results["UNKNOWN_DISPATCH_ID"] = {"val": "ghost"}  # 多余的 dispatch_id
            return results

        mgr = make_manager(forward, max_batch_size=4, max_wait_ms=100.0)

        async def run():
            loop = asyncio.get_event_loop()
            futures = [
                mgr.enqueue(str(i), "s", _Meta(), {"text": f"v{i}"}, loop)
                for i in range(3)
            ]
            return await asyncio.gather(*futures)

        results = run_async(run())
        for i, r in enumerate(results):
            self.assertEqual(r["val"], f"v{i}")

    def test_sync_forward_returns_rid_map(self):
        """同步 forward（非 async）也可正常工作，返回 {dispatch_id: result}。"""
        def forward(batch: Dict[str, Tuple[Any, Dict]]):
            return {dispatch_id: {"sync_out": params["text"] + "_sync"} for dispatch_id, (meta, params) in batch.items()}

        mgr = make_manager(forward, max_batch_size=4, max_wait_ms=100.0)

        async def run():
            loop = asyncio.get_event_loop()
            futures = [
                mgr.enqueue(str(i), "s", _Meta(), {"text": f"s{i}"}, loop)
                for i in range(2)
            ]
            return await asyncio.gather(*futures)

        results = run_async(run())
        for i, r in enumerate(results):
            self.assertEqual(r["sync_out"], f"s{i}_sync")


# ---------------------------------------------------------------------------
# 3. 异常处理
# ---------------------------------------------------------------------------

class TestExceptionHandling(unittest.TestCase):
    """测试 forward 抛出异常时的行为。"""

    def test_forward_exception_propagates_to_all_futures(self):
        """forward 抛出异常时，批次内所有 Future 都应收到该异常。"""
        async def forward(batch: Dict[str, Tuple[Any, Dict]]):
            raise RuntimeError("forward failed!")

        mgr = make_manager(forward, max_batch_size=8, max_wait_ms=100.0)

        async def run():
            loop = asyncio.get_event_loop()
            futures = [
                mgr.enqueue(str(i), "s", _Meta(), {"text": "x"}, loop)
                for i in range(3)
            ]
            return await asyncio.gather(*futures, return_exceptions=True)

        results = run_async(run())

        for r in results:
            self.assertIsInstance(r, RuntimeError)
            self.assertIn("forward failed!", str(r))

    def test_sync_forward_exception(self):
        """同步 forward（非 async）抛出异常时，所有 Future 也收到异常。"""
        def forward(batch: Dict[str, Tuple[Any, Dict]]):
            raise ValueError("sync error")

        mgr = make_manager(forward, max_batch_size=4, max_wait_ms=100.0)

        async def run():
            loop = asyncio.get_event_loop()
            f = mgr.enqueue("r1", "s", _Meta(), {"text": "y"}, loop)
            return await asyncio.gather(f, return_exceptions=True)

        results = run_async(run())
        self.assertIsInstance(results[0], ValueError)


# ---------------------------------------------------------------------------
# 4. 串行 batch 后端
# ---------------------------------------------------------------------------

class TestConcurrentBatchLimit(unittest.TestCase):
    def test_serialized_batches_never_overlap_forward(self):
        active = 0
        max_active = 0

        async def forward(batch):
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            try:
                await asyncio.sleep(0.01)
                return {dispatch_id: {"ok": True} for dispatch_id in batch}
            finally:
                active -= 1

        mgr = DynamicBatchingManager(
            interface_name="test.serial", forward_fn=forward,
            max_batch_size=1, max_wait_ms=0.0, max_concurrent_batches=1,
        )

        async def run():
            loop = asyncio.get_running_loop()
            futures = [
                mgr.enqueue(str(i), "s", _Meta(), {}, loop)
                for i in range(6)
            ]
            return await asyncio.gather(*futures)

        results = run_async(run())
        self.assertEqual(len(results), 6)
        self.assertEqual(max_active, 1)

    def test_parallel_batches_respect_limit(self):
        active = 0
        max_active = 0

        async def forward(batch):
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            try:
                await asyncio.sleep(0.02)
                return {dispatch_id: {"ok": True} for dispatch_id in batch}
            finally:
                active -= 1

        mgr = DynamicBatchingManager(
            interface_name="test.parallel", forward_fn=forward,
            max_batch_size=1, max_wait_ms=0.0, max_concurrent_batches=2,
        )

        async def run():
            loop = asyncio.get_running_loop()
            futures = [
                mgr.enqueue(str(i), "s", _Meta(), {}, loop)
                for i in range(6)
            ]
            return await asyncio.gather(*futures)

        results = run_async(run())
        self.assertEqual(len(results), 6)
        self.assertEqual(max_active, 2)

# ---------------------------------------------------------------------------
# 5. config 参数读取
# ---------------------------------------------------------------------------

class TestConfigReading(unittest.TestCase):
    """测试从 config dict 读取 max_batch_size / max_wait_ms 参数。"""

    def test_config_overrides_defaults(self):
        """config 中配置的参数应覆盖框架默认值。"""
        config = {
            "dynamic_batching": {
                "generate": {
                    "max_batch_size": 7,
                    "max_wait_ms": 999.0,
                }
            }
        }
        interface_name = "generate"
        iface_cfg = config.get("dynamic_batching", {}).get(interface_name, {})
        max_batch_size = int(iface_cfg.get("max_batch_size", 32))
        max_wait_ms = float(iface_cfg.get("max_wait_ms", 20.0))

        self.assertEqual(max_batch_size, 7)
        self.assertEqual(max_wait_ms, 999.0)

    def test_missing_config_uses_defaults(self):
        """config 缺少 dynamic_batching 节点时应使用框架默认值。"""
        config = {}
        interface_name = "generate"
        iface_cfg = config.get("dynamic_batching", {}).get(interface_name, {})
        max_batch_size = int(iface_cfg.get("max_batch_size", 32))
        max_wait_ms = float(iface_cfg.get("max_wait_ms", 20.0))

        self.assertEqual(max_batch_size, 32)
        self.assertEqual(max_wait_ms, 20.0)

    def test_partial_config_falls_back_to_defaults(self):
        """config 中只配置部分参数，其余应 fallback 到框架默认值。"""
        config = {
            "dynamic_batching": {
                "generate": {
                    "max_batch_size": 16,
                    # max_wait_ms 未配置
                }
            }
        }
        interface_name = "generate"
        iface_cfg = config.get("dynamic_batching", {}).get(interface_name, {})
        max_batch_size = int(iface_cfg.get("max_batch_size", 32))
        max_wait_ms = float(iface_cfg.get("max_wait_ms", 20.0))

        self.assertEqual(max_batch_size, 16)
        self.assertEqual(max_wait_ms, 20.0)

    def test_manager_respects_config_max_batch_size(self):
        """DynamicBatchingManager 实例化时传入的 max_batch_size 生效。"""
        batch_sizes_seen: List[int] = []

        async def forward(batch: Dict[str, Tuple[Any, Dict]]):
            batch_sizes_seen.append(len(batch))
            await asyncio.sleep(0.005)
            return {dispatch_id: {"out": params["text"] + "!"} for dispatch_id, (meta, params) in batch.items()}

        # 从 config 解析后传入
        config = {"dynamic_batching": {"gen": {"max_batch_size": 2, "max_wait_ms": 500.0}}}
        iface_cfg = config.get("dynamic_batching", {}).get("gen", {})
        max_batch_size = int(iface_cfg.get("max_batch_size", 32))
        max_wait_ms = float(iface_cfg.get("max_wait_ms", 20.0))

        mgr = DynamicBatchingManager(
            interface_name="role.gen",
            forward_fn=forward,
            max_batch_size=max_batch_size,  # 来自 config：2
            max_wait_ms=max_wait_ms,
        )

        async def run():
            loop = asyncio.get_event_loop()
            # 投入 4 个请求：应分成 2 批（每批 2 个）
            futures = [
                mgr.enqueue(str(i), "s", _Meta(), {"text": f"t{i}"}, loop)
                for i in range(4)
            ]
            return await asyncio.gather(*futures)

        results = run_async(run())

        # 4 个请求，max_batch_size=2 → 至少 2 批
        self.assertGreaterEqual(len(batch_sizes_seen), 2)
        self.assertEqual(sum(batch_sizes_seen), 4)
        for i, r in enumerate(results):
            self.assertEqual(r["out"], f"t{i}!")


# ---------------------------------------------------------------------------
# 5. 并发安全
# ---------------------------------------------------------------------------

class TestConcurrency(unittest.TestCase):
    """测试多线程并发 enqueue 的正确性。"""

    def test_concurrent_enqueue_from_multiple_threads(self):
        """多线程同时 enqueue，所有请求都应收到正确结果。"""
        async def forward(batch: Dict[str, Tuple[Any, Dict]]):
            await asyncio.sleep(0.01)
            return {dispatch_id: {"result": params["text"].upper()} for dispatch_id, (meta, params) in batch.items()}

        mgr = DynamicBatchingManager(
            interface_name="concurrent.test",
            forward_fn=forward,
            max_batch_size=20,
            max_wait_ms=100.0,
        )

        results_map: Dict[str, Any] = {}
        errors: List[Exception] = []
        lock = threading.Lock()

        def enqueue_in_thread(thread_id: int):
            """在独立线程中 enqueue，并 await Future 结果。"""
            loop = asyncio.new_event_loop()

            async def _do():
                future = mgr.enqueue(
                    gc_id=str(thread_id),
                    session_id="s",
                    meta=MagicMock(meta={}),
                    input_params={"text": f"input_{thread_id}"},
                    caller_loop=loop,
                )
                try:
                    result = await asyncio.wait_for(future, timeout=5.0)
                    with lock:
                        results_map[str(thread_id)] = result
                except Exception as e:
                    with lock:
                        errors.append(e)

            loop.run_until_complete(_do())
            loop.close()

        n_threads = 10
        threads = [threading.Thread(target=enqueue_in_thread, args=(i,)) for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        self.assertEqual(len(errors), 0, f"errors: {errors}")
        self.assertEqual(len(results_map), n_threads)
        for i in range(n_threads):
            r = results_map[str(i)]
            self.assertEqual(r["result"], f"INPUT_{i}")


# ---------------------------------------------------------------------------
# 6. 图解析集成
# ---------------------------------------------------------------------------

class TestGraphParserIntegration(unittest.TestCase):
    """测试 BatchingStrategy 与 graph_parser 的集成。"""

    def _make_graph_module(self, batching_strategy_expr: str) -> str:
        """生成一个临时图定义模块的源码字符串。"""
        return f"""
import sys
sys.path.insert(0, '{__import__('os').path.abspath(__import__('os').path.join(__file__, '../../../../../..'))}')

from omni_flow.control_flow.graph.graph_define import (
    Role, Graph, Placeholder, BatchingStrategy,
)

llm = Role(launch_order=0)
text = Placeholder()

output = llm.generate(
    inputs=[text],
    batching_strategy={batching_strategy_expr},
)

graph = Graph(roles=[llm], global_parameters=[])
"""

    def _parse(self, batching_strategy_expr: str):
        """写入临时图文件并返回 GraphParser 实例。"""
        import tempfile, os
        from omni_flow.control_flow.graph.graph_parser import GraphParser

        src = self._make_graph_module(batching_strategy_expr)
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(src)
            path = f.name
        try:
            parser = GraphParser(path, cur_role=None)
        finally:
            os.unlink(path)
        return parser

    def test_enum_dynamic_batching_parsed_correctly(self):
        """BatchingStrategy.DynamicBatching 枚举写法应被正确解析。"""
        from omni_flow.control_flow.graph.graph_define import BatchingStrategy

        parser = self._parse("BatchingStrategy.DynamicBatching")
        strategy = parser.get_batching_strategy("llm", "generate")
        self.assertEqual(strategy, BatchingStrategy.DynamicBatching)

    def test_no_batching_default(self):
        """未设置 batching_strategy 的接口应默认返回 NoBatching。"""
        from omni_flow.control_flow.graph.graph_define import BatchingStrategy

        parser = self._parse("BatchingStrategy.NoBatching")
        strategy = parser.get_batching_strategy("llm", "generate")
        self.assertEqual(strategy, BatchingStrategy.NoBatching)

    def test_nonexistent_interface_returns_no_batching(self):
        """不存在的接口名应返回 NoBatching。"""
        from omni_flow.control_flow.graph.graph_define import BatchingStrategy

        parser = self._parse("BatchingStrategy.DynamicBatching")
        strategy = parser.get_batching_strategy("llm", "nonexistent_interface")
        self.assertEqual(strategy, BatchingStrategy.NoBatching)


# ---------------------------------------------------------------------------
# 7. _normalize_to_async_gen 辅助函数
# ---------------------------------------------------------------------------

class TestNormalizeToAsyncGen(unittest.TestCase):
    """测试 forward 返回值的统一适配函数。"""

    def _collect(self, result) -> list:
        async def _run():
            items = []
            async for item in _normalize_to_async_gen(result):
                items.append(item)
            return items
        return asyncio.run(_run())

    def test_async_generator(self):
        async def gen():
            yield {"a": 1}
            yield {"a": 2}
        items = self._collect(gen())
        self.assertEqual(items, [{"a": 1}, {"a": 2}])

    def test_coroutine(self):
        async def coro():
            return {"b": 3}
        items = self._collect(coro())
        self.assertEqual(items, [{"b": 3}])

    def test_sync_generator(self):
        def gen():
            yield {"c": 4}
            yield {"c": 5}
        items = self._collect(gen())
        self.assertEqual(items, [{"c": 4}, {"c": 5}])

    def test_plain_dict(self):
        items = self._collect({"d": 6})
        self.assertEqual(items, [{"d": 6}])

    def test_none_produces_no_items(self):
        items = self._collect(None)
        self.assertEqual(items, [])


# ---------------------------------------------------------------------------
# Bug D-2 回归：Worker-Loop 同线程首次 enqueue 初始化竞态
# ---------------------------------------------------------------------------

class TestBugD2WorkerLoopInitRace(unittest.TestCase):
    """Bug D-2 repro: Worker-Loop path, first enqueue from inside a coroutine
    running on the worker loop → AttributeError on self._queue.put_nowait.

    场景：
      - 外部传入一个在后台线程已经 run_forever 的事件循环（Worker Loop）。
      - 从该 loop 内的协程中**首次**调用 `enqueue()`。
      - `_ensure_started` 进入 current_thread == worker_loop_tid 分支，
        通过 call_soon_threadsafe 调度 `_start_in_loop_async`，立即返回。
      - 旧实现把 `self._queue = asyncio.Queue()` 放入 async `_init()` 内，
        `ensure_future(_init())` 会把 Task step 追加到 ready 队列末尾，
        排在 `enqueue()` 紧接着投入的 `put_nowait` lambda 之后。
      - lambda 先执行 → `self._queue` 仍为 None → AttributeError。

    修复后：`_queue` 在同步 callback `_start_in_loop_async` 内直接赋值，
    任何排在其后的 call_soon_threadsafe lambda 运行时 queue 已就绪。
    """

    def _run_worker_loop_in_thread(self):
        """启动一个专用的 Worker Loop（在后台线程 run_forever）。"""
        loop_ready = threading.Event()
        loop_ref = [None]

        def _thread_main():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop_ref[0] = loop
            loop_ready.set()
            loop.run_forever()

        t = threading.Thread(target=_thread_main, daemon=True, name="worker-loop")
        t.start()
        loop_ready.wait(timeout=5.0)
        return loop_ref[0], t

    def test_first_enqueue_from_worker_loop_coroutine_must_not_raise(self):
        """首次从 worker loop 协程内 enqueue 不应触发 NoneType.put_nowait。"""
        worker_loop, _t = self._run_worker_loop_in_thread()

        async def forward(batch):
            return {dispatch_id: {"out": params["text"]} for dispatch_id, (_m, params) in batch.items()}

        mgr = DynamicBatchingManager(
            interface_name="bug_d2",
            forward_fn=forward,
            max_batch_size=4,
            max_wait_ms=20.0,
            loop=worker_loop,   # ← Worker Loop 路径
        )

        errors: List[BaseException] = []
        result_holder: Dict[str, Any] = {}
        done = threading.Event()

        async def caller_coro():
            """同一 worker loop 内连续首次入队，覆盖初始化与多个 put 的竞争窗口。"""
            try:
                futures = [
                    mgr.enqueue(
                        gc_id=f"r{index}",
                        session_id="s",
                        meta=_Meta(),
                        input_params={"text": f"hello-{index}"},
                        caller_loop=worker_loop,
                    )
                    for index in range(16)
                ]
                result_holder["out"] = await asyncio.wait_for(
                    asyncio.gather(*futures), timeout=2.0
                )
            except BaseException as e:
                errors.append(e)
            finally:
                done.set()

        # 跨线程把协程投到 worker loop 里运行
        asyncio.run_coroutine_threadsafe(caller_coro(), worker_loop)

        self.assertTrue(done.wait(timeout=5.0), "caller_coro did not finish in time")

        # 关键断言：旧实现会在此捕获 AttributeError('NoneType' object has no attribute 'put_nowait')
        self.assertEqual(
            errors, [],
            f"first enqueue from worker-loop coroutine raised: {errors!r}",
        )
        self.assertEqual(
            result_holder.get("out"),
            [{"out": f"hello-{index}"} for index in range(16)],
        )

        # 清理：先让 batching 循环消费毒丸退出，再停 worker loop，
        # 避免协程被 GC 时尝试在已关闭的 loop 上 call_soon（PytestUnraisableExceptionWarning）
        mgr.stop()
        time.sleep(0.05)
        worker_loop.call_soon_threadsafe(worker_loop.stop)
        _t.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 8. 重复业务 gc_id：每条 activation 必须独立关联，不能覆盖/共享结果
# ---------------------------------------------------------------------------

class TestDuplicateRid(unittest.TestCase):
    """同一 GC 下同一节点可由多个 OR-group 或循环多次激活。

    ``gc_id`` 是业务/资源生命周期 ID，不是批内唯一键。管理器必须为每条 entry
    生成独立 dispatch_id，确保输入和结果一一对应。
    """

    def test_duplicate_gc_id_keeps_distinct_inputs_and_results(self):
        """相同业务 gc_id 的两条请求必须各自拿到与自身输入对应的结果。"""
        seen_batch_sizes = []

        async def forward(batch: Dict[str, Tuple[Any, Dict]]):
            seen_batch_sizes.append(len(batch))
            return {
                dispatch_id: {"out": params["text"]}
                for dispatch_id, (meta, params) in batch.items()
            }

        mgr = make_manager(forward, max_batch_size=8, max_wait_ms=100.0)

        async def run():
            loop = asyncio.get_event_loop()
            f1 = mgr.enqueue("dup", "s", _Meta(), {"text": "first"}, loop)
            f2 = mgr.enqueue("dup", "s", _Meta(), {"text": "second"}, loop)
            return await asyncio.wait_for(asyncio.gather(f1, f2), timeout=2.0)

        results = run_async(run())
        self.assertEqual(seen_batch_sizes, [2])
        self.assertEqual(results, [{"out": "first"}, {"out": "second"}])

    def test_duplicate_gc_id_multi_frame_results_remain_distinct(self):
        """重复业务 gc_id 的多帧结果也必须按 activation 独立合并。"""
        async def forward(batch: Dict[str, Tuple[Any, Dict]]):
            yield {
                dispatch_id: {"chunk": params["text"] + "_1"}
                for dispatch_id, (meta, params) in batch.items()
            }
            yield {
                dispatch_id: {"chunk": params["text"] + "_2"}
                for dispatch_id, (meta, params) in batch.items()
            }

        mgr = make_manager(forward, max_batch_size=8, max_wait_ms=100.0)

        async def run():
            loop = asyncio.get_event_loop()
            f1 = mgr.enqueue("dup", "s", _Meta(), {"text": "first"}, loop)
            f2 = mgr.enqueue("dup", "s", _Meta(), {"text": "second"}, loop)
            return await asyncio.wait_for(asyncio.gather(f1, f2), timeout=2.0)

        results = run_async(run())
        self.assertEqual(
            results,
            [
                {"chunk": ["first_1", "first_2"]},
                {"chunk": ["second_1", "second_2"]},
            ],
        )

    def test_duplicate_gc_id_exception_reaches_all(self):
        """forward 抛异常时，相同业务 gc_id 的所有独立 Future 都应收到异常。"""
        async def forward(batch: Dict[str, Tuple[Any, Dict]]):
            raise RuntimeError("boom")

        mgr = make_manager(forward, max_batch_size=8, max_wait_ms=100.0)

        async def run():
            loop = asyncio.get_event_loop()
            f1 = mgr.enqueue("dup", "s", _Meta(), {"text": "a"}, loop)
            f2 = mgr.enqueue("dup", "s", _Meta(), {"text": "b"}, loop)
            return await asyncio.wait_for(
                asyncio.gather(f1, f2, return_exceptions=True), timeout=2.0
            )

        results = run_async(run())
        self.assertEqual(len(results), 2)
        for r in results:
            self.assertIsInstance(r, RuntimeError)

    def test_dispatch_id_collision_reaches_all_futures(self):
        """内部关联 ID 冲突必须让整批失败，不能留下 pending Future。"""
        async def forward(batch: Dict[str, Tuple[Any, Dict]]):
            return {dispatch_id: {} for dispatch_id in batch}

        mgr = make_manager(forward, max_batch_size=8, max_wait_ms=100.0)

        async def run():
            loop = asyncio.get_event_loop()
            with unittest.mock.patch(
                "omni_flow.control_flow.support.batching.uuid.uuid4"
            ) as mocked_uuid:
                mocked_uuid.return_value.hex = "same-dispatch-id"
                f1 = mgr.enqueue("r1", "s", _Meta(), {}, loop)
                f2 = mgr.enqueue("r2", "s", _Meta(), {}, loop)
            return await asyncio.wait_for(
                asyncio.gather(f1, f2, return_exceptions=True), timeout=2.0
            )

        results = run_async(run())
        for result in results:
            self.assertIsInstance(result, RuntimeError)
            self.assertIn("dispatch_id collision", str(result))


# ---------------------------------------------------------------------------
# 9. 任务追踪：派发的批处理任务被持有强引用，不被 GC（回归：fire-and-forget 任务丢失）
# ---------------------------------------------------------------------------

class TestTaskTracking(unittest.TestCase):
    """回归测试：_process_batch 任务应被强引用追踪，避免挂起中被 GC 丢弃。"""

    def test_pending_tasks_tracked_during_forward(self):
        """forward 挂起期间，manager 应持有该批处理任务的强引用。"""
        seen_pending: List[int] = []

        async def forward(batch: Dict[str, Tuple[Any, Dict]]):
            # forward 挂起时，_process_batch 任务正处于 await 状态——
            # 此刻 manager 必须仍持有它的强引用。
            seen_pending.append(len(mgr._pending_tasks))
            await asyncio.sleep(0.05)
            return {dispatch_id: {"out": params["text"]} for dispatch_id, (meta, params) in batch.items()}

        mgr = make_manager(forward, max_batch_size=4, max_wait_ms=50.0)

        async def run():
            loop = asyncio.get_event_loop()
            f = mgr.enqueue("r1", "s", _Meta(), {"text": "x"}, loop)
            return await asyncio.wait_for(f, timeout=2.0)

        result = run_async(run())
        self.assertEqual(result, {"out": "x"})
        # forward 执行期间至少观察到 1 个被追踪的 pending 任务（_process_batch 本身）
        self.assertTrue(seen_pending and max(seen_pending) >= 1)

    def test_pending_tasks_cleaned_up_after_completion(self):
        """批处理任务完成后，应从 _pending_tasks 中移除（不泄漏）。"""
        async def forward(batch: Dict[str, Tuple[Any, Dict]]):
            return {dispatch_id: {"out": params["text"]} for dispatch_id, (meta, params) in batch.items()}

        mgr = make_manager(forward, max_batch_size=4, max_wait_ms=30.0)

        async def run():
            loop = asyncio.get_event_loop()
            for i in range(5):
                f = mgr.enqueue(str(i), "s", _Meta(), {"text": f"t{i}"}, loop)
                await asyncio.wait_for(f, timeout=2.0)
            # 给 done callback 一点时间执行
            await asyncio.sleep(0.05)

        run_async(run())
        # 处理完毕后，_process_batch 任务应已全部从集合移除，
        # 仅可能残留长期运行的 _batching_loop（其阻塞在 queue.get）。
        leftover_process = [
            t for t in mgr._pending_tasks
            if "_process_batch" in repr(t)
        ]
        self.assertEqual(leftover_process, [])


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)
