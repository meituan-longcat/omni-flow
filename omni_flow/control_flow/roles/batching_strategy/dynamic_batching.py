"""
Dynamic Batching Manager
========================

职责
----
针对配置了 ``BatchingStrategy.DynamicBatching`` 的接口，将并发到来的多个单条请求
合并为一个批次后统一调用 ``forward``，再将批式结果按 rid 维度分发回各请求的 Future。

核心数据流
----------
单个请求进入 → ``enqueue()``
    │
    ▼
请求入队（AsyncQueue）+ 创建 ``asyncio.Future``
    │
    ▼（等待：凑满 max_batch_size 或超过 max_wait_ms）
``_batching_loop()``  ——  工作在固定事件循环中
    │
    ├── 取出 ≥1 条请求
    ├── 构造 batch_map：{rid: (meta, input_params)}
    ├── 调用 forward(batch_map) → {rid: result_dict}  ← 异步生成器
    ├── 按 rid 将结果写入对应 Future
    └── 若 forward 抛出异常 → 将 exception 写入所有未完成的 Future

``enqueue()`` 的调用方 await future → 拿到本条请求的结果 dict

forward 接口约定
----------------
批式接口的 ``forward`` 签名::

    async def generate(
        self,
        batch: Dict[str, Tuple[RequestMeta, Dict[str, Any]]],
    ) -> Dict[str, Dict[str, Any]]:
        \"\"\"
        batch: {rid: (meta, input_params)}
        返回: {rid: result_dict}
        \"\"\"
        results = {}
        for rid, (meta, params) in batch.items():
            results[rid] = {"output": do_inference(params)}
        return results

* 框架将本批次所有请求打包为 ``{rid: (meta, input_params)}`` 传给 forward。
* forward 返回 ``{rid: result_dict}``，框架按 rid 回填各请求的 Future。
* forward 的返回值可以是：
    - 普通协程（async def 返回 dict）：直接拿结果，回填各 rid 的 Future。
    - 异步生成器（async def + yield）：多次 yield ``{rid: partial_result}``，
      框架将多帧结果合并（同 rid 同 key 的多帧 value 拼成列表）后回填 Future。
    - 同步函数或同步生成器：同上，框架统一适配。

线程安全
--------
- ``enqueue()`` 可从任意线程/协程调用；它将 put 操作安全投递给 ``_loop``。
- ``_batching_loop`` 独占运行在 ``_loop`` 上，无需额外加锁。
- ``Future.set_result / set_exception`` 通过 ``call_soon_threadsafe`` 从
  ``_loop`` 投递到创建 Future 时所在的调用方 loop。
"""

from __future__ import annotations

import asyncio
import inspect
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from omni_flow.utils import logging

logger = logging.getLogger(__name__)

# 队列中的毒丸哨兵对象，用于通知 _batching_loop 优雅退出
_POISON_PILL = object()


# ---------------------------------------------------------------------------
# 单条请求的批式队列条目
# ---------------------------------------------------------------------------

@dataclass
class _BatchEntry:
    """一个待批处理的请求条目。

    ``request_rid`` 是业务/GC 生命周期 ID，允许同一 GC 的同一节点发生多次激活；
    ``dispatch_id`` 是本条入队记录的唯一关联 ID，仅用于 batch_map/result/Future
    分发。两者必须分离，不能假设一个 GC 内节点只激活一次。
    """
    request_rid: str
    dispatch_id: str
    session_id: str
    meta: Any                          # RequestMeta
    input_params: Dict[str, Any]       # 本条请求的输入参数
    future: asyncio.Future             # 调用方 await 的 Future（在调用方 loop 创建）
    caller_loop: asyncio.AbstractEventLoop  # Future 所属的 event loop
    enqueue_time: float = field(default_factory=time.monotonic)


# ---------------------------------------------------------------------------
# DynamicBatchingManager
# ---------------------------------------------------------------------------

class DynamicBatchingManager:
    """
    针对一个 ``(role, interface)`` 的 Dynamic Batching 管理器。

    Parameters
    ----------
    interface_name : str
        接口名，仅用于日志。
    max_batch_size : int
        最大批次大小，达到后立即触发。默认 32。
    max_wait_ms : float
        等待凑批的最大毫秒数，超时后强制触发。默认 20 ms。
    forward_fn : Callable
        实际的 forward 方法（子类实现），签名::

            async def forward(
                batch: Dict[str, Tuple[meta, input_params]]
            ) -> Dict[str, dict]:
                ...

        框架将本批次所有请求打包为 ``{rid: (meta, input_params)}`` 传入。
        forward 返回 ``{rid: result_dict}``，框架按 rid 回填各请求的 Future。
        forward 也可以是异步生成器，每次 yield ``{rid: partial_result}``，
        多帧结果会按 rid 累积后统一回填。
    loop : asyncio.AbstractEventLoop
        批处理循环运行所在的事件循环（Worker Loop）。
        若为 None，则在调用 ``enqueue()`` 时按需创建后台线程来运行。
    """

    def __init__(
        self,
        interface_name: str,
        forward_fn: Callable,
        max_batch_size: int = 32,
        max_wait_ms: float = 20.0,
        loop: Optional[asyncio.AbstractEventLoop] = None,
    ):
        self.interface_name = interface_name
        self.forward_fn = forward_fn
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms

        # 批处理循环所在的事件循环
        self._loop: Optional[asyncio.AbstractEventLoop] = loop
        # _loop 所在的操作系统线程 ID（用于检测"是否在 loop 所在线程中调用"）
        self._loop_thread_ident: Optional[int] = None
        self._loop_lock = threading.Lock()
        self._loop_thread: Optional[threading.Thread] = None

        # 内部请求队列（在 _loop 中使用，因此用 asyncio.Queue）
        self._queue: Optional[asyncio.Queue] = None
        self._started = False

        # 已派发但尚未完成的 _process_batch / _batching_loop 任务的强引用集合。
        # asyncio 事件循环只持有 Task 的弱引用，挂起中的 fire-and-forget 任务
        # 可能被 GC 回收，从而静默丢弃整批请求并使其 Future 永久挂起。
        # 在此持有强引用，任务完成后通过 done callback 移除。
        self._pending_tasks: set = set()

    # ------------------------------------------------------------------
    # 公开 API：入队
    # ------------------------------------------------------------------

    def enqueue(
        self,
        rid: str,
        session_id: str,
        meta: Any,
        input_params: Dict[str, Any],
        caller_loop: asyncio.AbstractEventLoop,
    ) -> asyncio.Future:
        """
        将一条请求加入批处理队列，返回 Future（在 caller_loop 中创建）。

        调用方 ``await future`` 可获得本条请求的结果（dict）。
        若 forward 抛出异常，future 会携带该异常。

        Parameters
        ----------
        rid : str
            业务请求/GC ID，仅用于追踪和资源归属；允许重复。管理器会为每条
            enqueue 记录生成唯一 ``dispatch_id``，作为 batch_map 与结果分发 key。
        session_id : str
        meta : RequestMeta
        input_params : dict
            单条请求的参数。
        caller_loop : asyncio.AbstractEventLoop
            调用方所在的 event loop，Future 在此 loop 创建并回填。
        """
        # Future 在调用方的 loop 中创建，这样调用方可以直接 await
        future: asyncio.Future = caller_loop.create_future()

        entry = _BatchEntry(
            request_rid=rid,
            dispatch_id=uuid.uuid4().hex,
            session_id=session_id,
            meta=meta,
            input_params=input_params,
            future=future,
            caller_loop=caller_loop,
        )

        self._ensure_started()

        # 从任意线程将 entry put 到 _loop 的 queue。
        # 注意：必须用 lambda 延迟对 self._queue.put_nowait 的求值。
        # 若直接写 call_soon_threadsafe(self._queue.put_nowait, entry)，
        # Python 会在调用 call_soon_threadsafe 时立即对参数求值，
        # 若此时 _queue 尚未在 Worker Loop 中初始化（为 None），会抛出
        # AttributeError: 'NoneType' object has no attribute 'put_nowait'。
        # 使用 lambda 可确保 put_nowait 在回调执行时（_queue 已就绪后）才被访问。
        self._loop.call_soon_threadsafe(lambda e=entry: self._queue.put_nowait(e))

        logger.debug(f"[DynamicBatching][{self.interface_name}] enqueued rid={rid}")
        return future

    # ------------------------------------------------------------------
    # 内部：任务追踪（防止 fire-and-forget 任务被 GC）
    # ------------------------------------------------------------------

    def _spawn_tracked(self, coro) -> asyncio.Task:
        """在当前 loop 中派发协程为 Task，并持有强引用直至完成。

        asyncio 仅对 Task 持弱引用，挂起中的 fire-and-forget 任务可能被 GC，
        导致整批请求静默丢失。此处将 Task 加入 ``_pending_tasks``，并在完成
        回调中移除，确保任务存活到执行结束。
        """
        task = asyncio.ensure_future(coro)
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)
        return task

    # ------------------------------------------------------------------
    # 内部：懒启动批处理循环
    # ------------------------------------------------------------------

    def _ensure_started(self):
        with self._loop_lock:
            if self._started:
                return
            self._started = True
            if self._loop is None or not self._loop.is_running():
                # ── 独立后台线程模式 ─────────────────────────────────────
                # 创建独立后台线程运行新 loop
                new_loop = asyncio.new_event_loop()
                self._loop = new_loop
                # 用 Event 等待 _queue 在后台线程中完成初始化
                ready_event = threading.Event()
                t = threading.Thread(
                    target=self._run_loop,
                    args=(new_loop, ready_event),
                    daemon=True,
                    name=f"DynBatch-{self.interface_name}",
                )
                t.start()
                self._loop_thread = t
                self._loop_thread_ident = t.ident  # 记录后台线程 ID
                # 阻塞直到 _queue 初始化完毕，确保 enqueue() 可以安全调用
                ready_event.wait(timeout=5.0)
            else:
                # ── Worker Loop 模式 ─────────────────────────────────────
                # 通过 CPython 私有属性获取 Worker Loop 所在线程 ID。
                # loop._thread_id 在 loop 运行后由 asyncio 内部赋值，
                # 可靠地标识 loop 当前运行的 OS 线程。
                worker_loop_tid: int = getattr(self._loop, '_thread_id', None)
                self._loop_thread_ident = worker_loop_tid

                # 判断当前是否就在 Worker Loop 所在线程（协程直接调用路径）。
                # 若是，不能同步 wait()——会死锁（阻塞 loop 本身）。
                # 此时 schedule 初始化任务即可；enqueue() 后续投入的 lambda
                # 与 _start_in_loop_async 同属 call_soon_threadsafe FIFO 队列，
                # _queue 初始化一定先于 put_nowait 执行。
                # 若当前在其他线程，则可以安全同步等待 ready_event。
                if threading.current_thread().ident == worker_loop_tid:
                    # 当前在 Worker Loop 线程内：schedule 初始化，不等待
                    self._loop.call_soon_threadsafe(self._start_in_loop_async)
                else:
                    # 当前在其他线程：可以安全地同步等待
                    ready_event = threading.Event()
                    self._loop.call_soon_threadsafe(
                        self._schedule_start_with_event, ready_event
                    )
                    ready_event.wait(timeout=5.0)

    def _run_loop(self, loop: asyncio.AbstractEventLoop, ready_event: Optional[threading.Event] = None):
        """后台线程入口：运行独立 event loop。"""
        asyncio.set_event_loop(loop)
        # _loop_thread_ident 已在 _ensure_started 中由主线程通过 t.ident 赋值，
        # 此处无需重复赋值（t.ident 与 current_thread().ident 相同）。
        loop.run_until_complete(self._main(ready_event))

    def _schedule_start_with_event(self, ready_event: threading.Event):
        """
        由 call_soon_threadsafe 调度，在 loop 线程中同步初始化 _queue，
        并启动 _batching_loop task，最后通知等待方。

        关键：_queue 必须在本同步 callback 内就绪，使得任何排在本 callback
        之后的 call_soon_threadsafe lambda（例如 enqueue 投入的 put_nowait）
        运行时 _queue 已非 None。若放入 async _init 内，Task 的 step 会被
        追加到 ready 队列末尾，排在 enqueue 的 lambda 之后 → 触发 AttributeError。
        """
        self._queue = asyncio.Queue()
        self._spawn_tracked(self._batching_loop())
        ready_event.set()

    def _start_in_loop_async(self):
        """
        由 call_soon_threadsafe 调度，在 loop 线程中（Worker Loop 路径）
        同步初始化 _queue，并启动 _batching_loop task。

        关键：_queue 的赋值必须发生在本同步 callback 内（而非放入 async 任务中），
        以保证在同一 FIFO 回调队列中排在本 callback 之后的 enqueue lambda
        能看到非 None 的 _queue。
        """
        self._queue = asyncio.Queue()
        self._spawn_tracked(self._batching_loop())

    async def _main(self, ready_event: Optional[threading.Event] = None):
        """独立后台 loop 的入口：初始化队列后进入批处理循环。"""
        self._queue = asyncio.Queue()
        # 通知 _ensure_started() 中的等待方，Queue 已就绪
        if ready_event is not None:
            ready_event.set()
        await self._batching_loop()

    # ------------------------------------------------------------------
    # 核心：批处理循环
    # ------------------------------------------------------------------

    async def _batching_loop(self):
        """
        持续运行的批处理协程：
        1. 阻塞等待第一条请求进入队列
        2. 等待 max_wait_ms 内尽可能多地收集请求（不超过 max_batch_size）
        3. 调用 forward，按 rid 回填 Future

        退出条件：
        - 队列中收到 _POISON_PILL 哨兵（由 stop() 注入）
        - asyncio.CancelledError（任务被取消）
        """
        logger.info(f"[DynamicBatching][{self.interface_name}] batching loop started "
                    f"max_batch_size={self.max_batch_size} max_wait_ms={self.max_wait_ms}")

        while True:
            # ── 等待第一条 ────────────────────────────────────────────────
            try:
                first_entry = await self._queue.get()
            except asyncio.CancelledError:
                break

            # 检查毒丸：stop() 注入的退出信号
            if first_entry is _POISON_PILL:
                logger.info(f"[DynamicBatching][{self.interface_name}] received stop signal, exiting")
                break

            batch: List[_BatchEntry] = [first_entry]
            deadline = time.monotonic() + self.max_wait_ms / 1000.0

            # ── 凑批：在 deadline 内尽可能多地取 ────────────────────────
            while len(batch) < self.max_batch_size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    entry = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                    if entry is _POISON_PILL:
                        # 凑批过程中收到毒丸，先处理当前批次，毒丸重新入队以退出外层循环
                        self._queue.put_nowait(_POISON_PILL)
                        break
                    batch.append(entry)
                except asyncio.TimeoutError:
                    break

            # ── 执行批次 forward ─────────────────────────────────────────
            self._spawn_tracked(self._process_batch(batch))

    # ------------------------------------------------------------------
    # 批次执行与结果分发
    # ------------------------------------------------------------------

    async def _process_batch(self, batch: List[_BatchEntry]):
        """
        执行一批请求：构造 batch_map → forward → 按 rid 回填 Future。

        batch_map 格式（传给 forward 的参数）::

            {rid: (meta, input_params)}

        forward 返回格式::

            {rid: result_dict}          # 普通返回 / 协程返回
            {rid: partial_result_dict}  # 异步生成器每次 yield 的帧

        多帧时，同一 rid 同一 key 的多个 value 累积为列表后统一回填 Future。
        """
        request_rids = [e.request_rid for e in batch]
        dispatch_ids = [e.dispatch_id for e in batch]
        logger.info(
            f"[DynamicBatching][{self.interface_name}] processing batch "
            f"size={len(batch)} request_rids={request_rids}"
        )

        # batch backend 只使用 dispatch_id 做关联；RequestMeta.rid 仍保留原始
        # request_rid，供业务日志、缓存和 MemoryManager 资源生命周期使用。
        batch_map: Dict[str, Tuple[Any, Dict[str, Any]]] = {
            e.dispatch_id: (e.meta, e.input_params) for e in batch
        }
        entry_map: Dict[str, List[_BatchEntry]] = {
            e.dispatch_id: [e] for e in batch
        }
        result_chunks: Dict[str, List[Dict[str, Any]]] = {
            e.dispatch_id: [] for e in batch
        }

        try:
            # dispatch_id 由管理器逐 entry 生成，必须唯一。重复业务 request_rid
            # 是合法的，但内部关联 ID 冲突必须让整批 Future 一致失败，不能在
            # try 外抛出后留下永久 pending 的调用方。
            if len(dispatch_ids) != len(set(dispatch_ids)):
                raise RuntimeError(
                    f"[DynamicBatching][{self.interface_name}] internal dispatch_id collision"
                )

            # ── 调用 forward ──────────────────────────────────────────────
            raw_result = self.forward_fn(batch_map)
            # 统一转为异步生成器，每帧应为 {rid: result_dict}
            async for frame in _normalize_to_async_gen(raw_result):
                if not isinstance(frame, dict):
                    logger.warning(
                        f"[DynamicBatching][{self.interface_name}] "
                        f"forward yielded non-dict frame: {type(frame)}, skipping"
                    )
                    continue
                # 将本帧中每个 rid 的结果追加到 result_chunks
                for rid, per_rid_result in frame.items():
                    if rid in result_chunks:
                        result_chunks[rid].append(per_rid_result if per_rid_result is not None else {})
                    else:
                        logger.warning(
                            f"[DynamicBatching][{self.interface_name}] "
                            f"forward returned unknown rid={rid}, ignoring"
                        )

            # ── 回填各 rid 的 Future ──────────────────────────────────────
            # 注意：若 forward 返回 None（_normalize_to_async_gen 不 yield 任何帧），
            # result_chunks 中各 rid 的列表为空，_finalize_batch 会回填空 dict {}。
            # 这是预期行为——None 等价于"无输出"。
            self._finalize_batch(entry_map, result_chunks)

        except Exception as exc:
            logger.error(
                f"[DynamicBatching][{self.interface_name}] forward failed: {exc}",
                exc_info=True,
            )
            # 将异常写入所有未完成 Future
            for entry in batch:
                if not entry.future.done():
                    entry.caller_loop.call_soon_threadsafe(
                        _safe_set_exception, entry.future, exc
                    )

    def _finalize_batch(
        self,
        entry_map: Dict[str, List[_BatchEntry]],
        result_chunks: Dict[str, List[Dict[str, Any]]],
    ):
        """
        将各 rid 累积的 result_chunks 合并为最终输出，通过 Future 回填。

        若只有一帧：直接返回该帧 dict。
        若多帧：将多帧同 key 的 value 合并为列表。
        若零帧：回填空 dict。

        key 是管理器生成的唯一 dispatch_id，严格对应一条 entry。业务 request_rid
        即使重复也不会共享结果。
        """
        for rid, chunks in result_chunks.items():
            entries = entry_map.get(rid)
            if not entries:
                continue

            if len(chunks) == 0:
                result = {}
            elif len(chunks) == 1:
                result = chunks[0]
            else:
                # 多帧合并：同 key 的多个 value 拼成列表
                result: Dict[str, Any] = {}
                for chunk in chunks:
                    for key, val in chunk.items():
                        if key not in result:
                            result[key] = []
                        result[key].append(val)

            # 通过 call_soon_threadsafe 回填 Future（跨 loop 安全）
            for entry in entries:
                if entry.future.done():
                    continue
                entry.caller_loop.call_soon_threadsafe(
                    _safe_set_result, entry.future, result
                )

    # ------------------------------------------------------------------
    # 停止
    # ------------------------------------------------------------------

    def stop(self):
        """停止批处理循环（用于 Role 析构时清理资源）。

        流程：
        1. 向队列投入毒丸（_POISON_PILL）通知 _batching_loop 优雅退出——
           这解决了 _batching_loop 阻塞在 queue.get() 无法感知停止信号的问题。
        2. 将队列中所有尚未处理的 entry（毒丸之前入队的请求）的 Future 注入
           CancelledError，避免调用方永久挂起。
        3. 对独立后台线程模式，等所有 in-flight 的 _process_batch 跑完后再
           终止线程（loop.stop），保证已派发批次的 Future 正常回填。

        注意：已经进入 _process_batch 处理中的批次不受影响，其 Future 会正常回填
        （stop 会先 await 这些 in-flight task 再停 loop）。
        """
        self._started = False

        if self._loop is None:
            return

        def _drain_and_stop():
            """在 loop 线程中执行：排空队列、注入 CancelledError、投毒丸。"""
            if self._queue is None:
                return
            # 排空队列中的等待请求，向其 Future 注入 CancelledError
            drained = 0
            while not self._queue.empty():
                try:
                    item = self._queue.get_nowait()
                    if item is _POISON_PILL:
                        continue
                    entry: _BatchEntry = item
                    if not entry.future.done():
                        entry.caller_loop.call_soon_threadsafe(
                            _safe_set_exception,
                            entry.future,
                            asyncio.CancelledError("DynamicBatchingManager stopped"),
                        )
                    drained += 1
                except asyncio.QueueEmpty:
                    break
            if drained:
                logger.info(
                    f"[DynamicBatching][{self.interface_name}] "
                    f"drained {drained} pending entries on stop"
                )
            # 投入毒丸，通知 _batching_loop 退出
            self._queue.put_nowait(_POISON_PILL)

        if self._loop.is_running():
            self._loop.call_soon_threadsafe(_drain_and_stop)
            if self._loop_thread is not None:
                # 独立后台线程模式：必须等"已 in-flight 的 _process_batch"跑完再停 loop。
                # 直接 call_soon(loop.stop) 会在仍挂起于 forward await 的 _process_batch
                # task 上销毁它（"Task was destroyed but it is pending!"），其调用方
                # Future 永不回填 → 调用方永久挂起（违反 docstring 承诺）。
                # 改为调度一个 drainer 协程：先让 _batching_loop 吃掉毒丸退出，再 await
                # 所有剩余 _pending_tasks（即 in-flight 的 _process_batch），最后才 stop。
                async def _drain_tasks_then_stop():
                    # 让出一次，确保 _drain_and_stop 投的毒丸被 _batching_loop 消费、
                    # _batching_loop 自身退出并从 _pending_tasks 移除。
                    await asyncio.sleep(0)
                    # 等所有 in-flight task 完成（排除 drainer 自身）。
                    me = asyncio.current_task()
                    pending = [t for t in self._pending_tasks if t is not me and not t.done()]
                    if pending:
                        await asyncio.gather(*pending, return_exceptions=True)
                    # 用 call_soon 调度 stop，让本 drainer 协程先干净返回，避免
                    # loop.stop() 在 drainer 仍 await 时把它留成 pending task。
                    self._loop.call_soon(self._loop.stop)
                self._loop.call_soon_threadsafe(
                    lambda: self._spawn_tracked(_drain_tasks_then_stop())
                )


# ---------------------------------------------------------------------------
# 帮助函数
# ---------------------------------------------------------------------------

def _safe_set_result(future: asyncio.Future, result: Any):
    """在 Future 所属 loop 中安全地设置结果（若已 done 则跳过）。"""
    if not future.done():
        future.set_result(result)


def _safe_set_exception(future: asyncio.Future, exc: BaseException):
    """在 Future 所属 loop 中安全地设置异常（若已 done 则跳过）。

    注意：exc 类型为 BaseException（而非 Exception），以支持 asyncio.CancelledError
    （Python 3.8+ 中 CancelledError 继承自 BaseException 而非 Exception）。
    """
    if not future.done():
        future.set_exception(exc)


async def _normalize_to_async_gen(result: Any):
    """
    将 forward 返回值统一转换为异步生成器（与 RoleImpl._normalize_to_async_gen 对齐）。
    """
    if inspect.isasyncgen(result):
        async for item in result:
            yield item
    elif inspect.isawaitable(result):
        val = await result
        if val is not None:
            yield val
    elif inspect.isgenerator(result):
        for item in result:
            yield item
    elif result is not None:
        yield result
