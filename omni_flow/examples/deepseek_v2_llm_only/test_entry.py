"""Step A 验证：业务侧 Entry（继承 v2 RoleImpl）能跑通 graph_call_with_cancel。

旧 entry.py 一字不改照搬过来（只换 import），通过 _stub_forward_fns 注入下游
LLM role 的模拟 forward。

不验证 HTTP 路由——entry.py 的 _handle_http_request 需要 outer_http_server 起 8181 端口；
这里直接调 self.graph_call_with_cancel 验证业务调用面。

Step C 接 sglang 跨进程时，下游 forward 不再走 _stub_forward_fns，而是通过真
跨进程 transport 来。
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import os
import unittest
from typing import Any, AsyncIterator, Dict, List
from unittest.mock import patch

import omni_flow.examples.deepseek_v2_llm_only.entry as entry_module
from omni_flow.examples.deepseek_v2_llm_only.entry import (
    Entry,
    _message_content_to_text,
    _normalize_messages,
)
from omni_flow.control_flow.roles.role import GraphCallResult
from omni_flow.control_flow.execution.engine import ControlFlowEngine
from omni_flow.control_flow.graph import compile_graph
from omni_flow.control_flow.graph.graph_parser import assemble_graph_parsers


# ============================================================================
# stub forward fns —— Step A 单进程下注入
# 真生产时这些方法在另一个进程（sglang fork）跑，通过 _omni_flow_ HTTP 路由来
# ============================================================================

async def _llm_parse_request(ip: Dict[str, Any]) -> AsyncIterator[Dict[str, Any]]:
    req = ip.get("input_request") or {}
    if isinstance(req, str):
        try:
            import json
            req = json.loads(req)
        except Exception:
            req = {"messages": [{"role": "user", "content": req}]}
    yield {
        "request_step": -1,
        "text_ids": req.get("text_ids") or [1, 2, 3, 4],
        "only_prefill": False,
        "max_new_tokens": req.get("max_new_tokens", 8),
        "sampling_params": req.get("sampling_params") or {},
        "input_extra_infos": req.get("input_extra_infos") or {},
    }


async def _llm_get_embedding(ip: Dict[str, Any]) -> AsyncIterator[Dict[str, Any]]:
    del ip
    yield {"text_emb": "<embed>"}


async def _llm_merge_input(ip: Dict[str, Any]) -> AsyncIterator[Dict[str, Any]]:
    n = len(ip.get("text_ids") or [])
    if n:
        yield {"prefill_len": n}


async def _llm_generate(ip: Dict[str, Any]) -> AsyncIterator[Dict[str, Any]]:
    max_new = ip.get("max_new_tokens", 4)
    if isinstance(max_new, str):
        try:
            max_new = int(max_new)
        except Exception:
            max_new = 4
    max_new = min(int(max_new), 8)
    for k in range(max_new):
        yield {
            "output_text": f"tok{k}",
            "output_tokens": [1000 + k],
            "audio_tokens": None,
            "step": k,
        }


_STUB = {
    "llm.interface.parse_request":   _llm_parse_request,
    "llm.interface.embedding_lookup": _llm_get_embedding,
    "llm.interface.merge_input":     _llm_merge_input,
    "llm.interface.generate":        _llm_generate,
}


def _single_process_engine_factory(plan, forward_fns, **kwargs):
    """Own every graph node locally when downstream roles are test stubs."""

    kwargs["local_role"] = None
    return ControlFlowEngine(plan, forward_fns, **kwargs)


def _compiled_plans(graph_path: str):
    with contextlib.redirect_stdout(io.StringIO()):
        parsers = assemble_graph_parsers(graph_path, role_label="entry")
    return {
        gid: compile_graph(parser.structured_graph)
        for gid, parser in parsers.items()
    }


def _make_entry() -> Entry:
    """构造 Entry——避开 entry.py 里的 outer_http_server 启动（端口冲突）。

    Entry.__init__ 会调 self.start() + 起 outer_http_server。我们绕开：
    直接 unittest 风格构造 v2 RoleImpl 然后包成"伪 Entry"——_stub_forward_fns
    注入。但旧 entry.py __init__ 接的 graph_path 必填——保留。
    """
    graph_path = os.path.join(os.path.dirname(__file__), "graph.py")
    # Entry.__init__ 会 super().__init__(name='entry', graph_path=..., config=...) +
    # self.start() + 起 HttpServer(port=8181) —— port 冲突会 raise
    # 我们改用 RoleImpl 直接构造，跳过 entry.py 的 HTTP 部分
    from omni_flow.control_flow.roles.role import RoleImpl

    class _NoHTTPEntry(RoleImpl):
        """与 Entry 行为一致但不起 HTTP server——单测用。"""
        def __init__(self, graph_path):
            super().__init__(
                name="entry", graph_path=graph_path, config={},
                _stub_forward_fns=_STUB,
                engine_factory=_single_process_engine_factory,
                _compiled_plans=_compiled_plans(graph_path),
                _test_mode=True,
            )

    return _NoHTTPEntry(graph_path)


class TestEntryV2(unittest.IsolatedAsyncioTestCase):

    async def test_http_handler_keeps_structured_graph_input(self):
        class Request:
            transport = None

            async def json(self):
                return {
                    "name": "send_request",
                    "meta": {"session_id": "structured"},
                    "input_params": {
                        "input_request": {
                            "messages": [{"role": "user", "content": "hello"}]
                        }
                    },
                }

        class Response:
            def __init__(self, *, status, headers):
                self.status = status
                self.headers = headers
                self.eof = False

            async def prepare(self, _request):
                return self

            async def write(self, _data):
                return None

            async def write_eof(self):
                self.eof = True

        entry = Entry.__new__(Entry)
        entry.consume_function_trace_capture = lambda _meta: None
        entry.memory_manager = type(
            "MemoryManager",
            (),
            {"get_real_tensor": staticmethod(lambda value: value)},
        )()
        observed = {}

        async def graph_call(name, session_id, input_params, **_kwargs):
            observed.update(
                name=name, session_id=session_id, input_params=input_params
            )

        entry.graph_call_with_cancel = graph_call
        with patch.object(entry_module.web, "StreamResponse", Response):
            response = await entry._handle_http_request(Request())

        self.assertTrue(response.eof)
        self.assertEqual(observed["name"], "send_request")
        self.assertEqual(observed["session_id"], "structured")
        self.assertIsInstance(
            observed["input_params"]["input_request"], dict
        )

    def test_message_content_to_text(self):
        self.assertEqual(_message_content_to_text("hello"), "hello")
        self.assertEqual(
            _message_content_to_text([
                {"type": "text", "text": "hi"},
                {"type": "image_url", "image_url": {"url": "file://a.png"}},
                {"type": "audio_url", "audio_url": {"url": "file://a.wav"}},
            ]),
            "hi[image][audio]",
        )

    def test_normalize_messages(self):
        out = _normalize_messages([
            {"role": "system", "content": "follow instruction"},
            {"role": "user", "content": [{"type": "text", "text": "hello"}]},
            {"role": "invalid", "content": None},
            "drop-this",
        ])
        self.assertEqual(
            out,
            [
                {"role": "system", "content": "follow instruction"},
                {"role": "user", "content": "hello"},
                {"role": "user", "content": ""},
            ],
        )

    async def test_entry_graph_call_with_cancel_streams_results(self):
        entry = _make_entry()
        results: List[GraphCallResult] = []

        async def on_result(ret: GraphCallResult) -> bool:
            # 验证 entry 的 on_result 接口签名
            results.append(ret)
            return True

        await entry.graph_call_with_cancel(
            name="send_request",
            session_id="test_s1",
            input_params={"input_request": {"text_ids": [1, 2, 3], "max_new_tokens": 3}},
            on_result=on_result,
        )

        # 至少有 wait（generate yield token）+ finish（system_finish 兜底）
        wait_results = [r for r in results if r.wait_outputs_or]
        finish_results = [r for r in results if r.finish_flags_or]
        self.assertGreater(len(wait_results), 0,
            msg=f"expected wait results, got {len(results)} total")
        self.assertGreaterEqual(len(finish_results), 1)
        # 验证公开结果字段
        for r in wait_results:
            self.assertTrue(r.success)
            self.assertEqual(r.session_id, "test_s1")
            self.assertIsNotNone(r.gc_id)
            # entry 业务读取的 ret.wait_outputs_or 是 dict
            self.assertIsInstance(r.wait_outputs_or, dict)
            # output_text 字段在
            self.assertIn("output_text", r.wait_outputs_or)

    async def test_cancel_via_on_result_returning_false(self):
        entry = _make_entry()

        seen: List[GraphCallResult] = []
        async def on_result(ret: GraphCallResult) -> bool:
            seen.append(ret)
            wait_frames = sum(bool(item.wait_outputs_or) for item in seen)
            return wait_frames < 2  # 2 个流式输出帧后 cancel

        await entry.graph_call_with_cancel(
            name="send_request",
            session_id="test_s2",
            input_params={"input_request": {"text_ids": [1], "max_new_tokens": 8}},
            on_result=on_result,
        )

        # 第 2 个流式输出帧触发 cancel 后不再消费后续输出；清理阶段是否
        # 另发 terminal/error envelope 不属于这个测试的业务帧断言。
        self.assertEqual(sum(bool(item.wait_outputs_or) for item in seen), 2)

    async def test_timeout_triggers_cancel(self):
        from omni_flow.control_flow.roles.role import RoleImpl

        # 业务 generate 故意慢
        async def slow_gen(ip):
            del ip
            await asyncio.sleep(2.0)
            yield {"output_text": "x", "output_tokens": [], "audio_tokens": None, "step": 0}

        stub = dict(_STUB)
        stub["llm.interface.generate"] = slow_gen

        graph_path = os.path.join(os.path.dirname(__file__), "graph.py")

        class E(RoleImpl):
            def __init__(self, gp):
                super().__init__(name="entry", graph_path=gp, config={},
                                 _stub_forward_fns=stub,
                                 engine_factory=_single_process_engine_factory,
                                 _compiled_plans=_compiled_plans(gp),
                                 _test_mode=True)

        entry = E(graph_path)

        async def on_result(ret):
            return True

        await entry.graph_call_with_cancel(
            name="send_request", session_id="t",
            input_params={"input_request": {"text_ids": [1], "max_new_tokens": 8}},
            on_result=on_result,
            timeout=0.1,
        )
        # 不 raise = 通过。timeout 内 cancel + 流程正确收尾。

    async def test_all_to_list_helper(self):
        from omni_flow.control_flow.roles.role import RoleImpl
        # dict / list / 普通值
        self.assertEqual(RoleImpl.all_to_list({"a": 1, "b": [1, 2]}),
                         {"a": 1, "b": [1, 2]})
        self.assertEqual(RoleImpl.all_to_list([1, "x", None]), [1, "x", None])


if __name__ == "__main__":
    unittest.main()
