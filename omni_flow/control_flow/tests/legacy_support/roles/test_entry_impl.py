"""EntryImpl 单测（token 拆包 + text 字符切分 + timeline 采集侧）。

覆盖 EntryImpl（entry 角色专用基类）的全部专属能力：
1. token 拆包（TestSplitTextByChars / TestSplitMergedTokens）：sglang decode 批合并帧
   → 逐 token 的拆包逻辑（_split_merged_tokens / _split_text_by_chars），纯逻辑
   （staticmethod，无需构造 EntryImpl / 真网络）。
2. timeline 采集侧 / 对外公开（TestEntryImplHasMethods / TestCollectTimeline /
   TestCollectTimelineLive）：collect_timeline / profile_cluster / mount_timeline_http
   ——entry 向全集群 broadcast 拉快照、对外挂 timeline HTTP（已从 RoleImpl 搬到
   EntryImpl）。用 _test_mode + auto_start_outer_http=False 构造，注入 stub
   server_register + http_server 模拟 broadcast。

注：RoleImpl 的 timeline **提供侧** handler（_handle_timeline_dump/ctrl，每个 worker
都需能提供自己 timeline）测试在 test_timeline_recycle.py（对象是 RoleImpl，不同类）。
"""

import asyncio
import json
import os
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

from omni_flow.control_flow.roles.role import RoleImpl
from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.control_flow.protocol import RequestKey
from omni_flow.control_flow import timeline as tl
from omni_flow.control_flow.timeline import collector
from omni_flow.control_flow.timeline.event import SpanKey


class TestFunctionTraceCapture(unittest.TestCase):
    def setUp(self):
        self.entry = EntryImpl.__new__(EntryImpl)
        self.entry._function_trace_capture_lock = threading.Lock()
        self.entry._function_trace_capture_id = "webui-test"

    def test_capture_is_consumed_once(self):
        first = {}
        second = {}
        self.assertEqual(self.entry.consume_function_trace_capture(first), "webui-test")
        self.assertEqual(first["function_trace_id"], "webui-test")
        self.assertEqual(self.entry.consume_function_trace_capture(second), "")
        self.assertNotIn("function_trace_id", second)

    def test_explicit_request_trace_does_not_consume_armed_capture(self):
        meta = {"function_trace_id": "explicit"}
        self.assertEqual(self.entry.consume_function_trace_capture(meta), "explicit")
        self.assertEqual(self.entry._function_trace_capture_id, "webui-test")


class TestSplitTextByChars(unittest.TestCase):
    def test_even_split_ascii(self):
        # "abcdef" 分 3 段 → ["ab","cd","ef"]
        self.assertEqual(EntryImpl._split_text_by_chars("abcdef", 3), ["ab", "cd", "ef"])

    def test_remainder_front_loaded(self):
        # "abcde"(5) 分 2 段 → 前段多 1：["abc","de"]
        self.assertEqual(EntryImpl._split_text_by_chars("abcde", 2), ["abc", "de"])

    def test_chinese_not_broken(self):
        # 中文按字符（码点）切分，不切断多字节字符。"你好世界"(4) 分 2 → ["你好","世界"]
        self.assertEqual(EntryImpl._split_text_by_chars("你好世界", 2), ["你好", "世界"])

    def test_chinese_remainder(self):
        # "你好世"(3) 分 2 → 前段多 1：["你好","世"]
        self.assertEqual(EntryImpl._split_text_by_chars("你好世", 2), ["你好", "世"])

    def test_len_less_than_n(self):
        # L<n：前 L 段各 1 字符，其余空。"ab"(2) 分 4 → ["a","b","",""]
        self.assertEqual(EntryImpl._split_text_by_chars("ab", 4), ["a", "b", "", ""])

    def test_empty_text(self):
        self.assertEqual(EntryImpl._split_text_by_chars("", 3), ["", "", ""])

    def test_full_segments_concat_equals_original(self):
        # 拼回等于原文（任意 n）
        text = "你好abc世界123"
        for n in (1, 2, 3, 5, len(text), len(text) + 2):
            segs = EntryImpl._split_text_by_chars(text, n)
            self.assertEqual(len(segs), n)
            self.assertEqual("".join(segs), text)


class TestSplitMergedTokens(unittest.TestCase):
    def test_basic_split_counts_and_order(self):
        merged = {
            "output_text": "abcd",
            "output_tokens": [11, 22, 33, 44],
            "step": [5, 6, 7, 8],
        }
        frames = EntryImpl._split_merged_tokens(merged)
        self.assertEqual(len(frames), 4)
        # 顺序 + 逐 token 内容
        self.assertEqual([f["output_tokens"] for f in frames],
                         [[11], [22], [33], [44]])
        self.assertEqual([f["step"] for f in frames], [5, 6, 7, 8])
        # text 字符平均切分（4 字符 4 token → 每 token 1 字符）
        self.assertEqual([f["output_text"] for f in frames], ["a", "b", "c", "d"])
        # 拼回文本一致
        self.assertEqual("".join(f["output_text"] for f in frames), "abcd")

    def test_chinese_text_split(self):
        merged = {
            "output_text": "你好世界",
            "output_tokens": [1, 2],
            "step": [1, 2],
        }
        frames = EntryImpl._split_merged_tokens(merged)
        self.assertEqual([f["output_text"] for f in frames], ["你好", "世界"])

    def test_tail_fields_on_last_only(self):
        # finish/full_* 等整批字段只挂末 token
        merged = {
            "output_text": "xy",
            "output_tokens": [7, 8],
            "step": [1, 2],
            "finish": True,
            "full_output_tokens": [7, 8],
            "max_new_tokens": 0,
        }
        frames = EntryImpl._split_merged_tokens(merged)
        self.assertEqual(len(frames), 2)
        # 首 token 不带 tail 字段
        self.assertNotIn("finish", frames[0])
        self.assertNotIn("full_output_tokens", frames[0])
        self.assertNotIn("max_new_tokens", frames[0])
        # 末 token 带全部 tail 字段
        self.assertTrue(frames[1]["finish"])
        self.assertEqual(frames[1]["full_output_tokens"], [7, 8])
        self.assertEqual(frames[1]["max_new_tokens"], 0)

    def test_step_fallback_when_mismatch(self):
        # step 缺失 → 用索引兜底
        merged = {"output_text": "ab", "output_tokens": [1, 2]}
        frames = EntryImpl._split_merged_tokens(merged)
        self.assertEqual([f["step"] for f in frames], [0, 1])

    def test_empty_batch(self):
        merged = {"output_text": "", "output_tokens": [], "step": []}
        self.assertEqual(EntryImpl._split_merged_tokens(merged), [])

    def test_backward_compat_non_list_tokens(self):
        # output_tokens 非 list（老格式 / 单 token）→ 原样单帧返回
        merged = {"output_text": "hi", "output_tokens": 42, "step": 3}
        frames = EntryImpl._split_merged_tokens(merged)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0]["output_tokens"], 42)

    def test_single_token_batch(self):
        merged = {"output_text": "hello", "output_tokens": [99], "step": [1]}
        frames = EntryImpl._split_merged_tokens(merged)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0]["output_tokens"], [99])
        self.assertEqual(frames[0]["output_text"], "hello")  # 单 token 拿全部 text


# ===========================================================================
# timeline 采集侧 / 对外公开（collect_timeline / profile_cluster / mount_timeline_http）
# ===========================================================================

def _make_entry():
    # auto_start_outer_http=False：测试不起对外 http；_test_mode 跳过真实基础设施。
    return EntryImpl(graph_path="x", _test_mode=True, auto_start_outer_http=False)


def _make_role(name="llm"):
    return RoleImpl(name=name, graph_path="x", _test_mode=True)


class TestEntryRoleName(unittest.TestCase):
    def test_defaults_to_entry_role(self):
        entry = _make_entry()
        self.assertEqual(entry.name, "entry")

    def test_preserves_explicit_frontend_role_name(self):
        entry = EntryImpl(
            graph_path="x",
            name="triton",
            _test_mode=True,
            auto_start_outer_http=False,
        )
        self.assertEqual(entry.name, "triton")


class _StubMeta:
    def __init__(self, ip, port):
        self.ip = ip
        self.port = port
        self.ipc_path = None


class _StubRegistry:
    def __init__(self, roles):
        self._roles = roles

    def get_all_roles(self):
        return self._roles

    def get_all_ttl_alive_roles(self):
        return self._roles


class _StubHttpServer:
    """按 (ip,port) 返回预置 dump/ctrl 响应，模拟 zmq broadcast。

    return_error=True 时真实 ZmqServer.send_request 把 handler 响应包在
    {"result": <handler dict>, "error": None} 里；这里如实模拟该包装。
    """
    def __init__(self, responses):
        self._responses = responses

    async def send_request(self, host=None, port=None, path=None, json_data=None,
                           http_timeout=5.0, return_error=False, ipc_path=None):
        handler_resp = self._responses.get((host, port), {}).get(path, {"success": False})
        if return_error:
            return {"result": handler_resp, "error": None}
        return handler_resp


def _snap_dict(metric, total, count):
    return {
        metric: {
            "cum": {
                "count": count, "total": total, "vmin": total / count, "vmax": total / count,
                "digest": {"delta": 100.0, "centroids": [[total / count, count]]},
            }
        }
    }


class TestRouteResolutionScope(unittest.TestCase):
    def setUp(self):
        self.role = _make_role("entry")
        self.current_plan = MagicMock()
        self.current_plan.nodes = {
            "entry.graph_call.send_request",
            "llm.interface.generate",
        }
        self.current_plan.interface_nodes = {}

        other_plan = MagicMock()
        other_plan.nodes = {"dit.interface.generate"}
        other_plan.interface_nodes = {}

        self.role.mgp = MagicMock()
        self.role.mgp.plans = {"llm_graph": self.current_plan, "dit_graph": other_plan}
        self.role.mgp.all_nodes = self.current_plan.nodes | other_plan.nodes
        self.role.server_register = MagicMock()
        self.role.server_register.get_route_path.return_value = {
            "llm": {
                "llm.interface.generate": [
                    ("10.0.0.2", 8002, 0, "/tmp/llm.sock")
                ]
            },
            "dit": {
                "dit.interface.generate": [
                    ("10.0.0.3", 8003, 0, "/tmp/dit.sock")
                ]
            },
        }
        self.role._shared_transport = MagicMock()
        self.role.memory_manager = MagicMock()

    def test_active_gc_only_resolves_current_plan_nodes(self):
        self.role._resolve_and_register_remote_addrs(
            "session", gc_id="gc", plan=self.current_plan,
            register_preload=False,
        )

        query_map = self.role.server_register.get_route_path.call_args.args[1]
        self.assertEqual(set(query_map), {"llm"})
        self.assertEqual(set(query_map["llm"]), {"llm.interface.generate"})
        self.role._shared_transport.register_remote_address.assert_called_once_with(
            "llm.interface.generate", "10.0.0.2", 8002, "/tmp/llm.sock",
            gc_id="gc",
        )

    def test_startup_without_plan_still_resolves_all_graph_nodes(self):
        self.role._resolve_and_register_remote_addrs(
            "", plan=None, register_preload=False,
        )

        query_map = self.role.server_register.get_route_path.call_args.args[1]
        self.assertEqual(set(query_map), {"llm", "dit"})
        self.assertEqual(set(query_map["llm"]), {"llm.interface.generate"})
        self.assertEqual(set(query_map["dit"]), {"dit.interface.generate"})


class TestPreloadSubscriberLifecycle(unittest.TestCase):
    def setUp(self):
        self.role = _make_role("entry")
        self.role.server_register = MagicMock()
        self.role.server_register.batch_get_mm_info.return_value = {
            ("10.0.0.2", 8002): (9002, "/tmp/mm.sock")
        }
        self.role.memory_manager = MagicMock()
        self.role.memory_manager.add_session_subscribers.return_value = {
            "kv_cache": True, "history_info": True,
        }
        self.role.memory_manager.remove_session_subscribers.return_value = {
            "kv_cache": True, "history_info": True,
        }
        self.downstream = {"llm": ("10.0.0.2", 8002)}

    def test_overlapping_gc_removes_only_after_last_owner(self):
        self.role._register_preload_subscribers(
            "session", self.downstream, gc_id="gc-1",
        )
        self.role._register_preload_subscribers(
            "session", self.downstream, gc_id="gc-2",
        )
        self.assertEqual(self.role.memory_manager.add_session_subscribers.call_count, 1)
        add_call = self.role.memory_manager.add_session_subscribers.call_args
        self.assertEqual(set(add_call.kwargs["param_names"]), {"kv_cache", "history_info"})

        self.role._unregister_preload_subscribers("session", gc_id="gc-1")
        self.role.memory_manager.remove_session_subscribers.assert_not_called()

        self.role._unregister_preload_subscribers("session", gc_id="gc-2")
        self.role.memory_manager.remove_session_subscribers.assert_called_once()
        remove_call = self.role.memory_manager.remove_session_subscribers.call_args
        self.assertEqual(set(remove_call.kwargs["param_names"]), {"kv_cache", "history_info"})
        self.assertFalse(self.role._preload_subscribed_by_gc)
        self.assertFalse(self.role._preload_subscriber_refs)

    def test_failed_remove_keeps_owner_for_retry(self):
        self.role._register_preload_subscribers(
            "session", self.downstream, gc_id="gc",
        )
        self.role.memory_manager.remove_session_subscribers.side_effect = RuntimeError("busy")
        self.role._unregister_preload_subscribers("session", gc_id="gc")
        self.assertIn(RequestKey("session", "gc"), self.role._preload_subscribed_by_gc)
        self.assertTrue(self.role._preload_subscriber_refs)

        self.role.memory_manager.remove_session_subscribers.side_effect = None
        self.role.memory_manager.remove_session_subscribers.return_value = {
            "kv_cache": True, "history_info": True,
        }
        self.role._unregister_preload_subscribers("session", gc_id="gc")
        self.assertFalse(self.role._preload_subscribed_by_gc)
        self.assertFalse(self.role._preload_subscriber_refs)

    def test_owner_cannot_be_cleaned_with_another_session(self):
        self.role._register_preload_subscribers(
            "session-a", self.downstream, gc_id="gc",
        )
        self.role._unregister_preload_subscribers("session-b", gc_id="gc")
        self.role.memory_manager.remove_session_subscribers.assert_not_called()
        self.assertIn(RequestKey("session-a", "gc"), self.role._preload_subscribed_by_gc)

    def test_terminal_resource_cleanup_deduplicates_successful_idle_release(self):
        self.role._register_preload_subscribers(
            "session", self.downstream, gc_id="gc",
        )
        request = RequestKey("session", "gc")

        import asyncio
        self.role._release_idle_request_resources(request)
        self.role._release_idle_request_resources(request)
        asyncio.run(self.role._release_terminal_resources(request))

        self.role.memory_manager.release_tmp_cache.assert_called_once_with(
            "gc", "session"
        )
        self.role.memory_manager.remove_session_subscribers.assert_called_once()
        self.assertNotIn(request, self.role._preload_subscribed_by_gc)

    def test_terminal_cleanup_recovers_from_idle_tmp_cache_failure(self):
        request = RequestKey("session", "gc")
        self.role.memory_manager.release_tmp_cache.side_effect = [
            RuntimeError("temporary MM failure"),
            None,
        ]

        with self.assertRaisesRegex(RuntimeError, "temporary MM failure"):
            self.role._release_idle_request_resources(request)

        import asyncio
        asyncio.run(self.role._release_terminal_resources(request))
        self.assertEqual(
            self.role.memory_manager.release_tmp_cache.call_args_list,
            [
                unittest.mock.call("gc", "session"),
                unittest.mock.call("gc", "session"),
            ],
        )


class TestEntryImplHasMethods(unittest.TestCase):
    def test_entry_impl_has_timeline_pub_methods(self):
        """回归：采集侧 / 对外公开方法在 EntryImpl 上。"""
        for m in ("mount_timeline_http", "mount_engine_profile_http",
                  "collect_timeline", "profile_cluster",
                  "_split_merged_tokens", "wrap_on_result_split"):
            self.assertTrue(hasattr(EntryImpl, m), f"EntryImpl missing {m}")

    def test_timeline_and_engine_profile_mounts_are_independent(self):
        class _RouteServer:
            def __init__(self):
                self.routes = {}

            def register_route(self, method, path, handler):
                self.routes[(method, path)] = handler

        entry = _make_entry()
        server = _RouteServer()
        entry.mount_timeline_http(server)
        self.assertNotIn(("POST", "/start_profile"), server.routes)
        self.assertNotIn(("POST", "/stop_profile"), server.routes)

        entry.mount_engine_profile_http(server)
        self.assertIn(("POST", "/start_profile"), server.routes)
        self.assertIn(("POST", "/stop_profile"), server.routes)


class TestCollectTimeline(unittest.IsolatedAsyncioTestCase):

    def tearDown(self):
        tl.config.set_enabled(False)

    async def test_engine_profile_targets_only_sglang_roles(self):
        registry = _StubRegistry({
            "llm": {"l1": _StubMeta("10.0.0.1", 100)},
            "llm_prefill": {"l2": _StubMeta("10.0.0.2", 100)},
            "triton": {"t1": _StubMeta("10.0.0.3", 100)},
            "memory_manager_g0": {"m1": _StubMeta("10.0.0.4", 100)},
        })
        server = _StubHttpServer({
            ("10.0.0.1", 100): {"/start_profile": {"success": True}},
            ("10.0.0.2", 100): {"/start_profile": {"success": True}},
            ("10.0.0.3", 100): {"/start_profile": {"success": False}},
            ("10.0.0.4", 100): {"/start_profile": {"success": False}},
        })

        results = await collector.forward_sglang_route(
            server, registry, "/start_profile", {"num_steps": 20},
        )
        self.assertEqual([role for role, _ in results], ["llm", "llm_prefill"])

    async def test_collect_merges_roles_and_instances(self):
        r = _make_entry()
        r.server_register = _StubRegistry({
            "llm": {"i1": _StubMeta("10.0.0.1", 100), "i2": _StubMeta("10.0.0.2", 100)},
            "entry": {"i3": _StubMeta("10.0.0.3", 100)},
        })
        r.http_server = _StubHttpServer({
            ("10.0.0.1", 100): {"/_timeline_dump_": {
                "success": True, "role": "llm", "stats": _snap_dict("activate→end", 3.0, 30)}},
            ("10.0.0.2", 100): {"/_timeline_dump_": {
                "success": True, "role": "llm", "stats": _snap_dict("activate→end", 7.0, 70)}},
            ("10.0.0.3", 100): {"/_timeline_dump_": {
                "success": True, "role": "entry", "stats": _snap_dict("_dep_ready→_activate", 0.5, 100)}},
        })

        report = await r.collect_timeline()
        self.assertEqual(set(report.roles), {"llm", "entry"})
        llm_snap = report.snapshot_for("llm")
        self.assertEqual(llm_snap.data["activate→end"]["cum"].count, 100)
        entry_snap = report.snapshot_for("entry")
        self.assertEqual(entry_snap.data["_dep_ready→_activate"]["cum"].count, 100)

    async def test_collect_export_json_and_text(self):
        r = _make_entry()
        r.server_register = _StubRegistry({
            "llm": {"i1": _StubMeta("10.0.0.1", 100)},
        })
        r.http_server = _StubHttpServer({
            ("10.0.0.1", 100): {"/_timeline_dump_": {
                "success": True, "role": "llm",
                "stats": _snap_dict("generate/input_0/activate→end", 3.0, 30)}},
        })

        with tempfile.TemporaryDirectory() as d:
            jpath = os.path.join(d, "report.json")
            await r.collect_timeline(output_path=jpath)
            self.assertTrue(os.path.exists(jpath))
            with open(jpath) as f:
                data = json.load(f)
            self.assertIn("llm", data)
            self.assertIn("generate/input_0", data["llm"])
            self.assertIn("activate→end", data["llm"]["generate/input_0"])

            tpath = os.path.join(d, "report.txt")
            await r.collect_timeline(output_path=tpath)
            self.assertTrue(os.path.exists(tpath))
            with open(tpath) as f:
                txt = f.read()
            self.assertIn("role=llm", txt)
            self.assertIn("activate→end", txt)

    async def test_profile_cluster_start_workload_stop(self):
        r = _make_entry()
        r.server_register = _StubRegistry({
            "llm": {"i1": _StubMeta("10.0.0.1", 100)},
        })
        r.http_server = _StubHttpServer({
            ("10.0.0.1", 100): {
                "/_timeline_ctrl_": {
                    "success": True, "status": "stopped", "role": "llm",
                    "stats": _snap_dict("_yield→_yield", 2.0, 40)},
            },
        })

        ran = {"v": False}

        async def workload():
            ran["v"] = True

        report = await r.profile_cluster(run_workload=workload, session="s9")
        self.assertTrue(ran["v"])
        self.assertIn("llm", report.roles)
        self.assertEqual(
            report.snapshot_for("llm").data["_yield→_yield"]["cum"].count, 40)


class _LiveHttpServer:
    """把 broadcast 请求真路由到各角色的真实 handler（用真 recorder 的真数据）。"""
    def __init__(self, roles_by_addr):
        self._by_addr = roles_by_addr

    async def send_request(self, host=None, port=None, path=None, json_data=None,
                           http_timeout=5.0, return_error=False, ipc_path=None):
        role = self._by_addr.get((host, port))

        class _Req:
            def __init__(self, d): self._d = d
            async def json(self): return self._d

        req = _Req(json_data or {})
        if role is None:
            handler_resp = {"success": False, "error": "no role"}
        elif path == "/_timeline_dump_":
            handler_resp = await role._handle_timeline_dump(req)
        elif path == "/_timeline_ctrl_":
            handler_resp = await role._handle_timeline_ctrl(req)
        else:
            handler_resp = {"success": False}
        if return_error:
            return {"result": handler_resp, "error": None}
        return handler_resp


class TestCollectTimelineLive(unittest.IsolatedAsyncioTestCase):
    """端到端：真 handler（worker RoleImpl._handle_timeline_dump）+ 真 recorder。"""

    def tearDown(self):
        tl.config.set_enabled(False)

    async def test_collect_from_real_handlers(self):
        # worker(llm) 灌真数据（其提供侧 dump handler 仍在 RoleImpl）；
        # entry(EntryImpl) 作 collector（采集侧 collect_timeline）。
        llm = _make_role("llm")
        entry = _make_entry()
        tl.config.set_enabled(True)
        try:
            rec = llm._timeline
            rec.start()
            k = SpanKey("gc", "llm", "llm.generate", "a")
            rec.record(k, "_activate", ts=1.0)
            rec.record(k, "_end", ts=1.5)
            rec.close_span(k)

            entry.server_register = _StubRegistry({
                "llm": {"i1": _StubMeta("10.0.0.1", 100)},
            })
            entry.http_server = _LiveHttpServer({("10.0.0.1", 100): llm})

            report = await entry.collect_timeline()
            self.assertIn("llm", report.roles)
            self.assertEqual(
                report.snapshot_for("llm").data["generate/activate→end"]["cum"].count, 1)
        finally:
            llm._timeline.stop()
            entry._timeline.stop()


class TestEntryWebUIConfig(unittest.TestCase):
    def test_missing_config_is_optional(self):
        class DemoEntry(EntryImpl):
            WEBUI_CONFIG_PATH = "/tmp/omni-flow-missing-webui/model.yaml"

        entry = DemoEntry.__new__(DemoEntry)
        self.assertEqual(entry._load_webui_config(), {})

    def test_strict_modality_and_realtime_contract(self):
        valid = [{
            "id": "demo",
            "capabilities": {
                "input_modalities": ["text"],
                "output_modalities": ["text"],
            },
            "realtime": {
                "enabled": False,
                "vad": {"enabled": False},
                "video": {"enabled": False},
            },
        }]
        EntryImpl._validate_webui_models(valid, "demo.yaml")
        invalid = [dict(valid[0], realtime={"enabled": True})]
        with self.assertRaisesRegex(ValueError, "realtime.vad.enabled"):
            EntryImpl._validate_webui_models(invalid, "demo.yaml")

    def test_missing_config_endpoint_returns_404(self):
        entry = EntryImpl.__new__(EntryImpl)
        entry.webui_config = {}
        response = asyncio.run(entry._handle_webui_config_request(None))
        self.assertEqual(response.status, 404)


if __name__ == "__main__":
    unittest.main()
