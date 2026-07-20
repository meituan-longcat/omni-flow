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

import json
import os
import tempfile
import unittest

from omni_flow.control_flow.roles.role import RoleImpl
from omni_flow.control_flow.roles.entry_impl import EntryImpl
from omni_flow.control_flow import timeline as tl
from omni_flow.control_flow.timeline.event import SpanKey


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


class TestEntryImplHasMethods(unittest.TestCase):
    def test_entry_impl_has_timeline_pub_methods(self):
        """回归：采集侧 / 对外公开方法在 EntryImpl 上。"""
        for m in ("mount_timeline_http", "collect_timeline", "profile_cluster",
                  "_split_merged_tokens", "wrap_on_result_split"):
            self.assertTrue(hasattr(EntryImpl, m), f"EntryImpl missing {m}")


class TestCollectTimeline(unittest.IsolatedAsyncioTestCase):

    def tearDown(self):
        tl.config.set_enabled(False)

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


if __name__ == "__main__":
    unittest.main()
