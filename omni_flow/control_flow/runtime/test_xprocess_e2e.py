"""跨进程端到端 smoke test：entry 进程通过 ZmqTransport 调 llm 进程。
"""
import asyncio
import json
import multiprocessing
import os
import signal
import sys
import time
import unittest
from typing import Dict, List


GRAPH_PATH = "omni_flow/examples/deepseek_v2_llm_only/graph.py"


def _bootstrap_and_run_llm(ready: multiprocessing.Event, stop: multiprocessing.Event):
    """子进程入口：启动 llm RoleImpl 并保持运行。"""
    sys.path.insert(0, os.getcwd())
    from omni_flow.control_flow.roles.role import RoleImpl

    class LLMRole(RoleImpl):
        async def parse_request(self, **ip):
            req = ip.get("input_request") or {}
            if isinstance(req, str):
                try:
                    req = json.loads(req)
                except Exception:
                    req = {}
            yield {
                "request_step": -1,
                "text_ids": req.get("text_ids") or [1, 2, 3],
                "max_new_tokens": req.get("max_new_tokens", 4),
                "sampling_params": req.get("sampling_params") or {},
                "input_extra_infos": req.get("input_extra_infos") or {},
            }

        async def get_embedding(self, **ip):
            yield {"text_emb": "<embed>"}

        async def prefix_matching(self, **ip):
            n = len(ip.get("text_ids") or [])
            yield {"prefix_len": 0, "recompute_len": 0, "extend_len": n}

        async def generate(self, **ip):
            max_new = int(ip.get("max_new_tokens", 4))
            for k in range(min(max_new, 4)):
                yield {
                    "output_text": f"tok{k}",
                    "output_tokens": [1000 + k],
                    "audio_tokens": None,
                    "step": k,
                }

    llm = LLMRole(
        name="llm",
        graph_path=GRAPH_PATH,
        config={},
        server_register_query_interval=0.1,
    )
    llm.start()
    ready.set()
    try:
        while not stop.is_set():
            time.sleep(0.1)
    finally:
        llm.stop()


class TestCrossProcessE2E(unittest.IsolatedAsyncioTestCase):

    async def test_entry_calls_llm_via_zmq_transport(self):
        from omni_flow.control_flow.roles.role import GraphCallResult

        # 清残留（上次非正常退出可能留下 stale 心跳，靠 TTL 过期也行但等得久）
        import redis
        r = redis.Redis(host="127.0.0.1", port=6379, db=0, decode_responses=True)
        for key in r.scan_iter("omni_flow:role:*"):
            r.delete(key)

        ready = multiprocessing.Event()
        stop = multiprocessing.Event()
        proc = multiprocessing.Process(
            target=_bootstrap_and_run_llm, args=(ready, stop), daemon=True,
        )
        proc.start()

        try:
            # 等 llm 就绪
            if not ready.wait(timeout=10):
                self.fail("llm process did not become ready within 10s")

            # 起 entry（不带 stub forward——下游 llm 由跨进程 transport 走）
            from omni_flow.control_flow.roles.role import RoleImpl

            entry = RoleImpl(
                name="entry",
                graph_path=GRAPH_PATH,
                config={},
                server_register_query_interval=0.1,
            )
            entry.start()

            results: List[GraphCallResult] = []
            async def on_result(ret: GraphCallResult) -> bool:
                results.append(ret)
                return True

            try:
                await asyncio.wait_for(
                    entry.graph_call_with_cancel(
                        name="send_request",
                        session_id="xproc_test_s1",
                        input_params={"input_request": {"text_ids": [1, 2, 3], "max_new_tokens": 3}},
                        on_result=on_result,
                        timeout=30,
                    ),
                    timeout=35,
                )
            except asyncio.TimeoutError:
                self.fail(
                    f"graph_call_with_cancel timed out after 35s. "
                    f"Got {len(results)} results: "
                    f"{[(r.success, bool(r.wait_outputs_or), bool(r.finish_flags_or), r.error) for r in results]}"
                )

            wait_results = [r for r in results if r.wait_outputs_or]
            finish_results = [r for r in results if r.finish_flags_or]
            self.assertGreater(
                len(wait_results), 0,
                f"Expected wait results, got {len(results)} total: "
                f"{[(r.success, bool(r.wait_outputs_or), bool(r.finish_flags_or), r.error) for r in results]}"
            )
            self.assertGreaterEqual(len(finish_results), 1)

            entry.stop()
        finally:
            stop.set()
            proc.join(timeout=5)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
