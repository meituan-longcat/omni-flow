"""Real graph facade → Rust executor → Python parser → native tokenizer → Python.

No GPU model is involved: this checks preprocessing concurrency and contracts,
not model TTFT/TPOT. Memory values are in-process to isolate the parse path.
"""
import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from omni_flow.compute_flow.llm.request_preparation import RequestParsingMixin
from omni_flow.compute_flow.entry.preprocess.tests.test_native_tokenizer import tokenizer
from omni_flow.control_flow.sdk.graph import compile_graph
from omni_flow.control_flow.sdk.graph import StructuredGraph as Graph, GraphCallNode, InterfaceNode, Dependency
from omni_flow.control_flow.sdk.role import RoleImpl, NullMemoryManager
from omni_flow.control_flow.sdk.execution import current_forward_invocation


def plan():
    marker = 'Placeholder(name="input_request")'
    root = GraphCallNode(role="worker", call_name="run",
        inputs_or=[[Dependency(source=marker, local_name=marker)]])
    parser = InterfaceNode(role="worker", interface_name="parse_request",
        inputs_or=[[Dependency(source=root.full_name, source_output="input_request", local_name="input_request")]],
        config={"join_mode": True})
    root.wait_outputs_or = [[Dependency(source=parser.full_name, source_output=key, local_name=key)
                            for key in ("full_text_ids", "business_owner")]]
    return compile_graph(Graph(roles=["worker"], interface_nodes={parser.full_name: parser},
                              graph_call_nodes={root.full_name: root}, all_nodes=[root, parser]))


class Memory(NullMemoryManager):
    pass


class ParseRole(RequestParsingMixin, RoleImpl):
    def _frame0_extra_fields(self, *, req_obj, runs, session_id, req_id):
        # This Python continuation is reached only AFTER the Rust tokenizer.
        assert current_forward_invocation().request.gc_id == req_id
        self.business_threads.add(threading.get_ident())
        return {"business_owner": req_id}


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("model", ["wordlevel", "deepseek"])
def test_graph_parse_native_roundtrip_is_parallel_and_isolated(threads, model, monkeypatch):
    from functools import wraps
    from inspect import signature
    from omni_flow.control_flow.sdk.execution import ControlFlowEngine

    original_init = ControlFlowEngine.__init__
    observed_workers = []

    @wraps(original_init)
    def observe_native_engine(self, *args, **kwargs):
        arguments = signature(original_init).bind(self, *args, **kwargs)
        arguments.apply_defaults()
        original_init(self, *args, **kwargs)
        observed_workers.append(arguments.arguments["worker_count"])

    monkeypatch.setattr(ControlFlowEngine, "__init__", observe_native_engine)
    async def run():
        if model == "deepseek":
            from pathlib import Path
            from transformers import AutoTokenizer
            root = Path("/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/DeepSeek-V2-Lite")
            if not (root / "tokenizer.json").is_file():
                pytest.skip("local DeepSeek tokenizer assets unavailable")
            source = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
        else:
            source = tokenizer()
        role = ParseRole("worker", "", config={"max_running_requests": 16,
            "preprocess": {"threads": threads, "max_batch_size": 16, "max_wait_ms": 10},
            "dynamic_batching": {"parse_request": {"max_wait_ms": 2}}},
            _compiled_plans={"run": plan()}, memory_manager=Memory(), _test_mode=True)
        role.tokenizer = source
        role.request_model_options = SimpleNamespace()
        role.request_hf_config = SimpleNamespace()
        role.business_threads = set()
        before_stats = role._get_tokenizer().initialize().stats()
        try:
            messages = [[{"role": "user", "content": "hello world " * (4000 + i) + f"request-{i}"}]
                        for i in range(16)]
            expected = [source.apply_chat_template(chat, add_generation_prompt=True, return_dict=False)
                        for chat in messages]
            payloads = [json.dumps({"messages": chat, "sampling_params": {"max_new_tokens": 1}})
                        for chat in messages]
            handles = await asyncio.gather(*(role.start_graph_call(
                "run", f"session-{i}", {"input_request": payloads[i]}, gc_id=f"request-{i}",
            ) for i in range(16)))
            pending = asyncio.gather(*(h.wait() for h in handles))
            done, _ = await asyncio.wait([pending], timeout=30)
            if not done:
                print("unfinished native stats", role._get_tokenizer().initialize().stats(), flush=True)
                for task in asyncio.all_tasks():
                    task.print_stack()
                raise AssertionError("parse graph did not complete")
            results = pending.result()
            for i, result in enumerate(results):
                assert result[0].wait_outputs_or["full_text_ids"] == expected[i]
                assert result[0].wait_outputs_or["business_owner"] == f"request-{i}"
            stats = role._get_tokenizer().initialize().stats()
            cpu_ns = stats["compute_cpu_ns"] - before_stats["compute_cpu_ns"]
            wall_ns = stats["compute_wall_ns"] - before_stats["compute_wall_ns"]
            print("native parse concurrency:", model, stats, "Python callback threads:", len(role.business_threads),
                  "native CPU/wall:", round(cpu_ns / max(1, wall_ns), 3))
            assert stats["completed"] - before_stats["completed"] == 16
            assert stats["maximum_batch"] > 1
            assert stats["active"] == 0
            if threads == 1:
                assert stats["maximum_active"] == 1
            else:
                assert 1 < stats["maximum_active"] <= threads
            assert len(role.business_threads) > 1
            # Admission permits 16 requests; the native business pool is separate.
            # Observe the real constructor without replacing the native class or
            # bypassing Role's forward registration and batching adapters.
            assert observed_workers == [4]
            assert len(role.business_threads) <= observed_workers[0]
        finally:
            await role.stop_async()
    asyncio.run(asyncio.wait_for(run(), timeout=60))


def test_parser_streams_and_fast_request_finishes_before_slow_peer():
    entered, release = threading.Event(), threading.Event()
    class StreamingRole(ParseRole):
        def _parse_request_item(self, meta, inputs):
            yield {"full_text_ids": [1], "business_owner": meta.gc_id}
            if meta.gc_id == "slow":
                entered.set()
                assert release.wait(5)
    async def run():
        role = StreamingRole("worker", "", config={"max_running_requests": 4},
            _compiled_plans={"run": plan()}, memory_manager=Memory(), _test_mode=True)
        iterator = None
        try:
            slow = await role.start_graph_call("run", "slow-session", {"input_request": ""}, gc_id="slow")
            iterator = slow.results()
            first = await asyncio.wait_for(anext(iterator), 1)
            assert first.wait_outputs_or["business_owner"] == "slow"
            while not entered.is_set():
                await asyncio.sleep(.001)
            fast = await role.start_graph_call("run", "fast-session", {"input_request": ""}, gc_id="fast")
            results = await asyncio.wait_for(fast.wait(), 1)
            assert results[0].wait_outputs_or["business_owner"] == "fast"
            assert not role._batching_managers
        finally:
            release.set()
            if iterator is not None:
                async for _ in iterator:
                    pass
            await role.stop_async()
    asyncio.run(run())
