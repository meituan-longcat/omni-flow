"""Isolate the DeepSeek parse graph from SGLang, MM and network ingress.

Run Role on a separate event loop from the client, with either the real parser
or a constant-output hook. The delta is diagnostic, not production TTFT.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import cProfile
import json
import math
import os
from pathlib import Path
import statistics
import threading
import time
from types import SimpleNamespace

from omni_flow.compute_flow.llm.request_preparation import RequestParsingMixin
from omni_flow.control_flow.sdk.graph import compile_graph
from omni_flow.control_flow.sdk.graph import Dependency, StructuredGraph as Graph, GraphCallNode, InterfaceNode
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.protocol import RequestKey, ResultKind
from omni_flow.control_flow.sdk.transport_zmq import ZmqServer
from omni_flow.examples.deepseek_v2_llm_only.benchmark_client import FULL_PROMPT


def _plan():
    marker = 'Placeholder(name="input_request")'
    root = GraphCallNode(role="worker", call_name="run", inputs_or=[[
        Dependency(source=marker, local_name=marker)]])
    parser = InterfaceNode(role="worker", interface_name="parse_request", inputs_or=[[
        Dependency(source=root.full_name, source_output="input_request", local_name="input_request")]],
        config={"join_mode": True})
    root.wait_outputs_or = [[Dependency(source=parser.full_name, source_output=key, local_name=key)
                             for key in ("full_text_ids", "business_owner")]]
    graph = Graph(roles=["worker"], interface_nodes={parser.full_name: parser},
                  graph_call_nodes={root.full_name: root}, all_nodes=[root, parser])
    return compile_graph(graph)


class _Memory:
    get_real_tensor = staticmethod(lambda value: value)
    wrap_output_for_return = staticmethod(lambda value: value)

    def release_tmp_cache(self, *args, **kwargs):
        return None


class _ParseRole(RequestParsingMixin, RoleImpl):
    def _frame0_extra_fields(self, *, req_obj, runs, session_id, req_id):
        return {"business_owner": req_id}

    async def _parse_request_item(self, meta, input_params):
        marks = {"hook_start_ns": time.perf_counter_ns()}
        self.business_marks[meta.gc_id] = marks
        try:
            async for frame in super()._parse_request_item(meta, input_params):
                marks.setdefault("first_frame_ns", time.perf_counter_ns())
                yield frame
        finally:
            marks["hook_end_ns"] = time.perf_counter_ns()


class _NoopRole(_ParseRole):
    def _parse_request_item(self, meta, input_params):
        marks = {"hook_start_ns": time.perf_counter_ns()}
        self.business_marks[meta.gc_id] = marks
        marks["first_frame_ns"] = time.perf_counter_ns()
        yield {"full_text_ids": [1], "business_owner": meta.gc_id}
        marks["hook_end_ns"] = time.perf_counter_ns()


def _metric(values):
    ordered = sorted(values)
    return {"avg": statistics.mean(values), "p50": statistics.median(values),
            "p95": ordered[math.ceil(len(ordered) * .95) - 1], "max": ordered[-1]}


async def _run_case(mode, concurrency, requests, tokenizer, payloads, profile_path=None,
                    role_limit=32, stage_probe=False):
    """Give Role a separate event loop, as in production."""
    ready = threading.Event()
    state = {}

    def serve():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        role_cls = _NoopRole if mode == "noop" else _ParseRole
        role = role_cls("worker", "", config={"max_running_requests": role_limit,
                        "native_chain_experiment": os.environ.get("OMNI_FLOW_EXPERIMENT_NATIVE_CHAIN") == "1",
                        "preprocess": {"threads": 4, "template_mode": "rust"}},
                        _compiled_plans={"run": _plan()}, memory_manager=_Memory(), _test_mode=True)
        role.tokenizer = tokenizer
        role.request_model_options = SimpleNamespace()
        role.request_hf_config = SimpleNamespace()
        role.business_marks = {}
        role.stage_marks = {}
        if stage_probe:
            graph_engine = role._engine_for(role._gid_for_name("run"))
            original_engine_start = graph_engine.start_graph_call

            async def timed_engine_start(request, *args, **kwargs):
                marks = role.stage_marks.setdefault(request.gc_id, {})
                marks["engine_start_ns"] = time.perf_counter_ns()
                try:
                    return await original_engine_start(request, *args, **kwargs)
                finally:
                    marks["engine_return_ns"] = time.perf_counter_ns()

            graph_engine.start_graph_call = timed_engine_start
        role._get_tokenizer().initialize()
        state.update(loop=loop, role=role)
        ready.set()
        profiler = cProfile.Profile() if profile_path is not None else None
        try:
            if profiler is not None:
                profiler.enable()
            loop.run_forever()
        finally:
            if profiler is not None:
                profiler.disable()
                profiler.dump_stats(str(profile_path))
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()

    thread = threading.Thread(target=serve, name="parse-only-role-loop", daemon=True)
    thread.start()
    if not await asyncio.to_thread(ready.wait, 30):
        raise TimeoutError("parse-only Role loop startup")
    loop, role = state["loop"], state["role"]

    async def invoke(index, first_wait: concurrent.futures.Future):
        entered = time.perf_counter_ns()
        try:
            handle = await role.start_graph_call(
                "run", f"parse-only-{mode}-{concurrency}-{index}",
                {"input_request": payloads[index % len(payloads)]},
                gc_id=f"parse-only-{mode}-{concurrency}-{index}")
            accepted = time.perf_counter_ns()
            async for frame in handle:
                if frame.wait_outputs_or:
                    output = frame.wait_outputs_or
                    assert output["business_owner"] == f"parse-only-{mode}-{concurrency}-{index}"
                    if mode == "parse":
                        assert output["full_text_ids"]
                    if not first_wait.done():
                        first_wait.set_result(None)
            if not first_wait.done():
                raise RuntimeError("parse-only graph completed without a WAIT result")
            marks = role.business_marks.pop(f"parse-only-{mode}-{concurrency}-{index}")
            stages = role.stage_marks.pop(f"parse-only-{mode}-{concurrency}-{index}", {})
            return entered, accepted, marks, stages
        except BaseException as exc:
            if not first_wait.done():
                first_wait.set_exception(exc)
            raise

    limiter = asyncio.Semaphore(concurrency)

    async def one(index):
        async with limiter:
            start = time.perf_counter_ns()
            first_wait: concurrent.futures.Future = concurrent.futures.Future()
            future = asyncio.run_coroutine_threadsafe(invoke(index, first_wait), loop)
            await asyncio.wrap_future(first_wait)
            first_observed = time.perf_counter_ns()
            entered, accepted, marks, stages = await asyncio.wrap_future(future)
            done = time.perf_counter_ns()
            row = {"start_ms": start / 1e6,
                    "client_to_role_ms": (entered - start) / 1e6,
                    "admission_ms": (accepted - entered) / 1e6,
                    "role_to_hook_ms": (marks["hook_start_ns"] - entered) / 1e6,
                    "hook_to_first_frame_ms": (marks["first_frame_ns"] - marks["hook_start_ns"]) / 1e6,
                    "hook_frame_to_first_wait_ms": (first_observed - marks["first_frame_ns"]) / 1e6,
                    "first_wait_ms": (first_observed - start) / 1e6,
                    "finish_after_first_wait_ms": (done - first_observed) / 1e6,
                    "post_admission_ms": (done - accepted) / 1e6,
                    "complete_ms": (done - start) / 1e6}
            if stages:
                row["role_to_engine_ms"] = (stages["engine_start_ns"] - entered) / 1e6
                row["engine_start_ms"] = (
                    stages["engine_return_ns"] - stages["engine_start_ns"]
                ) / 1e6
                row["engine_to_hook_ms"] = (
                    marks["hook_start_ns"] - stages["engine_start_ns"]
                ) / 1e6
                row["engine_return_to_role_accept_ms"] = (
                    accepted - stages["engine_return_ns"]
                ) / 1e6
            return row

    try:
        await one(-1)
        rows = await asyncio.gather(*(one(i) for i in range(requests)))
        stats = role._get_tokenizer().initialize().stats()
        return {"mode": mode, "concurrency": concurrency, "requests": requests,
                "metrics": {key: _metric([row[key] for row in rows])
                            for key in (("client_to_role_ms", "admission_ms",
                                        "role_to_hook_ms", "hook_to_first_frame_ms",
                                        "hook_frame_to_first_wait_ms", "first_wait_ms",
                                        "finish_after_first_wait_ms", "post_admission_ms",
                                        "complete_ms") + (("role_to_engine_ms", "engine_start_ms",
                                        "engine_to_hook_ms", "engine_return_to_role_accept_ms")
                                        if stage_probe else ()))},
                "tokenizer": stats, "per_request": rows}
    finally:
        await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(asyncio.sleep(.05), loop))
        stop = asyncio.run_coroutine_threadsafe(role.stop_async(), loop)
        await asyncio.wrap_future(stop)
        async def drain_fixture_reducers():
            current = asyncio.current_task()
            pending = [task for task in asyncio.all_tasks()
                       if task is not current and task.get_name().startswith("token-path-reducer:")]
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(drain_fixture_reducers(), loop))
        loop.call_soon_threadsafe(loop.stop)
        await asyncio.to_thread(thread.join, 10)
        if thread.is_alive():
            raise RuntimeError("parse-only Role loop did not stop")


async def _run_engine_noop_case(concurrency, requests):
    """Same client/Role-loop bridge, but enter the graph engine directly."""
    ready = threading.Event()
    state = {}

    def serve():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        parser_node = "worker.interface.parse_request"
        hook_marks = {}

        def fixed_return(payload):
            hook_marks[payload["input_request"]] = time.perf_counter_ns()
            return {"full_text_ids": [1], "business_owner": payload["input_request"]}

        engine = ControlFlowEngine(
            _plan(),
            {parser_node: fixed_return},
            native_chain_experiment=os.environ.get("OMNI_FLOW_EXPERIMENT_NATIVE_CHAIN") == "1",
        )
        state.update(loop=loop, engine=engine, hook_marks=hook_marks)
        ready.set()
        try:
            loop.run_forever()
        finally:
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()

    thread = threading.Thread(target=serve, name="direct-engine-noop-loop", daemon=True)
    thread.start()
    if not await asyncio.to_thread(ready.wait, 30):
        raise TimeoutError("direct engine loop startup")
    loop, engine = state["loop"], state["engine"]
    limiter = asyncio.Semaphore(concurrency)

    async def invoke(index, first_wait):
        entered = time.perf_counter_ns()
        request_id = f"engine-noop-{concurrency}-{index}"
        request = RequestKey(request_id, request_id)
        handle = await engine.start_graph_call(
            request, "worker.graph_call.run", {"input_request": request_id}
        )
        accepted = time.perf_counter_ns()
        results = handle._context.lifecycle.results
        ready_at_accept = bool(results.results)
        try:
            await results.wait_for_change(0)
            assert results.results[0].kind is ResultKind.WAIT
            assert results.results[0].data["business_owner"] == request_id
            first_wait.set_result(None)
            await handle.wait()
        except BaseException as exc:
            if not first_wait.done():
                first_wait.set_exception(exc)
            raise
        finally:
            await engine.close_graph_call(request)
        return entered, accepted, state["hook_marks"].pop(request_id), ready_at_accept

    async def one(index):
        async with limiter:
            started = time.perf_counter_ns()
            first_wait = concurrent.futures.Future()
            future = asyncio.run_coroutine_threadsafe(invoke(index, first_wait), loop)
            await asyncio.wrap_future(first_wait)
            first_observed = time.perf_counter_ns()
            entered, accepted, hook_started, ready_at_accept = await asyncio.wrap_future(future)
            done = time.perf_counter_ns()
            return {"client_to_role_ms": (entered - started) / 1e6,
                    "admission_ms": (accepted - entered) / 1e6,
                    "role_to_hook_ms": (hook_started - entered) / 1e6,
                    "hook_to_first_wait_ms": (first_observed - hook_started) / 1e6,
                    "ready_at_accept": int(ready_at_accept),
                    "first_wait_ms": (first_observed - started) / 1e6,
                    "finish_after_first_wait_ms": (done - first_observed) / 1e6,
                    "complete_ms": (done - started) / 1e6}

    try:
        await one(-1)
        rows = await asyncio.gather(*(one(i) for i in range(requests)))
        return {"mode": "engine_noop", "concurrency": concurrency,
                "requests": requests,
                "metrics": {key: _metric([row[key] for row in rows])
                            for key in rows[0]},
                "per_request": rows}
    finally:
        await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(engine.close(), loop))
        loop.call_soon_threadsafe(loop.stop)
        await asyncio.to_thread(thread.join, 10)
        if thread.is_alive():
            raise RuntimeError("direct engine loop did not stop")


async def _run_echo_ingress(concurrency, requests):
    """Measure the real native TCP router plus Python handler, without graph."""
    async def handler(request):
        return {"index": (await request.json())["index"]}

    server = ZmqServer(host="0.0.0.0", port=0, role_name="parse-only-echo")
    server.register_route("/echo", handler, run_in_worker=True)
    server.start()
    limiter = asyncio.Semaphore(concurrency)
    async def one(index):
        async with limiter:
            start = time.perf_counter_ns()
            # 127.0.0.2 is loopback-routable but not the direct-delivery alias;
            # this exercises the actual TCP router/ingress/handler path.
            result = await server.send_request(
                "127.0.0.2", server.get_actual_port(), "/echo",
                {"index": index}, http_timeout=5)
            assert result["index"] == index
            done = time.perf_counter_ns()
            return {"complete_ms": (done - start) / 1e6}
    try:
        await asyncio.gather(*(one(-index - 1) for index in range(16)))
        rows = await asyncio.gather(*(one(index) for index in range(requests)))
        return {"mode": "tcp_echo", "concurrency": concurrency,
                "requests": requests, "metrics": {"complete_ms": _metric(
                    [row["complete_ms"] for row in rows])}, "per_request": rows}
    finally:
        server.stop()


async def _main(args):
    from transformers import AutoTokenizer
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), local_files_only=True)
    payloads = [json.dumps({"messages": [{"role": "user", "content": FULL_PROMPT + f"\nRequest {i}"}],
                            "sampling_params": {"max_new_tokens": 64}})
                for i in range(args.requests)]
    rows = []
    for concurrency in args.concurrency:
        for mode in args.modes:
            if mode == "engine_noop":
                row = await _run_engine_noop_case(concurrency, args.requests)
                rows.append(row)
                print(mode, concurrency,
                      "first_wait", round(row["metrics"]["first_wait_ms"]["avg"], 3),
                      "first_wait_p95", round(row["metrics"]["first_wait_ms"]["p95"], 3),
                      "complete", round(row["metrics"]["complete_ms"]["avg"], 3),
                      flush=True)
                continue
            profile_path = (
                args.output.with_name(f"{args.output.stem}-{mode}-c{concurrency}.pstats")
                if args.profile_control else None
            )
            row = await _run_case(
                mode, concurrency, args.requests, tokenizer, payloads, profile_path,
                args.role_limit, args.stage_probe,
            )
            rows.append(row)
            print(mode, concurrency,
                  "first_wait", round(row["metrics"]["first_wait_ms"]["avg"], 3),
                  "first_wait_p95", round(row["metrics"]["first_wait_ms"]["p95"], 3),
                  "complete", round(row["metrics"]["complete_ms"]["avg"], 3),
                  "complete_p95", round(row["metrics"]["complete_ms"]["p95"], 3),
                  flush=True)
    if args.include_echo:
        for concurrency in args.concurrency:
            row = await _run_echo_ingress(concurrency, args.requests)
            rows.append(row)
            print("tcp_echo", concurrency, "complete", round(row["metrics"]["complete_ms"]["avg"], 3),
                  "p95", round(row["metrics"]["complete_ms"]["p95"], 3), flush=True)
    args.output.write_text(json.dumps({"metric_schema": "first_wait_v2",
                                      "model_path": str(args.model_path),
                                      "workload": {"requests": args.requests,
                                                   "concurrency": args.concurrency,
                                                   "modes": args.modes,
                                                   "prompt_chars": len(FULL_PROMPT),
                                                   "external_role_loop": True,
                                                   "role_limit": args.role_limit,
                                                   "stage_probe": args.stage_probe,
                                                   "include_echo": args.include_echo},
                                      "runs": rows}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=Path(os.environ.get(
        "OMNI_FLOW_MODEL_ROOT", "/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/DeepSeek-V2-Lite")))
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--modes", nargs="+", choices=("noop", "parse", "engine_noop"),
                        default=["noop", "parse"],
                        help="engine_noop bypasses Role admission but retains the graph engine")
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--role-limit", type=int, default=32,
                        help="maximum simultaneous requests admitted by the synthetic Role")
    parser.add_argument("--include-echo", action="store_true",
                        help="also benchmark native TCP ingress with a no-graph echo handler")
    parser.add_argument("--profile-control", action="store_true",
                        help="diagnostic cProfile on the Role loop; profiled timings are not a performance baseline")
    parser.add_argument("--stage-probe", action="store_true",
                        help="diagnostic Role/Engine/result markers; do not use for performance acceptance")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if options.requests < 1 or min(options.concurrency) < 1 or options.role_limit < 1:
        parser.error("requests, concurrency and role limit must be positive")
    asyncio.run(_main(options))
