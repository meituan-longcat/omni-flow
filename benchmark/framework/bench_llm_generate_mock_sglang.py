#!/usr/bin/env python3
"""End-to-end llm.generate benchmark with real Data Flow v2 + Compute Flow native
GenerateOwner and a mock SGLang ZMQ scheduler that yields synthetic tokens.

Measures all framework overhead outside SGLang GPU model forward:
- Request begin + history/KV prepare_resources + prefix match + allocation
- Forward worker handoff + grant attach + publication completion + lane seal
- Token streaming through NativeGenerateAdmission
- Tail teardown: publication barrier, writer drain/release, lease close, tmp/request release
"""
from __future__ import annotations

import argparse
import asyncio
import ctypes as c
import itertools
import json
import math
import os
import queue
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import msgpack
import torch
import zmq


class _AbiBytes(c.Structure):
    _fields_ = [("data", c.c_void_p), ("length", c.c_size_t)]


_AbiReply = c.CFUNCTYPE(None, c.c_void_p, c.c_uint32, _AbiBytes)
_AbiSubmit = c.CFUNCTYPE(None, c.c_void_p, _AbiBytes, _AbiReply, c.c_void_p)


class _ServiceV2(c.Structure):
    _fields_ = [
        ("version", c.c_uint32),
        ("size", c.c_uint32),
        ("pid", c.c_uint32),
        ("execution", c.c_uint32),
        ("context", c.c_void_p),
        ("retain", c.c_void_p),
        ("release", c.c_void_p),
        ("submit", _AbiSubmit),
    ]


_abi_pending: dict[int, queue.Queue] = {}
_abi_ids = itertools.count(1)


@_AbiReply
def _abi_reply(context, status, value):
    q = _abi_pending.pop(context)
    q.put((status, c.string_at(value.data, value.length)))


def _extract_service(capsule) -> _ServiceV2:
    get = c.pythonapi.PyCapsule_GetPointer
    get.argtypes = [c.py_object, c.c_char_p]
    get.restype = c.c_void_p
    table = c.cast(
        get(capsule, b"omni.python_rust_bridge.native_service.v2"), c.POINTER(_ServiceV2)
    ).contents
    assert table.version == 2 and table.size >= c.sizeof(_ServiceV2)
    return table


def call_service_raw(table: _ServiceV2, payload: bytes, timeout: float = 60.0) -> dict:
    q: queue.Queue = queue.Queue()
    token = next(_abi_ids)
    _abi_pending[token] = q
    buf = c.create_string_buffer(payload)
    table.submit(table.context, _AbiBytes(c.cast(buf, c.c_void_p), len(payload)), _abi_reply, token)
    status, raw = q.get(timeout=timeout)
    if status != 0:
        raise RuntimeError(f"native service error (status={status}): {raw.decode(errors='replace')}")
    return json.loads(raw)


def call_service(table: _ServiceV2, protocol: str, command: str, timeout: float = 60.0, **body) -> dict:
    payload = json.dumps({"protocol": protocol, "body": {"command": command, **body}}).encode()
    return call_service_raw(table, payload, timeout=timeout)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct / 100.0 * len(ordered)) - 1))
    return ordered[idx]


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {"avg_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0}
    return {
        "avg_ms": statistics.mean(values),
        "p50_ms": percentile(values, 50),
        "p95_ms": percentile(values, 95),
        "p99_ms": percentile(values, 99),
        "max_ms": max(values),
    }


def make_token_ext(token_ids: list[int]) -> msgpack.ExtType:
    payload = bytearray([0, 0, 0, 2, 0xA1, 105])
    for tok in token_ids:
        payload.extend(int(tok).to_bytes(4, "little", signed=True))
    return msgpack.ExtType(1, bytes(payload))


def make_batch_token_output(
    rid: str,
    token_ids: list[int],
    prompt_len: int,
    completion_tokens: int,
    finished: bool,
    extra: dict | None = None,
) -> bytes:
    response = [None] * 57
    response[0] = "BatchTokenIDOutput"
    response[1] = [rid]
    response[3] = [{"type": "length", "length": completion_tokens} if finished else None]
    for index in range(4, 15):
        response[index] = [True if index in (8, 9, 10) else 0]
    response[4] = ["t"]
    ext = make_token_ext(token_ids)
    response[5] = [ext]
    response[7] = [ext]
    response[11] = [prompt_len]
    response[13] = [completion_tokens]
    response[56] = [extra if extra is not None else {}]
    return msgpack.packb(response)


def start_mm_daemon(
    work_dir: Path,
    model_dir: Path,
    device: str,
    kv_slots: int,
    page_size: int,
    history_pages: int,
    tmp_bytes: int,
) -> tuple[subprocess.Popen, Path, dict]:
    model_cfg = json.loads((model_dir / "config.json").read_text())
    width = int(model_cfg["kv_lora_rank"]) + int(model_cfg["qk_rope_head_dim"])
    layers = int(model_cfg["num_hidden_layers"])
    hidden = int(model_cfg["hidden_size"])
    kv_slot_bytes = page_size * width * 2
    hist_slot_bytes = page_size * (hidden * 2 + 4 * 8 + 2 * 4)

    socket_path = work_dir / "mm.sock"
    config_path = work_dir / "mm.json"
    is_cuda = device.startswith("cuda")
    device_id = int(device.split(":")[1]) if is_cuda else 0
    repo = Path(__file__).resolve().parents[2]
    cfg = json.loads((repo / "omni_flow/data_flow/config/service.example.json").read_text())
    cfg["socket"] = str(socket_path)
    cfg["metadata_mode"] = "local"
    cfg["metadata_domain"] = "bench-llm-generate-mock-sglang"
    cfg["workers"] = 16
    cfg["max_connections"] = 256
    cfg["control_workers"] = 8
    cfg["max_control_connections"] = 64
    cfg["max_owner_connections"] = 512
    cfg["max_frame_bytes"] = 16 * 1024 * 1024
    cfg["max_host_bytes"] = max(4 * 1024 * 1024 * 1024, history_pages * hist_slot_bytes * 4 + tmp_bytes + 1024 * 1024 * 1024)
    cfg["tmp"] = {
        "capacity_bytes": tmp_bytes,
        "max_owners": 4096,
        "max_outputs_per_owner": 256,
        "max_output_bytes": 64 * 1024 * 1024,
        "max_cache_entries": 0,
    }
    cfg["sessions"] = {
        "max_sessions": 4096,
        "max_streams": 320,
        "max_pages_per_session": 65536,
        "max_retained_pages": max(262144, history_pages * 4),
        "max_publication_pages": 65536,
        "max_retained_bytes": max(2 * 1024 * 1024 * 1024, history_pages * hist_slot_bytes * 2),
    }
    cfg["transfers"] = {
        "workers": 16,
        "capacity": 4096,
        "reserved_demand": 64,
        "max_records": 32768,
        "max_active_bytes": max(16 * 1024 * 1024 * 1024, kv_slots * layers * kv_slot_bytes),
        "aging_ms": 1000,
    }
    cfg["registration"] = {
        "max_resources": 32,
        "max_pools": max(128, layers * 2 + 16),
        "max_slots": max(4194304, kv_slots * layers * 2),
        "max_device_bytes": max(8 * 1024 * 1024 * 1024, (kv_slots + 4) * layers * kv_slot_bytes * 2) if is_cuda else 0,
        "max_file_bytes": 0,
    }
    cfg["resources"] = []
    cfg["pools"] = [
        {
            "name": "history_host",
            "slots": history_pages,
            "page_bytes": hist_slot_bytes,
            "storage": {"medium": "host"},
        },
        {
            "name": "tmp_host",
            "slots": max(64, tmp_bytes // (1024 * 1024)),
            "page_bytes": 1024 * 1024,
            "storage": {"medium": "host"},
        },
    ]
    config_path.write_text(json.dumps(cfg))
    daemon_bin = os.environ.get("OMNI_FLOW_V2_DAEMON")
    if not daemon_bin:
        raise RuntimeError("OMNI_FLOW_V2_DAEMON must point to omni-data-flow-v2 binary")
    log_file = (work_dir / "mm.log").open("w")
    proc = subprocess.Popen(
        [daemon_bin, str(config_path)],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log_file.close()
            raise RuntimeError(f"MM daemon exited early:\n{(work_dir / 'mm.log').read_text()}")
        if socket_path.exists():
            break
        time.sleep(0.05)
    else:
        proc.terminate()
        raise TimeoutError("Timed out waiting for MM daemon socket")
    return proc, socket_path, {"layers": layers, "width": width, "hidden": hidden}


def seed_kv_prefix(native, client, kv_config: dict, hit_tokens: int, page_size: int, layers: int, width: int, device: str):
    if hit_tokens <= 0:
        return
    name = "prefix-bootstrap"
    req_id = client.begin_request(name, name)
    pages = native.derive_page_ids(list(range(hit_tokens)), page_size)
    lease = client.kv_sequence_prepare(
        json.dumps(kv_config),
        req_id,
        json.dumps({"read_page_ids": [], "cow_source_page_id": None, "private_pages": len(pages)}),
    )
    assigned = json.loads(lease.summary_json)["assignment"]["private_slots"]
    is_host = not device.startswith("cuda")
    ordinal = int(device.split(":")[1]) if not is_host else 0
    dlpack_spec = json.dumps({"dtype": "bf16", "shape": [page_size, 1, 1, width]})
    try:
        for offset in range(0, len(pages), 128):
            selected = assigned[offset : offset + 128]
            producer = lease.begin_kv(selected)
            for cap in json.loads(producer.capabilities_json):
                grant = client.attach_owned_grant(json.dumps(cap), ordinal=ordinal, host=is_host)
                try:
                    _ = torch.utils.dlpack.from_dlpack(grant.dlpack(0, dlpack_spec))
                    del _
                    if not is_host:
                        grant.record_completion(torch.cuda.current_stream(ordinal).cuda_stream)
                        grant.wait_completion(30)
                finally:
                    grant.close()
            receipt = lease.publish_complete([producer], selected, pages[offset : offset + 128])
            res = json.loads(receipt.result(120))
            assert res["page_count"] == len(selected) * layers, res
    finally:
        lease.close()
        client.end_request_named(name, name, cancel=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--mode", choices=("kv",), default="kv")
    parser.add_argument("--role", choices=("unified", "prefill"), default="unified")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--kv-tokens", type=int, default=65536)
    parser.add_argument("--kv-hit-tokens", type=int, default=61440)
    parser.add_argument("--page-size", type=int, default=64)
    parser.add_argument("--kv-slots", type=int, default=10000)
    parser.add_argument("--decode-tokens", type=int, default=32)
    parser.add_argument("--decode-delay-ms", type=float, default=0.0)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--mm-log-out", type=Path, default=None)
    parser.add_argument("--profile-sched", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--worker-config", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_config is not None:
        return run_mock_scheduler_worker(args.worker_config)

    def log(msg: str):
        if args.verbose:
            print(f"[bench] {msg}", file=sys.stderr, flush=True)

    import omni_flow_data_flow_v2_native as native
    from omni_flow.compute_flow.utils.kv_resource_projection import KvResourceProjection
    from omni_flow.data_flow.client.manager import NativeDataFlowManager
    from omni_flow.utils.native_runtime.asyncio import call_native
    from omni_flow.utils.native_runtime.zmq_rpc import NativeRpcSocket

    def unpack_request_resources(flow: dict) -> None:
        resources_map = flow.get("resources")
        if not isinstance(resources_map, dict):
            return
        for res in resources_map.values():
            if isinstance(res, dict) and res.get("kind") == "kv":
                for key in (
                    "allocation_layout",
                    "slots",
                    "slots_by_rank",
                    "slots_by_pool",
                    "slot_token_offset",
                    "page_ids",
                    "kv_content_lookahead",
                    "native_forward_handoff",
                    "native_forward_handoffs",
                ):
                    if key in res and key not in flow:
                        flow[key] = res[key]

    _bg_loop = asyncio.new_event_loop()
    _bg_thread = threading.Thread(target=_bg_loop.run_forever, daemon=True)
    _bg_thread.start()

    def query_async(obj, method: str, **kwargs):
        async def _invoke():
            return await call_native(getattr(obj, f"{method}_async"), native.NativeCompletionPort, **kwargs)
        return asyncio.run_coroutine_threadsafe(_invoke(), _bg_loop).result()

    with tempfile.TemporaryDirectory(prefix="bench-llm-gen-") as tmp_str:
        work_dir = Path(tmp_str)
        history_pages = 256
        mm_proc, socket_path, geom = start_mm_daemon(
            work_dir,
            args.model,
            args.device,
            args.kv_slots,
            args.page_size,
            history_pages,
            tmp_bytes=512 * 1024 * 1024,
        )
        try:
            is_cuda = args.device.startswith("cuda")
            ordinal = int(args.device.split(":")[1]) if is_cuda else 0
            if is_cuda:
                torch.cuda.set_device(ordinal)

            manager = NativeDataFlowManager(
                config={
                    "socket": str(socket_path),
                    "model": "bench-deepseek",
                    "revision": "bench-v1",
                    "devices": {
                        args.device: {"weight": "tmp_host", "tmp": "tmp_host"},
                        "cpu": {"weight": "tmp_host", "tmp": "tmp_host"},
                    },
                }
            )
            client = manager._native_client
            manager.configure_model_layout(1, [["0"]])
            tensors, count = manager.alloc_global_param_views(
                "kv_cache",
                sub_names_list=[["kv"], list(map(str, range(geom["layers"])))],
                page_count=args.kv_slots,
                page_size=args.page_size,
                mid_shape=[1],
                slice_names_list=[["0"]],
                post_shape=[geom["width"]],
                dtype=torch.bfloat16,
                device=args.device,
                first_n_token_for_dummy_output=args.page_size,
                slot_group="token-pages",
                resource_group={"group_id": "full-attention", "kind": "token_pages", "same_slots": True},
            )
            assert count == args.kv_slots
            manifests = manager.global_params_final_handle()
            manifest = manifests["kv_cache"]
            kv_config, actual_page, _ = KvResourceProjection.kv_config_from_manifests([manifest])
            assert actual_page == args.page_size and len(kv_config["components"]) == geom["layers"]
            kv_pools = [comp["pool"] for comp in kv_config["components"]]
            del tensors
            seed_kv_prefix(
                native, client, kv_config, args.kv_hit_tokens, args.page_size, geom["layers"], geom["width"], args.device
            )
            log("kv prefix seeded")

            history_provider = None

            in_addr = f"ipc://{work_dir}/sched_in.ipc"
            out_addr = f"ipc://{work_dir}/sched_out.ipc"
            ctrl_addr = f"ipc://{work_dir}/sched_ctrl.ipc"
            ctx = zmq.Context()

            rpc_socket = ctx.socket(zmq.DEALER)
            rpc_socket.bind(ctrl_addr)
            rpc = NativeRpcSocket(native, rpc_socket, peer_ready_timeout_ms=0)

            admission = native.NativeGenerateAdmission()
            admission.bind_transport(in_addr, out_addr, max(args.concurrency * 2, 64), True, 1)

            resources = client.resources(
                json.dumps(
                    {
                        "model": "bench-deepseek",
                        "revision": "bench-v1",
                        "devices": {
                            args.device: {"weight": "tmp_host", "tmp": "tmp_host"},
                            "cpu": {"weight": "tmp_host", "tmp": "tmp_host"},
                        },
                    }
                )
            )
            provider_state = native.NativeSequenceProviderState()
            pub_registry = native.NativePublicationRegistry()

            gen_config = {
                "vocab_size": 102400,
                "context_len": args.kv_tokens + args.decode_tokens + 256,
                "service": "bench-llm-generate",
                "device": args.device,
                "pp": 1,
                "tp": 1,
                "io_workers": 1,
                "output_fields": [],
                "kv_bindings": {
                    "0": {
                        "page_size": args.page_size,
                        "config": kv_config,
                    }
                },
            }
            service, _cancel_service = admission.history_generate_service(
                client,
                history_provider,
                provider_state,
                pub_registry,
                resources,
                json.dumps(gen_config),
                rpc._actor,
            )
            release_service = admission.release_service()
            service_abi = _extract_service(service)
            release_abi = _extract_service(release_service)

            worker_cfg_path = work_dir / "worker_cfg.json"
            worker_out_path = work_dir / "worker_out.json"
            worker_ready_path = work_dir / "worker_ready"
            worker_cfg_path.write_text(
                json.dumps(
                    {
                        "socket": str(socket_path),
                        "in_addr": in_addr,
                        "out_addr": out_addr,
                        "ctrl_addr": ctrl_addr,
                        "device": args.device,
                        "role": args.role,
                        "page_size": args.page_size,
                        "kv_tokens": args.kv_tokens,
                        "decode_tokens": args.decode_tokens,
                        "decode_delay_ms": args.decode_delay_ms,
                        "kv_pools": kv_pools,
                        "profile_sched": args.profile_sched,
                        "warmup": args.warmup,
                        "verbose": args.verbose,
                        "ready_path": str(worker_ready_path),
                        "out_path": str(worker_out_path),
                    }
                )
            )
            worker_proc = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--model", str(args.model), "--worker-config", str(worker_cfg_path)]
            )
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                if worker_proc.poll() is not None:
                    raise RuntimeError(f"Mock scheduler worker exited early with code {worker_proc.returncode}")
                if worker_ready_path.exists():
                    break
                time.sleep(0.02)
            else:
                worker_proc.terminate()
                raise TimeoutError("Timed out waiting for mock scheduler worker")

            prompt_tokens = list(range(args.kv_tokens))
            preencoded_open_fields = {
                "input_ids": prompt_tokens,
                "max_new_tokens": args.decode_tokens,
            }

            open_payload_template = json.dumps(
                {
                    "protocol": "omni.graph.forward.v2",
                    "body": {
                        "command": "open",
                        "input": {
                            "kind": "mapping",
                            "value": preencoded_open_fields,
                        },
                        "invocation": {
                            "request": {"session_id": "__REQ_NAME__", "gc_id": "__REQ_NAME__"},
                            "config": {"as_llm_prefill": args.role == "prefill"},
                        },
                    },
                }
            ).encode()
            client_timings: dict[str, list[float]] = {
                "begin_ms": [],
                "open_ms": [],
                "first_next_ms": [],
            }

            def run_one(req_idx: int) -> tuple[float, float, float]:
                req_name = f"bench-req-{req_idx}"
                open_payload = open_payload_template.replace(b"__REQ_NAME__", req_name.encode())
                t0 = time.perf_counter()
                numeric = client.begin_request(req_name, req_name)
                t_begin = time.perf_counter()
                log(f"req {req_name} open")
                t_first = None
                try:
                    op_reply = call_service_raw(service_abi, open_payload)
                    t_open = time.perf_counter()
                    assert op_reply.get("response") == "opened", op_reply
                    op = op_reply["operation"]
                    log(f"req {req_name} opened op={op}")
                    while True:
                        frame = call_service(service_abi, "omni.graph.forward.v2", "next", operation=op)
                        log(f"req {req_name} frame={frame.get('response')}")
                        if frame["response"] == "end":
                            break
                        if t_first is None:
                            t_first = time.perf_counter()
                            if args.profile_sched and req_idx >= args.warmup:
                                client_timings["begin_ms"].append((t_begin - t0) * 1000.0)
                                client_timings["open_ms"].append((t_open - t_begin) * 1000.0)
                                client_timings["first_next_ms"].append((t_first - t_open) * 1000.0)
                        call_service(
                            service_abi,
                            "omni.graph.forward.v2",
                            "ack",
                            operation=op,
                            sequence=frame["sequence"],
                        )
                    t_last_token = time.perf_counter()
                    join_reply = call_service(service_abi, "omni.graph.forward.v2", "join", operation=op)
                    log(f"req {req_name} joined={join_reply}")
                    assert join_reply.get("error") is None, join_reply
                    call_service(service_abi, "omni.graph.forward.v2", "retire", operation=op)
                finally:
                    log(f"req {req_name} release")
                    rel_begin = call_service(
                        release_abi,
                        "omni.compute.release.v1",
                        "begin",
                        session=req_name,
                        request=req_name,
                    )
                    if "ticket" in rel_begin:
                        call_service(
                            release_abi,
                            "omni.compute.release.v1",
                            "complete",
                            ticket=rel_begin["ticket"],
                        )
                    query_async(resources, "release_tmp", request=numeric, streams_json="{}")
                    query_async(
                        client,
                        "end_request_named",
                        name=req_name,
                        session=req_name,
                        cancel=False,
                        verify_global_integrity=True,
                    )
                t_end = time.perf_counter()
                ttft_ms = ((t_first or t_end) - t0) * 1000.0
                e2e_ms = (t_end - t0) * 1000.0
                tail_ms = (t_end - t_last_token) * 1000.0
                return ttft_ms, e2e_ms, tail_ms

            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                if args.warmup > 0:
                    list(pool.map(run_one, range(args.warmup)))
                results = list(pool.map(run_one, range(args.warmup, args.warmup + args.requests)))

            worker_proc.terminate()
            try:
                worker_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                worker_proc.kill()
            worker_out = json.loads(worker_out_path.read_text()) if worker_out_path.exists() else {}
            worker_errors = worker_out.get("worker_errors", [])
            sched_timings = worker_out.get("sched_timings", {})
            rpc.close()
            ctx.destroy(linger=0)
            _bg_loop.call_soon_threadsafe(_bg_loop.stop)
            _bg_thread.join(timeout=2)

            summary = {
                "mode": args.mode,
                "role": args.role,
                "concurrency": args.concurrency,
                "requests": args.requests,
                "kv_tokens": args.kv_tokens,
                "kv_hit_tokens": args.kv_hit_tokens,
                "decode_tokens": args.decode_tokens,
                "worker_errors": worker_errors,
                "ttft": summarize([r[0] for r in results]),
                "e2e": summarize([r[1] for r in results]),
                "tail": summarize([r[2] for r in results]),
            }
            if args.profile_sched:
                summary["sched_profile"] = {
                    k: summarize(v[args.warmup:]) for k, v in sched_timings.items() if v
                }
                summary["client_profile"] = {
                    k: summarize(v) for k, v in client_timings.items() if v
                }
            print(json.dumps(summary, indent=2))
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(summary, indent=2))
            return 1 if worker_errors else 0
        finally:
            if "worker_proc" in locals() and worker_proc.poll() is None:
                worker_proc.terminate()
                try:
                    worker_proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    worker_proc.kill()
            mm_proc.terminate()
            try:
                mm_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                mm_proc.kill()
            if args.mm_log_out is not None and (work_dir / "mm.log").exists():
                args.mm_log_out.parent.mkdir(parents=True, exist_ok=True)
                args.mm_log_out.write_text((work_dir / "mm.log").read_text())
            if args.verbose and (work_dir / "mm.log").exists():
                mm_text = (work_dir / "mm.log").read_text()
                if mm_text.strip():
                    print("=== MM LOG (tail 40) ===", file=sys.stderr)
                    print("\n".join(mm_text.splitlines()[-40:]), file=sys.stderr)


def run_mock_scheduler_worker(cfg_path: Path) -> int:
    import signal
    import zmq.asyncio
    import omni_flow_data_flow_v2_native as native
    from omni_flow.utils.native_runtime.asyncio import call_native

    cfg = json.loads(cfg_path.read_text())
    is_cuda = cfg["device"].startswith("cuda")
    ordinal = int(cfg["device"].split(":")[1]) if is_cuda else 0
    if is_cuda:
        torch.cuda.set_device(ordinal)

    client = native.Client(cfg["socket"])
    drain_writer, release_writer, _ = native.bind_session_management(client, 0, "STAGE_LOCAL")
    session_endpoints = {
        "drain_session_writer": drain_writer,
        "release_session_writer": release_writer,
    }
    kv_pools = cfg["kv_pools"]
    page_size = int(cfg["page_size"])
    role = cfg["role"]
    decode_tokens = int(cfg["decode_tokens"])
    decode_delay_ms = float(cfg["decode_delay_ms"])
    kv_tokens = int(cfg["kv_tokens"])
    profile_sched = bool(cfg["profile_sched"])
    verbose = bool(cfg["verbose"])
    worker_errors: list[str] = []
    sched_timings: dict[str, list[float]] = {
        "unpack": [],
        "guard_init_prepare": [],
        "guard_setup_submit": [],
    }

    def unpack_request_resources(flow: dict) -> None:
        resources_map = flow.get("resources")
        if not isinstance(resources_map, dict):
            return
        for res in resources_map.values():
            if isinstance(res, dict) and res.get("kind") == "kv":
                for key in (
                    "allocation_layout",
                    "slots",
                    "slots_by_rank",
                    "slots_by_pool",
                    "slot_token_offset",
                    "page_ids",
                    "kv_content_lookahead",
                    "native_forward_handoff",
                    "native_forward_handoffs",
                ):
                    if key in res and key not in flow:
                        flow[key] = res[key]

    async def runner() -> None:
        loop = asyncio.get_running_loop()
        stop_ev = asyncio.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop_ev.set)

        actx = zmq.asyncio.Context()
        pull = actx.socket(zmq.PULL)
        push = actx.socket(zmq.PUSH)
        peer = actx.socket(zmq.DEALER)
        pull.connect(cfg["in_addr"])
        push.connect(cfg["out_addr"])
        peer.connect(cfg["ctrl_addr"])
        tasks: set[asyncio.Task] = set()
        push_lock = asyncio.Lock()
        peer_lock = asyncio.Lock()
        Path(cfg["ready_path"]).write_text("ready")

        async def handle_ctrl(correlation: bytes, body: bytes) -> None:
            control = msgpack.unpackb(body, raw=False)
            method, parameters = control[3:5]
            try:
                completion = session_endpoints[method](**parameters)
                await call_native(completion.wait_async, native.NativeCompletionPort)
                reply = ["RpcReqOutput", None, None, True, ""]
            except BaseException as exc:
                import traceback
                traceback.print_exc()
                worker_errors.append(f"control {method}: {exc}")
                reply = ["RpcReqOutput", None, None, False, str(exc)]
            async with peer_lock:
                await peer.send_multipart([correlation, msgpack.packb(reply)])

        async def handle_req(raw: bytes) -> None:
            t_start = time.perf_counter()
            packet = msgpack.unpackb(raw, raw=False)
            if not packet or packet[0] != "TokenizedGenerateReqInput":
                return
            t_unpack = time.perf_counter()
            rid = packet[1]
            if verbose:
                print(f"[bench] sched recv rid={rid}", file=sys.stderr, flush=True)
            extra_infos = packet[52] if len(packet) > 52 else {}
            flow = (extra_infos or {}).get("omni_flow") or {}
            prompt_len = int(flow.get("prefill_len", kv_tokens))
            try:
                first_emitted = False
                if flow:
                    unpack_request_resources(flow)
                    handoff = flow.get("native_forward_handoff")
                    pub_ctx = flow.get("native_publication_context")
                    if handoff is not None:
                        if isinstance(handoff, dict) and handoff.get("version") == 2 and "groups" in handoff:
                            group0 = handoff["groups"][0]
                            handoff = group0["handoff"]
                            group_pools = group0.get("pools") or kv_pools
                        else:
                            group_pools = kv_pools
                        guard = client.forward_worker_guard(
                            handoff["authority"],
                            handoff["ticket"],
                            handoff["capabilities"],
                            group_pools,
                            rank=0,
                            ordinal=ordinal,
                            host=not is_cuda,
                            sequence_has_history=bool(flow.get("sequence_has_history", False)),
                            import_lease=True,
                        )
                        await call_native(guard.prepare_async, native.NativeCompletionPort)
                        t_prepare = time.perf_counter()
                        if handoff.get("completion_templates"):
                            guard.bind_completion_templates(
                                int(handoff["first"]), handoff["completion_templates"]
                            )
                        stream_ptr = (
                            torch.cuda.current_stream(ordinal).cuda_stream if is_cuda else None
                        )
                        if is_cuda:
                            guard.bind_stream(stream_ptr)
                        if pub_ctx is not None:
                            guard.prepare_checkpoints()
                            guard.retain()
                            guard.bind_span(int(handoff["first"]), page_size, list(handoff["slots"]))
                            prefix_tokens = int(flow.get("native_prefix_tokens", 0))
                            direct_activation = guard.begin_activation(prefix_tokens)
                            first_page = prefix_tokens // page_size
                            stop_page = prompt_len // page_size
                            lane = next(v["lane"] for v in pub_ctx["lanes"] if v["rank"] == 0)
                            if first_page < stop_page:
                                _, descriptor, _ = guard.completion_plan(first_page, stop_page)
                                plan = json.loads(descriptor)
                                plan["publication_context"] = {
                                    "owner": pub_ctx["owner"],
                                    "request": pub_ctx["request"],
                                    "context": pub_ctx["context"],
                                    "lane": lane,
                                }
                                guard.submit_publication_completion(json.dumps(plan), stream_ptr)
                                t_submit = time.perf_counter()
                                if role == "unified":
                                    first_emitted = True
                                    async with push_lock:
                                        await push.send(
                                            make_batch_token_output(
                                                rid=rid,
                                                token_ids=[101],
                                                prompt_len=prompt_len,
                                                completion_tokens=1,
                                                finished=(decode_tokens <= 1),
                                                extra={},
                                            )
                                        )
                                if profile_sched:
                                    sched_timings["unpack"].append((t_unpack - t_start) * 1000.0)
                                    sched_timings["guard_init_prepare"].append((t_prepare - t_unpack) * 1000.0)
                                    sched_timings["guard_setup_submit"].append((t_submit - t_prepare) * 1000.0)
                            direct_activation.record_checkpoint(prompt_len + decode_tokens, stream_ptr)
                            await call_native(direct_activation.wait_checkpoint_async, native.NativeCompletionPort)
                            if first_page < stop_page:
                                poll_req = json.dumps(
                                    {
                                        "method": "transfer",
                                        "request": {
                                            "operation": "poll_request",
                                            "owner": plan["owner"],
                                            "request": plan["request"],
                                            "operation_id": plan["producer_operation"],
                                        },
                                    }
                                )
                                while not json.loads(
                                    await call_native(client.call_json_async, native.NativeCompletionPort, request=poll_req)
                                )["operations"]:
                                    await asyncio.sleep(0.0005)
                            seal_req = json.dumps(
                                {
                                    "method": "transfer",
                                    "request": {
                                        "operation": "seal_publication_lane",
                                        "owner": pub_ctx["owner"],
                                        "request": pub_ctx["request"],
                                        "context": pub_ctx["context"],
                                        "lane": lane,
                                        "failed": False,
                                    },
                                }
                            )
                            await call_native(client.call_json_async, native.NativeCompletionPort, request=seal_req)
                        else:
                            guard.record_completion(stream_ptr)
                            await call_native(guard.wait_completion_async, native.NativeCompletionPort)
                start_step = 2 if first_emitted else 1
                for step in range(start_step, decode_tokens + 1):
                    if step > 1 and decode_delay_ms > 0:
                        await asyncio.sleep(decode_delay_ms / 1000.0)
                    msg = make_batch_token_output(
                        rid=rid,
                        token_ids=[100 + (step % 1000)],
                        prompt_len=prompt_len,
                        completion_tokens=step,
                        finished=(step == decode_tokens),
                        extra={},
                    )
                    async with push_lock:
                        await push.send(msg)
            except BaseException as exc:
                import traceback
                traceback.print_exc()
                worker_errors.append(f"scheduler {rid}: {exc}")

        def spawn(coro):
            task = asyncio.create_task(coro)
            tasks.add(task)
            task.add_done_callback(tasks.discard)

        async def pull_loop():
            while not stop_ev.is_set():
                try:
                    raw = await pull.recv()
                    spawn(handle_req(raw))
                except asyncio.CancelledError:
                    break

        async def ctrl_loop():
            while not stop_ev.is_set():
                try:
                    corr, body = await peer.recv_multipart()
                    spawn(handle_ctrl(corr, body))
                except asyncio.CancelledError:
                    break

        t_pull = asyncio.create_task(pull_loop())
        t_ctrl = asyncio.create_task(ctrl_loop())
        await stop_ev.wait()
        t_pull.cancel()
        t_ctrl.cancel()
        for t in list(tasks):
            t.cancel()
        pull.close(linger=0)
        push.close(linger=0)
        peer.close(linger=0)
        actx.term()
        Path(cfg["out_path"]).write_text(
            json.dumps({"worker_errors": worker_errors, "sched_timings": sched_timings})
        )

    asyncio.run(runner())
    return 0


if __name__ == "__main__":
    sys.exit(main())
