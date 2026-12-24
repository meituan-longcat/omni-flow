"""Launch real services and measure them from an independent HTTP client.

source omni_flow/deploy/create_env.sh
python -m benchmark.control_flow.benchmark
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import socket
import statistics
import subprocess
import sys
import time

from .run_control import (
    IncompleteRunError, StopAfterCurrentRun, load_completed_run, run_logged, write_json,
)

ROOT = Path(os.environ.get("OMNI_FLOW_SOURCE_DIR", Path(__file__).resolve().parents[2])).resolve()
EXAMPLE = ROOT / "benchmark/control_flow"


def configure_role_allocator(resource, library):
    """Apply an explicit process allocator to roles, preserving other preloads."""
    if not library:
        return None
    path = Path(library).resolve(strict=True)
    if not path.is_file() or any(c.isspace() or c == ":" for c in str(path)):
        raise ValueError("role allocator must be a file with no LD_PRELOAD separators in its path")
    for group in resource["resources"]["resource_groups"]:
        for role in group["roles"]:
            env = role.setdefault("ray_actor_options", {}).setdefault("env_vars", {})
            existing = env.get("LD_PRELOAD", os.environ.get("LD_PRELOAD", ""))
            env["LD_PRELOAD"] = str(path) + (":" + existing if existing else "")
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def runtime_fingerprints():
    """Identify the actual measured implementation, including untracked Rust files."""
    package = ROOT / "omni_flow/control_flow"
    paths = [p for p in package.rglob("*") if p.is_file()
             and not any(part in {"target", "__pycache__", "tests", "tools"}
                         for part in p.relative_to(package).parts)
             and not p.name.startswith("test_")
             and (p.suffix in {".rs", ".py", ".toml", ".so"} or p.name == "Cargo.lock")]
    fingerprints = {str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted(paths)}
    shared = [ROOT / "Cargo.toml", ROOT / "Cargo.lock",
              ROOT / "omni_flow/compute_flow/entry/entry.py",
              ROOT / "omni_flow/deploy/launch/launch.py"]
    shared.extend(p for p in (ROOT / "omni_flow/utils/native_runtime").rglob("*")
                  if p.is_file() and p.suffix in {".rs", ".py", ".toml"}
                  and "target" not in p.parts)
    for directory in (EXAMPLE / "native", ROOT / "benchmark/framework", ROOT / "benchmark/client", ROOT / "omni_flow/utils/client/native",
                      ROOT / "omni_flow/examples/native_bundle", ROOT / "omni_flow/utils/native_sdk", ROOT / "omni_flow/data_flow/client/native", ROOT / "omni_flow/compute_flow/encoder/native", ROOT / "omni_flow/compute_flow/diffusion/native", ROOT / "omni_flow/compute_flow/llm/native/bindings", ROOT / "omni_flow/compute_flow/llm/backends/sglang/native"):
        shared.extend(p for p in directory.rglob("*") if p.is_file()
                      and p.suffix in {".rs", ".toml", ".sh"})
    fingerprints.update({"shared/" + str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(shared)})
    import importlib.util
    spec = importlib.util.find_spec("omni_flow.control_flow._native")
    if spec is None or not spec.origin:
        raise RuntimeError("Rust control-flow native extension is not installed")
    fingerprints["loaded_native_extension"] = hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest()
    return fingerprints


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def summary(values):
    values = [value for value in values if value is not None]
    if not values:
        return None
    values = sorted(values)
    return {"avg_ms": statistics.mean(values), "max_ms": values[-1],
            **{f"p{p}_ms": values[math.ceil(len(values) * p / 100) - 1]
               for p in (50, 95, 99)}}


def client(args):
    """Offline model-free protocol adapter; all load and shard clocks are Rust."""
    from omni_flow.utils.client import batch as native_client
    from omni_flow.control_flow.sdk.protocol import SYSTEM_FINISH
    import base64
    rows, batches, processes = [], [], []
    shards = getattr(args,"client_shards",1)
    binary = getattr(args,"rust_client","") or None
    output_count = args.stream_items or 1
    stream_start = getattr(args,"stream_start",0)
    expected = list(range(stream_start,stream_start+output_count)) if args.stream_items else [1]
    keys=("value","finish","eof","tpot","stream","tail")
    omni_join = getattr(args, "omni_join", False)
    with (args.output / "requests.jsonl").open("w") as raw_file:
        for repeat in range(args.repeats):
            if repeat and Path(args.stop_file).exists(): break
            levels=args.concurrency if repeat % 2 == 0 else args.concurrency[::-1]
            for concurrency in levels:
                group=args.output/f"native-r{repeat}-c{concurrency}"
                group.mkdir()
                barrier=group/"rendezvous"
                if shards > 1: barrier.mkdir()
                plans, payload_sets = [], []
                for shard in range(shards):
                    payloads={"warmup":[],"requests":[]}
                    specs={"warmup":[],"requests":[]}
                    local=concurrency//shards
                    for phase,count in (("warmup",max(concurrency,args.warmup)//shards),("requests",args.requests//shards)):
                        for index in range(count):
                            session=f"shard{shard}-r{repeat}-c{concurrency}-{phase}-{index}"
                            payload={"name":"run","meta":{"session_id":session},
                                "input_params":{"request":args.stream_items or 0}}
                            if args.stream_items: payload["input_params"]["start"]=stream_start
                            payloads[phase].append(payload)
                            specs[phase].append(dict(url=args.url.rstrip("/")+"/benchmark/request",
                                body=json.dumps(payload).encode(), headers={"content-type":"application/json"},
                                framing="ndjson",terminal="finish",terminal_json_pointer="/kind",
                                terminal_json_equals={"/data/"+SYSTEM_FINISH:[]},
                                expected_frames=[
                                    dict(equals={
                                        "/kind": "wait",
                                        "/data/value": value,
                                        **({"/data/decoded_audio": value} if omni_join else {}),
                                    })
                                    for value in expected
                                ]
                                    +[dict(equals={"/kind":"finish","/data/"+SYSTEM_FINISH:[]})]))
                    directory=group/f"shard-{shard}"
                    synchronization=dict(directory=str(barrier.resolve()),participants=shards,ordinal=shard,
                        timeout_s=args.timeout) if shards>1 else None
                    plan=native_client.prepare_batch_plan(specs["requests"],specs["warmup"],concurrency=local,
                        warmup_concurrency=local,timeout_s=args.timeout,directory=directory,start_barrier=synchronization)
                    plans.append((plan,directory,"--plan"))
                    payload_sets.append(payloads)
                reports=native_client.run_native_plans(plans,binary=binary)
                if len({(r["client_host"],r["clock_domain_id"]) for r in reports}) != 1:
                    raise ValueError("client shard clocks belong to different hosts/boot domains")
                processes.extend(r["client_pid"] for r in reports)
                records=[]
                for shard,report in enumerate(reports):
                    for warmup,phase in ((True,"warmup"),(False,"requests")):
                        for native in report[phase]:
                            index=int(native["id"].rsplit("-",1)[1])
                            session=payload_sets[shard][phase][index]["meta"]["session_id"]
                            row=dict(phase=f"r{repeat}-c{concurrency}-{'warmup' if warmup else 'measured'}",
                                concurrency=concurrency,repeat=repeat,warmup=warmup,session_id=session,
                                client_shard=shard,start_ns=native["start_ns"],events=[],
                                timing_identity=native_client.TIMING_IDENTITY,native_events_file=report["raw_events_file"])
                            try:
                                for event in native["events"]:
                                    row["events"].append(dict(observed_ns=event["observed_ns"],
                                        frame=json.loads(base64.b64decode(event["data_base64"],validate=True))))
                                if native.get("error"): raise ValueError(native["error"])
                                frames=[e["frame"] for e in row["events"]]
                                if [f["kind"] for f in frames] != ["wait"]*output_count+["finish"]:
                                    raise ValueError(f"unexpected stream: {frames}")
                                expected_data = (
                                    [{"value": v, "decoded_audio": v} for v in expected]
                                    if omni_join else [{"value": v} for v in expected]
                                )
                                if [f["data"] for f in frames[:-1]] != expected_data:
                                    raise ValueError(f"invalid values: {frames}")
                                if frames[-1]["data"].get(SYSTEM_FINISH) != []:
                                    raise ValueError("invalid physical SYSTEM_FINISH")
                                first,last=(row["events"][i]["observed_ns"] for i in (0,-2))
                                row.update(value_ms=(first-native["start_ns"])/1e6,
                                    last_value_ms=(last-native["start_ns"])/1e6,
                                    finish_ms=(native["terminal_ns"]-native["start_ns"])/1e6,
                                    eof_ms=(native["drained_ns"]-native["start_ns"])/1e6,
                                    stream_ms=(last-first)/1e6,
                                    tpot_ms=(last-first)/1e6/(output_count-1) if output_count>1 else None,
                                    tail_ms=(native["drained_ns"]-last)/1e6)
                            except Exception as error:
                                row["error"]=f"{type(error).__name__}: {error}"
                            metadata=native.get("protocol_metadata",{})
                            if "first_body_ready_ns" in metadata:
                                row["first_output_diagnostics"]={key:int(metadata[name]) if name in metadata else None
                                    for key,name in (("body_ready_ns","first_body_ready_ns"),("line_ready_ns","first_line_ready_ns"),("parse_finished_ns","first_parse_finished_ns"))}
                            records.append(row)
                            raw_file.write(json.dumps(row)+"\n")
                raw_file.flush()
                measured=[r for r in records if not r["warmup"]]
                good=[r for r in measured if "error" not in r]
                # All launched native owners share one host/boot monotonic
                # clock. Include the full batch and its failures, not merely
                # the interval spanned by successful response samples.
                elapsed=(max(r["measured_drained_ns"] for r in reports)-min(r["measured_started_ns"] for r in reports))/1e9
                batch=dict(repeat=repeat,concurrency=concurrency,requests=len(measured),
                    errors=len(measured)-len(good),elapsed_s=elapsed,throughput_rps=len(good)/elapsed,
                    timing_identity=native_client.TIMING_IDENTITY,
                    lifecycle_errors=[e for r in reports for e in r["errors"]],
                    **{k:summary([r[k+"_ms"] for r in good]) for k in keys})
                batches.append(batch)
                rows.extend(measured)
                write_json(args.output/"batches.json",batches)
                write_json(args.output/"client-processes.json",processes)
                print(json.dumps(batch),flush=True)
                if (not all(r["passed"] for r in reports) or len(measured)!=args.requests
                    or any("error" in r for r in records)):
                    raise RuntimeError("native client/protocol validation failed; see requests.jsonl and native events")
    merged=[]
    for concurrency in args.concurrency:
        records=[r for r in rows if r["concurrency"]==concurrency]
        elapsed=sum(b["elapsed_s"] for b in batches if b["concurrency"]==concurrency)
        if not records: continue
        merged.append(dict(concurrency=concurrency,requests=len(records),errors=0,
            throughput_rps=len(records)/elapsed,timing_identity=native_client.TIMING_IDENTITY,
            **{k:summary([r[k+"_ms"] for r in records]) for k in keys}))
    write_json(args.output/"summary.json",merged)


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    state = {"success": False, "phase": "starting", "timed_complete": False,
             "drain_complete": False, "cleanup_complete": False, "error": None}
    write_json(args.output / "run-result.json", state)
    try:
        _run_service(args, state)
    except BaseException as exc:
        state.update(phase="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    else:
        state.update(success=True, phase="complete")
    finally:
        state["stop_requested"] = Path(args.stop_file).exists()
        state["missing_artifacts"] = [name for name in (
            "requests.jsonl", "batches.json", "summary.json", "services-before.json",
            "services-after.json", "cleanup.json",
        ) if not (args.output / name).is_file()]
        write_json(args.output / "run-result.json", state)


def _run_service(args, state):
    from omni_flow.utils.redis_management.tooling import admin_client, RedisError
    try:
        import ray
    except ImportError:
        ray = None
    import yaml
    from omni_flow.deploy.launch.launch import launch, shutdown_launch_result

    if args.control_only:
        from omni_flow.control_flow import native
        if not hasattr(native(), "benchmark_empty_service"):
            raise RuntimeError("control-only resource boundary requires --features python,benchmark; use benchmark/framework/run_empty.sh")
    redis_port, http_port = free_port(), free_port()
    redis_binary = shutil.which("redis-server")
    if not redis_binary:
        raise RuntimeError("redis-server not found; source omni_flow/deploy/create_env.sh first")
    os.environ["MINIMAL_GRAPH_HTTP_PORT"] = str(http_port)
    os.environ["OMNI_FLOW_TIMELINE"] = "off"
    os.environ["OMNI_FLOW_LOG_DIR"] = str(args.output / "roles")
    os.environ["OMNI_FLOW_SHM_PREFIX"] = f"/dev/shm/minimal-graph-{os.getpid()}"
    # Unique group/actor/MM names, plus a fresh Ray instance and Redis server.
    resource = yaml.safe_load((EXAMPLE / "resource.yaml").read_text())
    role_allocator = configure_role_allocator(resource, args.role_allocator_library)
    resource["resources"]["resource_groups"][0]["name"] += f"_{os.getpid()}"
    if args.control_only:
        group = resource["resources"]["resource_groups"][0]
        group.pop("memory_manager", None)
        for role in group["roles"]:
            role.setdefault("ray_actor_options", {}).setdefault("env_vars", {})[
                "MINIMAL_GRAPH_CONTROL_ONLY"] = "1"
    if args.stream_items:
        for role in resource["resources"]["resource_groups"][0]["roles"]:
            if role["name"] == "entry" and not args.python_http:
                role["role_class"] = "benchmark.control_flow.roles.NativeEntry"
            if role["name"] == "worker":
                role["role_class"] = "benchmark.control_flow.roles." + (
                    "PlainGenerateRole" if args.plain_output else
                    "TracedGenerateRole" if args.generation_probe else "GenerateRole")
    if args.rust_interfaces:
        if args.omni_join:
            roles = resource["resources"]["resource_groups"][0]["roles"]
            if not any(r["name"] == "vision_encoder" for r in roles):
                roles.insert(0, {
                    "name": "vision_encoder",
                    "role_class": "benchmark.control_flow.rust_roles.OmniVisionEncoderRole",
                    "resource": {"replicas": 1, "cpu": 2},
                    "ray_actor_options": {
                        "env_vars": {"MINIMAL_GRAPH_CONTROL_ONLY": "1"} if args.control_only else {}
                    },
                })
            if not any(r["name"] == "audio_decoder" for r in roles):
                roles.insert(1, {
                    "name": "audio_decoder",
                    "role_class": "benchmark.control_flow.rust_roles.OmniAudioDecoderRole",
                    "resource": {"replicas": 1, "cpu": 2},
                    "ray_actor_options": {
                        "env_vars": {"MINIMAL_GRAPH_CONTROL_ONLY": "1"} if args.control_only else {}
                    },
                })
            resource["resources"]["ray"]["local_num_cpus"] = max(
                int(resource["resources"]["ray"].get("local_num_cpus", 8)), 12
            )
        for role in resource["resources"]["resource_groups"][0]["roles"]:
            if role["name"] == "vision_encoder":
                role["role_class"] = "benchmark.control_flow.rust_roles.OmniVisionEncoderRole"
            elif role["name"] == "audio_decoder":
                role["role_class"] = "benchmark.control_flow.rust_roles.OmniAudioDecoderRole"
            else:
                role["role_class"] = "benchmark.control_flow.rust_roles." + (
                    "Entry" if role["name"] == "entry" else "GenerateRole")
            role.setdefault("ray_actor_options", {}).setdefault("env_vars", {}).update(
                MINIMAL_BENCH_ITEMS=str(args.stream_items),
                MINIMAL_BENCH_START=str(args.stream_start),
                MINIMAL_BENCH_DECODE_DELAY_MS=str(args.decode_delay_ms),
                MINIMAL_BENCH_OMNI_JOIN="1" if args.omni_join else "0",
                MINIMAL_BENCH_OMNI_IMAGES=str(args.omni_images),
                MINIMAL_BENCH_HTTP_ONLY="1" if args.http_only else "0")
            if os.environ.get("OMNI_FLOW_FIRST_OUTPUT_DIAGNOSTICS") == "1":
                role["ray_actor_options"]["env_vars"]["OMNI_FLOW_FIRST_OUTPUT_DIAGNOSTICS"] = "1"
    if args.kv_model:
        resource["resources"]["resource_groups"][0]["accelerator_kind"] = "GPU"
        mm = resource["resources"]["resource_groups"][0]["memory_manager"]
        resource["resources"]["ray"]["worker_ready_timeout_seconds"] = 60
        mm.update(global_params_model_path=args.kv_model, cpu_capacity_gb=4,
                  hbm_capacity_gb=[32] if args.kv_device.startswith("cuda") else [],
                  global_params_cpu_radio=0, global_params_ssd_radio=0)
        for role in resource["resources"]["resource_groups"][0]["roles"]:
            role["ray_actor_options"]["env_vars"].update(
                MINIMAL_BENCH_KV_MODEL=args.kv_model, MINIMAL_BENCH_KV_TOKENS=str(args.kv_tokens),
                MINIMAL_BENCH_KV_HIT=str(args.kv_hit_tokens), MINIMAL_BENCH_KV_PAGE=str(args.kv_page_size),
                MINIMAL_BENCH_KV_SLOTS=str(args.kv_slots), MINIMAL_BENCH_KV_DEVICE=args.kv_device,
                MINIMAL_BENCH_KV_SKIP_PREPARE="1" if args.kv_skip_prepare else "0",
                MINIMAL_BENCH_KV_SMALL_INPUT="1" if args.kv_mask_input else "0",
                MINIMAL_BENCH_KV_PUBLISH="1" if args.kv_publish else "0",
                MINIMAL_BENCH_CONCURRENCY=str(max(args.concurrency)))
            if role["name"] == "worker" and args.kv_device.startswith("cuda"):
                role["resource"]["accelerator"] = 1
    graph_name = "graph_activation.py" if args.activation_hop else "graph_streaming.py" if args.stream_items else "graph.py"
    if args.fixed_parser:
        graph_name = "graph_local_generate.py" if args.local_generate else "graph_fixed_parse.py"
    if args.omni_join:
        graph_name = "graph_omni_join.py"
    if args.kv_model:
        graph_name = "graph_kv.py"
    resource_path = args.output / "resource.yaml"
    resource_path.write_text(yaml.safe_dump(resource))
    for path in EXAMPLE.glob("*.py"):
        shutil.copyfile(path, args.output / path.name)
    shutil.copyfile(EXAMPLE / "config.yaml", args.output / "config.yaml")
    if args.omni_join:
        cfg = yaml.safe_load((args.output / "config.yaml").read_text())
        cfg.setdefault("vision_encoder", {
            "max_running_requests": 128,
            "dynamic_batching": {
                "encode": {"max_batch_size": 8, "max_wait_ms": 1, "max_inflight_batches": 2}
            },
        })
        cfg.setdefault("audio_decoder", {
            "max_running_requests": 128,
        })
        (args.output / "config.yaml").write_text(yaml.safe_dump(cfg))
    if args.diagnostic_timeline:
        diagnostic_config = yaml.safe_load((args.output / "config.yaml").read_text())
        diagnostic_config.setdefault("timeline", {}).setdefault("request_trace", {}).update(
            max_traces=2048, max_spans_per_trace=8192)
        (args.output / "config.yaml").write_text(yaml.safe_dump(diagnostic_config))
    sglang_root = (ROOT / "sglang").resolve()
    from omni_flow.utils.client.batch import executable
    client_binary = args.rust_client or executable()
    environment = {"time": datetime.now(timezone.utc).isoformat(), "python": sys.version,
                   "platform": platform.platform(), "client_pid": None, "driver_pid": os.getpid(),
                   "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                   "git_status": subprocess.check_output(["git", "status", "--short"], text=True),
                   "args": {**vars(args), "output": str(args.output)},
                   "redis_port": redis_port, "http_port": http_port,
                   "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in EXAMPLE.iterdir() if p.is_file()},
                   "runtime_sha256": runtime_fingerprints(),
                   "runtime": "rust",
                   "role_allocator": role_allocator,
                   "sglang_commit": subprocess.check_output(
                       ["git", "-C", str(sglang_root), "rev-parse", "HEAD"], text=True).strip(),
                   "client_language": "rust",
                   "client_timing_identity": "rust-client-send-to-drain-v1",
                   "business_language": "rust" if args.rust_interfaces else "python",
                   "ablation": "http-only" if args.http_only else "local-generate" if args.local_generate else "remote-graph",
                   "stream_items": args.stream_items,
                   "stream_start": args.stream_start,
                   "decode_delay_ms": args.decode_delay_ms,
                   "rust_client_path": client_binary,
                   "rust_client_sha256": hashlib.sha256(Path(client_binary).read_bytes()).hexdigest(),
                   "cpu_affinity": sorted(os.sched_getaffinity(0)),
                   "loadavg": os.getloadavg()}
    patch = subprocess.check_output(["git", "diff", "HEAD", "--binary"])
    for name in subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard"], text=True).splitlines():
        added = subprocess.run(["git", "diff", "--no-index", "--binary", "--", "/dev/null", name], capture_output=True)
        if added.returncode not in (0, 1):
            raise RuntimeError(f"cannot freeze benchmark source: {name}")
        patch += added.stdout
    (args.output / "workspace.patch").write_bytes(patch)
    write_json(args.output / "environment.json", environment)
    result = None
    server = None
    discovery_registry = None
    cleanup = {}
    try:
        with (args.output / "redis.log").open("w") as log:
            server = subprocess.Popen([redis_binary, "--bind", "127.0.0.1", "--port", str(redis_port),
                                       "--save", "", "--appendonly", "no"], stdout=log, stderr=subprocess.STDOUT)
        r = admin_client(connection=f"redis://127.0.0.1:{redis_port}/0", socket_timeout=1)
        deadline = time.monotonic() + 10
        while True:
            try:
                if r.ping():
                    break
            except RedisError:
                if server.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("isolated Redis failed to start")
                time.sleep(0.1)
        result = launch(str(EXAMPLE / graph_name), str(resource_path), redis_port=redis_port,
                        ray_address="local", app_config_path=str(args.output / "config.yaml"))
        environment["mm_actor_count"] = len(result.get("mm_actors", []))
        if args.control_only:
            assert not result.get("mm_actors"), "control-only launched a MemoryManager"
        actors = {name: data["actors"][0] for name, data in result["roles"].items()}
        from omni_flow.control_flow import native as _cf_native
        role_endpoints: dict[str, str] = {}

        def _resolve_role_endpoint(role_name, actor):
            nonlocal discovery_registry
            if role_name in role_endpoints:
                return role_endpoints[role_name]
            status_ep = getattr(actor, "_omni_status_endpoint", None)
            if isinstance(status_ep, (tuple, list)) and len(status_ep) == 2 and status_ep[0] and status_ep[1]:
                ep = f"tcp://{status_ep[0]}:{int(status_ep[1])}"
                role_endpoints[role_name] = ep
                return ep
            if discovery_registry is None:
                discovery_registry = _cf_native().NativeServiceRegistry.connect(
                    role_name="benchmark_observer", ip="127.0.0.1", port=0, dp_size=1,
                    redis_host="127.0.0.1", redis_port=redis_port, query_interval=-1.0,
                )
            deadline = time.monotonic() + 15.0
            while True:
                addrs = discovery_registry.get_roles_addresses(role_name)
                if addrs:
                    ep = f"tcp://{next(iter(addrs.values()))}"
                    role_endpoints[role_name] = ep
                    return ep
                if time.monotonic() > deadline:
                    raise RuntimeError(f"timed out discovering RPC endpoint for role {role_name!r}")
                time.sleep(0.05)

        def _call_role_admin(role_name, actor, ray_method, rpc_path, payload, timeout_s):
            if ray is not None and hasattr(actor, ray_method):
                method = getattr(actor, ray_method)
                args_tuple = (payload["action"], payload["session"]) if rpc_path == "/_benchmark_profile_" else ()
                return ray.get(method.remote(*args_tuple), timeout=timeout_s)
            endpoint = _resolve_role_endpoint(role_name, actor)
            return _cf_native().native_rpc_call(endpoint, rpc_path, payload, int(timeout_s * 1000))

        def snapshots():
            return {name: _call_role_admin(name, actor, "benchmark_snapshot", "/_benchmark_snapshot_", {}, 15)
                    for name, actor in actors.items()}

        before = snapshots()
        environment["mapped_role_allocators"] = {}
        for name, snapshot in before.items():
            maps = Path(f"/proc/{snapshot['pid']}/maps").read_text()
            mapped = {line.split(maxsplit=5)[-1] for line in maps.splitlines()}
            if role_allocator and role_allocator["path"] not in mapped:
                raise RuntimeError(f"requested allocator was not mapped in role {name}")
            (args.output / f"{name}-allocator-maps.txt").write_text(maps)
            environment["mapped_role_allocators"][name] = {
                path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                for path in sorted(mapped) if path.startswith("/") and "libtcmalloc" in Path(path).name
            }
        if len({s["pid"] for s in before.values()}) != len(before):
            raise AssertionError(f"roles must occupy distinct processes: {before}")
        for snapshot in before.values():
            assert snapshot["native_sha256"] == environment["runtime_sha256"]["loaded_native_extension"], snapshot
            assert snapshot["transport"] == "ZmqTransport" and snapshot["registry"] == "NativeServiceRegistry", snapshot
            if args.control_only:
                assert snapshot["control_only"] and snapshot["memory_manager"] == "ControlOnlyMemory", snapshot
                assert snapshot["mm_port"] is None, snapshot
            else:
                assert snapshot["memory_manager"] == "NativeDataFlowManager" and snapshot["mm_port"], snapshot
            assert not snapshot["test_mode"] and not snapshot["timeline"] and not snapshot["request_trace"], snapshot
            assert not snapshot["probe_installed"], snapshot
            assert snapshot["max_running_requests"] > 0, snapshot
        (args.output / "services-before.json").write_text(json.dumps(before, indent=2))
        global_node = getattr(getattr(ray, "_private", None), "worker", None) if ray is not None else None
        global_node = getattr(global_node, "_global_node", None)
        environment["ray_session_dir"] = global_node.get_session_dir_path() if global_node is not None else None
        client_module = "benchmark.control_flow.benchmark"
        command = [sys.executable, "-m", client_module, "--client",
                   "--url", f"http://127.0.0.1:{http_port}", "--output", str(args.output),
                   "--requests", str(args.requests), "--warmup", str(args.warmup),
                   "--repeats", str(args.repeats), "--timeout", str(args.timeout),
                   "--stop-file", args.stop_file,
                   "--stream-items", str(args.stream_items),
                   "--stream-start", str(getattr(args, "stream_start", 0)),
                   "--client-shards", str(args.client_shards),
                   "--concurrency", *map(str, args.concurrency)]
        if args.rust_client:
            command += ["--rust-client",args.rust_client]
        if args.omni_join:
            command += ["--omni-join"]
        if args.diagnostic_timeline:
            profile_session = f"kv-diagnostic-{os.getpid()}"
            profile_start = {name: _call_role_admin(name, actor, "benchmark_profile", "/_benchmark_profile_", {"action": "start", "session": profile_session}, 40)
                             for name, actor in actors.items()}
            write_json(args.output / "profile-start.json", profile_start)
            assert all(response.get("success") for response in profile_start.values()), profile_start
        with (args.output / "client.log").open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            environment["client_pid"] = process.pid
            (args.output / "environment.json").write_text(json.dumps(environment, indent=2))
            state["phase"] = "measuring"
            write_json(args.output / "run-result.json", state)
            try:
                returncode = process.wait(timeout=args.run_timeout)
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        state.update(phase="draining", client_returncode=returncode,
                     timed_complete=returncode == 0)
        write_json(args.output / "run-result.json", state)
        deadline = time.monotonic() + 60
        while True:
            after = snapshots()
            write_json(args.output / "services-after.json", after)
            pending = any(s[k] for s in after.values() for k in (
                "contexts", "active_requests", "active_handles", "active_graph_calls", "quarantined_resources"))
            pending = pending or any(any(s["cleanup_indexes"].values()) for s in after.values())
            if not pending or time.monotonic() > deadline:
                break
            time.sleep(0.5)
        if args.diagnostic_timeline:
            profile_stop = {name: _call_role_admin(name, actor, "benchmark_profile", "/_benchmark_profile_", {"action": "stop", "session": profile_session}, 40)
                            for name, actor in actors.items()}
            write_json(args.output / "profile-stop.json", profile_stop)
            assert all(response.get("success") for response in profile_stop.values()), profile_stop
            restored = snapshots()
            write_json(args.output / "profile-restored.json", restored)
            assert all(not s["timeline"] and not s["request_trace"] for s in restored.values()), restored
        if args.kv_model:
            snapshot = next(s for s in after.values() if "kv_workload" in s)
            assert snapshot["kv_workload"]["held"] == 0, snapshot["kv_workload"]
            rows = snapshot["kv_workload"]["rows"]
            expected_requests = 0 if args.kv_skip_prepare else args.requests + max(args.concurrency[0], args.warmup)
            assert len(rows) == expected_requests, (len(rows), expected_requests)
            assert all(row["hit_tokens"] == args.kv_hit_tokens for row in rows), rows
            for key in ("global_held_references", "global_private_reserved_pages"):
                assert snapshot["kv_health"][key] == 0, snapshot["kv_health"]
        state["drain_complete"] = not pending
        if returncode or pending:
            raise RuntimeError(f"client exit={returncode}, pending={pending}; see client.log/services-after.json")
        print((args.output / "summary.json").read_text(), flush=True)
    finally:
        primary_error = sys.exc_info()[0] is not None
        cleanup_errors = []
        state["phase"] = "cleaning"
        write_json(args.output / "run-result.json", state)
        if result:
            for name, data in result["roles"].items():
                try:
                    actor = data["actors"][0]
                    if ray is not None and hasattr(actor, "stop_async"):
                        ray.get(actor.stop_async.remote(), timeout=30)
                    elif hasattr(actor, "stop"):
                        actor.stop(timeout=30)
                    elif hasattr(actor, "shutdown"):
                        actor.shutdown()
                    cleanup[name] = "stopped"
                except Exception as exc:
                    cleanup[name] = str(exc)
                    cleanup_errors.append(f"{name}: {exc}")
            try:
                shutdown_launch_result(result)
            except Exception as exc:
                cleanup_errors.append(f"launcher: {exc}")
        if discovery_registry is not None:
            try:
                discovery_registry.stop()
            except Exception:
                pass
        if ray is not None and ray.is_initialized():
            try:
                ray.shutdown()
            except Exception as exc:
                cleanup_errors.append(f"ray: {exc}")
        if server:
            try:
                server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
                cleanup["redis_exit"] = server.returncode
                if server.returncode:
                    cleanup_errors.append(f"redis: exit {server.returncode}")
            except Exception as exc:
                cleanup_errors.append(f"redis: {exc}")
        state["cleanup_complete"] = not cleanup_errors
        state["cleanup_errors"] = cleanup_errors
        if cleanup_errors:
            cleanup["errors"] = cleanup_errors
        write_json(args.output / "cleanup.json", cleanup)
        if cleanup_errors and not primary_error:
            raise RuntimeError("benchmark cleanup failed: " + "; ".join(cleanup_errors))


def service_command(args, output, levels, repeats=1):
    command = [sys.executable, "-m", "benchmark.control_flow.benchmark",
               "--service-run", "--reuse-services", "--repeats", str(repeats),
               "--output", str(output), "--requests", str(args.requests),
               "--warmup", str(args.warmup), "--timeout", str(args.timeout),
               "--run-timeout", str(args.run_timeout), "--stop-file", args.stop_file,
               "--concurrency", *map(str, levels)]
    if getattr(args, "activation_hop", False):
        command += ["--activation-hop"]
    if getattr(args, "client_shards", 1) > 1:
        command += ["--client-shards", str(args.client_shards)]
    if getattr(args, "plain_output", False):
        command.append("--plain-output")
    if getattr(args, "python_http", False):
        command.append("--python-http")
    if getattr(args, "generation_probe", False):
        command.append("--generation-probe")
    if getattr(args, "diagnostic_timeline", False):
        command.append("--diagnostic-timeline")
    if getattr(args, "stream_items", 0):
        command += ["--stream-items", str(args.stream_items), "--stream-start", str(getattr(args, "stream_start", 0))]
    if getattr(args, "decode_delay_ms", 0):
        command += ["--decode-delay-ms", str(args.decode_delay_ms)]
    if getattr(args, "kv_publish", False):
        command.append("--kv-publish")
    if getattr(args, "kv_skip_prepare", False):
        command.append("--kv-skip-prepare")
    if getattr(args, "kv_mask_input", False):
        command.append("--kv-mask-input")
    if getattr(args, "kv_model", False):
        for option in ("model", "tokens", "hit_tokens", "page_size", "slots", "device"):
            command += ["--kv-" + option.replace("_", "-"), str(getattr(args, "kv_" + option))]
    if args.control_only:
        command.append("--control-only")
    for name in ("fixed_parser", "omni_join", "rust_interfaces", "local_generate", "http_only"):
        if getattr(args, name, False):
            command.append("--" + name.replace("_", "-"))
    if getattr(args, "omni_join", False):
        command += ["--omni-images", str(args.omni_images)]
    if getattr(args, "rust_client", ""):
        command += ["--rust-client", args.rust_client]
    if getattr(args, "role_allocator_library", ""):
        command += ["--role-allocator-library", args.role_allocator_library]
    return command


def service_identity(output):
    """Compare repeated launches after removing their isolated group suffix."""
    import yaml

    resource = yaml.safe_load((output / "resource.yaml").read_text())
    for group in resource["resources"]["resource_groups"]:
        group["name"] = group["name"].rsplit("_", 1)[0]
    environment = json.loads((output / "environment.json").read_text())
    return {
        "resource": resource,
        "config": yaml.safe_load((output / "config.yaml").read_text()),
        "cpu_affinity": environment["cpu_affinity"],
        "source_sha256": environment["source_sha256"],
        "runtime_sha256": environment["runtime_sha256"],
        "role_allocator": environment.get("role_allocator"),
        "client_timing_identity": environment.get("client_timing_identity"),
        "rust_client_sha256": environment.get("rust_client_sha256"),
        "mapped_role_allocators": environment.get("mapped_role_allocators", {}),
    }


def independent_runs(args, stop):
    """Repeat entire service startup, preserving normal replay-retention limits."""
    args.output.mkdir(parents=True, exist_ok=False)
    batches = []
    samples = {c: {k: [] for k in ("value", "finish", "eof", "tpot", "stream", "tail")} for c in args.concurrency}
    state = {"success": False, "planned_runs": args.repeats, "completed_runs": 0,
             "stop_requested": False, "error": None}
    expected_identity = None
    try:
        for repeat in range(args.repeats):
            if stop.requested:
                break
            output = args.output / f"startup-{repeat}"
            levels = args.concurrency if repeat % 2 == 0 else args.concurrency[::-1]
            returncode = run_logged(service_command(args, output, levels),
                                    args.output / f"startup-{repeat}.log", stop=stop)
            artifacts = load_completed_run(output)
            if returncode:
                raise IncompleteRunError(output, reason=f"service process exit {returncode}")
            identity = service_identity(output)
            if expected_identity is None:
                expected_identity = identity
                write_json(args.output / "service-identity.json", identity)
            elif identity != expected_identity:
                raise IncompleteRunError(
                    output, reason="implementation or resource identity changed between service startups")
            for batch in artifacts["batches"]:
                batches.append({**batch, "startup": repeat})
            for row in artifacts["rows"]:
                if row["warmup"]:
                    continue
                for metric, values in samples[row["concurrency"]].items():
                    values.append(row[metric + "_ms"])
            state["completed_runs"] += 1
            write_json(args.output / "batches.json", batches)
            print(f"Completed startup {repeat + 1}/{args.repeats}: {output}", flush=True)
    except BaseException as exc:
        state["error"] = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, IncompleteRunError):
            state["incomplete_run"] = exc.details
        raise
    else:
        state["success"] = True
    finally:
        state["stop_requested"] = stop.requested
        write_json(args.output / "summary.json", merge_runs(args.concurrency, batches, samples))
        write_json(args.output / "sweep-result.json", state)
    print((args.output / "summary.json").read_text(), flush=True)


def merge_runs(levels, batches, samples):
    merged = []
    for c in levels:
        selected = [b for b in batches if b["concurrency"] == c]
        if not selected:
            continue
        count = sum(b["requests"] for b in selected)
        merged.append({"concurrency": c, "requests": count, "errors": 0,
                       "throughput_rps": count / sum(b["elapsed_s"] for b in selected),
                       **{k: summary(v) for k, v in samples[c].items()}})
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rust-interfaces", action="store_true", help="Synthetic native business interfaces; needs python,benchmark build")
    parser.add_argument("--rust-client", default="", help="Path to the shared Rust benchmark client (also accepts the framework CLI alias)")
    parser.add_argument("--role-allocator-library", default="",
                        help="Diagnostic: LD_PRELOAD this allocator in role actors only; record its hash and mappings")
    parser.add_argument("--diagnostic-timeline", action="store_true", help="Diagnostic only: capture native role timelines and request traces; not performance acceptance")
    parser.add_argument("--kv-mask-input", action="store_true", help="Diagnostic mask: reduce transported input IDs to 128; requires kv-skip-prepare, retains original registered KV pools and prefix")
    parser.add_argument("--kv-skip-prepare", action="store_true", help="Diagnostic mask: keep KV registration, input transport and MM request lifecycle, skip KV match/allocation")
    parser.add_argument("--kv-model", default="", help="MLA checkpoint directory; real KV pools, masked compute")
    parser.add_argument("--kv-publish", action="store_true", help="Exercise async KV page publication and terminal receipt verification for newly written private KV pages")
    parser.add_argument("--kv-tokens", type=int, default=65536)
    parser.add_argument("--kv-hit-tokens", type=int, default=61440)
    parser.add_argument("--kv-page-size", type=int, default=64)
    parser.add_argument("--kv-slots", type=int, default=10000)
    parser.add_argument("--kv-device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--fixed-parser", action="store_true", help="Include Entry parser returning fixed fields")
    parser.add_argument("--omni-join", action="store_true",
                        help="Qwen3-Omni-shaped Entry -> VisionEncoder (KeyedLB + DynamicBatching) -> Thinker (inputs_or + activate_by_count + passthrough) -> Entry")
    parser.add_argument("--omni-images", type=int, default=4,
                        help="Number of image frames emitted per request in --omni-join mode")
    parser.add_argument("--local-generate", action="store_true", help="Diagnostic: generate in Entry instead of remote worker")
    parser.add_argument("--http-only", action="store_true", help="Diagnostic: native HTTP output only, bypass graph execution")
    parser.add_argument("--activation-hop", action="store_true")
    parser.add_argument("--client-shards", type=int, default=1)
    parser.add_argument("--client", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--service-run", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--control-only", action="store_true",
                        help="Real Rust Roles and native IPC/TCP with inline scalars; no MM process/client or data resource operations")
    parser.add_argument("--reuse-services", action="store_true",
                        help="Keep services across repeats (long runs can exhaust default replay retention)")
    parser.add_argument("--url", default="http://127.0.0.1:8181")
    parser.add_argument("--output", type=Path, default=Path("artifacts/minimal-role-service") / datetime.now().strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 8, 16, 32, 64])
    parser.add_argument("--plain-output", action="store_true",
                        help="Yield inline JSON scalars without MM output wrappers; retain real MM lifecycle")
    parser.add_argument("--python-http", action="store_true",
                        help="Diagnostic ablation: use Python HTTP adapter instead of native graph owner")
    parser.add_argument("--generation-probe", action="store_true",
                        help="Time generator input, wrapping and yield/resume in a separate diagnostic run")
    parser.add_argument("--stream-start", type=int, default=0, help="First integer emitted by the streaming interface")
    parser.add_argument("--decode-delay-ms", type=int, default=0,
                        help="Synthetic Rust decode wait before every token, including the first; 0..60000ms")
    parser.add_argument("--stream-items", type=int, default=0,
                        help="Use async model-free generate with this many scalar yields")
    parser.add_argument("--requests", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--stop-file", type=Path,
                        help="Create this file to stop after the current run and cleanup (default: OUTPUT.stop)")
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--run-timeout", type=float, default=1800)
    args = parser.parse_args()
    if not 0 <= args.decode_delay_ms <= 60000 or (args.decode_delay_ms and not args.rust_interfaces):
        parser.error("decode-delay-ms requires Rust interfaces and an integer in 0..60000")
    if args.kv_mask_input and not args.kv_skip_prepare:
        parser.error("kv-mask-input requires kv-skip-prepare")
    if args.kv_skip_prepare and not args.kv_model:
        parser.error("kv-skip-prepare requires kv-model")
    if args.kv_model:
        args.kv_model = str(Path(args.kv_model).resolve(strict=True))
        if args.control_only or not args.rust_interfaces or args.local_generate or args.http_only:
            parser.error("KV mode requires remote Rust interfaces and the real MM")
        if not (0 <= args.kv_hit_tokens < args.kv_tokens <= 131072 and args.kv_page_size > 0
                and args.kv_hit_tokens % args.kv_page_size == 0):
            parser.error("invalid KV token/hit/page geometry")
    if args.rust_interfaces and (args.activation_hop or args.plain_output or args.generation_probe):
        parser.error("Rust interfaces cannot use Python generator or activation-hop modes")
    if args.rust_interfaces and (not args.fixed_parser or not (args.control_only or args.kv_model) or args.python_http):
        parser.error("rust-interfaces requires fixed-parser, control-only and native HTTP")
    if args.fixed_parser and (not args.rust_interfaces or not 1 <= args.stream_items <= 4096):
        parser.error("fixed-parser requires rust-interfaces and stream-items in 1..4096")
    if (args.local_generate or args.http_only) and not args.rust_interfaces:
        parser.error("local-generate/http-only require rust-interfaces")
    if args.local_generate and args.http_only:
        parser.error("select one diagnostic ablation per run")
    if args.rust_client:
        args.rust_client = str(Path(args.rust_client).resolve(strict=True))
    if args.stream_start < 0 or args.stream_start + args.stream_items >= 2**64:
        parser.error("stream range must fit u64")
    args.output = args.output.resolve()
    args.stop_file = str((args.stop_file or args.output.with_name(
        args.output.name + ".stop"
    )).resolve())
    if args.client_shards < 1 or any(value % args.client_shards for value in [*args.concurrency, args.requests, args.warmup]):
        parser.error("concurrency, requests and warmup must be divisible by positive client-shards")
    if args.activation_hop and not args.stream_items:
        parser.error("activation-hop requires stream-items")
    if args.control_only and args.generation_probe:
        parser.error("generation-probe measures the real MM boundary; use it without control-only")
    if args.plain_output and args.generation_probe:
        parser.error("plain-output and generation-probe are separate ablations")
    if args.stream_items < 0:
        parser.error("stream-items must be nonnegative")
    if min(args.concurrency) < 1 or args.requests < max(args.concurrency) or args.warmup < 0 or args.repeats < 1 or min(args.timeout, args.run_timeout) <= 0:
        parser.error("require concurrency >= 1, requests >= max concurrency, positive repeats/timeouts, warmup >= 0")
    if args.client:
        client(args)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with StopAfterCurrentRun(args.stop_file) as stop:
            try:
                if args.service_run:
                    run(args)
                elif args.reuse_services:
                    if args.output.exists():
                        parser.error(f"output directory already exists: {args.output}")
                    returncode = run_logged(
                        service_command(args, args.output, args.concurrency, args.repeats),
                        args.output.with_name(args.output.name + ".driver.log"), stop=stop)
                    artifacts = load_completed_run(args.output)
                    if returncode:
                        raise IncompleteRunError(args.output, reason=f"service process exit {returncode}")
                    print(json.dumps(artifacts["summary"], indent=2), flush=True)
                else:
                    independent_runs(args, stop)
            except IncompleteRunError as exc:
                parser.exit(1, str(exc) + "\n")


if __name__ == "__main__":
    main()
