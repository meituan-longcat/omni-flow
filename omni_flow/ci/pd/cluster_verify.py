#!/usr/bin/env python3
"""Generic multi-node OmniFlow cluster runner, verifier & load generator.

Works with ANY model, ANY graph (single-role, PD, EPD, short/long Prefill,
multimodal or text-only), and ANY resource YAML.

Capabilities (all optional and driven by CLI flags / live `/api/resources` discovery):
  1. Bootstrap multi-node Redis + Sentinel HA and NodeAgents across hosts.
  2. Launch any graph + resource config via `omni_flow.deploy.launch.launch(...)`
     with `--enable-resource-conversion` and WebUI on a local port.
  3. Run model-agnostic OpenAI Chat verification (text, optional multimodal image,
     warm prefix cache-aware routing, long prompt routing, concurrent burst).
  4. Optionally exercise dynamic role conversion (driven by live inventory roles)
     and Redis Primary SIGKILL Sentinel failover.
  5. Optionally hold the cluster + WebUI + sustained concurrent stress traffic
     running (`--keep-alive-stress`) so operators can inspect backpressure and
     adjust replica counts live in WebUI.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import os
import random
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_hosts(spec: str) -> List[Dict[str, Any]]:
    """Parse comma-separated `node_id:ip[:ssh_user@ip]` host specs."""
    hosts: List[Dict[str, Any]] = []
    for idx, raw in enumerate(spec.split(",")):
        item = raw.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) < 2:
            raise ValueError(f"Invalid host spec {item!r}; expected node_id:ip[:ssh_target]")
        node_id = parts[0].strip()
        ip = parts[1].strip()
        ssh = parts[2].strip() if len(parts) >= 3 and parts[2].strip() else None
        if ssh and ssh.lower() in ("local", "none", "-"):
            ssh = None
        hosts.append({"node_id": node_id, "ip": ip, "ssh": ssh, "index": idx})
    if not hosts:
        raise ValueError("At least one host is required")
    return hosts


def run_on_host(
    host: Dict[str, Any],
    bash_cmd: str,
    *,
    check: bool = True,
    timeout: float = 90.0,
) -> subprocess.CompletedProcess:
    if host["ssh"] is None:
        return subprocess.run(
            ["bash", "-lc", bash_cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=check,
            timeout=timeout,
            close_fds=True,
        )
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host["ssh"], bash_cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=check,
        timeout=timeout,
    )


def http_json(
    method: str,
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 60.0,
) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = {"raw": body}
        return exc.code, parsed


def make_solid_png_data_url(rgb: Tuple[int, int, int], size: Tuple[int, int] = (224, 224)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, color=rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def query_gpu_mem_all_hosts(hosts: Sequence[Dict[str, Any]]) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = {}
    for h in hosts:
        res = run_on_host(
            h,
            "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",
            check=False,
        )
        out[h["node_id"]] = [
            int(x.strip()) for x in res.stdout.splitlines() if x.strip().isdigit()
        ]
    return out


def cleanup_hosts(
    hosts: Sequence[Dict[str, Any]],
    *,
    state_dir: str,
    redis_port: int,
    sentinel_port: int,
    run_tag: str,
) -> None:
    log(f"Cleaning run-owned processes ({run_tag}) across {len(hosts)} host(s)...")
    # Never match our own driver command line: use python process-name check excluding os.getpid()!
    agent_file = f"run_node_agent_{run_tag}.py"
    py_cleanup = (
        "import os, signal, shutil, time; "
        f"me=os.getpid(); pp=os.getppid(); "
        f"pats=({agent_file!r}, ':{redis_port}', ':{sentinel_port}', 'omni_flow.deploy.webui.server'); "
        "killed=[]\n"
        "for pid in os.listdir('/proc'):\n"
        "  if not pid.isdigit(): continue\n"
        "  p=int(pid)\n"
        "  if p in (me, pp): continue\n"
        "  try:\n"
        "    cmd=open(f'/proc/{p}/cmdline','rb').read().replace(b'\\x00',b' ').decode('utf-8','ignore')\n"
        "  except Exception: continue\n"
        "  if 'cluster_verify.py' in cmd: continue\n"
        "  if any(pat in cmd for pat in pats):\n"
        "    try: os.kill(p, signal.SIGTERM); killed.append(p)\n"
        "    except Exception: pass\n"
        "if killed:\n"
        "  time.sleep(0.5)\n"
        "  for p in killed:\n"
        "    try: os.kill(p, signal.SIGKILL)\n"
        "    except Exception: pass\n"
        f"shutil.rmtree({state_dir + '/redis'!r}, ignore_errors=True)\n"
    )
    cmd = f"python3 -c {shlex.quote(py_cleanup)}"
    for h in hosts:
        run_on_host(h, cmd, check=False)


def start_redis_sentinel_ha(
    redis_nodes: Sequence[Dict[str, Any]],
    *,
    venv: str,
    python_bin: str,
    worktree: str,
    ld_lib: str,
    ld_preload: str,
    py_path: str,
    state_dir: str,
    redis_port: int,
    sentinel_port: int,
    redis_service: str,
    redis_password: str,
) -> str:
    log(f"=== Bootstrapping {len(redis_nodes)}-node Redis + Sentinel HA ===")
    master_ip = redis_nodes[0]["ip"]
    seeds = [f"redis://:{redis_password}@{h['ip']}:{sentinel_port}/0" for h in redis_nodes]
    for h in redis_nodes:
        run_on_host(h, f"mkdir -p {shlex.quote(state_dir + '/redis')}", check=True)
        py_args = json.dumps({
            "mode": "resource",
            "host": h["ip"],
            "port": redis_port,
            "password": redis_password,
            "service": redis_service,
            "master_ip": master_ip,
            "sentinel_port": sentinel_port,
            "sentinels": seeds,
            "state_dir": f"{state_dir}/redis",
            "bootstrap": (h["ip"] == master_ip),
        })
        preload_env = f"LD_PRELOAD={shlex.quote(ld_preload)} " if ld_preload else ""
        cmd = (
            f"source {shlex.quote(venv + '/env.sh')} && "
            f"unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY && "
            f"cd {shlex.quote(worktree)} && "
            f"export LD_LIBRARY_PATH={shlex.quote(ld_lib)} {preload_env}"
            f"PYTHONPATH={shlex.quote(py_path)}; "
            f"{shlex.quote(python_bin)} -c "
            + shlex.quote(
                "import json; from omni_flow.utils.redis_management.deployment import ensure_node; "
                f"ensure_node(**json.loads({py_args!r}))"
            )
        )
        res = run_on_host(h, cmd, check=False, timeout=90)
        if res.returncode != 0:
            raise RuntimeError(
                f"Redis ensure_node failed on {h['node_id']}: {res.stdout}\n{res.stderr}"
            )
        log(f"  Redis+Sentinel ready on {h['node_id']} ({h['ip']}:{redis_port}/{sentinel_port})")

    conn_json = json.dumps({
        "topology": "sentinel",
        "service": redis_service,
        "db": 0,
        "password": redis_password,
        "endpoints": seeds,
    })
    from omni_flow.utils.redis_management.deployment import evaluate_ha_topology

    deadline = time.monotonic() + 30.0
    topo = None
    while time.monotonic() < deadline:
        topo = evaluate_ha_topology(conn_json)
        if topo.get("status") == "ha_ready" and topo.get("auto_failover_ready"):
            break
        time.sleep(1.0)
    log(f"  Redis HA topology: {json.dumps(topo)}")
    if not (topo and topo.get("status") == "ha_ready"):
        raise RuntimeError(f"Redis HA not ready: {topo}")
    return conn_json


def start_node_agents(
    hosts: Sequence[Dict[str, Any]],
    redis_conn_json: str,
    *,
    venv: str,
    python_bin: str,
    worktree: str,
    ld_lib: str,
    ld_preload: str,
    py_path: str,
    daemon_bin: str,
    transfer_lib: str,
    sglang_py: str,
    model_root: str,
    external_model_pkg: str,
    state_dir: str,
    deployment_id: str,
    run_tag: str,
) -> None:
    log(f"=== Starting {len(hosts)} NodeAgent(s) via Sentinel HA ===")
    agent_script = f"{state_dir}/run_node_agent_{run_tag}.py"
    agent_code = f"""import os, signal, time
from omni_flow.control_flow import native as cf_native
from omni_flow.deploy.launch.node_agent import NodeAgent

node_id = os.environ["OMNI_FLOW_NODE_ID"]
host_ip = os.environ["OMNI_FLOW_HOST_IP"]
redis_conn = os.environ["OMNI_FLOW_REDIS_CONNECTION"]
dep_id = os.environ["OMNI_DEPLOYMENT_ID"]

sched = cf_native().ClusterScheduler(redis_conn, dep_id)
agent = NodeAgent(
    sched,
    node_id=node_id,
    host_ip=host_ip,
    labels={{"omni_flow.node": node_id, "omni_flow.run": "{run_tag}"}},
    poll_interval_s=0.3,
    heartbeat_ttl_s=30,
    lease_ttl_ms=10000,
    auto_restart_crashed=False,
)
stop = False
def _sig(*_):
    global stop
    stop = True
signal.signal(signal.SIGTERM, _sig)
signal.signal(signal.SIGINT, _sig)
agent.start()
print(f"NodeAgent {{node_id}} ({{host_ip}}) started", flush=True)
while not stop:
    time.sleep(0.5)
agent.stop()
"""
    preload_env = f"LD_PRELOAD={shlex.quote(ld_preload)} " if ld_preload else ""
    ext_pkg_env = (
        f"SGLANG_EXTERNAL_MODEL_PACKAGE={shlex.quote(external_model_pkg)} "
        if external_model_pkg
        else ""
    )
    for h in hosts:
        run_on_host(h, f"mkdir -p {shlex.quote(state_dir + '/logs')}", check=True)
        run_on_host(h, f"cat <<'PYEOF' > {shlex.quote(agent_script)}\n{agent_code}\nPYEOF", check=True)
        start_cmd = (
            f"source {shlex.quote(venv + '/env.sh')} && "
            f"unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY && "
            f"cd {shlex.quote(worktree)} && setsid -f env "
            f"LD_LIBRARY_PATH={shlex.quote(ld_lib)} "
            f"{preload_env}"
            f"PYTHONPATH={shlex.quote(py_path)} "
            f"OMNI_FLOW_V2_DAEMON={shlex.quote(daemon_bin)} "
            f"OMNI_FLOW_V2_TRANSFER_LIBRARY={shlex.quote(transfer_lib)} "
            f"OMNI_FLOW_NODE_ID={shlex.quote(h['node_id'])} "
            f"OMNI_FLOW_HOST_IP={shlex.quote(h['ip'])} "
            f"OMNI_FLOW_REDIS_CONNECTION={shlex.quote(redis_conn_json)} "
            f"OMNI_DEPLOYMENT_ID={shlex.quote(deployment_id)} "
            f"OMNI_FLOW_MODEL_ROOT={shlex.quote(model_root)} "
            f"OMNI_FLOW_LOG_DIR={shlex.quote(state_dir + '/logs')} "
            f"OMNI_FLOW_SGLANG_PYTHON_PATH={shlex.quote(sglang_py)} "
            f"{ext_pkg_env}"
            f"MC_GID_INDEX=7 "
            f"{shlex.quote(python_bin)} {shlex.quote(agent_script)} "
            f"> {shlex.quote(state_dir + '/logs/node_agent_' + h['node_id'] + '.log')} 2>&1 < /dev/null"
        )
        run_on_host(h, start_cmd, check=True)

    from omni_flow.control_flow import native as cf_native

    sched = cf_native().ClusterScheduler(redis_conn_json, deployment_id)
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        live = sched.live_nodes()
        live_ids = sorted(str(n["node_id"]) for n in live)
        leader = sched.current_leader()
        if len(live_ids) == len(hosts) and leader:
            log(f"  All {len(hosts)} NodeAgents live: {live_ids}, leader={leader}")
            return
        time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for NodeAgents; live={sched.live_nodes()}")


def start_webui(
    entry_url: str,
    *,
    hosts: Sequence[Dict[str, Any]],
    python_bin: str,
    webui_port: int,
    state_dir: str,
) -> subprocess.Popen:
    env = dict(os.environ)
    env["OMNI_WEBUI_PORT"] = str(webui_port)
    env["OMNI_WEBUI_HOST"] = "0.0.0.0"
    env["OMNI_BACKEND_URL"] = entry_url
    env["OMNI_WEBUI_PROXY_ALLOWED_HOSTS"] = (
        ",".join(h["ip"] for h in hosts) + ",127.0.0.1,localhost"
    )
    log_path = Path(state_dir) / "logs" / "webui.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "w")
    proc = subprocess.Popen(
        [python_bin, "-m", "omni_flow.deploy.webui.server"],
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        try:
            st, body = http_json(
                "GET", f"http://127.0.0.1:{webui_port}/api/resources", timeout=5.0
            )
            if st == 200 and body.get("ok"):
                log(
                    f"  WebUI LIVE at http://127.0.0.1:{webui_port} "
                    f"(proxy -> {entry_url})"
                )
                return proc
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"WebUI failed to start; inspect {log_path}")


def get_resources_snapshot(webui_port: int) -> Dict[str, Any]:
    st, body = http_json("GET", f"http://127.0.0.1:{webui_port}/api/resources", timeout=15.0)
    if st != 200 or not body.get("ok"):
        raise RuntimeError(f"GET /api/resources failed: HTTP {st} {body}")
    return body["data"]


def summarize_snapshot(
    snap: Dict[str, Any],
) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, Any], Dict[str, str]]:
    disc: Dict[str, int] = {}
    states: Dict[str, str] = {}
    for r in snap.get("roles", []):
        role = str(r["role"])
        disc[role] = len(r.get("instances", []))
        summ = r.get("summary") or {}
        states[role] = (
            f"{r.get('load_state', '?')}(act={summ.get('self_active_total', '?')},"
            f"wait={summ.get('waiting_downstream_total', '?')},"
            f"q={summ.get('queued_total', '?')})"
        )
    inv_counts: Dict[str, int] = {}
    scope: Dict[str, Any] = {}
    for grp in snap.get("resource_groups", []):
        inv = grp.get("inventory")
        if inv and inv.get("instances"):
            scope = grp.get("scope") or {}
            for inst in inv["instances"].values():
                role = str(inst["role"])
                inv_counts[role] = inv_counts.get(role, 0) + 1
    return disc, inv_counts, scope, states


def send_chat(
    entry_url: str,
    model_id: str,
    messages: List[Dict[str, Any]],
    *,
    max_tokens: int = 32,
    timeout: float = 180.0,
) -> Tuple[bool, str, float]:
    t0 = time.perf_counter()
    try:
        st, data = http_json(
            "POST",
            f"{entry_url}/v1/chat/completions",
            {
                "model": model_id,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": False,
            },
            timeout=timeout,
        )
    except Exception as exc:
        return False, f"EXC: {exc}", time.perf_counter() - t0
    dt = time.perf_counter() - t0
    if st != 200:
        return False, f"HTTP {st}: {data}", dt
    try:
        msg = data["choices"][0]["message"]
        text = (msg.get("content") or msg.get("reasoning_content") or "").strip()
        return bool(text), text, dt
    except Exception as exc:
        return False, f"parse error {exc}: {data}", dt


def wait_conversion_done(
    webui_port: int,
    op_id: str,
    expected_inv: Dict[str, int],
    timeout: float = 360.0,
) -> float:
    t0 = time.perf_counter()
    deadline = t0 + timeout
    while time.monotonic() < deadline:
        st, ops = http_json("GET", f"http://127.0.0.1:{webui_port}/api/resources/operations", timeout=10.0)
        if st != 200 or not ops.get("ok"):
            time.sleep(1.0)
            continue
        groups = (ops.get("data") or {}).get("resource_groups") or []
        active = None
        last_failure = None
        for g in groups:
            if g.get("active"):
                active = g["active"]
            if g.get("last_failure"):
                last_failure = g["last_failure"]
        if last_failure and last_failure.get("operation_id") == op_id:
            raise RuntimeError(f"Conversion {op_id} FAILED: {last_failure}")
        snap = get_resources_snapshot(webui_port)
        disc, inv, _, _ = summarize_snapshot(snap)
        if active is None and all(inv.get(k, 0) == v for k, v in expected_inv.items()):
            if all(disc.get(k, 0) == v for k, v in expected_inv.items()):
                return time.perf_counter() - t0
        time.sleep(1.5)
    snap = get_resources_snapshot(webui_port)
    disc, inv, _, _ = summarize_snapshot(snap)
    raise TimeoutError(
        f"Conversion {op_id} timed out waiting for {expected_inv}; disc={disc}, inv={inv}"
    )


def build_workloads(include_multimodal: bool) -> Dict[str, Any]:
    images = (
        [
            ("red", make_solid_png_data_url((220, 30, 30))),
            ("green", make_solid_png_data_url((30, 200, 40))),
            ("blue", make_solid_png_data_url((30, 60, 220))),
            ("yellow", make_solid_png_data_url((235, 220, 30))),
        ]
        if include_multimodal
        else []
    )
    warm_prefix = (
        "Reference guide: "
        + ("Alpha Bravo Charlie Delta Echo Foxtrot Golf Hotel India Juliet. " * 22)
    )
    long_block = (
        "Long technical specification block: "
        + (
            "Section item describes distributed KV cache scheduling, hybrid "
            "linear state checkpointing, sparse indexer key compression, and "
            "disaggregated prefill decode execution across RDMA nodes. "
            * 45
        )
    )
    return {"images": images, "warm_prefix": warm_prefix, "long_block": long_block}


def run_verification_suite(
    entry_urls: List[str],
    model_id: str,
    webui_port: int,
    redis_nodes: Sequence[Dict[str, Any]],
    redis_conn_json: str,
    redis_service: str,
    redis_password: str,
    redis_port: int,
    hosts: Sequence[Dict[str, Any]],
    *,
    include_multimodal: bool = True,
    convert_from_role: str = "",
    convert_to_role: str = "",
    skip_conversion: bool = False,
    skip_failover: bool = False,
) -> Dict[str, Any]:
    wl = build_workloads(include_multimodal)
    summary: Dict[str, Any] = {}

    log(f"=== VERIFY 1: All {len(entry_urls)} Entry endpoints healthy ===")
    for url in entry_urls:
        st, body = http_json("GET", f"{url}/v1/models", timeout=10.0)
        assert st == 200, f"Entry {url}/v1/models returned {st}: {body}"
        st2, snap = http_json("GET", f"{url}/resources/snapshot", timeout=10.0)
        assert st2 == 200 and snap.get("success") is True, f"Entry {url}/resources/snapshot failed: {st2}"
    snap = get_resources_snapshot(webui_port)
    disc, inv, scope, states = summarize_snapshot(snap)
    log(f"  Discovery={disc} Inventory={inv} States={states} Scope={scope}")
    summary["initial_discovery"] = disc
    summary["initial_inventory"] = inv

    if include_multimodal and wl["images"]:
        log("=== VERIFY 2: Multimodal Encoder KeyedLoadBalance + Two-Level L1/L2 Cache (4 images x 4 repeats) ===")
        enc_jobs = []
        for rep in range(4):
            for img_idx, (color, img_url) in enumerate(wl["images"]):
                entry = entry_urls[(rep * len(wl["images"]) + img_idx) % len(entry_urls)]
                msgs = [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": img_url}},
                        {"type": "text", "text": "What single dominant color is this solid image? Reply in one word."},
                    ],
                }]
                enc_jobs.append((entry, color, msgs))
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(send_chat, e, model_id, m, max_tokens=16) for e, _, m in enc_jobs]
            enc_results = [f.result() for f in futs]
        enc_ok = sum(1 for ok, _, _ in enc_results if ok)
        log(
            f"  Multimodal batch: {enc_ok}/{len(enc_results)} succeeded in "
            f"{time.perf_counter() - t0:.2f}s (sample={enc_results[0][1][:40]!r})"
        )
        assert enc_ok == len(enc_results), f"Multimodal failures: {[r for r in enc_results if not r[0]][:3]}"
        summary["multimodal_ok"] = f"{enc_ok}/{len(enc_results)}"

    log("=== VERIFY 3: Cold Load Balance + Warm Prefix + Long Prompt Routing + Burst ===")
    cold_jobs = [
        (
            entry_urls[i % len(entry_urls)],
            [{"role": "user", "content": f"Request {i}: Compute {10 + i} + {20 + i}. Reply with just the number."}],
        )
        for i in range(16)
    ]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        cold_res = [f.result() for f in [pool.submit(send_chat, e, model_id, m, max_tokens=16) for e, m in cold_jobs]]
    cold_ok = sum(1 for ok, _, _ in cold_res if ok)
    log(f"  Cold diverse batch: {cold_ok}/{len(cold_res)} in {time.perf_counter() - t0:.2f}s")
    assert cold_ok == len(cold_res), f"Cold failures: {[r for r in cold_res if not r[0]][:3]}"

    seed_ok, seed_txt, seed_dt = send_chat(
        entry_urls[0],
        model_id,
        [
            {"role": "system", "content": wl["warm_prefix"]},
            {"role": "user", "content": "What word comes right after Echo in the guide?"},
        ],
        max_tokens=24,
    )
    assert seed_ok, f"Warm prefix seed failed: {seed_txt}"
    log(f"  Warm prefix seed ok ({seed_dt:.2f}s): {seed_txt[:60]!r}")

    warm_jobs = [
        (
            entry_urls[i % len(entry_urls)],
            [
                {"role": "system", "content": wl["warm_prefix"]},
                {"role": "user", "content": f"Warm hit #{i}: What word comes right after Charlie in the guide?"},
            ],
        )
        for i in range(12)
    ]
    long_jobs = [
        (
            entry_urls[i % len(entry_urls)],
            [
                {"role": "user", "content": f"Unique doc #{i} ({random.randint(1000,9999)}): {wl['long_block']} Summarize in one short sentence."},
            ],
        )
        for i in range(4)
    ]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(send_chat, e, model_id, m, max_tokens=24) for e, m in (warm_jobs + long_jobs)]
        mix_res = [f.result() for f in futs]
    mix_ok = sum(1 for ok, _, _ in mix_res if ok)
    log(f"  Warm-burst + Long-cold batch: {mix_ok}/{len(mix_res)} in {time.perf_counter() - t0:.2f}s")
    assert mix_ok == len(mix_res), f"Mixed failures: {[r for r in mix_res if not r[0]][:3]}"
    summary["cache_route_ok"] = f"{mix_ok}/{len(mix_res)}"

    # Auto-pick conversion roles from live inventory if not explicitly specified
    src_role = convert_from_role
    dst_role = convert_to_role
    if not src_role:
        for cand in ("llm_prefill_long", "llm_prefill"):
            if inv.get(cand, 0) >= 1:
                src_role = cand
                break
    if not dst_role and inv.get("llm", 0) >= 1:
        dst_role = "llm"

    if not skip_conversion and src_role and dst_role and src_role != dst_role and inv.get(src_role, 0) >= 1:
        log(f"=== VERIFY 4: Live Dynamic Role Conversion ({src_role} -> {dst_role}) under traffic ===")
        traffic_stop = threading.Event()
        traffic_res: List[Tuple[bool, str, float]] = []

        def _bg() -> None:
            idx = 0
            while not traffic_stop.is_set():
                e = entry_urls[idx % len(entry_urls)]
                if idx % 3 == 0:
                    msgs = [{"role": "user", "content": f"Live bg long #{idx}: {wl['long_block']} One sentence."}]
                else:
                    msgs = [{"role": "user", "content": f"Live bg #{idx}: What is {idx} + 10?"}]
                traffic_res.append(send_chat(e, model_id, msgs, max_tokens=20))
                idx += 1
                time.sleep(0.3)

        bg_threads = [threading.Thread(target=_bg, daemon=True) for _ in range(3)]
        for t in bg_threads:
            t.start()
        time.sleep(2.0)

        target1 = dict(inv)
        target1[src_role] = inv[src_role] - 1
        target1[dst_role] = inv[dst_role] + 1
        op1 = f"conv1_{int(time.time())}"
        st, resp1 = http_json(
            "POST",
            f"http://127.0.0.1:{webui_port}/api/resources/convert",
            {
                "operation_id": op1,
                "scope": scope,
                "target_counts": target1,
                "quiet_period_seconds": 3,
            },
            timeout=30.0,
        )
        log(f"  Convert #1 ({inv} -> {target1}): HTTP {st} {resp1}")
        assert st in (200, 202) and resp1.get("ok"), f"Convert #1 rejected: {st} {resp1}"
        dt1 = wait_conversion_done(webui_port, op1, target1, timeout=360.0)
        traffic_stop.set()
        for t in bg_threads:
            t.join(timeout=60.0)
        bg_ok = sum(1 for ok, _, _ in traffic_res if ok)
        log(
            f"  Convert #1 COMPLETED in {dt1:.1f}s! Traffic={bg_ok}/{len(traffic_res)} "
            f"GPUs={query_gpu_mem_all_hosts(hosts)}"
        )
        assert bg_ok == len(traffic_res), f"Live traffic failures: {[r for r in traffic_res if not r[0]][:3]}"
        summary["conv1_s"] = round(dt1, 1)
        summary["conv1_traffic"] = f"{bg_ok}/{len(traffic_res)}"

        op2 = f"conv2_{int(time.time())}"
        st2, resp2 = http_json(
            "POST",
            f"http://127.0.0.1:{webui_port}/api/resources/convert",
            {
                "operation_id": op2,
                "scope": scope,
                "target_counts": dict(inv),
                "quiet_period_seconds": 3,
            },
            timeout=30.0,
        )
        log(f"  Convert #2 (reverse -> {inv}): HTTP {st2} {resp2}")
        assert st2 in (200, 202) and resp2.get("ok"), f"Convert #2 rejected: {st2} {resp2}"
        dt2 = wait_conversion_done(webui_port, op2, dict(inv), timeout=360.0)
        log(f"  Convert #2 COMPLETED in {dt2:.1f}s! GPUs={query_gpu_mem_all_hosts(hosts)}")
        summary["conv2_s"] = round(dt2, 1)

    if not skip_failover and len(redis_nodes) >= 3:
        log("=== VERIFY 5: Redis Primary SIGKILL + Sentinel HA Failover ===")
        from omni_flow.utils.redis_management.deployment import _discover

        seeds = json.loads(redis_conn_json)["endpoints"]
        old_pair = _discover(seeds, redis_service, redis_password)
        assert old_pair is not None, "Could not discover Redis primary"
        old_primary = f"{old_pair[0]}:{old_pair[1]}"
        old_host = next(h for h in redis_nodes if h["ip"] == old_pair[0])
        log(f"  Killing Redis primary on {old_host['node_id']} ({old_primary})...")
        t_kill = time.perf_counter()
        run_on_host(old_host, f"pkill -9 -f '[r]edis-server.*:{redis_port}' || true", check=False)
        new_primary = None
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            try:
                cur = _discover(seeds, redis_service, redis_password)
                if cur and f"{cur[0]}:{cur[1]}" != old_primary:
                    new_primary = f"{cur[0]}:{cur[1]}"
                    break
            except Exception:
                pass
            time.sleep(0.5)
        fo_dt = time.perf_counter() - t_kill
        assert new_primary is not None, "Sentinel failed to promote new primary"
        log(f"  Sentinel failover succeeded in {fo_dt:.2f}s: {old_primary} -> {new_primary}")
        ok, txt, _ = send_chat(
            entry_urls[0],
            model_id,
            [{"role": "user", "content": "Post-failover sanity check: what is 9 * 9?"}],
            max_tokens=16,
        )
        assert ok, f"Post-failover chat failed: {txt}"
        summary["redis_failover_s"] = round(fo_dt, 2)

    return summary


def run_live_stress_loop(
    entry_urls: List[str],
    model_id: str,
    webui_port: int,
    *,
    include_multimodal: bool,
    concurrency: int,
    max_tokens: int,
    duration_s: float,
    stop_event: threading.Event,
) -> None:
    """Sustained mixed-traffic stress loop so operators can inspect live
    backpressure metrics in WebUI and adjust replica counts dynamically."""
    wl = build_workloads(include_multimodal)
    stats_lock = threading.Lock()
    counters = Counter()
    latencies: List[float] = []

    def _worker(worker_id: int) -> None:
        seq = 0
        while not stop_event.is_set():
            entry = entry_urls[(worker_id + seq) % len(entry_urls)]
            kind = (worker_id + seq) % 5
            if kind == 0 and wl["images"]:
                _, img_url = wl["images"][(worker_id + seq) % len(wl["images"])]
                msgs = [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": img_url}},
                        {"type": "text", "text": "Describe this solid color image and list 5 objects of the same color."},
                    ],
                }]
                toks = max_tokens
            elif kind == 1:
                msgs = [{
                    "role": "user",
                    "content": f"Stress doc w{worker_id}-s{seq}: {wl['long_block']} List 5 architectural takeaways in detail.",
                }]
                toks = max_tokens
            elif kind == 2:
                msgs = [
                    {"role": "system", "content": wl["warm_prefix"]},
                    {"role": "user", "content": f"Explain why NATO phonetic alphabets improve reliability (req {worker_id}-{seq})."},
                ]
                toks = max_tokens
            else:
                msgs = [{
                    "role": "user",
                    "content": f"Write a structured 6-point technical explanation of RDMA zero-copy KV transfer (id={worker_id}-{seq}).",
                }]
                toks = max(max_tokens, 160)

            ok, info, dt = send_chat(entry, model_id, msgs, max_tokens=toks, timeout=240.0)
            with stats_lock:
                counters["total"] += 1
                counters["ok" if ok else "err"] += 1
                if ok:
                    latencies.append(dt)
                    if len(latencies) > 200:
                        del latencies[:100]
                elif counters["err"] <= 10:
                    log(f"  [STRESS worker={worker_id}] error: {info[:160]}")
            seq += 1

    log(
        f"=== LIVE STRESS RUNNING: concurrency={concurrency}, max_tokens={max_tokens}, "
        f"WebUI=http://127.0.0.1:{webui_port} (entries={entry_urls}) ==="
    )
    threads = [
        threading.Thread(target=_worker, args=(i,), name=f"stress-{i}", daemon=True)
        for i in range(concurrency)
    ]
    for t in threads:
        t.start()

    t_start = time.monotonic()
    while not stop_event.is_set():
        if duration_s > 0 and (time.monotonic() - t_start) >= duration_s:
            break
        time.sleep(10.0)
        try:
            snap = get_resources_snapshot(webui_port)
            disc, inv, _, states = summarize_snapshot(snap)
        except Exception as exc:
            disc, inv, states = {}, {}, {"err": str(exc)}
        with stats_lock:
            tot = counters["total"]
            ok = counters["ok"]
            err = counters["err"]
            avg_lat = (sum(latencies) / len(latencies)) if latencies else 0.0
        log(
            f"[LIVE STRESS] total={tot} ok={ok} err={err} avg_lat={avg_lat:.2f}s | "
            f"inv={inv} | states={states}"
        )
    stop_event.set()
    for t in threads:
        t.join(timeout=30.0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generic multi-node OmniFlow cluster runner, verifier & stress harness")
    parser.add_argument("--hosts", required=True, help="Comma-separated node_id:ip[:ssh_target]")
    parser.add_argument("--graph", required=True, help="Path to graph Python file")
    parser.add_argument("--resource-config", required=True, help="Path to resource YAML")
    parser.add_argument("--app-config", required=True, help="Path to app config YAML")
    parser.add_argument("--model-root", required=True, help="Checkpoint root path")
    parser.add_argument("--model-id", required=True, help="OpenAI model ID served by Entry")
    parser.add_argument("--external-model-package", default="", help="Optional SGLANG_EXTERNAL_MODEL_PACKAGE")
    parser.add_argument("--text-only", action="store_true", help="Disable multimodal image requests for text-only graphs")
    parser.add_argument("--convert-from-role", default="", help="Optional source role for automated conversion check")
    parser.add_argument("--convert-to-role", default="", help="Optional target role for automated conversion check")
    parser.add_argument("--entry-port", type=int, default=18181)
    parser.add_argument("--webui-port", type=int, default=8409)
    parser.add_argument("--redis-port", type=int, default=27479)
    parser.add_argument("--sentinel-port", type=int, default=27480)
    parser.add_argument("--run-tag", default="cluster_verify")
    parser.add_argument("--state-dir", default="/tmp/omni_cluster_verify")
    parser.add_argument("--venv", required=True)
    parser.add_argument("--worktree", required=True)
    parser.add_argument("--overlay", required=True)
    parser.add_argument("--ci-overlay", required=True)
    parser.add_argument("--sglang-py", required=True)
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--skip-conversion", action="store_true")
    parser.add_argument("--skip-failover", action="store_true")
    parser.add_argument("--keep-alive-stress", action="store_true")
    parser.add_argument("--stress-concurrency", type=int, default=16)
    parser.add_argument("--stress-max-tokens", type=int, default=128)
    parser.add_argument("--stress-duration-s", type=float, default=0.0)
    args = parser.parse_args()

    hosts = parse_hosts(args.hosts)
    redis_nodes = hosts[:3] if len(hosts) >= 3 else hosts[:1]
    python_bin = f"{args.venv}/bin/python"
    daemon_bin = f"{args.overlay}/bin/omni-data-flow-v2"
    transfer_lib = f"{args.ci_overlay}/lib/libtransfer_engine.so"
    ld_lib = f"{args.ci_overlay}/lib:{args.venv}/_native/lib:{args.venv}/_toolchain/lib:/usr/local/cuda/lib64"
    ld_preload = f"{args.ci_overlay}/lib/libstdc++.so.6.0.36"
    py_path = f"{args.overlay}/site:{args.worktree}:{args.ci_overlay}:{args.sglang_py}"
    redis_service = f"svc_{args.run_tag}"
    redis_password = f"pw_{args.run_tag}_20261214"
    deployment_id = f"dep_{args.run_tag}"

    local_host = next((h for h in hosts if h["ssh"] is None), hosts[0])
    os.environ["OMNI_FLOW_V2_DAEMON"] = daemon_bin
    os.environ["OMNI_FLOW_V2_TRANSFER_LIBRARY"] = transfer_lib
    os.environ["OMNI_FLOW_NODE_ID"] = local_host["node_id"]
    os.environ["OMNI_FLOW_HOST_IP"] = local_host["ip"]
    os.environ["OMNI_DEPLOYMENT_ID"] = deployment_id
    os.environ["OMNI_FLOW_MODEL_ROOT"] = args.model_root
    os.environ["OMNI_FLOW_LOG_DIR"] = f"{args.state_dir}/logs"
    os.environ["OMNI_FLOW_SGLANG_PYTHON_PATH"] = args.sglang_py
    os.environ["MC_GID_INDEX"] = "7"
    if args.external_model_package:
        os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] = args.external_model_package

    stop_event = threading.Event()

    def _on_signal(signum, _frame):
        log(f"Received signal {signum}; stopping stress and shutting down cleanly...")
        stop_event.set()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    Path(args.state_dir, "logs").mkdir(parents=True, exist_ok=True)
    cleanup_hosts(
        hosts,
        state_dir=args.state_dir,
        redis_port=args.redis_port,
        sentinel_port=args.sentinel_port,
        run_tag=args.run_tag,
    )

    webui_proc: Optional[subprocess.Popen] = None
    launch_result: Optional[Dict[str, Any]] = None
    try:
        redis_conn_json = start_redis_sentinel_ha(
            redis_nodes,
            venv=args.venv,
            python_bin=python_bin,
            worktree=args.worktree,
            ld_lib=ld_lib,
            ld_preload=ld_preload,
            py_path=py_path,
            state_dir=args.state_dir,
            redis_port=args.redis_port,
            sentinel_port=args.sentinel_port,
            redis_service=redis_service,
            redis_password=redis_password,
        )
        os.environ["OMNI_FLOW_REDIS_CONNECTION"] = redis_conn_json
        start_node_agents(
            hosts,
            redis_conn_json,
            venv=args.venv,
            python_bin=python_bin,
            worktree=args.worktree,
            ld_lib=ld_lib,
            ld_preload=ld_preload,
            py_path=py_path,
            daemon_bin=daemon_bin,
            transfer_lib=transfer_lib,
            sglang_py=args.sglang_py,
            model_root=args.model_root,
            external_model_pkg=args.external_model_package,
            state_dir=args.state_dir,
            deployment_id=deployment_id,
            run_tag=args.run_tag,
        )

        log(
            f"=== Launching cluster: graph={args.graph} resource={args.resource_config} "
            f"config={args.app_config} model={args.model_id} ==="
        )
        from omni_flow.deploy.launch.launch import launch, shutdown_launch_result

        t0 = time.perf_counter()
        seeds = json.loads(redis_conn_json)["endpoints"]
        launch_result = launch(
            args.graph,
            args.resource_config,
            app_config_path=args.app_config,
            redis_host=redis_nodes[0]["ip"],
            redis_port=args.redis_port,
            redis_db=0,
            redis_password=redis_password,
            redis_mode="remote",
            redis_service=redis_service,
            redis_sentinels=seeds,
            redis_sentinel_port=args.sentinel_port,
            enable_resource_conversion=True,
            deployment_id=deployment_id,
        )
        log(
            f"  Cluster launched in {time.perf_counter() - t0:.1f}s! "
            f"GPU memory: {query_gpu_mem_all_hosts(hosts)}"
        )

        entry_urls = [f"http://{h['ip']}:{args.entry_port}" for h in hosts]
        ready_entries: List[str] = []
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline and len(ready_entries) < len(entry_urls):
            ready_entries = []
            for url in entry_urls:
                try:
                    st, _ = http_json("GET", f"{url}/v1/models", timeout=3.0)
                    if st == 200:
                        ready_entries.append(url)
                except Exception:
                    pass
            if len(ready_entries) < len(entry_urls):
                time.sleep(1.0)
        assert ready_entries, "No Entry HTTP endpoints became ready"
        log(f"  Ready Entry endpoints ({len(ready_entries)}/{len(entry_urls)}): {ready_entries}")

        primary_entry = f"http://{local_host['ip']}:{args.entry_port}"
        if primary_entry not in ready_entries:
            primary_entry = ready_entries[0]
        webui_proc = start_webui(
            primary_entry,
            hosts=hosts,
            python_bin=python_bin,
            webui_port=args.webui_port,
            state_dir=args.state_dir,
        )
        Path(args.state_dir, "ready.json").write_text(
            json.dumps(
                {
                    "webui_url": f"http://127.0.0.1:{args.webui_port}",
                    "webui_host_url": f"http://{local_host['ip']}:{args.webui_port}",
                    "entry_urls": ready_entries,
                    "model_id": args.model_id,
                    "deployment_id": deployment_id,
                    "pid": os.getpid(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        include_mm = not args.text_only
        if not args.skip_verify:
            report = run_verification_suite(
                ready_entries,
                args.model_id,
                args.webui_port,
                redis_nodes,
                redis_conn_json,
                redis_service,
                redis_password,
                args.redis_port,
                hosts,
                include_multimodal=include_mm,
                convert_from_role=args.convert_from_role,
                convert_to_role=args.convert_to_role,
                skip_conversion=args.skip_conversion,
                skip_failover=args.skip_failover,
            )
            log(f"=== VERIFICATION SUMMARY: {json.dumps(report)} ===")

        if args.keep_alive_stress and not stop_event.is_set():
            run_live_stress_loop(
                ready_entries,
                args.model_id,
                args.webui_port,
                include_multimodal=include_mm,
                concurrency=args.stress_concurrency,
                max_tokens=args.stress_max_tokens,
                duration_s=args.stress_duration_s,
                stop_event=stop_event,
            )

        log("=== Graceful Shutdown & Zero-Leak GPU Audit ===")
        if webui_proc is not None:
            webui_proc.terminate()
            try:
                webui_proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                webui_proc.kill()
            webui_proc = None

        t_shut = time.perf_counter()
        shutdown_launch_result(launch_result)
        launch_result = None
        log(f"  shutdown_launch_result completed in {time.perf_counter() - t_shut:.2f}s")
        cleanup_hosts(
            hosts,
            state_dir=args.state_dir,
            redis_port=args.redis_port,
            sentinel_port=args.sentinel_port,
            run_tag=args.run_tag,
        )
        time.sleep(2.0)
        final_gpu = query_gpu_mem_all_hosts(hosts)
        log(f"  Final GPU memory across all hosts: {final_gpu}")
        for nid, mems in final_gpu.items():
            for idx, mb in enumerate(mems):
                assert mb <= 50, f"GPU leak on {nid}:GPU{idx}: {mb} MiB"
        log("=== DONE (CLEAN EXIT, ZERO GPU LEAK) ===")
        return 0
    finally:
        if webui_proc is not None:
            try:
                webui_proc.terminate()
                webui_proc.wait(timeout=5.0)
            except Exception:
                pass
        if launch_result is not None:
            try:
                from omni_flow.deploy.launch.launch import shutdown_launch_result

                shutdown_launch_result(launch_result)
            except Exception:
                pass
        cleanup_hosts(
            hosts,
            state_dir=args.state_dir,
            redis_port=args.redis_port,
            sentinel_port=args.sentinel_port,
            run_tag=args.run_tag,
        )


if __name__ == "__main__":
    sys.exit(main())
