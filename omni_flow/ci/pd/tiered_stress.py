#!/usr/bin/env python3
"""Model-agnostic 3-tier (GPU->CPU->SSD) offload/upload, layerwise preload,
cancellation, canary, and post-upload greedy accuracy stress harness for PD CI.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import re
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import aiohttp
import redis

ANOMALY_PATTERN = re.compile(
    r"PANIC|FATAL|Quarantined|Traceback|corrupt|mismatch",
)
BENIGN_ANOMALY_PATTERNS = (
    re.compile(r"Fixing v5 tokenizer component mismatch"),
)
LAYERWISE_TAGS = (
    "ttft.v2.preload.staged_wave",
    "ttft.v2.preload.staged_commit",
    "ttft.v2.preload.staged_adopt",
    "ttft.v2.preload.notice",
    "ttft.v2.prepare",
    "ttft.v2.remote_read",
)


def make_text_block(seed: str, approx_words: int) -> str:
    unit = (
        f"Section {seed}: Distributed KV cache paging balances memory utilization, "
        "prefill decode handoff latency, shared prefix reuse, and metadata scaling "
        "across multi-node accelerator clusters with deterministic token hashing. "
    )
    unit_words = len(unit.split())
    repeats = max(1, (approx_words + unit_words - 1) // unit_words)
    return " ".join(f"[{seed}-{index}] {unit}" for index in range(repeats))


def extract_delta_text(raw_content: Any) -> str:
    if isinstance(raw_content, list):
        parts: List[str] = []
        for item in raw_content:
            if not item:
                continue
            parts.append(item.get("text", "") if isinstance(item, dict) else str(item))
        return "".join(parts)
    return str(raw_content or "")


def percentile(values: Sequence[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(len(ordered) * ratio))
    return round(ordered[index], 2)


def canary_passed(reference: Dict[str, str], observed: Dict[str, str]) -> bool:
    arith_ok = observed.get("short_arith") == reference.get("short_arith") or (
        "42" in observed.get("short_arith", "")
    )
    needle_ok = observed.get("long_needle") == reference.get("long_needle") or (
        "74291" in observed.get("long_needle", "")
    )
    multiturn_ok = observed.get("multiturn") == reference.get("multiturn") or (
        "ORBITAL-99" in observed.get("multiturn", "")
    )
    return bool(arith_ok and needle_ok and multiturn_ok)


def offload_probe_passed(code_alpha: str, code_beta: str, observed_text: str) -> bool:
    return (code_alpha in observed_text) and (code_beta in observed_text)


def scan_diagnostics_text(text: str) -> Dict[str, Dict[str, Any]]:
    counts: Dict[str, int] = {}
    latencies: Dict[str, List[float]] = {}
    for line in text.splitlines():
        if "[TRANSFER-DIAG]" in line:
            match = re.search(r"\[TRANSFER-DIAG\]\s*(\{.*\})", line)
            if match:
                try:
                    event = json.loads(match.group(1))
                    event_name = str(event.get("event", "unknown"))
                    counts[event_name] = counts.get(event_name, 0) + 1
                    for key in ("elapsed_ms", "duration_ms", "wall_ms"):
                        if isinstance(event.get(key), (int, float)):
                            latencies.setdefault(event_name, []).append(float(event[key]))
                            break
                except Exception:
                    pass
        for tag in LAYERWISE_TAGS:
            if tag in line:
                counts[tag] = counts.get(tag, 0) + 1
                match = re.search(r"(?:elapsed_ms|wall_ms|ms)=([0-9.]+)", line)
                if match:
                    latencies.setdefault(tag, []).append(float(match.group(1)))
    summary: Dict[str, Dict[str, Any]] = {}
    for key, count in sorted(counts.items()):
        vals = sorted(latencies.get(key, []))
        if vals:
            summary[key] = {
                "count": count,
                "p50_ms": percentile(vals, 0.50),
                "p95_ms": percentile(vals, 0.95),
                "max_ms": round(vals[-1], 2),
            }
        else:
            summary[key] = {"count": count}
    return summary


def scan_anomalies_text(text: str, limit: int = 20) -> List[str]:
    findings: List[str] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if any(pattern.search(line) for pattern in BENIGN_ANOMALY_PATTERNS):
            continue
        if ANOMALY_PATTERN.search(line):
            findings.append(f"L{line_no}: {line[:240]}")
            if len(findings) >= limit:
                break
    return findings


def evaluate_gates(
    summary: Dict[str, Any],
    *,
    require_zero_raw_eval: bool = True,
    max_stall_limit_s: float = 60.0,
    require_ssd_activity: bool = False,
    require_layerwise_activity: bool = False,
) -> Tuple[bool, List[str]]:
    failures: List[str] = []
    if summary.get("ok_total", 0) <= 0:
        failures.append("no completed requests")
    if summary.get("err_total", 0) != 0:
        failures.append(f"err_total={summary.get('err_total')}")
    if not summary.get("all_canaries_passed", False):
        failures.append("canary check failed")
    if not summary.get("all_offload_probes_passed", False):
        failures.append("post-upload greedy probe failed")
    max_stall = float(summary.get("max_stall_s", 0.0))
    if max_stall_limit_s > 0 and max_stall > max_stall_limit_s:
        failures.append(f"max_stall_s={max_stall} > {max_stall_limit_s}")
    redis_final = summary.get("redis_final")
    if require_zero_raw_eval and isinstance(redis_final, dict):
        raw_eval = int(redis_final.get("raw_eval_calls", 0) or 0)
        if raw_eval != 0:
            failures.append(f"redis raw_eval_calls={raw_eval}")
    mm_entries = list(summary.get("mm_local_final") or []) + list(
        summary.get("mm_remote_final") or []
    )
    quarantined_pages = sum(int(entry.get("quarantined_pages") or 0) for entry in mm_entries)
    quarantined_bytes = sum(int(entry.get("quarantined_bytes") or 0) for entry in mm_entries)
    if quarantined_pages != 0 or quarantined_bytes != 0:
        failures.append(
            f"quarantined pages={quarantined_pages} bytes={quarantined_bytes}"
        )
    if mm_entries and not all(entry.get("ready", True) for entry in mm_entries):
        failures.append("one or more MM daemons reported ready=false")
    if require_ssd_activity:
        local_ssd = summary.get("ssd_local_final") or {}
        remote_ssd = summary.get("ssd_remote_final") or {}
        peak_mib = float(summary.get("ssd_peak_mib", 0.0) or 0.0)
        total_mib = float(local_ssd.get("mib", 0.0) or 0.0) + float(
            remote_ssd.get("mib", 0.0) or 0.0
        )
        if max(peak_mib, total_mib) <= 0.0:
            failures.append("expected SSD tier activity but observed 0.0 MiB")
    if require_layerwise_activity:
        diag_local = summary.get("log_diagnostics_local") or {}
        diag_remote = summary.get("log_diagnostics_remote") or {}
        layerwise_hits = sum(
            int((diag.get(tag) or {}).get("count", 0))
            for diag in (diag_local, diag_remote)
            for tag in LAYERWISE_TAGS[:4]
        )
        if layerwise_hits <= 0:
            failures.append("expected layerwise staged preload activity but count=0")
    anomalies = list(summary.get("log_anomalies_local") or []) + list(
        summary.get("log_anomalies_remote") or []
    )
    if anomalies:
        failures.append(f"log anomalies detected ({len(anomalies)})")
    return (len(failures) == 0, failures)


async def send_chat(
    http: aiohttp.ClientSession,
    url: str,
    model: str,
    messages: List[Dict[str, str]],
    session_id: str,
    max_tokens: int,
    extra_kwargs: Dict[str, Any],
    cancel_after_chunks: int = 0,
    timeout_s: int = 180,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "session_id": session_id,
        "temperature": 0.0,
        "top_k": 1,
        "max_tokens": max_tokens,
        "stream": True,
    }
    payload.update(extra_kwargs)
    started_at = time.perf_counter()
    first_token_at: Optional[float] = None
    chunks: List[str] = []
    events = 0
    cancelled_mid = False
    async with http.post(
        url, json=payload, timeout=aiohttp.ClientTimeout(total=timeout_s)
    ) as resp:
        if resp.status != 200:
            body = await resp.text()
            raise RuntimeError(f"HTTP {resp.status}: {body[:400]}")
        async for raw_line in resp.content:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("error"):
                raise RuntimeError(f"SSE error: {obj['error']}")
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            text = extract_delta_text(delta.get("content"))
            if text:
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                chunks.append(text)
                events += 1
                if cancel_after_chunks > 0 and events >= cancel_after_chunks:
                    cancelled_mid = True
                    resp.close()
                    break
    finished_at = time.perf_counter()
    full_text = "".join(chunks)
    if not cancelled_mid and not full_text.strip():
        raise RuntimeError(f"empty completion for session={session_id}")
    ttft_ms = (
        (first_token_at - started_at)
        if first_token_at is not None
        else (finished_at - started_at)
    ) * 1000.0
    total_ms = (finished_at - started_at) * 1000.0
    decode_ms = (
        (finished_at - first_token_at) * 1000.0 if first_token_at is not None else 0.0
    )
    tpot_ms = decode_ms / max(1, events - 1) if events > 1 else decode_ms
    return {
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "total_ms": total_ms,
        "chunks": events,
        "text": full_text,
        "cancelled_mid": cancelled_mid,
    }


def snapshot_redis(
    host: str, port: int, password: Optional[str]
) -> Optional[Dict[str, Any]]:
    if port <= 0:
        return None
    client = redis.Redis(host=host, port=port, password=password or None)
    mem = client.info("memory")
    stats = client.info("stats")
    cmdstats = client.info("commandstats")
    keys = client.keys("*")
    gb_keys = [key for key in keys if b":gb:" in key]
    gpage_keys = [key for key in keys if b":gpage:" in key]
    raw_eval = (cmdstats.get("cmdstat_eval") or {}).get("calls", 0)
    evalsha = (cmdstats.get("cmdstat_evalsha") or {}).get("calls", 0)
    return {
        "used_memory_mb": round(int(mem.get("used_memory") or 0) / (1024 * 1024), 2),
        "used_memory_peak_mb": round(
            int(mem.get("used_memory_peak") or 0) / (1024 * 1024), 2
        ),
        "total_commands": int(stats.get("total_commands_processed") or 0),
        "total_keys": len(keys),
        "gb_keys": len(gb_keys),
        "gpage_keys": len(gpage_keys),
        "raw_eval_calls": int(raw_eval),
        "evalsha_calls": int(evalsha),
    }


def query_local_mm_health() -> List[Dict[str, Any]]:
    try:
        import omni_flow_data_flow_v2_native as native_df
    except Exception:
        return []
    entries: List[Dict[str, Any]] = []
    for sock in sorted(glob.glob("/tmp/omni-dfv2-mm-*/mm.sock")):
        try:
            health = json.loads(
                native_df.Client(sock).call_json(json.dumps({"method": "health"}))
            )
            entries.append(
                {
                    "sock": sock,
                    "ready": health.get("ready"),
                    "endpoint": health.get("endpoint"),
                    "held_refs": health.get("global_held_references"),
                    "priv_reserved": health.get("global_private_reserved_pages"),
                    "quarantined_pages": health.get("global_private_quarantined_pages"),
                    "quarantined_bytes": health.get("transfer_quarantined_bytes"),
                    "heartbeat_failures": health.get("heartbeat_failures"),
                    "cleanup_failures": health.get("cleanup_failures"),
                    "tier_maintenance": health.get("tier_maintenance"),
                }
            )
        except Exception:
            continue
    return entries


def query_remote_mm_health(remote_ssh: str, remote_env_script: str = "") -> List[Dict[str, Any]]:
    if not remote_ssh:
        return []
    prefix = f"source {remote_env_script} >/dev/null 2>&1; " if remote_env_script else ""
    python_snippet = (
        "import glob, json, omni_flow_data_flow_v2_native as native_df\n"
        "out = []\n"
        "for sock in sorted(glob.glob('/tmp/omni-dfv2-mm-*/mm.sock')):\n"
        "  try:\n"
        "    health = json.loads(native_df.Client(sock).call_json(json.dumps({'method': 'health'})))\n"
        "    out.append({'sock': sock, 'ready': health.get('ready'), 'endpoint': health.get('endpoint'),\n"
        "      'held_refs': health.get('global_held_references'), 'priv_reserved': health.get('global_private_reserved_pages'),\n"
        "      'quarantined_pages': health.get('global_private_quarantined_pages'), 'quarantined_bytes': health.get('transfer_quarantined_bytes'),\n"
        "      'heartbeat_failures': health.get('heartbeat_failures'), 'cleanup_failures': health.get('cleanup_failures'),\n"
        "      'tier_maintenance': health.get('tier_maintenance')})\n"
        "  except Exception: pass\n"
        "print(json.dumps(out))\n"
    )
    cmd = [
        "ssh",
        "-n",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=no",
        remote_ssh,
        f"{prefix}python3 - << 'PY'\n{python_snippet}PY",
    ]
    try:
        output = subprocess.check_output(cmd, text=True, timeout=15)
        return json.loads(output.strip() or "[]")
    except Exception:
        return []


def check_ssd_dir(path: str, remote_ssh: str = "") -> Dict[str, Any]:
    if not path:
        return {"files": 0, "mib": 0.0}
    script = (
        f"if [ -d '{path}' ]; then "
        f"files=$(find '{path}' -type f | wc -l); "
        f"kb=$(du -sk '{path}' | awk '{{print $1}}'); "
        f"if [ \"$files\" = \"0\" ]; then "
        f"  mm_pids=$(pgrep -f omni-data-flow-v2 | tr '\\n' ',' | sed 's/,$//'); "
        f"  if [ -n \"$mm_pids\" ]; then "
        f"    lsof -p \"$mm_pids\" 2>/dev/null | grep '{path}' | awk '{{c++; s+=$7}} END{{printf \"%d %d\\n\", c+0, int((s+0)/1024)}}'; "
        f"  else echo '0 0'; fi; "
        f"else echo \"$files $kb\"; fi; else echo '0 0'; fi"
    )
    try:
        if remote_ssh:
            out = subprocess.check_output(
                [
                    "ssh",
                    "-n",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "StrictHostKeyChecking=no",
                    remote_ssh,
                    script,
                ],
                text=True,
                timeout=10,
            ).strip()
        else:
            out = subprocess.check_output(["bash", "-c", script], text=True, timeout=10).strip()
        file_count, kb_count = out.split()
        return {"files": int(file_count), "mib": round(int(kb_count) / 1024.0, 1)}
    except Exception:
        return {"files": 0, "mib": 0.0}


def collect_log_audit(
    log_dir: str, remote_ssh: str = ""
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    if not log_dir:
        return {}, []
    if remote_ssh:
        try:
            text = subprocess.check_output(
                [
                    "ssh",
                    "-n",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "StrictHostKeyChecking=no",
                    remote_ssh,
                    f"cat {log_dir}/*.log {log_dir}/logs/*.log 2>/dev/null || true",
                ],
                text=True,
                timeout=30,
            )
        except Exception:
            return {}, []
    else:
        chunks: List[str] = []
        patterns = [
            os.path.join(log_dir, "*.log"),
            os.path.join(log_dir, "logs", "*.log"),
        ]
        seen_paths: set[str] = set()
        for pattern in patterns:
            for file_path in sorted(glob.glob(pattern)):
                if file_path in seen_paths or not os.path.isfile(file_path):
                    continue
                seen_paths.add(file_path)
                with open(file_path, errors="ignore") as handle:
                    chunks.append(handle.read())
        text = "\n".join(chunks)
    return scan_diagnostics_text(text), scan_anomalies_text(text)


async def run_stress(args: argparse.Namespace) -> int:
    chat_url = args.url.rstrip("/") + "/v1/chat/completions"
    extra_kwargs = json.loads(args.extra_kwargs_json) if args.extra_kwargs_json else {}
    run_id = uuid.uuid4().hex[:6]
    probe_count = max(2, int(args.offload_probes))
    mid_split = max(1, probe_count // 2)
    mid_probe_minutes = {
        max(1, int(args.duration_s // 150)),
        max(2, int((args.duration_s * 4) // 300)),
    }

    canary_half_words = max(1200, args.long_words // 2)
    canary_long_doc = (
        "Audit Archive Canary: Primary vault code is 74291. Keep 74291 exact.\n\n"
        + make_text_block(f"canaryA-{run_id}", canary_half_words)
        + "\n\nMid-Archive Canary Checkpoint: Vault code remains 74291. Keep 74291 exact.\n\n"
        + make_text_block(f"canaryB-{run_id}", canary_half_words)
        + "\n\n[canary] Report the exact 5-digit vault code from this archive. Reply with ONLY the 5 digits."
    )

    connector = aiohttp.TCPConnector(limit=64)
    async with aiohttp.ClientSession(connector=connector) as http:
        async def run_canaries(tag: str) -> Dict[str, str]:
            res_arith = await send_chat(
                http,
                chat_url,
                args.model,
                [{"role": "user", "content": "What is 17 + 25? Reply with ONLY the integer."}],
                f"canary-a-{run_id}-{tag}",
                16,
                extra_kwargs,
            )
            res_needle = await send_chat(
                http,
                chat_url,
                args.model,
                [{"role": "user", "content": canary_long_doc}],
                f"canary-b-{run_id}-{tag}",
                24,
                extra_kwargs,
            )
            session_mt = f"canary-c-{run_id}-{tag}"
            turn1_msgs = [
                {"role": "user", "content": "Session record: the exact codeword is ORBITAL-99. Acknowledge with OK."}
            ]
            res_turn1 = await send_chat(
                http, chat_url, args.model, turn1_msgs, session_mt, 16, extra_kwargs
            )
            turn2_msgs = turn1_msgs + [
                {"role": "assistant", "content": res_turn1["text"]},
                {
                    "role": "user",
                    "content": "\n\nQuestion: What is the exact codeword from the session record above? Reply with ONLY the codeword.\nCodeword:",
                },
            ]
            res_turn2 = await send_chat(
                http, chat_url, args.model, turn2_msgs, session_mt, 24, extra_kwargs
            )
            return {
                "short_arith": res_arith["text"].strip(),
                "long_needle": res_needle["text"].strip(),
                "multiturn": res_turn2["text"].strip(),
            }

        print(f"[T=0] Capturing deterministic canary baselines for {args.tag}...", flush=True)
        canary_ref = await run_canaries("ref")
        print(f"[T=0] Canary ref: {json.dumps(canary_ref, ensure_ascii=False)}", flush=True)

        offload_probes: List[Dict[str, Any]] = []
        half_words = max(1200, args.long_words // 2)
        for probe_idx in range(probe_count):
            code_alpha = f"{310000 + probe_idx * 7919}"
            code_beta = f"{620000 + probe_idx * 6131}"
            prefix_doc = (
                f"Audit Archive #{probe_idx}: Primary cipher alpha is {code_alpha}. Keep {code_alpha} exact.\n\n"
                + make_text_block(f"probeA-{run_id}-{probe_idx}", half_words)
                + f"\n\nMid-Archive Checkpoint #{probe_idx}: Secondary cipher beta is {code_beta}. Keep {code_beta} exact.\n\n"
                + make_text_block(f"probeB-{run_id}-{probe_idx}", half_words)
            )
            offload_probes.append(
                {
                    "idx": probe_idx,
                    "code_a": code_alpha,
                    "code_b": code_beta,
                    "prefix": prefix_doc,
                }
            )

        async def verify_offload_probes(indices: Sequence[int], phase: str) -> Dict[str, Any]:
            items: List[Dict[str, Any]] = []
            all_ok = True
            for probe_idx in indices:
                probe = offload_probes[probe_idx]
                question = (
                    f"{probe['prefix']}\n\n[{phase}] Report the exact two 6-digit ciphers "
                    "(alpha and beta) separated by a comma. Reply with ONLY alpha,beta.\nCiphers:"
                )
                result = await send_chat(
                    http,
                    chat_url,
                    args.model,
                    [{"role": "user", "content": question}],
                    f"probe-{run_id}-{probe_idx}-{phase}",
                    24,
                    extra_kwargs,
                    timeout_s=240,
                )
                observed_text = result["text"].strip()
                passed = offload_probe_passed(
                    probe["code_a"], probe["code_b"], observed_text
                )
                if not passed:
                    all_ok = False
                items.append(
                    {
                        "probe": probe_idx,
                        "phase": phase,
                        "ok": passed,
                        "ttft_ms": round(result["ttft_ms"], 1),
                        "expected": f"{probe['code_a']},{probe['code_b']}",
                        "got": observed_text,
                    }
                )
            return {"phase": phase, "ok": all_ok, "items": items}

        print(f"[T=0] Warming {probe_count} offload->upload accuracy probes...", flush=True)
        probe_warm = await verify_offload_probes(list(range(probe_count)), "warm_t0")
        print(
            f"[T=0] Probe warm ok={probe_warm['ok']} ttfts={[item['ttft_ms'] for item in probe_warm['items']]}",
            flush=True,
        )

        long_prefixes = [
            make_text_block(f"lp-{run_id}-{idx}", args.long_words) for idx in range(12)
        ]
        short_prefixes = [
            make_text_block(f"sp-{run_id}-{idx}", args.short_words) for idx in range(8)
        ]

        totals: Dict[str, Any] = {
            "short_ok": 0,
            "short_err": 0,
            "long_ok": 0,
            "long_err": 0,
            "cancel_ok": 0,
            "cancel_err": 0,
            "short_ttft": [],
            "short_tpot": [],
            "long_ttft": [],
            "long_tpot": [],
            "errors": [],
            "canary_checks": [],
            "offload_probe_checks": [probe_warm],
            "minutes": [],
        }
        last_finish_at = [time.monotonic()]
        max_stall_s = [0.0]
        ssd_peak_mib = [0.0]

        started_at = time.monotonic()
        deadline_at = started_at + args.duration_s
        stop_event = asyncio.Event()

        async def short_worker(worker_id: int) -> None:
            turn = 0
            while not stop_event.is_set() and time.monotonic() < deadline_at:
                bucket = (worker_id + turn) % len(short_prefixes)
                session_id = f"sw-{run_id}-{worker_id}-{turn // 3}"
                messages = [
                    {
                        "role": "user",
                        "content": f"{short_prefixes[bucket]}\nSummarize key point #{turn} in 1 short sentence.",
                    }
                ]
                try:
                    res = await send_chat(
                        http,
                        chat_url,
                        args.model,
                        messages,
                        session_id,
                        args.max_tokens,
                        extra_kwargs,
                        timeout_s=180,
                    )
                    totals["short_ok"] += 1
                    totals["short_ttft"].append(res["ttft_ms"])
                    totals["short_tpot"].append(res["tpot_ms"])
                    last_finish_at[0] = time.monotonic()
                except Exception as exc:
                    totals["short_err"] += 1
                    if len(totals["errors"]) < 30:
                        totals["errors"].append(
                            {
                                "t": round(time.monotonic() - started_at, 1),
                                "kind": "short",
                                "err": repr(exc),
                            }
                        )
                    await asyncio.sleep(0.25)
                turn += 1

        async def long_worker(worker_id: int) -> None:
            req_idx = 0
            while not stop_event.is_set() and time.monotonic() < deadline_at:
                if req_idx % 2 == 0:
                    doc = make_text_block(
                        f"cold-{run_id}-{worker_id}-{req_idx}", args.long_words
                    )
                else:
                    doc = long_prefixes[(worker_id * 3 + req_idx) % len(long_prefixes)]
                session_id = f"lw-{run_id}-{worker_id}-{req_idx}"
                messages = [
                    {
                        "role": "user",
                        "content": f"{doc}\nQuestion #{req_idx}: State the core theme in one sentence.",
                    }
                ]
                try:
                    res = await send_chat(
                        http,
                        chat_url,
                        args.model,
                        messages,
                        session_id,
                        args.max_tokens,
                        extra_kwargs,
                        timeout_s=240,
                    )
                    totals["long_ok"] += 1
                    totals["long_ttft"].append(res["ttft_ms"])
                    totals["long_tpot"].append(res["tpot_ms"])
                    last_finish_at[0] = time.monotonic()
                except Exception as exc:
                    totals["long_err"] += 1
                    if len(totals["errors"]) < 30:
                        totals["errors"].append(
                            {
                                "t": round(time.monotonic() - started_at, 1),
                                "kind": "long",
                                "err": repr(exc),
                            }
                        )
                    await asyncio.sleep(0.25)
                req_idx += 1

        async def cancel_worker() -> None:
            cancel_idx = 0
            while not stop_event.is_set() and time.monotonic() < deadline_at:
                await asyncio.sleep(args.cancel_interval_s)
                if stop_event.is_set() or time.monotonic() >= deadline_at:
                    break
                doc = (
                    long_prefixes[cancel_idx % len(long_prefixes)]
                    if cancel_idx % 2 == 0
                    else short_prefixes[cancel_idx % len(short_prefixes)]
                )
                session_id = f"cancel-{run_id}-{cancel_idx}"
                messages = [
                    {
                        "role": "user",
                        "content": f"{doc}\nWrite a detailed 10-paragraph analysis (#{cancel_idx}).",
                    }
                ]
                try:
                    await send_chat(
                        http,
                        chat_url,
                        args.model,
                        messages,
                        session_id,
                        128,
                        extra_kwargs,
                        cancel_after_chunks=args.cancel_after_chunks,
                        timeout_s=120,
                    )
                    totals["cancel_ok"] += 1
                except Exception as exc:
                    totals["cancel_err"] += 1
                    if len(totals["errors"]) < 30:
                        totals["errors"].append(
                            {
                                "t": round(time.monotonic() - started_at, 1),
                                "kind": "cancel",
                                "err": repr(exc),
                            }
                        )
                cancel_idx += 1

        async def monitor() -> None:
            minute = 0
            initial_redis = snapshot_redis(
                args.redis_host, args.redis_port, args.redis_password
            )
            prev_cmds = initial_redis["total_commands"] if initial_redis else 0
            while time.monotonic() < deadline_at:
                for _ in range(12):
                    await asyncio.sleep(5)
                    stall = time.monotonic() - last_finish_at[0]
                    if stall > max_stall_s[0]:
                        max_stall_s[0] = stall
                    if time.monotonic() >= deadline_at:
                        break
                minute += 1
                redis_snap = snapshot_redis(
                    args.redis_host, args.redis_port, args.redis_password
                )
                cmd_delta = (
                    (redis_snap["total_commands"] - prev_cmds) if redis_snap else 0
                )
                if redis_snap:
                    prev_cmds = redis_snap["total_commands"]
                local_mm = query_local_mm_health()
                remote_mm = query_remote_mm_health(
                    args.remote_ssh, args.remote_env_script
                )
                local_ssd = check_ssd_dir(args.ssd_path)
                remote_ssd = (
                    check_ssd_dir(args.ssd_path, args.remote_ssh)
                    if args.remote_ssh
                    else {"files": 0, "mib": 0.0}
                )
                ssd_peak_mib[0] = max(
                    ssd_peak_mib[0], local_ssd["mib"] + remote_ssd["mib"]
                )
                canary_ok: Optional[bool] = None
                canary_diff: Optional[Dict[str, Any]] = None
                if minute in mid_probe_minutes:
                    try:
                        probe_res = await verify_offload_probes(
                            list(range(mid_split)), f"upload_m{minute}"
                        )
                        totals["offload_probe_checks"].append(probe_res)
                        print(
                            f"[M={minute:2d}] OFFLOAD->UPLOAD PROBES ok={probe_res['ok']} "
                            f"items={[(item['probe'], item['ok'], item['ttft_ms']) for item in probe_res['items']]}",
                            flush=True,
                        )
                    except Exception as exc:
                        totals["offload_probe_checks"].append(
                            {"phase": f"upload_m{minute}", "ok": False, "err": repr(exc)}
                        )
                if minute % 2 == 0 or time.monotonic() >= deadline_at:
                    try:
                        observed = await run_canaries(f"m{minute}")
                        canary_ok = canary_passed(canary_ref, observed)
                        if not canary_ok:
                            canary_diff = {"ref": canary_ref, "got": observed}
                        totals["canary_checks"].append(
                            {"minute": minute, "ok": canary_ok, "diff": canary_diff}
                        )
                    except Exception as exc:
                        canary_ok = False
                        totals["canary_checks"].append(
                            {"minute": minute, "ok": False, "diff": str(exc)}
                        )
                wm_local = sum(
                    (entry.get("tier_maintenance") or {}).get("queued_total", 0)
                    for entry in local_mm
                )
                wm_remote = sum(
                    (entry.get("tier_maintenance") or {}).get("queued_total", 0)
                    for entry in remote_mm
                )
                quarantined_pages = sum(
                    int(entry.get("quarantined_pages") or 0)
                    for entry in local_mm + remote_mm
                )
                row = {
                    "minute": minute,
                    "short_ok": totals["short_ok"],
                    "short_err": totals["short_err"],
                    "long_ok": totals["long_ok"],
                    "long_err": totals["long_err"],
                    "cancel_ok": totals["cancel_ok"],
                    "cancel_err": totals["cancel_err"],
                    "max_stall_s": round(max_stall_s[0], 1),
                    "redis": redis_snap,
                    "wm_queued_local": wm_local,
                    "wm_queued_remote": wm_remote,
                    "quarantined_pages": quarantined_pages,
                    "ssd_local": local_ssd,
                    "ssd_remote": remote_ssd,
                    "canary_ok": canary_ok,
                }
                totals["minutes"].append(row)
                redis_mem = redis_snap["used_memory_mb"] if redis_snap else 0.0
                raw_eval = redis_snap["raw_eval_calls"] if redis_snap else 0
                print(
                    f"[M={minute:2d}] ok={totals['short_ok'] + totals['long_ok']} "
                    f"(S={totals['short_ok']} L={totals['long_ok']}) "
                    f"err={totals['short_err'] + totals['long_err']} cancel={totals['cancel_ok']} "
                    f"stall_max={max_stall_s[0]:.1f}s | WM_q={wm_local}/{wm_remote} q_pg={quarantined_pages} | "
                    f"SSD={local_ssd['mib']}MiB({local_ssd['files']}f)/{remote_ssd['mib']}MiB({remote_ssd['files']}f) | "
                    f"Redis={redis_mem}MB raw_eval={raw_eval} cmds/m={cmd_delta} | canary={canary_ok}",
                    flush=True,
                )

        worker_tasks = (
            [asyncio.create_task(short_worker(idx)) for idx in range(args.short_workers)]
            + [asyncio.create_task(long_worker(idx)) for idx in range(args.long_workers)]
            + ([asyncio.create_task(cancel_worker())] if args.cancel_interval_s > 0 else [])
        )
        monitor_task = asyncio.create_task(monitor())
        await monitor_task
        stop_event.set()
        await asyncio.gather(*worker_tasks, return_exceptions=True)

        await asyncio.sleep(5)
        final_canary = await run_canaries("final")
        final_ok = canary_passed(canary_ref, final_canary)
        totals["canary_checks"].append(
            {"minute": "final", "ok": final_ok, "got": final_canary}
        )
        try:
            final_probes = await verify_offload_probes(
                list(range(mid_split, probe_count)), "upload_final"
            )
            totals["offload_probe_checks"].append(final_probes)
            print(
                f"[FINAL] OFFLOAD->UPLOAD PROBES ok={final_probes['ok']} "
                f"items={[(item['probe'], item['ok'], item['ttft_ms'], item['got']) for item in final_probes['items']]}",
                flush=True,
            )
        except Exception as exc:
            totals["offload_probe_checks"].append(
                {"phase": "upload_final", "ok": False, "err": repr(exc)}
            )
        await asyncio.sleep(3)

        local_mm_end = query_local_mm_health()
        remote_mm_end = query_remote_mm_health(args.remote_ssh, args.remote_env_script)
        redis_end = snapshot_redis(
            args.redis_host, args.redis_port, args.redis_password
        )
        local_ssd_end = check_ssd_dir(args.ssd_path)
        remote_ssd_end = (
            check_ssd_dir(args.ssd_path, args.remote_ssh)
            if args.remote_ssh
            else {"files": 0, "mib": 0.0}
        )
        ssd_peak_mib[0] = max(
            ssd_peak_mib[0], local_ssd_end["mib"] + remote_ssd_end["mib"]
        )
        diag_local, anomalies_local = collect_log_audit(args.log_dir)
        diag_remote, anomalies_remote = collect_log_audit(
            args.remote_log_dir or args.log_dir, args.remote_ssh
        )

        elapsed = time.monotonic() - started_at
        ok_total = totals["short_ok"] + totals["long_ok"]
        err_total = totals["short_err"] + totals["long_err"] + totals["cancel_err"]
        summary: Dict[str, Any] = {
            "tag": args.tag,
            "elapsed_s": round(elapsed, 1),
            "ok_total": ok_total,
            "short_ok": totals["short_ok"],
            "long_ok": totals["long_ok"],
            "cancel_ok": totals["cancel_ok"],
            "err_total": err_total,
            "qps": round(ok_total / max(1.0, elapsed), 3),
            "max_stall_s": round(max_stall_s[0], 1),
            "short_ttft_ms": {
                "p50": percentile(totals["short_ttft"], 0.50),
                "p95": percentile(totals["short_ttft"], 0.95),
                "p99": percentile(totals["short_ttft"], 0.99),
            },
            "short_tpot_ms": {
                "p50": percentile(totals["short_tpot"], 0.50),
                "p95": percentile(totals["short_tpot"], 0.95),
            },
            "long_ttft_ms": {
                "p50": percentile(totals["long_ttft"], 0.50),
                "p95": percentile(totals["long_ttft"], 0.95),
                "p99": percentile(totals["long_ttft"], 0.99),
            },
            "long_tpot_ms": {
                "p50": percentile(totals["long_tpot"], 0.50),
                "p95": percentile(totals["long_tpot"], 0.95),
            },
            "all_canaries_passed": all(check["ok"] for check in totals["canary_checks"]),
            "all_offload_probes_passed": all(
                check["ok"] for check in totals["offload_probe_checks"]
            ),
            "offload_probe_checks": totals["offload_probe_checks"],
            "canary_checks": totals["canary_checks"],
            "redis_final": redis_end,
            "mm_local_final": local_mm_end,
            "mm_remote_final": remote_mm_end,
            "ssd_local_final": local_ssd_end,
            "ssd_remote_final": remote_ssd_end,
            "ssd_peak_mib": round(ssd_peak_mib[0], 1),
            "log_diagnostics_local": diag_local,
            "log_diagnostics_remote": diag_remote,
            "log_anomalies_local": anomalies_local,
            "log_anomalies_remote": anomalies_remote,
            "errors": totals["errors"],
            "minutes": totals["minutes"],
        }
        passed, gate_failures = evaluate_gates(
            summary,
            require_zero_raw_eval=not args.allow_raw_eval,
            max_stall_limit_s=args.max_stall_s,
            require_ssd_activity=args.require_ssd_activity,
            require_layerwise_activity=args.require_layerwise_activity,
        )
        summary["passed"] = passed
        summary["gate_failures"] = gate_failures
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[SUMMARY {args.tag}] passed={passed} elapsed={summary['elapsed_s']}s "
            f"ok={ok_total} (S={totals['short_ok']} L={totals['long_ok']} cancel={totals['cancel_ok']}) "
            f"err={err_total} qps={summary['qps']} max_stall={summary['max_stall_s']}s | "
            f"S_ttft={summary['short_ttft_ms']['p50']}/{summary['short_ttft_ms']['p95']}ms "
            f"L_ttft={summary['long_ttft_ms']['p50']}/{summary['long_ttft_ms']['p95']}ms | "
            f"canaries={summary['all_canaries_passed']} probes={summary['all_offload_probes_passed']} "
            f"ssd_peak={summary['ssd_peak_mib']}MiB failures={gate_failures}",
            flush=True,
        )
        return 0 if passed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8181")
    parser.add_argument("--model", required=True)
    parser.add_argument("--redis-host", default=os.environ.get("REDIS_HOST", "127.0.0.1"))
    parser.add_argument(
        "--redis-port",
        type=int,
        default=int(os.environ.get("REDIS_PORT", "0") or "0"),
    )
    parser.add_argument("--redis-password", default=os.environ.get("REDIS_PASSWORD", ""))
    parser.add_argument("--remote-ssh", default="")
    parser.add_argument("--remote-env-script", default="")
    parser.add_argument("--ssd-path", default="")
    parser.add_argument("--log-dir", default=os.environ.get("OMNI_FLOW_LOG_DIR", ""))
    parser.add_argument("--remote-log-dir", default="")
    parser.add_argument("--duration-s", type=int, default=300)
    parser.add_argument("--short-workers", type=int, default=4)
    parser.add_argument("--long-workers", type=int, default=3)
    parser.add_argument("--short-words", type=int, default=320)
    parser.add_argument("--long-words", type=int, default=5600)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--offload-probes", type=int, default=6)
    parser.add_argument("--cancel-interval-s", type=float, default=15.0)
    parser.add_argument("--cancel-after-chunks", type=int, default=2)
    parser.add_argument("--max-stall-s", type=float, default=60.0)
    parser.add_argument("--allow-raw-eval", action="store_true")
    parser.add_argument("--require-ssd-activity", action="store_true")
    parser.add_argument("--require-layerwise-activity", action="store_true")
    parser.add_argument("--extra-kwargs-json", default="")
    parser.add_argument("--output", required=True)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return asyncio.run(run_stress(args))


if __name__ == "__main__":
    raise SystemExit(main())
