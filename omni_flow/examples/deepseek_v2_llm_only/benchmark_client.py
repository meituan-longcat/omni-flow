#!/usr/bin/env python3
"""统一 1P1D 压测客户端: 同时支持 omni-flow /request (NDJSON 流) 和 sglang /generate (SSE 流).

在客户端侧统一采集 TTFT / TPOT / e2e:
  - TTFT = 首个"包含 token 的 chunk"到达时间 - 请求发出时间
  - TPOT = (末 token 回调时间 - 首 token 回调时间) / 首批后 token 数
  - e2e  = 请求 done 时间 - 请求发出时间

用法:
  python benchmark_client.py --backend omniflow --url http://127.0.0.1:8181/request \
      --concurrency 8 --num-requests 40 --max-new-tokens 128 \
      --output results/omniflow_c8.json

  python benchmark_client.py --backend sglang --url http://127.0.0.1:8188/generate \
      --concurrency 8 --num-requests 40 --max-new-tokens 128 \
      --output results/sglang_c8.json
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional

import urllib.request
import urllib.error

try:
    from omni_flow.compute_flow.entry.stream_protocol import (
        TimedTokenAccumulator,
        canonical_output_token_ids,
        output_token_delta_count,
        parse_frame,
        token_ids,
    )
except ModuleNotFoundError:
    repository_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repository_root))
    from omni_flow.compute_flow.entry.stream_protocol import (  # type: ignore[no-redef]
        TimedTokenAccumulator,
        canonical_output_token_ids,
        output_token_delta_count,
        parse_frame,
        token_ids,
    )


ROUND0 = (
    "In the year 2150, climate disasters had reshaped the world. Most paper "
    "books were gone-destroyed by floods, fires, or simply abandoned as "
    "digital screens took over. But in the ruins of an old city, a hidden "
    "building remained: The Central Archive, the last free public library. "
    "Its guardian, 70-year-old Professor Elias, refused to let knowledge die. "
)
ROUND1 = (
    "Every morning, Elias woke before sunrise to repair crumbling books with "
    "acid-free tape and digitize them using a solar-powered scanner. His only "
    "helper was Mira, a 16-year-old girl who had lost her parents in the "
    "Great Migration. She believed books held souls that screens couldn't "
    "replicate. One day, a group of Tech Enforcers arrived. This place is "
    "obsolete, their leader declared. All information belongs in the Global "
    "Cloud now. Elias argued, The Cloud can be hacked, censored, or lost. "
    "Paper endures. The leader sneered, Then endure this. They began seizing "
    "books to be recycled. Mira rushed to the basement, where Elias had "
    "secretly stored rare volumes. She found a handwritten journal from 2024 "
    "describing how to grow crops in polluted soil-a skill now vital. That "
    "night, Mira and Elias hatched a plan. They distributed books to local "
    "children, who hid them in backpacks. Meanwhile, Elias hacked into the "
    "Enforcers' database, exposing their plan to erase historical records. "
    "The public outcry forced the Enforcers to retreat. Weeks later, the "
    "library became a community hub. Scientists used old journals to revive "
    "extinct plants, and elders recorded oral histories. Elias smiled as "
    "children debated stories from 20th-century novels. Knowledge isn't just "
    "data, he told Mira. It's freedom. What does obsolete mean in the "
    "context of the Enforcers' argument?"
)
FULL_PROMPT = ROUND0 + ROUND1


@dataclass
class ReqResult:
    idx: int
    ok: bool
    status: int = 0
    ttft_ms: float = 0.0
    tpot_ms: Optional[float] = None
    output_throughput_tokens_s: Optional[float] = None
    e2e_ms: float = 0.0
    n_tokens: int = 0
    output_events: int = 0
    output: str = ""
    error: str = ""


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


def _post_stream(url: str, payload: dict, timeout: float):
    """POST 并流式读回, yield 每一行 (bytes)."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    resp = urllib.request.urlopen(req, timeout=timeout)
    try:
        for raw in resp:
            if raw:
                yield resp.status, raw
    finally:
        resp.close()


def _text_value(value, field: str) -> str:
    """Return protocol text without turning malformed values into fake output."""

    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return "".join(value)
    raise ValueError(f"{field} must be a string or a list of strings")


def _wait_output(data) -> tuple[str, int]:
    """Extract one observable output event and its best available token count."""

    if data is None:
        return "", 0
    if not isinstance(data, dict):
        raise ValueError("wait data must be an object")
    text = _text_value(data.get("output_text"), "wait.data.output_text")
    chunk_tokens = output_token_delta_count(
        data,
        text_fallback=True,
    )
    return text, chunk_tokens


def _finish_output(data) -> tuple[str, int]:
    if data is None:
        return "", 0
    if not isinstance(data, dict):
        raise ValueError("finish data must be an object")
    text = _text_value(
        data.get("full_output_text"), "finish.data.full_output_text",
    )
    tokens = len(token_ids(
        data.get("full_output_tokens"),
        field="finish.data.full_output_tokens",
    ))
    return text, tokens


def run_omniflow(url: str, idx: int, prompt: str, max_new_tokens: int,
                 timeout: float, include_in_backend_perf: bool = True) -> ReqResult:
    """omni-flow /request: NDJSON, 每行是 {"kind": "wait"/"finish"/"error", "data": ...}.
    仅带非空文本或显式 token id 的 wait 帧视作可观测输出事件。"""
    session_id = f"bench-{uuid.uuid4().hex[:12]}"
    meta = {"session_id": session_id}
    payload = {
        "name": "send_request",
        "meta": meta,
        "input_params": {
            "input_request": {
                "messages": [{"role": "user", "content": prompt}],
                "raw_text": True,
                "sampling_params": {
                    "max_new_tokens": max_new_tokens,
                    "temperature": 0.0,
                    "top_k": 1,
                    "ignore_eos": True,
                },
            }
        },
    }
    # 同一请求起点同时采集跨进程 wall clock 和客户端本地 monotonic：
    # 前者透传给 backend，后者用于本客户端 TTFT/TPOT/e2e，二者口径对齐。
    req_start_unix_ns = time.time_ns()
    t0 = _now_ms()
    payload["user_meta"] = {
        "_omni_perf_entry_start_unix_ns": req_start_unix_ns,
        "_omni_perf_include_in_avg": include_in_backend_perf,
    }
    token_timing = TimedTokenAccumulator()
    status = 0
    accumulated: List[str] = []
    full_text = ""
    finish_count = 0
    protocol_frames: list[dict] = []
    try:
        for line_number, (status, line) in enumerate(
            _post_stream(url, payload, timeout), start=1,
        ):
            if not line.strip():
                continue
            try:
                obj = parse_frame(line, line_number=line_number)
            except Exception as error:
                raise ValueError(f"invalid NDJSON event: {error}") from error
            if finish_count:
                raise ValueError("finish must be the last non-empty NDJSON frame")
            protocol_frames.append(obj)
            kind = obj.get("kind")
            if kind == "wait":
                text, chunk_tokens = _wait_output(obj.get("data"))
                if chunk_tokens > 0:
                    now = _now_ms()
                    token_timing.record(chunk_tokens, now / 1000.0)
                    if text:
                        accumulated.append(text)
            elif kind == "finish":
                finish_count += 1
                full_text, _ = _finish_output(obj.get("data"))
            elif kind == "error":
                return ReqResult(idx=idx, ok=False, status=status,
                                 error=str(obj.get("data")))
            # ACK is protocol bookkeeping and never a timed output event.
    except urllib.error.HTTPError as e:
        return ReqResult(idx=idx, ok=False, status=e.code,
                         error=f"HTTPError: {e.reason}")
    except Exception as e:
        return ReqResult(idx=idx, ok=False, status=status,
                         error=f"{type(e).__name__}: {e}")

    e2e = _now_ms() - t0
    explicit_tokens = len(canonical_output_token_ids(protocol_frames))
    n = max(token_timing.total, explicit_tokens)
    output_events = token_timing.event_count
    if finish_count != 1:
        return ReqResult(
            idx=idx, ok=False, status=status, e2e_ms=e2e,
            n_tokens=n, output_events=output_events,
            output=full_text or "".join(accumulated),
            error=f"expected exactly one terminal finish event; got {finish_count}",
        )
    if token_timing.first_ts is None:
        return ReqResult(idx=idx, ok=False, status=status,
                         e2e_ms=e2e, output=full_text,
                         error="no non-empty output events received")
    ttft = token_timing.first_ts * 1000.0 - t0
    output = full_text if full_text else "".join(accumulated)
    if not output:
        return ReqResult(
            idx=idx, ok=False, status=status, ttft_ms=ttft, e2e_ms=e2e,
            n_tokens=n, output_events=output_events,
            error="request finished without generated text",
        )
    if output_events < 2 or token_timing.decode_tokens < 1:
        return ReqResult(
            idx=idx, ok=False, status=status, ttft_ms=ttft, e2e_ms=e2e,
            n_tokens=n, output_events=output_events, output=output,
            error=("TPOT requires at least 2 non-empty output events and 2 "
                   f"tokens; got events={output_events}, tokens={n}"),
        )
    tpot = token_timing.tpot_ms
    if tpot is None:
        interval_ms = (
            (token_timing.last_ts - token_timing.first_ts) * 1000.0
            if token_timing.last_ts is not None else 0.0
        )
        return ReqResult(
            idx=idx, ok=False, status=status, ttft_ms=ttft, e2e_ms=e2e,
            n_tokens=n, output_events=output_events, output=output,
            error=f"TPOT requires a positive output interval; got {interval_ms}",
        )
    return ReqResult(idx=idx, ok=True, status=status,
                     ttft_ms=ttft, tpot_ms=tpot,
                     output_throughput_tokens_s=(
                         token_timing.decode_throughput_tokens_s
                     ), e2e_ms=e2e, n_tokens=n,
                     output_events=output_events, output=output)


def run_sglang(url: str, idx: int, prompt: str, max_new_tokens: int,
               timeout: float, include_in_backend_perf: bool = True) -> ReqResult:
    """sglang /generate: stream=true, 每 chunk 是 SSE 或 raw json."""
    payload = {
        "text": prompt,
        "sampling_params": {
            "max_new_tokens": max_new_tokens,
            "temperature": 0.0,
            "top_k": 1,
            "ignore_eos": True,
        },
        "stream": True,
    }
    t0 = _now_ms()
    token_timing = TimedTokenAccumulator()
    n = 0
    status = 0
    prev_text_len = 0
    previous_completion_tokens = 0
    completion_timing_reliable = True
    last_text = ""
    try:
        for status, line in _post_stream(url, payload, timeout):
            s = line.decode("utf-8", errors="replace").strip()
            if not s:
                continue
            # SSE: 前缀 "data: "
            if s.startswith("data:"):
                s = s[5:].strip()
            if s == "[DONE]":
                break
            try:
                obj = json.loads(s)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid SSE JSON event: {error}") from error
            if not isinstance(obj, dict):
                raise ValueError("SSE JSON event must be an object")
            # sglang stream: {"text": "累积文本", "meta_info": {...}}
            text = obj.get("text", "")
            if isinstance(text, str) and text:
                last_text = text
            new_len = len(text) if isinstance(text, str) else 0
            meta_info = obj.get("meta_info", {})
            if not isinstance(meta_info, dict):
                raise ValueError("SSE meta_info must be an object")
            completion_tokens = meta_info.get("completion_tokens")
            has_completion_count = (
                isinstance(completion_tokens, int)
                and not isinstance(completion_tokens, bool)
                and completion_tokens >= previous_completion_tokens
            )
            completion_delta = (
                completion_tokens - previous_completion_tokens
                if has_completion_count else 0
            )
            text_grew = new_len > prev_text_len
            if completion_timing_reliable and completion_delta > 0:
                now = _now_ms()
                token_timing.record(completion_delta, now / 1000.0)
            elif text_grew:
                now = _now_ms()
                token_timing.record(1, now / 1000.0)
                completion_timing_reliable = False
            if text_grew:
                prev_text_len = new_len
            if has_completion_count:
                previous_completion_tokens = completion_tokens
                n = max(n, completion_tokens)
            elif completion_tokens is not None:
                completion_timing_reliable = False
            if meta_info.get("finish_reason"):
                break
    except urllib.error.HTTPError as e:
        return ReqResult(idx=idx, ok=False, status=e.code,
                         error=f"HTTPError: {e.reason}")
    except Exception as e:
        return ReqResult(idx=idx, ok=False, status=status,
                         error=f"{type(e).__name__}: {e}")

    e2e = _now_ms() - t0
    n = max(n, token_timing.total)
    output_events = token_timing.event_count
    if token_timing.first_ts is None:
        return ReqResult(idx=idx, ok=False, status=status,
                         error="no tokens received")
    ttft = token_timing.first_ts * 1000.0 - t0
    if output_events < 2 or token_timing.decode_tokens < 1:
        return ReqResult(
            idx=idx, ok=False, status=status, ttft_ms=ttft, e2e_ms=e2e,
            n_tokens=n, output_events=output_events, output=last_text,
            error=("TPOT requires at least 2 non-empty output events and 2 "
                   f"tokens; got events={output_events}, tokens={n}"),
        )
    tpot = token_timing.tpot_ms
    if tpot is None:
        interval_ms = (
            (token_timing.last_ts - token_timing.first_ts) * 1000.0
            if token_timing.last_ts is not None else 0.0
        )
        return ReqResult(
            idx=idx, ok=False, status=status, ttft_ms=ttft, e2e_ms=e2e,
            n_tokens=n, output_events=output_events, output=last_text,
            error=f"TPOT requires a positive output interval; got {interval_ms}",
        )
    return ReqResult(idx=idx, ok=True, status=status,
                     ttft_ms=ttft, tpot_ms=tpot,
                     output_throughput_tokens_s=(
                         token_timing.decode_throughput_tokens_s
                     ), e2e_ms=e2e, n_tokens=n,
                     output_events=output_events, output=last_text)


def pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _atomic_write_json(path: str, payload: dict) -> None:
    destination = os.path.abspath(path)
    os.makedirs(os.path.dirname(destination) or ".", exist_ok=True)
    temporary = f"{destination}.tmp.{os.getpid()}"
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
    os.replace(temporary, destination)


def summarize(results: List[ReqResult], warmup: int, wall_ms: float,
              backend: str, concurrency: int, num_requests: int,
              max_new_tokens: int, benchmark_metadata: dict = None,
              warmup_results: List[ReqResult] | None = None,
              prewarmup_results: List[ReqResult] | None = None) -> dict:
    ok = [r for r in results if r.ok]
    # New callers execute warmup as a distinct phase and pass it explicitly;
    # legacy/direct callers can still request prefix dropping.  Distinct phases
    # keep warmup latency out of both samples *and* the measured wall clock.
    kept = ok if warmup_results is not None else (
        ok[warmup:] if len(ok) > warmup else ok
    )
    ttft = [r.ttft_ms for r in kept]
    tpot = [
        r.tpot_ms for r in kept
        if r.tpot_ms is not None
        and r.tpot_ms > 0
        and r.output_events >= 2
        and r.n_tokens >= 2
    ]
    e2e = [r.e2e_ms for r in kept]
    decode_throughput = [
        r.output_throughput_tokens_s for r in kept
        if r.output_throughput_tokens_s is not None
        and r.output_throughput_tokens_s > 0
    ]
    output_tokens = [float(r.n_tokens) for r in kept]
    out_tok = sum(r.n_tokens for r in kept)

    def stat(x):
        if not x:
            return {"count": 0, "avg": None, "p50": None, "p95": None,
                    "p99": None, "min": None, "max": None}
        return {
            "count": len(x),
            "avg": round(sum(x) / len(x), 2),
            "p50": round(pct(x, 0.5), 2),
            "p95": round(pct(x, 0.95), 2),
            "p99": round(pct(x, 0.99), 2),
            "min": round(min(x), 2),
            "max": round(max(x), 2),
        }

    thr_req = len(kept) / (wall_ms / 1000) if wall_ms > 0 else 0
    thr_tok = out_tok / (wall_ms / 1000) if wall_ms > 0 else 0

    warmup_values = warmup_results or []
    prewarmup_values = prewarmup_results or []
    tpot_observed_count = len(tpot)
    tpot_missing_count = len(kept) - tpot_observed_count
    return {
        "backend": backend,
        "concurrency": concurrency,
        "num_requests": num_requests,
        "max_new_tokens": max_new_tokens,
        "passed": (
            len(ok) == num_requests
            and len(kept) == num_requests
            and all(
                result.n_tokens >= 2
                and result.output_events >= 2
                and result.tpot_ms is not None
                and result.tpot_ms > 0
                for result in kept
            )
            and all(result.ok for result in warmup_values)
            and all(result.ok for result in prewarmup_values)
        ),
        "warmup_dropped": (
            len(warmup_results) if warmup_results is not None else warmup
        ),
        "warmup": {
            "excluded_from_measurement": True,
            "count": len(warmup_values),
            "ok_count": sum(result.ok for result in warmup_values),
            "failure_count": sum(not result.ok for result in warmup_values),
            "per_request": [asdict(result) for result in warmup_values],
        },
        "prewarmup": {
            "excluded_from_measurement": True,
            "count": len(prewarmup_values),
            "ok_count": sum(result.ok for result in prewarmup_values),
            "failure_count": sum(not result.ok for result in prewarmup_values),
            "per_request": [asdict(result) for result in prewarmup_values],
        },
        "ok_count": len(ok),
        "kept_count": len(kept),
        "tpot_observed_count": tpot_observed_count,
        "tpot_missing_count": tpot_missing_count,
        "wall_time_s": round(wall_ms / 1000, 2),
        "throughput_req_per_s": round(thr_req, 3),
        "throughput_out_tok_per_s": round(thr_tok, 2),
        "ttft_ms": stat(ttft),
        "tpot_ms": stat(tpot),
        "output_throughput_tokens_s": stat(decode_throughput),
        "e2e_ms": stat(e2e),
        "output_tokens": stat(output_tokens),
        "total_output_tokens": out_tok,
        "benchmark_metadata": benchmark_metadata or {},
        "per_request": [asdict(r) for r in results],
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", required=True, choices=["omniflow", "sglang"])
    p.add_argument("--url", required=True,
                   help="omniflow: http://host:8181/request  |  sglang: http://host:8188/generate")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--num-requests", type=int, default=40)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--warmup", type=int, default=5,
                   help="从统计中剔除的前 N 条请求 (用于消除 cuda graph capture 尖峰)")
    p.add_argument("--prewarmup", type=int, default=8,
                   help="正式测量前独立跑 N 条 warmup 请求, 结果不计入 (用于预热 cuda "
                        "graph / KV cache / 传输通路). 0 表示跳过")
    p.add_argument("--prewarmup-concurrency", type=int, default=0,
                   help="prewarmup 阶段的并发度, 0 表示与 --concurrency 一致")
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--output", default=None, help="结果 JSON 路径")
    p.add_argument("--prompt", default=None,
                   help="覆盖 prompt; 缺省用内置中长上下文 (~700 tok)")
    p.add_argument("--benchmark-id", default=None,
                   help="可复现实验 ID；transport A/B 时两组必须相同")
    p.add_argument("--transport-mode", default="unspecified",
                   choices=["unspecified", "python", "rust"],
                   help="记录实际 Omni-Flow IPC client 模式；该参数不改变服务端配置")
    p.add_argument("--run-index", type=int, default=1,
                   help="同一 benchmark-id 下的重复运行序号")
    p.add_argument("--router-mode", default="unspecified",
                   choices=["unspecified", "python", "rust"],
                   help="记录 IPC ROUTER owner 模式；该参数不改变服务端配置")

    p.add_argument("--server-manifest", default=None,
                   help="服务启动时写入的 JSON 配置快照；用于 A/B 可比性校验")
    return p.parse_args()


def build_benchmark_metadata(args, prompt: str) -> dict:
    """记录影响可比性的输入；不将易变的时间/进程 ID 纳入 contract。"""
    server_manifest = None
    if args.server_manifest:
        try:
            with open(args.server_manifest) as manifest_file:
                manifest = json.load(manifest_file)
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(
                f"cannot load server manifest {args.server_manifest}: {error}"
            ) from error
        actual_transport = manifest.get("transport_mode")
        actual_router = manifest.get("router_mode", "python")
        if args.transport_mode != "unspecified" and actual_transport != args.transport_mode:
            raise RuntimeError(
                f"server manifest transport_mode={actual_transport!r} does not match "
                f"requested transport_mode={args.transport_mode!r}"
            )
        if args.router_mode != "unspecified" and actual_router != args.router_mode:
            raise RuntimeError(
                f"server manifest router_mode={actual_router!r} does not match "
                f"requested router_mode={args.router_mode!r}"
            )

        # transport_mode is intentionally excluded from the contract: it is the
        # only expected difference between Python and Rust A/B server launches.
        server_manifest = manifest.get("server_config", manifest)

    return {
        "contract_version": 1,
        "benchmark_id": args.benchmark_id,
        "run_index": args.run_index,
        "transport_mode": args.transport_mode,
        "router_mode": args.router_mode,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),

        "sampling": {
            "max_new_tokens": args.max_new_tokens,
            "temperature": 0.0,
            "top_k": 1,
            "ignore_eos": True,
        },
        "request_plan": {
            "concurrency": args.concurrency,
            "num_requests": args.num_requests,
            "warmup": args.warmup,
            "prewarmup": args.prewarmup,
            "prewarmup_concurrency": args.prewarmup_concurrency or args.concurrency,
            "timeout_s": args.timeout,
        },
        "client_runtime": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        },
        "server_manifest": server_manifest,
    }


def main() -> int:
    args = parse_args()
    if args.concurrency < 1 or args.num_requests < 1:
        print("[bench] concurrency and num-requests must be positive", file=sys.stderr)
        return 2
    if args.warmup < 0 or args.prewarmup < 0:
        print("[bench] warmup counts cannot be negative", file=sys.stderr)
        return 2
    prompt = args.prompt if args.prompt else FULL_PROMPT
    runner = run_omniflow if args.backend == "omniflow" else run_sglang
    try:
        benchmark_metadata = build_benchmark_metadata(args, prompt)
    except RuntimeError as error:
        print(f"[bench] invalid benchmark metadata: {error}", file=sys.stderr)
        return 2

    print(f"[bench] backend={args.backend} url={args.url} "
          f"C={args.concurrency} N={args.num_requests} "
          f"max_new={args.max_new_tokens} warmup={args.warmup} "
          f"prewarmup={args.prewarmup} benchmark_id={args.benchmark_id} "
          f"transport={args.transport_mode} router={args.router_mode} "
          f"run_index={args.run_index}",
          flush=True)

    prewarmup_results: List[ReqResult] = []
    if args.prewarmup > 0:
        pw_c = args.prewarmup_concurrency or args.concurrency
        pw_c = max(1, min(pw_c, args.prewarmup))
        print(f"[prewarmup] running {args.prewarmup} throwaway requests "
              f"@ concurrency={pw_c} ...", flush=True)
        pw_t0 = _now_ms()
        pw_ok = 0
        pw_fail = 0
        with ThreadPoolExecutor(max_workers=pw_c) as pool:
            pw_futs = [
                pool.submit(runner, args.url, -1 - i, prompt,
                            args.max_new_tokens, args.timeout, False)
                for i in range(args.prewarmup)
            ]
            for f in as_completed(pw_futs):
                r = f.result()
                prewarmup_results.append(r)
                if r.ok:
                    pw_ok += 1
                else:
                    pw_fail += 1
                    print(f"  [prewarmup ERR] idx={r.idx} status={r.status} "
                          f"err={r.error}", flush=True)
        print(f"[prewarmup] done: ok={pw_ok} fail={pw_fail} "
              f"took {(_now_ms() - pw_t0)/1000:.1f}s", flush=True)
        prewarmup_results.sort(key=lambda result: result.idx)
        if pw_fail:
            print("[prewarmup] refusing to measure after a failed warmup", file=sys.stderr)
            if args.output:
                failed = summarize(
                    [], 0, 0.0, args.backend, args.concurrency,
                    args.num_requests, args.max_new_tokens, benchmark_metadata,
                    warmup_results=[], prewarmup_results=prewarmup_results,
                )
                failed["failure_phase"] = "prewarmup"
                _atomic_write_json(args.output, failed)
            return 1

    warmup_results: List[ReqResult] = []
    if args.warmup > 0:
        warmup_concurrency = max(1, min(args.concurrency, args.warmup))
        print(f"[warmup] running {args.warmup} excluded requests "
              f"@ concurrency={warmup_concurrency} ...", flush=True)
        with ThreadPoolExecutor(max_workers=warmup_concurrency) as pool:
            warmup_futures = [
                pool.submit(
                    runner, args.url, -100000 - index, prompt,
                    args.max_new_tokens, args.timeout, False,
                )
                for index in range(args.warmup)
            ]
            for future in as_completed(warmup_futures):
                warmup_results.append(future.result())
        warmup_results.sort(key=lambda result: result.idx)
        warmup_failures = [result for result in warmup_results if not result.ok]
        print(f"[warmup] done: ok={len(warmup_results) - len(warmup_failures)} "
              f"fail={len(warmup_failures)}", flush=True)
        if warmup_failures:
            for result in warmup_failures:
                print(f"  [warmup ERR] status={result.status} err={result.error}",
                      flush=True)
            print("[warmup] refusing to measure after a failed warmup", file=sys.stderr)
            if args.output:
                failed = summarize(
                    [], 0, 0.0, args.backend, args.concurrency,
                    args.num_requests, args.max_new_tokens, benchmark_metadata,
                    warmup_results=warmup_results,
                    prewarmup_results=prewarmup_results,
                )
                failed["failure_phase"] = "warmup"
                _atomic_write_json(args.output, failed)
            return 1

    results: List[ReqResult] = []
    t0 = _now_ms()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [
            pool.submit(
                runner, args.url, i, prompt, args.max_new_tokens, args.timeout,
                True,
            )
            for i in range(args.num_requests)
        ]
        for i, f in enumerate(as_completed(futs)):
            r = f.result()
            results.append(r)
            tag = "OK" if r.ok else "ERR"
            if not r.ok:
                print(f"  [{tag}] idx={r.idx} status={r.status} err={r.error}",
                      flush=True)
            elif (i + 1) % 10 == 0:
                print(f"  progress {i+1}/{args.num_requests} last: "
                      f"ttft={r.ttft_ms:.1f} tpot={r.tpot_ms:.2f} "
                      f"e2e={r.e2e_ms:.1f} n_tok={r.n_tokens}", flush=True)
    wall_ms = _now_ms() - t0
    results.sort(key=lambda r: r.idx)
    summary = summarize(results, 0, wall_ms,
                        args.backend, args.concurrency,
                        args.num_requests, args.max_new_tokens,
                        benchmark_metadata,
                        warmup_results=warmup_results,
                        prewarmup_results=prewarmup_results)

    print("\n=== Result ===")
    print(f"backend={summary['backend']}  C={summary['concurrency']}  "
          f"wall={summary['wall_time_s']}s  "
          f"ok={summary['ok_count']}/{summary['num_requests']}  "
          f"throughput={summary['throughput_req_per_s']} req/s  "
          f"{summary['throughput_out_tok_per_s']} tok/s")
    for k in ("ttft_ms", "tpot_ms", "e2e_ms"):
        s = summary[k]
        if s["count"] == 0:
            print(f"{k:10s}  unavailable")
        else:
            print(f"{k:10s}  avg={s['avg']:.2f}  p50={s['p50']:.2f}  "
                  f"p95={s['p95']:.2f}  max={s['max']:.2f}")

    if args.output:
        _atomic_write_json(args.output, summary)
        print(f"\n[saved] {args.output}")

    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
