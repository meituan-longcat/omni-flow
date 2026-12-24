#!/usr/bin/env python3
"""统一 1P1D 压测客户端: 支持 OpenAI Chat 和 sglang /generate 流。

在客户端侧统一采集 TTFT / TPOT / e2e:
  - TTFT = 首个"包含 token 的 chunk"到达时间 - 请求发出时间
  - TPOT = (末 token 回调时间 - 首 token 回调时间) / 首批后 token 数
  - e2e  = 请求 done 时间 - 请求发出时间

用法:
  python benchmark_client.py --backend openai --url http://127.0.0.1:8181/v1/chat/completions \
      --concurrency 8 --num-requests 40 --max-new-tokens 128 \
      --output results/omniflow_c8.json

  python benchmark_client.py --backend sglang --url http://127.0.0.1:8188/generate \
      --concurrency 8 --num-requests 40 --max-new-tokens 128 \
      --output results/sglang_c8.json
"""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import argparse
import hashlib
import json
import os
import platform
import uuid
from dataclasses import dataclass, asdict, field
from typing import List, Optional


from omni_flow.examples.tools.openai_chat_client import graph_envelope_to_chat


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


def aligned_request_prompt(prompt: str, index: int) -> str:
    """Return the deterministic topology-A/B prompt for one request."""

    return f"{prompt}\nBenchmark request sequence: {index}."


@dataclass
class ReqResult:
    idx: int
    ok: bool
    status: int = 0
    ttft_ms: float = 0.0
    tpot_ms: Optional[float] = None
    output_throughput_tokens_s: Optional[float] = None
    e2e_ms: float = 0.0
    n_tokens: int | None = None
    output_events: int = 0
    output: str = ""
    error: str = ""
    session_id: str = ""
    output_timestamps_ms: list[float] = field(default_factory=list)
    output_token_counts: list[int | None] = field(default_factory=list)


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
        and r.n_tokens is not None and r.n_tokens >= 2
    ]
    e2e = [r.e2e_ms for r in kept]
    decode_throughput = [
        r.output_throughput_tokens_s for r in kept
        if r.output_throughput_tokens_s is not None
        and r.output_throughput_tokens_s > 0
    ]
    output_tokens = [float(r.n_tokens) for r in kept if r.n_tokens is not None]
    request_gaps = [
        [b - a for a, b in zip(r.output_timestamps_ms, r.output_timestamps_ms[1:])]
        for r in kept if len(r.output_timestamps_ms) >= 2
    ]
    out_tok = sum(r.n_tokens for r in kept) if all(r.n_tokens is not None for r in kept) else None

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
    thr_tok = out_tok / (wall_ms / 1000) if wall_ms > 0 and out_tok is not None else None

    warmup_values = warmup_results or []
    prewarmup_values = prewarmup_results or []
    tpot_observed_count = len(tpot)
    tpot_missing_count = len(kept) - tpot_observed_count
    return {
        "backend": backend,
        "token_accounting": "explicit-generated-counts-v1",
        "tpot_definition": "output-window-ms / tokens-after-first-batch; unavailable without aligned counts",
        "output_gap_ms": stat([gap for gaps in request_gaps for gap in gaps]),
        "request_mean_gap_ms": stat([sum(gaps) / len(gaps) for gaps in request_gaps]),
        "request_max_gap_ms": stat([max(gaps) for gaps in request_gaps]),
        "output_gap_observed_requests": len(request_gaps),
        "concurrency": concurrency,
        "num_requests": num_requests,
        "max_new_tokens": max_new_tokens,
        "passed": (
            len(ok) == num_requests
            and len(kept) == num_requests
            and all(
                result.n_tokens is not None and result.n_tokens >= 2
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
        "throughput_out_tok_per_s": round(thr_tok, 2) if thr_tok is not None else None,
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
    p.add_argument("--model", help="served model ID; discover once when omitted")
    p.add_argument("--backend", required=True, choices=["openai", "sglang"])
    p.add_argument("--url", required=True,
                   help="openai: http://host:8181/v1/chat/completions | sglang: http://host:8188/generate")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--num-requests", type=int, default=40)
    p.add_argument("--min-duration-s", type=float, default=None)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--stream-interval", type=int, default=None,
                   help="Explicit per-request engine callback interval; omitted uses server default")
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
    p.add_argument(
        "--unique-request-suffix", action="store_true",
        help=("append a deterministic request index so prewarmup cannot turn "
              "the measured PD workload into an all-prefix-hit workload"),
    )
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
            "stream_interval": getattr(args, "stream_interval", None),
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
            "unique_request_suffix": args.unique_request_suffix,
        },
        "client_runtime": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        },
        "server_manifest": server_manifest,
    }


def result_from_native(index: int, row: dict, backend: str, *, session_id: str = "") -> ReqResult:
    """Convert immutable native events; every duration uses the Rust record clocks."""
    from omni_flow.utils.client import batch as native_client
    analyze = native_client.openai_result if backend == "openai" else native_client.sglang_result
    value = analyze(row)
    error = value["error"]
    if value["tpot_ms"] is None:
        error = error or "TPOT unavailable: output-aligned token intervals were not supplied"
    arrivals = value["output_events_timing"]
    return ReqResult(idx=index, ok=value["ok"] and not error, status=value["status"],
        ttft_ms=value["ttft_ms"] or 0.0, tpot_ms=value["tpot_ms"],
        output_throughput_tokens_s=value["output_throughput_tokens_s"],
        e2e_ms=value["e2e_ms"], n_tokens=value["output_tokens"], output_events=value["output_events"],
        output=value["prediction"], error=error, session_id=session_id,
        output_timestamps_ms=[(event["observed_ns"]-row["start_ns"])/1e6 for event in arrivals],
        output_token_counts=[event["token_delta"] for event in arrivals])


def main() -> int:
    from omni_flow.ci.benchmark.native_report import command_report
    args = parse_args()
    if args.concurrency < 1 or args.num_requests < 1:
        print("[bench] concurrency and num-requests must be positive", file=sys.stderr)
        return 2
    if args.warmup < 0 or args.prewarmup < 0:
        print("[bench] warmup counts cannot be negative", file=sys.stderr)
        return 2
    if args.stream_interval is not None and args.stream_interval < 1:
        print("[bench] stream-interval must be positive", file=sys.stderr)
        return 2
    prompt = args.prompt if args.prompt else FULL_PROMPT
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

    from omni_flow.utils.client import batch as native_client
    model = (args.model or native_client.discover_model(args.url)) if args.backend == "openai" else None
    def prepare(index, measured):
        text = aligned_request_prompt(prompt, index) if args.unique_request_suffix else prompt
        sampling = dict(max_new_tokens=args.max_new_tokens, temperature=0.0, top_k=1, ignore_eos=True)
        if args.stream_interval is not None:
            sampling["stream_interval"] = args.stream_interval
        if args.backend == "openai":
            sampling["top_p"] = 1.0
            envelope = dict(name="send_request", meta={"session_id": f"bench-{uuid.uuid4().hex[:12]}"},
                input_params={"input_request": {"messages": [{"role": "user", "content": text}],
                    "raw_text": True, "sampling_params": sampling, "model": model}})
            payload = graph_envelope_to_chat(envelope, args.url, model=model)
            return native_client.http_spec(args.url, payload)
        spec = native_client.http_spec(args.url, dict(text=text, sampling_params=sampling, stream=True))
        spec["output_json_pointers"] = ["/text"]
        return spec
    specs = [prepare(index, True) for index in range(args.num_requests)]
    warmups = [prepare(-1-index, False) for index in range(args.prewarmup)]
    warmups += [prepare(-100000-index, False) for index in range(args.warmup)]
    destination = Path(args.output or f"benchmark-{uuid.uuid4().hex}.json").resolve()
    native_directory = native_client.artifact_directory(destination.with_suffix(".native"))
    raw = native_client.run_batch(specs, warmups, concurrency=args.concurrency,
        warmup_concurrency=min(args.concurrency, args.prewarmup_concurrency or args.concurrency),
        timeout_s=args.timeout, directory=native_directory, min_duration_s=args.min_duration_s)
    def convert(row, inputs, warmup=False):
        index = int(row["id"].split("-")[-1])
        template_idx = int((row.get("template_id") or row["id"]).split("-")[-1])
        payload = json.loads(inputs[template_idx]["body"])
        session_id = (payload.get("metadata") or {}).get("session_id", "")
        return result_from_native(-1-index if warmup else index, row, args.backend, session_id=session_id)
    results = [convert(row, specs) for row in raw["requests"]]
    warmup_values = [convert(row, warmups, True) for row in sorted(raw["warmup"], key=lambda row: int(row["id"].split("-")[-1]))]
    prewarmup_results = warmup_values[:args.prewarmup]
    warmup_results = warmup_values[args.prewarmup:]
    effective_requests = raw["requested_count"] if args.min_duration_s is not None else args.num_requests
    summary = summarize(results, 0, native_client.measured_wall_s(raw)*1000,
        args.backend, args.concurrency, effective_requests, args.max_new_tokens, benchmark_metadata,
        warmup_results=warmup_results, prewarmup_results=prewarmup_results)
    summary.update(timing_identity=native_client.TIMING_IDENTITY, timing_boundaries=native_client.TIMING_BOUNDARIES,
        raw_events_file=raw["raw_events_file"], client_runtime="rust",
        initialization_ms=raw["initialization_ns"]/1e6, cleanup_ms=raw["cleanup_ns"]/1e6)
    summary["passed"] = summary["passed"] and raw["passed"]
    summary["native_client"] = command_report(raw, [asdict(value) for value in results],
        [asdict(value) for value in warmup_values], requests=effective_requests, concurrency=args.concurrency,
        warmup=args.prewarmup+args.warmup, warmup_concurrency=min(args.concurrency, args.prewarmup_concurrency or args.concurrency),
        directory=native_directory, metrics=())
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
