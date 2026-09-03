#!/usr/bin/env python3
"""并发请求测试脚本.

参考 request.sh / request_multi_round.sh 的请求格式, 用 Python 并发地向
omni-flow 的 /request 接口发起多个 session 的请求, 每个 session 支持:
  - single 模式: 单轮一次 request
  - multi  模式: 多轮 (默认两次) request, 复用同一 session_id 触发 prefix cache

--sessions: 要发出的请求链总数 (= session 总数, 单轮模式下即总 request 数).
--concurrency: 同时在飞的请求链数 (ThreadPool worker 数), 与 sessions 解耦.

用法示例:
  # 总共 64 个 session, 但同时只跑 16 路并发
  python request_concurrent.py --mode single --sessions 64 --concurrency 16

  # 8 个 session, 每个 session 两轮 (复用 session_id 命中 prefix cache)
  python request_concurrent.py --mode multi --sessions 8 --concurrency 8 --rounds 2
"""

import argparse
import json
import os
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import List, Optional

import urllib.request
import urllib.error


ROUND0_MESSAGE = (
    "In the year 2150, climate disasters had reshaped the world. Most paper "
    "books were gone-destroyed by floods, fires, or simply abandoned as "
    "digital screens took over. But in the ruins of an old city, a hidden "
    "building remained: The Central Archive, the last free public library. "
    "Its guardian, 70-year-old Professor Elias, refused to let knowledge die. "
)

ROUND1_MESSAGE = (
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


@dataclass
class RoundResult:
    session_id: str
    round_idx: int
    ok: bool
    status: int
    latency_s: float
    error: str = ""
    response_preview: str = ""


@dataclass
class SessionResult:
    session_id: str
    rounds: List[RoundResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(r.ok for r in self.rounds)

    @property
    def total_latency_s(self) -> float:
        return sum(r.latency_s for r in self.rounds)


def build_payload(session_id: str, content: str, max_new_tokens: int,
                  temperature: float, top_k: int, ignore_eos: bool,
                  function_trace_id: str = "") -> dict:
    meta = {"session_id": session_id}
    if function_trace_id:
        meta["function_trace_id"] = function_trace_id
    return {
        "name": "send_request",
        "meta": meta,
        "input_params": {
            "input_request": {
                "messages": [{"role": "user", "content": content}],
                "raw_text": True,
                "sampling_params": {
                    "max_new_tokens": max_new_tokens,
                    "temperature": temperature,
                    "top_k": top_k,
                    "ignore_eos": ignore_eos,
                },
            }
        },
    }


def post_json(url: str, payload: dict, timeout: float) -> tuple[int, str]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", errors="replace")
        return resp.status, body


_TOKEN_LIST_KEYS = (
    "tokens", "output_tokens", "generated_tokens",
    "output_token_ids", "token_ids", "output_ids",
)
_TEXT_KEYS = ("text", "output_text", "generated_text", "raw_text")


def _find_first(obj, keys):
    """Recursively search obj for the first value matching one of keys."""
    if isinstance(obj, dict):
        for k in keys:
            if k in obj:
                return obj[k]
        for v in obj.values():
            r = _find_first(v, keys)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find_first(v, keys)
            if r is not None:
                return r
    return None


def print_received_tokens(session_id: str, round_idx: int, body: str) -> None:
    """Print tokens received in response for one request, with step indices."""
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        print(f"[recv] sid={session_id} round={round_idx} "
              f"(non-json) body={body}", flush=True)
        return

    tokens = _find_first(data, _TOKEN_LIST_KEYS)
    text = _find_first(data, _TEXT_KEYS)

    if isinstance(tokens, list):
        print(f"[recv] sid={session_id} round={round_idx} "
              f"tokens_count={len(tokens)}", flush=True)
        for step, tok in enumerate(tokens):
            print(f"    sid={session_id} round={round_idx} "
                  f"step={step} token={tok!r}", flush=True)
    elif isinstance(text, str):
        print(f"[recv] sid={session_id} round={round_idx} "
              f"text_len={len(text)}", flush=True)
        for step, ch in enumerate(text.split()):
            print(f"    sid={session_id} round={round_idx} "
                  f"step={step} token={ch!r}", flush=True)
    else:
        print(f"[recv] sid={session_id} round={round_idx} body={body}",
              flush=True)


def run_one_round(url: str, session_id: str, round_idx: int, content: str,
                  max_new_tokens: int, temperature: float, top_k: int,
                  ignore_eos: bool, timeout: float,
                  function_trace_id: str = "") -> RoundResult:
    payload = build_payload(session_id, content, max_new_tokens,
                            temperature, top_k, ignore_eos,
                            function_trace_id)
    t0 = time.perf_counter()
    try:
        status, body = post_json(url, payload, timeout)
        latency = time.perf_counter() - t0
        print_received_tokens(session_id, round_idx, body)
        preview = body[:200].replace("\n", " ")
        return RoundResult(session_id=session_id, round_idx=round_idx,
                           ok=200 <= status < 300, status=status,
                           latency_s=latency, response_preview=preview)
    except urllib.error.HTTPError as e:
        latency = time.perf_counter() - t0
        return RoundResult(session_id=session_id, round_idx=round_idx,
                           ok=False, status=e.code, latency_s=latency,
                           error=f"HTTPError: {e.reason}")
    except Exception as e:
        latency = time.perf_counter() - t0
        return RoundResult(session_id=session_id, round_idx=round_idx,
                           ok=False, status=0, latency_s=latency,
                           error=f"{type(e).__name__}: {e}")


def run_session(url: str, session_id: str, messages: List[str],
                per_round_max_new_tokens: List[int],
                temperature: float, top_k: int, ignore_eos: bool,
                timeout: float, verbose: bool,
                function_trace_id: str = "") -> SessionResult:
    result = SessionResult(session_id=session_id)
    for i, content in enumerate(messages):
        max_new = per_round_max_new_tokens[i]
        rr = run_one_round(url, session_id, i, content, max_new,
                           temperature, top_k, ignore_eos, timeout,
                           function_trace_id)
        result.rounds.append(rr)
        if verbose:
            tag = "OK" if rr.ok else "ERR"
            extra = rr.error if rr.error else rr.response_preview[:120]
            print(f"  [{tag}] sid={session_id} round={i} "
                  f"status={rr.status} latency={rr.latency_s:.3f}s "
                  f"=> {extra}", flush=True)
        if not rr.ok:
            break
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8181/request",
                   help="omni-flow /request 接口地址")
    p.add_argument("--mode", choices=["single", "multi"], default="single",
                   help="single: 每个 session 单轮; multi: 多轮")
    p.add_argument("--rounds", type=int, default=2,
                   help="multi 模式下每个 session 的轮数 (默认 2)")
    p.add_argument("--sessions", type=int, default=None,
                   help="要发出的请求链总数 (= session 总数). 缺省等于 "
                        "--concurrency, 保持与旧脚本行为兼容")
    p.add_argument("--concurrency", type=int, default=8,
                   help="同时在飞的请求链数 (ThreadPool worker 数), 与 "
                        "--sessions 解耦")
    p.add_argument("--warmup", type=int, default=0,
                   help="正式统计前完成的预热 session 数，不计入汇总 (默认 0)")
    p.add_argument("--function-trace-id",
                   default=os.environ.get("OMNI_FLOW_FUNCTION_TRACE_ID", ""),
                   help="附加到指定正式请求的 FUNCTION_TRACE ID；warmup 不追踪")
    p.add_argument("--trace-session-index", type=int, default=0,
                   help="仅追踪该正式 session 下标 (默认 0)")
    p.add_argument("--max-new-tokens", type=int, default=512,
                   help="最后一轮(或单轮)的 max_new_tokens")
    p.add_argument("--prefill-max-new-tokens", type=int, default=1,
                   help="multi 模式下非最后一轮的 max_new_tokens (默认 1, "
                        "用于只做 prefill, 让后续轮命中 prefix cache)")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-k", type=int, default=1)
    p.add_argument("--ignore-eos", action="store_true", default=True)
    p.add_argument("--no-ignore-eos", dest="ignore_eos", action="store_false")
    p.add_argument("--timeout", type=float, default=300.0,
                   help="单个请求超时 (秒)")
    p.add_argument("--session-prefix", default="py-concurrent",
                   help="session_id 前缀")
    p.add_argument("--message", default=None,
                   help="自定义消息内容; 留空则使用内置 ROUND0/ROUND1 故事文本")
    p.add_argument("--quiet", action="store_true",
                   help="只打印汇总, 不打印每个 round 的明细")
    return p.parse_args()


def build_round_messages(mode: str, rounds: int,
                         custom_message: Optional[str]) -> List[str]:
    if custom_message:
        return [custom_message] * (1 if mode == "single" else rounds)

    if mode == "single":
        # 单轮等同于 request.sh: 一次性把所有上下文发出去
        return [ROUND0_MESSAGE + ROUND1_MESSAGE]

    # multi 模式: 第一轮只发 ROUND0 让其建 prefix, 第二轮发 ROUND0+ROUND1
    # 第 3 轮及以后重复 ROUND1, 保证 session 上下文持续增长
    msgs = [ROUND0_MESSAGE, ROUND1_MESSAGE]
    while len(msgs) < rounds:
        msgs.append(msgs[-1] + ROUND1_MESSAGE)
    return msgs[:rounds]


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * pct
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize(results: List[SessionResult], wall_s: float, mode: str) -> None:
    total_sessions = len(results)
    ok_sessions = sum(1 for r in results if r.ok)
    all_rounds = [rr for r in results for rr in r.rounds]
    ok_rounds = [rr for rr in all_rounds if rr.ok]
    err_rounds = [rr for rr in all_rounds if not rr.ok]

    round_lats = [rr.latency_s for rr in ok_rounds]
    session_lats = [r.total_latency_s for r in results if r.ok]

    print("\n=== Summary ===")
    print(f"mode={mode}  wall_time={wall_s:.2f}s")
    print(f"sessions: total={total_sessions} ok={ok_sessions} "
          f"failed={total_sessions - ok_sessions}")
    print(f"rounds:   total={len(all_rounds)} ok={len(ok_rounds)} "
          f"failed={len(err_rounds)}")

    if round_lats:
        print(f"round latency (s): "
              f"avg={sum(round_lats) / len(round_lats):.3f} "
              f"min={min(round_lats):.3f} "
              f"p50={percentile(round_lats, 0.5):.3f} "
              f"p95={percentile(round_lats, 0.95):.3f} "
              f"max={max(round_lats):.3f}")

    if session_lats:
        print(f"session total latency (s): "
              f"avg={sum(session_lats) / len(session_lats):.3f} "
              f"min={min(session_lats):.3f} "
              f"p50={percentile(session_lats, 0.5):.3f} "
              f"p95={percentile(session_lats, 0.95):.3f} "
              f"max={max(session_lats):.3f}")

    if wall_s > 0 and ok_rounds:
        print(f"throughput: {len(ok_rounds) / wall_s:.2f} req/s")

    if err_rounds:
        print("\nfirst few errors:")
        for rr in err_rounds[:5]:
            print(f"  sid={rr.session_id} round={rr.round_idx} "
                  f"status={rr.status} err={rr.error}")


def main() -> int:
    args = parse_args()

    rounds = 1 if args.mode == "single" else args.rounds
    if args.mode == "multi" and rounds < 1:
        print("ERROR: --rounds must be >= 1", file=sys.stderr)
        return 2
    if args.warmup < 0:
        print("ERROR: --warmup must be >= 0", file=sys.stderr)
        return 2

    round_messages = build_round_messages(args.mode, rounds, args.message)

    # 每一轮的 max_new_tokens: 中间轮用 prefill_max_new_tokens, 最后一轮用 max_new_tokens
    per_round_mnt = [args.prefill_max_new_tokens] * (rounds - 1) + [args.max_new_tokens]

    total_sessions = args.sessions if args.sessions is not None else args.concurrency
    if total_sessions < 1:
        print("ERROR: --sessions must be >= 1", file=sys.stderr)
        return 2
    workers = max(1, min(args.concurrency, total_sessions))
    if args.function_trace_id and not (
            0 <= args.trace_session_index < total_sessions):
        print("ERROR: --trace-session-index must select an existing session",
              file=sys.stderr)
        return 2

    ts = int(time.time())
    sessions = [
        f"{args.session_prefix}-{ts}-{i}-{uuid.uuid4().hex[:6]}"
        for i in range(total_sessions)
    ]

    print(f"[config] url={args.url} mode={args.mode} rounds={rounds} "
          f"sessions={total_sessions} concurrency={workers} "
          f"warmup={args.warmup} max_new_tokens={args.max_new_tokens} "
          f"trace_session_index={args.trace_session_index if args.function_trace_id else 'off'}",
          flush=True)

    if args.warmup:
        warmup_workers = min(workers, args.warmup)
        warmup_sessions = [
            f"{args.session_prefix}-warmup-{ts}-{i}-{uuid.uuid4().hex[:6]}"
            for i in range(args.warmup)
        ]
        print(f"[warmup] starting sessions={args.warmup} "
              f"concurrency={warmup_workers}", flush=True)
        with ThreadPoolExecutor(max_workers=warmup_workers) as pool:
            warmup_futures = [
                pool.submit(
                    run_session, args.url, sid, round_messages, per_round_mnt,
                    args.temperature, args.top_k, args.ignore_eos,
                    args.timeout, False, "",
                )
                for sid in warmup_sessions
            ]
            warmup_results = [fut.result() for fut in as_completed(warmup_futures)]
        if not all(result.ok for result in warmup_results):
            failed = sum(not result.ok for result in warmup_results)
            print(f"ERROR: warmup failed: {failed}/{args.warmup} sessions",
                  file=sys.stderr)
            return 1
        print("[warmup] completed; starting measured requests", flush=True)

    t0 = time.perf_counter()
    results: List[SessionResult] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(
                run_session, args.url, sid, round_messages, per_round_mnt,
                args.temperature, args.top_k, args.ignore_eos,
                args.timeout, not args.quiet,
                args.function_trace_id if i == args.trace_session_index else "",
            )
            for i, sid in enumerate(sessions)
        ]
        for fut in as_completed(futures):
            results.append(fut.result())
    wall = time.perf_counter() - t0

    summarize(results, wall, args.mode)
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
