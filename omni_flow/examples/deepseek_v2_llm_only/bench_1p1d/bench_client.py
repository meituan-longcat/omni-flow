#!/usr/bin/env python3
"""统一 1P1D 压测客户端: 同时支持 omni-flow /request (NDJSON 流) 和 sglang /generate (SSE 流).

在客户端侧统一采集 TTFT / TPOT / e2e:
  - TTFT = 首个"包含 token 的 chunk"到达时间 - 请求发出时间
  - TPOT = (末 token 时间 - 首 token 时间) / (n_tokens - 1)
  - e2e  = 请求 done 时间 - 请求发出时间

用法:
  python bench_client.py --backend omniflow --url http://127.0.0.1:8181/request \
      --concurrency 8 --num-requests 40 --max-new-tokens 128 \
      --output results/omniflow_c8.json

  python bench_client.py --backend sglang --url http://127.0.0.1:8188/generate \
      --concurrency 8 --num-requests 40 --max-new-tokens 128 \
      --output results/sglang_c8.json
"""

import argparse
import json
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from typing import List

import urllib.request
import urllib.error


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
    tpot_ms: float = 0.0
    e2e_ms: float = 0.0
    n_tokens: int = 0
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


def run_omniflow(url: str, idx: int, prompt: str, max_new_tokens: int,
                 timeout: float) -> ReqResult:
    """omni-flow /request: NDJSON, 每行是 {"kind": "wait"/"finish"/"error", "data": ...}.
    每个 kind=wait 的 chunk 视作一个 token 到达."""
    session_id = f"bench-{uuid.uuid4().hex[:12]}"
    payload = {
        "name": "send_request",
        "meta": {"session_id": session_id},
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
    t0 = _now_ms()
    first_tok_ms = None
    last_tok_ms = None
    n = 0
    status = 0
    accumulated: List[str] = []
    full_text = ""
    try:
        for status, line in _post_stream(url, payload, timeout):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = obj.get("kind")
            if kind == "wait":
                now = _now_ms()
                if first_tok_ms is None:
                    first_tok_ms = now
                last_tok_ms = now
                n += 1
                data = obj.get("data") or {}
                if isinstance(data, dict):
                    ot = data.get("output_text")
                    if isinstance(ot, list):
                        accumulated.append("".join(str(t) for t in ot))
                    elif ot is not None:
                        accumulated.append(str(ot))
            elif kind == "finish":
                data = obj.get("data") or {}
                if isinstance(data, dict):
                    fo = data.get("full_output_text")
                    if isinstance(fo, str) and fo:
                        full_text = fo
                break
            elif kind == "error":
                return ReqResult(idx=idx, ok=False, status=status,
                                 error=str(obj.get("data")))
    except urllib.error.HTTPError as e:
        return ReqResult(idx=idx, ok=False, status=e.code,
                         error=f"HTTPError: {e.reason}")
    except Exception as e:
        return ReqResult(idx=idx, ok=False, status=0,
                         error=f"{type(e).__name__}: {e}")

    e2e = _now_ms() - t0
    if first_tok_ms is None:
        return ReqResult(idx=idx, ok=False, status=status,
                         error="no tokens received")
    ttft = first_tok_ms - t0
    tpot = ((last_tok_ms - first_tok_ms) / (n - 1)) if n >= 2 else 0.0
    output = full_text if full_text else "".join(accumulated)
    return ReqResult(idx=idx, ok=True, status=status,
                     ttft_ms=ttft, tpot_ms=tpot, e2e_ms=e2e, n_tokens=n,
                     output=output)


def run_sglang(url: str, idx: int, prompt: str, max_new_tokens: int,
               timeout: float) -> ReqResult:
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
    first_tok_ms = None
    last_tok_ms = None
    n = 0
    status = 0
    prev_text_len = 0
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
            except json.JSONDecodeError:
                continue
            # sglang stream: {"text": "累积文本", "meta_info": {...}}
            text = obj.get("text", "")
            if isinstance(text, str) and text:
                last_text = text
            new_len = len(text) if isinstance(text, str) else 0
            if new_len > prev_text_len:
                now = _now_ms()
                if first_tok_ms is None:
                    first_tok_ms = now
                last_tok_ms = now
                n += 1
                prev_text_len = new_len
            if obj.get("meta_info", {}).get("finish_reason"):
                # 尝试从 meta_info 拿准确 token 数
                mi = obj["meta_info"]
                completion_tok = mi.get("completion_tokens")
                if isinstance(completion_tok, int) and completion_tok > 0:
                    n = completion_tok
                break
    except urllib.error.HTTPError as e:
        return ReqResult(idx=idx, ok=False, status=e.code,
                         error=f"HTTPError: {e.reason}")
    except Exception as e:
        return ReqResult(idx=idx, ok=False, status=0,
                         error=f"{type(e).__name__}: {e}")

    e2e = _now_ms() - t0
    if first_tok_ms is None:
        return ReqResult(idx=idx, ok=False, status=status,
                         error="no tokens received")
    ttft = first_tok_ms - t0
    tpot = ((last_tok_ms - first_tok_ms) / (n - 1)) if n >= 2 else 0.0
    return ReqResult(idx=idx, ok=True, status=status,
                     ttft_ms=ttft, tpot_ms=tpot, e2e_ms=e2e, n_tokens=n,
                     output=last_text)


def pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize(results: List[ReqResult], warmup: int, wall_ms: float,
              backend: str, concurrency: int, num_requests: int,
              max_new_tokens: int) -> dict:
    ok = [r for r in results if r.ok]
    kept = ok[warmup:] if len(ok) > warmup else ok
    ttft = [r.ttft_ms for r in kept]
    tpot = [r.tpot_ms for r in kept if r.n_tokens >= 2]
    e2e = [r.e2e_ms for r in kept]
    out_tok = sum(r.n_tokens for r in kept)

    def stat(x):
        if not x:
            return {"avg": 0, "p50": 0, "p95": 0, "min": 0, "max": 0}
        return {
            "avg": round(sum(x) / len(x), 2),
            "p50": round(pct(x, 0.5), 2),
            "p95": round(pct(x, 0.95), 2),
            "min": round(min(x), 2),
            "max": round(max(x), 2),
        }

    thr_req = len(kept) / (wall_ms / 1000) if wall_ms > 0 else 0
    thr_tok = out_tok / (wall_ms / 1000) if wall_ms > 0 else 0

    return {
        "backend": backend,
        "concurrency": concurrency,
        "num_requests": num_requests,
        "max_new_tokens": max_new_tokens,
        "warmup_dropped": warmup,
        "ok_count": len(ok),
        "kept_count": len(kept),
        "wall_time_s": round(wall_ms / 1000, 2),
        "throughput_req_per_s": round(thr_req, 3),
        "throughput_out_tok_per_s": round(thr_tok, 2),
        "ttft_ms": stat(ttft),
        "tpot_ms": stat(tpot),
        "e2e_ms": stat(e2e),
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
    return p.parse_args()


def main() -> int:
    args = parse_args()
    prompt = args.prompt if args.prompt else FULL_PROMPT
    runner = run_omniflow if args.backend == "omniflow" else run_sglang

    print(f"[bench] backend={args.backend} url={args.url} "
          f"C={args.concurrency} N={args.num_requests} "
          f"max_new={args.max_new_tokens} warmup={args.warmup} "
          f"prewarmup={args.prewarmup}",
          flush=True)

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
                            args.max_new_tokens, args.timeout)
                for i in range(args.prewarmup)
            ]
            for f in as_completed(pw_futs):
                r = f.result()
                if r.ok:
                    pw_ok += 1
                else:
                    pw_fail += 1
                    print(f"  [prewarmup ERR] idx={r.idx} status={r.status} "
                          f"err={r.error}", flush=True)
        print(f"[prewarmup] done: ok={pw_ok} fail={pw_fail} "
              f"took {(_now_ms() - pw_t0)/1000:.1f}s", flush=True)

    results: List[ReqResult] = []
    t0 = _now_ms()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [
            pool.submit(runner, args.url, i, prompt,
                        args.max_new_tokens, args.timeout)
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

    summary = summarize(results, args.warmup, wall_ms,
                        args.backend, args.concurrency,
                        args.num_requests, args.max_new_tokens)

    print("\n=== Result ===")
    print(f"backend={summary['backend']}  C={summary['concurrency']}  "
          f"wall={summary['wall_time_s']}s  "
          f"ok={summary['ok_count']}/{summary['num_requests']}  "
          f"throughput={summary['throughput_req_per_s']} req/s  "
          f"{summary['throughput_out_tok_per_s']} tok/s")
    for k in ("ttft_ms", "tpot_ms", "e2e_ms"):
        s = summary[k]
        print(f"{k:10s}  avg={s['avg']:.2f}  p50={s['p50']:.2f}  "
              f"p95={s['p95']:.2f}  max={s['max']:.2f}")

    if args.output:
        import os
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\n[saved] {args.output}")

    return 0 if summary["ok_count"] == args.num_requests else 1


if __name__ == "__main__":
    sys.exit(main())
