#!/usr/bin/env python3
"""LlamaMoE-ASR 并发请求测试脚本.

仿照 deepseek_v2_llm_only/request_concurrent.py 的并发 / 多轮 / 汇总骨架,
针对 ASR 的请求格式与流式响应做适配。每个 session 支持:
  - single 模式: 单轮一次 request
  - multi  模式: 多轮 (默认两次) request, 复用同一 session_id 触发 prefix cache

与 LLM 版的主要差异
-------------------
- 请求体用 audio_url (file://) 而非纯文本 content; 不带 raw_text
- 采样参数带 stop_token_ids=[2] (ASR eos), top_p, repetition_penalty
- 响应是 application/x-ndjson 流: 每行一个 JSON
    {"kind": "wait",   "data": {...}}   # 每个 decode step 一条
    {"kind": "finish", "data": {..., "full_output_text": "..."}}  # 收尾
  需按行流式解析才能拿到 token 数 / 识别文本 / 首 token 延迟 (TTFT)

用法示例
--------
  # 默认音频, 16 路并发共 64 个 session, 单轮
  python request_concurrent.py --mode single --sessions 64 --concurrency 16

  # 8 个 session, 每个 session 两轮 (复用 session_id)
  python request_concurrent.py --mode multi --sessions 8 --concurrency 8 --rounds 2

  # 指定多个音频, multi 模式按轮次轮换 (round0 用 a.wav, round1 用 b.wav ...)
  python request_concurrent.py --mode multi --audio a.wav b.wav --rounds 2

目录模式 (批量识别)
-------------------
  # 读取 /data/wav 下所有 *.wav, 每个文件发一次 ASR 请求,
  # 结果写入 output.json, 每行 "key text" (key = 文件名去掉 .wav)
  python request_concurrent.py --audio-dir /data/wav --output output.json

  # 同上, 但输出 JSON Lines, 并发 32
  python request_concurrent.py --audio-dir /data/wav --output out.jsonl \
      --output-format jsonl --concurrency 32
"""

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import urllib.request
import urllib.error

try:
    from omni_flow.compute_flow.audio_metadata import wav_duration_seconds
    from omni_flow.examples.tools.asr_stream_protocol import (
        parse_frame,
        validate_frames,
    )
except ModuleNotFoundError:
    # Keep direct ``python path/to/request_concurrent.py`` execution working.
    repository_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repository_root))
    from omni_flow.compute_flow.audio_metadata import wav_duration_seconds
    from omni_flow.examples.tools.asr_stream_protocol import (
        parse_frame,
        validate_frames,
    )


# 默认音频: 与本脚本同目录下的 meishuman_100s.wav
DEFAULT_AUDIO = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "meishuman_100s.wav"
)
_DURATION_UNSET = object()


@dataclass
class RoundResult:
    session_id: str
    round_idx: int
    audio: str
    ok: bool
    status: int
    latency_s: float
    ttft_s: Optional[float] = None        # 首个非空输出帧延迟
    last_output_s: Optional[float] = None # 最后一个非空输出帧相对请求起点
    first_output_frame_token_count: int = 0
    token_count: int = 0                  # 精确 token 数；旧服务才回退非空帧数
    output_text: str = ""
    error: str = ""
    audio_duration_s: Optional[float] = None  # 音频实际时长 (秒)

    @property
    def decode_s(self) -> float:
        """decode 阶段耗时 = 总延迟 - TTFT (无 TTFT 时为 0)."""
        if self.ttft_s is None or self.last_output_s is None:
            return 0.0
        return max(0.0, self.last_output_s - self.ttft_s)

    @property
    def tpot_s(self) -> Optional[float]:
        """Time Per Output Token = decode 阶段每 token 平均耗时.

        TPOT = observable_decode_window / tokens_after_first_output_frame.
        首个输出帧可能批量携带多个 token，因此不能固定减一；finish 到达
        延迟也不属于 decode window。
        """
        subsequent_tokens = (
            self.token_count - self.first_output_frame_token_count
        )
        if (
            self.ttft_s is None
            or self.last_output_s is None
            or subsequent_tokens <= 0
            or self.last_output_s <= self.ttft_s
        ):
            return None
        return self.decode_s / subsequent_tokens

    @property
    def rtf(self) -> Optional[float]:
        """Real-Time Factor = latency / audio_duration."""
        if self.audio_duration_s is None or self.audio_duration_s <= 0:
            return None
        return self.latency_s / self.audio_duration_s


@dataclass
class SessionResult:
    session_id: str
    rounds: List[RoundResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.rounds) and all(r.ok for r in self.rounds)

    @property
    def total_latency_s(self) -> float:
        return sum(r.latency_s for r in self.rounds)


def build_payload(session_id: str, audio_path: str, max_new_tokens: int,
                  temperature: float, top_p: float, top_k: int,
                  repetition_penalty: float, stop_token_ids: List[int],
                  ignore_eos: bool, skip_special_tokens: bool) -> dict:
    """构造 ASR 请求体 (audio_url 格式, 对齐 request.sh)."""
    audio_url = "file://" + os.path.abspath(audio_path)
    sampling_params = {
        "temperature": temperature,
        "max_new_tokens": max_new_tokens,
        "top_p": top_p,
        "top_k": top_k,
        "repetition_penalty": repetition_penalty,
        "stop_token_ids": stop_token_ids,
        "skip_special_tokens": skip_special_tokens,
    }
    if ignore_eos:
        sampling_params["ignore_eos"] = True
    return {
        "name": "send_request",
        "meta": {"session_id": session_id},
        "input_params": {
            "input_request": {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "audio_url",
                             "audio_url": {"url": audio_url}}
                        ],
                    }
                ],
                "sampling_params": sampling_params,
                "input_extra_infos": {},
            }
        },
    }


def _extract_text(data) -> str:
    """从 wait/finish chunk 的 data 里取 output_text / full_output_text."""
    if not isinstance(data, dict):
        return ""
    for key in ("full_output_text", "output_text", "text", "generated_text"):
        v = data.get(key)
        if isinstance(v, str) and v:
            return v
    return ""


def run_one_round(url: str, session_id: str, round_idx: int, audio_path: str,
                  max_new_tokens: int, temperature: float, top_p: float,
                  top_k: int, repetition_penalty: float,
                  stop_token_ids: List[int], ignore_eos: bool,
                  skip_special_tokens: bool, timeout: float,
                  audio_duration_s=_DURATION_UNSET) -> RoundResult:
    """发起一轮 ASR 请求, 流式读取 NDJSON 并统计."""
    payload = build_payload(session_id, audio_path, max_new_tokens,
                            temperature, top_p, top_k, repetition_penalty,
                            stop_token_ids, ignore_eos, skip_special_tokens)
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    first_output_ts: Optional[float] = None
    last_output_ts: Optional[float] = None
    first_output_frame_token_count = 0
    output_frame_count = 0
    exact_token_count = 0
    terminal_token_count: Optional[int] = None
    finish_text = ""
    wait_text = ""
    status = 0
    err_msg = ""
    finish_count = 0
    last_kind = None
    frames: List[dict] = []

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            for raw in resp:
                if not raw.strip():
                    continue
                obj = parse_frame(raw, line_number=len(frames) + 1)
                frames.append(obj)
                kind = obj.get("kind")
                last_kind = kind
                if kind == "wait":
                    chunk_data = obj.get("data")
                    batch_token_count = 0
                    if isinstance(chunk_data, dict) and isinstance(
                        chunk_data.get("output_tokens"), list
                    ):
                        batch_token_count = len(chunk_data["output_tokens"])
                        exact_token_count += batch_token_count
                    t = _extract_text(chunk_data)
                    if t or batch_token_count:
                        arrived_at = time.perf_counter()
                        if first_output_ts is None:
                            first_output_ts = arrived_at
                            # Legacy text-only streams expose one decode step
                            # per non-empty WAIT but no ids.
                            first_output_frame_token_count = (
                                batch_token_count or 1
                            )
                        last_output_ts = arrived_at
                        output_frame_count += 1
                    if t:
                        wait_text += t
                elif kind == "finish":
                    finish_count += 1
                    finish_data = obj.get("data")
                    t = _extract_text(finish_data)
                    if t:
                        finish_text = t
                    if isinstance(finish_data, dict):
                        for field in ("full_output_tokens", "output_tokens"):
                            full_tokens = finish_data.get(field)
                            if isinstance(full_tokens, list) and full_tokens:
                                terminal_token_count = len(full_tokens)
                                break
                elif kind == "error":
                    d = obj.get("data")
                    err_msg = f"server error: {d}" if d else "server error"

        validate_frames(frames)
        latency = time.perf_counter() - t0
        ttft = (
            first_output_ts - t0 if first_output_ts is not None else None
        )
        last_output_s = (
            last_output_ts - t0 if last_output_ts is not None else None
        )
        output_text = finish_text or wait_text
        if finish_count != 1:
            err_msg = err_msg or f"expected exactly one finish frame, got {finish_count}"
        elif last_kind != "finish":
            err_msg = err_msg or "finish frame did not terminate the stream"
        elif not output_text.strip():
            err_msg = err_msg or "empty ASR transcript"
        token_count = (
            terminal_token_count
            if terminal_token_count is not None
            else exact_token_count or output_frame_count
        )
        ok = 200 <= status < 300 and not err_msg
        return RoundResult(
            session_id=session_id, round_idx=round_idx, audio=audio_path,
            ok=ok, status=status, latency_s=latency, ttft_s=ttft,
            last_output_s=last_output_s,
            first_output_frame_token_count=first_output_frame_token_count,
            token_count=token_count, output_text=output_text, error=err_msg,
            audio_duration_s=(
                _wav_duration(audio_path)
                if audio_duration_s is _DURATION_UNSET
                else audio_duration_s
            ),
        )
    except urllib.error.HTTPError as e:
        latency = time.perf_counter() - t0
        body = ""
        try:
            body = e.read().decode("utf-8", errors="replace")[:200]
        except Exception:
            pass
        return RoundResult(
            session_id=session_id, round_idx=round_idx, audio=audio_path,
            ok=False, status=e.code, latency_s=latency,
            error=f"HTTPError {e.code}: {e.reason} {body}",
        )
    except Exception as e:
        latency = time.perf_counter() - t0
        return RoundResult(
            session_id=session_id, round_idx=round_idx, audio=audio_path,
            ok=False, status=0, latency_s=latency,
            error=f"{type(e).__name__}: {e}",
        )


def run_session(url: str, session_id: str, audios: List[str],
                per_round_mnt: List[int], temperature: float, top_p: float,
                top_k: int, repetition_penalty: float,
                stop_token_ids: List[int], ignore_eos: bool,
                skip_special_tokens: bool, timeout: float, verbose: bool,
                dump_text: bool,
                audio_durations: Optional[Dict[str, Optional[float]]] = None,
                ) -> SessionResult:
    if audio_durations is None:
        audio_durations = {
            path: _wav_duration(path) for path in dict.fromkeys(audios)
        }
    result = SessionResult(session_id=session_id)
    for i, audio_path in enumerate(audios):
        rr = run_one_round(
            url, session_id, i, audio_path, per_round_mnt[i],
            temperature, top_p, top_k, repetition_penalty,
            stop_token_ids, ignore_eos, skip_special_tokens, timeout,
            audio_duration_s=audio_durations.get(audio_path),
        )
        result.rounds.append(rr)
        if verbose:
            tag = "OK" if rr.ok else "ERR"
            ttft = f"ttft={rr.ttft_s:.3f}s" if rr.ttft_s is not None else "ttft=-"
            extra = rr.error if rr.error else (
                f"tokens={rr.token_count} text_len={len(rr.output_text)}"
            )
            print(f"  [{tag}] sid={session_id} round={i} "
                  f"audio={os.path.basename(audio_path)} "
                  f"status={rr.status} latency={rr.latency_s:.3f}s {ttft} "
                  f"=> {extra}", flush=True)
            if dump_text and rr.output_text:
                preview = rr.output_text if len(rr.output_text) <= 200 \
                    else rr.output_text[:200] + "..."
                print(f"          text: {preview}", flush=True)
        if not rr.ok:
            break
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--url", default="http://127.0.0.1:8181/request",
                   help="omni-flow /request 接口地址")
    p.add_argument("--mode", choices=["single", "multi"], default="single",
                   help="single: 每个 session 单轮; multi: 多轮复用 session_id")
    p.add_argument("--rounds", type=int, default=2,
                   help="multi 模式下每个 session 的轮数 (默认 2)")
    p.add_argument("--audio", nargs="+", default=None,
                   help="一个或多个音频文件路径; multi 模式按轮次轮换 "
                        f"(默认: {DEFAULT_AUDIO})")
    p.add_argument("--audio-dir", default=None,
                   help="目录模式: 读取该目录下所有 *.wav, 每个 wav 发一次 ASR 请求, "
                        "结果按 'key text' 写入 --output (key = 文件名去掉 .wav); "
                        "指定后忽略 --mode/--rounds/--sessions/--audio")
    p.add_argument("--repeat", type=int, default=1,
                   help="目录模式下每个 wav 重复请求的次数 (默认 1). "
                        "用于增大请求总数验证稳态性能; repeat>1 时 key 带 "
                        "'_rN' 后缀 (如 10s_xxx_r2) 以区分每次重复")
    p.add_argument("--output", default="output.json",
                   help="目录模式输出文件 (默认 output.json)")
    p.add_argument("--output-format", choices=["text", "jsonl"], default="text",
                   help="目录模式输出格式: text='key text' 每行一条; "
                        "jsonl={\"key\":..,\"text\":..} 每行一个 JSON (默认 text)")
    p.add_argument("--sessions", type=int, default=None,
                   help="请求链总数 (= session 总数). 缺省等于 --concurrency")
    p.add_argument("--concurrency", type=int, default=8,
                   help="同时在飞的请求链数 (ThreadPool worker 数)")
    p.add_argument("--max-new-tokens", type=int, default=4096,
                   help="每轮 max_new_tokens")
    p.add_argument("--prefill-max-new-tokens", type=int, default=None,
                   help="multi 模式下非最后一轮的 max_new_tokens; "
                        "缺省 (= --max-new-tokens) 即每轮都做完整 decode. "
                        "设为 1 可像 LLM 版那样只做 prefill 触发 prefix cache")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=1)
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--stop-token-ids", type=int, nargs="+", default=[2],
                   help="ASR eos (默认 2)")
    p.add_argument("--ignore-eos", action="store_true", default=False,
                   help="忽略 eos (默认 False, 即在 stop_token_ids 处停止)")
    p.add_argument("--no-skip-special-tokens", dest="skip_special_tokens",
                   action="store_false", default=True,
                   help="输出保留 special tokens (默认跳过)")
    p.add_argument("--timeout", type=float, default=300.0,
                   help="单个请求超时 (秒)")
    p.add_argument("--session-prefix", default="asr-concurrent",
                   help="session_id 前缀")
    p.add_argument("--dump-text", action="store_true",
                   help="每轮打印识别文本预览 (前 200 字符)")
    p.add_argument("--quiet", action="store_true",
                   help="只打印汇总, 不打印每轮明细")
    p.add_argument("--metrics-output", default=None,
                   help="原子写入结构化性能 JSON（与目录模式 --output 分离）")
    return p.parse_args()


def resolve_audios(mode: str, rounds: int, provided: Optional[List[str]]
                   ) -> List[str]:
    """确定每轮使用的音频文件列表."""
    audios = provided if provided else [DEFAULT_AUDIO]
    for a in audios:
        if not os.path.isfile(a):
            raise FileNotFoundError(f"audio file not found: {a}")
    if mode == "single":
        return [audios[0]]
    return [audios[i % len(audios)] for i in range(rounds)]


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * pct
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize(results: List[SessionResult], wall_s: float, mode: str) -> dict:
    total_sessions = len(results)
    ok_sessions = sum(1 for r in results if r.ok)
    all_rounds = [rr for r in results for rr in r.rounds]
    ok_rounds = [rr for rr in all_rounds if rr.ok]
    err_rounds = [rr for rr in all_rounds if not rr.ok]

    round_lats = [rr.latency_s for rr in ok_rounds]
    session_lats = [r.total_latency_s for r in results if r.ok]
    ttfts = [rr.ttft_s for rr in ok_rounds if rr.ttft_s is not None]
    tpots = [rr.tpot_s for rr in ok_rounds if rr.tpot_s is not None]
    rtfs = [rr.rtf for rr in ok_rounds if rr.rtf is not None]
    tok_counts = [rr.token_count for rr in ok_rounds]
    total_tokens = sum(tok_counts)

    print("\n=== Summary ===")
    print(f"mode={mode}  wall_time={wall_s:.2f}s")
    print(f"sessions: total={total_sessions} ok={ok_sessions} "
          f"failed={total_sessions - ok_sessions}")
    print(f"rounds:   total={len(all_rounds)} ok={len(ok_rounds)} "
          f"failed={len(err_rounds)}")
    print(f"tokens:   total={total_tokens} "
          f"avg/round={total_tokens / len(ok_rounds):.1f}" if ok_rounds
          else "tokens:   total=0")

    def stats(name: str, vals: List[float]) -> None:
        if not vals:
            return
        print(f"{name}: "
              f"avg={sum(vals) / len(vals):.3f} "
              f"min={min(vals):.3f} "
              f"p50={percentile(vals, 0.5):.3f} "
              f"p95={percentile(vals, 0.95):.3f} "
              f"max={max(vals):.3f}")

    stats("round latency (s)   ", round_lats)
    stats("session latency (s) ", session_lats)
    stats("TTFT (s)            ", ttfts)
    stats("TPOT (s)            ", tpots)
    stats("audio RTF           ", rtfs)

    # 吞吐: req/s 与 token/s
    if wall_s > 0 and ok_rounds:
        print(f"throughput: {len(ok_rounds) / wall_s:.2f} req/s")
    if wall_s > 0 and total_tokens > 0:
        print(f"token throughput: {total_tokens / wall_s:.2f} tok/s")

    if err_rounds:
        print("\nfirst few errors:")
        for rr in err_rounds[:5]:
            print(f"  sid={rr.session_id} round={rr.round_idx} "
                  f"status={rr.status} err={rr.error}")

    def distribution(values: List[float], scale: float = 1.0) -> dict:
        scaled = [float(value) * scale for value in values]
        if not scaled:
            return {}
        return {
            "count": len(scaled),
            "mean": sum(scaled) / len(scaled),
            "min": min(scaled),
            "max": max(scaled),
            "p50": percentile(scaled, 0.50),
            "p95": percentile(scaled, 0.95),
            "p99": percentile(scaled, 0.99),
        }

    statistics = {
        "e2e_ms": distribution(round_lats, 1000.0),
        "ttft_ms": distribution(ttfts, 1000.0),
        "tpot_ms": distribution(tpots, 1000.0),
        "output_tokens": distribution([float(value) for value in tok_counts]),
        "audio_rtf": distribution(rtfs),
    }
    statistics = {name: value for name, value in statistics.items() if value}
    return {
        "contract_version": 1,
        "passed": ok_sessions == total_sessions and not err_rounds,
        "mode": mode,
        "sessions": total_sessions,
        "success_count": ok_sessions,
        "failure_count": total_sessions - ok_sessions,
        "wall_time_s": wall_s,
        "request_throughput_rps": len(ok_rounds) / wall_s if wall_s else 0.0,
        "output_throughput_tokens_s": total_tokens / wall_s if wall_s else 0.0,
        "statistics": statistics,
        "metrics": {
            name: value["p50"] for name, value in statistics.items()
        },
        "total_output_tokens": total_tokens,
        "errors": [
            {"session_id": rr.session_id, "round": rr.round_idx,
             "status": rr.status, "error": rr.error}
            for rr in err_rounds
        ],
    }


def _atomic_write_metrics(path: str, value: dict) -> None:
    destination = os.path.abspath(path)
    os.makedirs(os.path.dirname(destination) or ".", exist_ok=True)
    temporary = f"{destination}.tmp.{os.getpid()}"
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    os.replace(temporary, destination)


def scan_wav_dir(audio_dir: str, repeat: int = 1) -> List[Tuple[str, str]]:
    """扫描目录下所有 .wav 文件, 返回 [(key, abs_path), ...] 并按 key 排序.

    repeat > 1 时, 每个 wav 生成 repeat 个任务, key 带 '_rN' 后缀.
    """
    if not os.path.isdir(audio_dir):
        raise FileNotFoundError(f"audio dir not found: {audio_dir}")
    items: List[Tuple[str, str]] = []
    for name in os.listdir(audio_dir):
        full = os.path.join(audio_dir, name)
        if not name.lower().endswith(".wav") or not os.path.isfile(full):
            continue
        base_key = os.path.splitext(name)[0]
        if repeat <= 1:
            items.append((base_key, os.path.abspath(full)))
        else:
            for r in range(1, repeat + 1):
                items.append((f"{base_key}_r{r}", os.path.abspath(full)))
    items.sort(key=lambda x: x[0])
    return items


def write_output(results: List[Tuple[str, str, RoundResult]],
                 output_path: str, fmt: str, repeat: int = 1) -> None:
    """把目录模式结果写入文件, 每个 wav 一行.

    repeat > 1 时只保留每个原始 wav 的最后一次重复结果 (去掉 _rN 后缀).
    """
    # repeat > 1: 只保留最后一次重复 (key 去掉 _rN 后缀)
    if repeat > 1:
        seen: Dict[str, Tuple[str, str, RoundResult]] = {}
        for key, audio, rr in results:
            m = re.match(r"^(.+)_r\d+$", key)
            base_key = m.group(1) if m else key
            seen[base_key] = (base_key, audio, rr)
        results = list(seen.values())

    with open(output_path, "w", encoding="utf-8") as f:
        for key, _audio, rr in results:
            text = rr.output_text
            if fmt == "jsonl":
                rec = {"key": key, "text": text}
                if not rr.ok and rr.error:
                    rec["error"] = rr.error
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            else:  # text: "key text", 文本内换行压成空格, 保证一行一条
                safe_text = " ".join(text.split()) if text else ""
                line = f"{key} {safe_text}" if safe_text else key
                f.write(line + "\n")


def _wav_duration(path: str) -> Optional[float]:
    """读取 PCM/IEEE-float WAV 时长 (秒); 失败返回 None."""
    try:
        return wav_duration_seconds(path)
    except Exception:
        return None


def _bucket_of(key: str) -> str:
    """从文件名前缀提取时长桶标签, 如 '1s_xxx' -> '1s'; 无前缀返回 'other'.

    自动剥离 '_rN' 重复后缀 (如 '10s_xxx_r2' -> '10s').
    """
    # 先剥离重复后缀 _rN
    m = re.match(r"^(.+)_r\d+$", key)
    if m:
        key = m.group(1)
    if "_" in key:
        prefix = key.split("_", 1)[0]
        if prefix:
            return prefix
    return "other"


def _print_bucket_stats(name: str, rrs: List[RoundResult]) -> None:
    """打印一个时长桶的 latency/ttft/tpot/rtf 统计."""
    if not rrs:
        return
    lats = [r.latency_s for r in rrs]
    ttfts = [r.ttft_s for r in rrs if r.ttft_s is not None]
    tpots = [r.tpot_s for r in rrs if r.tpot_s is not None]
    rtfs = [r.rtf for r in rrs if r.rtf is not None]
    toks = [r.token_count for r in rrs]
    durs = [r.audio_duration_s for r in rrs if r.audio_duration_s is not None]

    def _line(metric: str, vals: List[float], unit: str) -> None:
        if not vals:
            return
        print(f"    {metric:10s} avg={sum(vals)/len(vals):.3f}{unit} "
              f"min={min(vals):.3f} p50={percentile(vals,0.5):.3f} "
              f"p95={percentile(vals,0.95):.3f} max={max(vals):.3f}")

    dur_str = f"avg_dur={sum(durs)/len(durs):.2f}s" if durs else "dur=n/a"
    tok_str = f"avg_tok={sum(toks)/len(toks):.1f}" if toks else "tok=n/a"
    print(f"  [{name}] n={len(rrs)} {dur_str} {tok_str}")
    _line("latency", lats, "s")
    _line("ttft", ttfts, "s")
    _line("tpot", tpots, "s")
    _line("rtf", rtfs, "")


def run_directory_mode(args: argparse.Namespace) -> int:
    """目录模式: 读取 --audio-dir 下所有 wav, 并发识别, 写入 --output."""
    try:
        tasks = scan_wav_dir(args.audio_dir, repeat=args.repeat)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    if not tasks:
        print(f"ERROR: no .wav files found in {args.audio_dir}", file=sys.stderr)
        return 2

    # Resolve metadata once per unique source before measured worker timing.
    audio_durations = {
        path: _wav_duration(path)
        for path in dict.fromkeys(audio_path for _, audio_path in tasks)
    }

    workers = max(1, min(args.concurrency, len(tasks)))
    print(f"[dir-mode] url={args.url} audio_dir={args.audio_dir} "
          f"wav_count={len(tasks)} (repeat={args.repeat}) concurrency={workers} "
          f"max_new_tokens={args.max_new_tokens} output={args.output} "
          f"output_format={args.output_format}", flush=True)

    def _task(item: Tuple[str, str]) -> Tuple[str, str, RoundResult]:
        key, audio_path = item
        session_id = f"{args.session_prefix}-{key}-{uuid.uuid4().hex[:8]}"
        rr = run_one_round(
            args.url, session_id, 0, audio_path, args.max_new_tokens,
            args.temperature, args.top_p, args.top_k,
            args.repetition_penalty, args.stop_token_ids,
            args.ignore_eos, args.skip_special_tokens, args.timeout,
            audio_duration_s=audio_durations[audio_path],
        )
        return key, audio_path, rr

    total = len(tasks)
    t0 = time.perf_counter()
    results: List[Tuple[str, str, RoundResult]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_task, item) for item in tasks]
        done = 0
        for fut in as_completed(futures):
            key, audio_path, rr = fut.result()
            results.append((key, audio_path, rr))
            done += 1
            if not args.quiet:
                tag = "OK" if rr.ok else "ERR"
                if rr.ok:
                    ttft = f"{rr.ttft_s:.3f}" if rr.ttft_s is not None else "-"
                    tpot = f"{rr.tpot_s:.3f}" if rr.tpot_s is not None else "-"
                    dur = f"{rr.audio_duration_s:.2f}" if rr.audio_duration_s else "-"
                    rtf = f"{rr.rtf:.2f}" if rr.rtf is not None else "-"
                    extra = (f"tok={rr.token_count} "
                             f"text_len={len(rr.output_text)}")
                    print(f"  [{tag}] ({done}/{total}) key={key} "
                          f"dur={dur}s latency={rr.latency_s:.3f}s "
                          f"ttft={ttft}s tpot={tpot}s rtf={rtf} "
                          f"=> {extra}", flush=True)
                else:
                    extra = rr.error or "unknown error"
                    print(f"  [{tag}] ({done}/{total}) key={key} "
                          f"status={rr.status} latency={rr.latency_s:.3f}s "
                          f"=> {extra}", flush=True)
                if args.dump_text and rr.output_text:
                    preview = (rr.output_text if len(rr.output_text) <= 200
                               else rr.output_text[:200] + "...")
                    print(f"          text: {preview}", flush=True)
    wall = time.perf_counter() - t0

    # 按 key 排序, 保证输出稳定可复现
    results.sort(key=lambda x: x[0])
    write_output(results, args.output, args.output_format, repeat=args.repeat)

    ok = sum(1 for _, _, rr in results if rr.ok)
    ok_rrs = [rr for _, _, rr in results if rr.ok]
    print("\n=== Summary ===")
    print(f"dir-mode  wall_time={wall:.2f}s")
    print(f"wav: total={total} ok={ok} failed={total - ok}")

    ok_lats = [r.latency_s for r in ok_rrs]
    ttfts = [r.ttft_s for r in ok_rrs if r.ttft_s is not None]
    tpots = [r.tpot_s for r in ok_rrs if r.tpot_s is not None]
    rtfs = [r.rtf for r in ok_rrs if r.rtf is not None]
    tok_counts = [r.token_count for r in ok_rrs]

    def _line(metric: str, vals: List[float], unit: str) -> None:
        if not vals:
            return
        print(f"{metric:12s} avg={sum(vals)/len(vals):.3f}{unit} "
              f"min={min(vals):.3f} p50={percentile(vals,0.5):.3f} "
              f"p95={percentile(vals,0.95):.3f} max={max(vals):.3f}")

    _line("latency(s)", ok_lats, "s")
    _line("ttft(s)", ttfts, "s")
    _line("tpot(s)", tpots, "s")
    _line("rtf", rtfs, "")
    if tok_counts:
        print(f"tokens:       total={sum(tok_counts)} "
              f"avg={sum(tok_counts)/len(tok_counts):.1f}")
    if wall > 0 and ok > 0:
        print(f"throughput: {ok / wall:.2f} req/s")
        tot_tok = sum(tok_counts)
        if tot_tok > 0:
            print(f"token throughput: {tot_tok / wall:.2f} tok/s")
    print(f"output: {args.output} ({args.output_format})")

    # ── 按时长桶分组统计 ──
    buckets: Dict[str, List[RoundResult]] = {}
    for key, _ap, rr in results:
        if not rr.ok:
            continue
        b = _bucket_of(key)
        buckets.setdefault(b, []).append(rr)
    if buckets:
        print("\n=== Per-Bucket (by filename prefix) ===")
        for b in sorted(buckets.keys()):
            _print_bucket_stats(b, buckets[b])

    failed = [(k, rr) for k, _, rr in results if not rr.ok]
    if failed:
        print("\nfirst few errors:")
        for k, rr in failed[:5]:
            print(f"  key={k} status={rr.status} err={rr.error}")

    return 0 if ok == total else 1


def main() -> int:
    args = parse_args()

    # 目录模式: 批量识别一个目录下的 wav, 写入 --output
    if args.audio_dir:
        return run_directory_mode(args)

    rounds = 1 if args.mode == "single" else args.rounds
    if args.mode == "multi" and rounds < 1:
        print("ERROR: --rounds must be >= 1", file=sys.stderr)
        return 2

    try:
        round_audios = resolve_audios(args.mode, rounds, args.audio)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    # Exclude invariant local metadata I/O from request wall time and share
    # the result across every concurrent session/round.
    audio_durations = {
        path: _wav_duration(path) for path in dict.fromkeys(round_audios)
    }

    # 每轮 max_new_tokens: multi 模式中间轮用 prefill_max_new_tokens (缺省同 max),
    # 最后一轮用 max_new_tokens
    prefill_mnt = (args.prefill_max_new_tokens
                   if args.prefill_max_new_tokens is not None
                   else args.max_new_tokens)
    per_round_mnt = [prefill_mnt] * (rounds - 1) + [args.max_new_tokens]

    total_sessions = args.sessions if args.sessions is not None else args.concurrency
    if total_sessions < 1:
        print("ERROR: --sessions must be >= 1", file=sys.stderr)
        return 2
    workers = max(1, min(args.concurrency, total_sessions))

    ts = int(time.time())
    sessions = [
        f"{args.session_prefix}-{ts}-{i}-{uuid.uuid4().hex[:6]}"
        for i in range(total_sessions)
    ]

    print(f"[config] url={args.url} mode={args.mode} rounds={rounds} "
          f"sessions={total_sessions} concurrency={workers} "
          f"max_new_tokens={args.max_new_tokens} "
          f"audios={[os.path.basename(a) for a in round_audios]}", flush=True)

    t0 = time.perf_counter()
    results: List[SessionResult] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(
                run_session, args.url, sid, round_audios, per_round_mnt,
                args.temperature, args.top_p, args.top_k,
                args.repetition_penalty, args.stop_token_ids,
                args.ignore_eos, args.skip_special_tokens,
                args.timeout, not args.quiet, args.dump_text, audio_durations,
            )
            for sid in sessions
        ]
        for fut in as_completed(futures):
            results.append(fut.result())
    wall = time.perf_counter() - t0

    report = summarize(results, wall, args.mode)
    if args.metrics_output:
        _atomic_write_metrics(args.metrics_output, report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
