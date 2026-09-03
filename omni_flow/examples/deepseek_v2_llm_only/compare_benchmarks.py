#!/usr/bin/env python3
"""读取 results/{omniflow,sglang}_c<C>.json, 输出对比 markdown 表."""

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict


def load_all(result_dir: str):
    pat = re.compile(r"(omniflow|sglang)_c(\d+)\.json$")
    by_backend = defaultdict(dict)  # backend -> {C -> summary}
    for path in sorted(glob.glob(os.path.join(result_dir, "*.json"))):
        m = pat.search(os.path.basename(path))
        if not m:
            continue
        backend = m.group(1)
        c = int(m.group(2))
        with open(path) as f:
            by_backend[backend][c] = json.load(f)
    return by_backend


def emit_table(by_backend):
    all_c = sorted({c for d in by_backend.values() for c in d.keys()})
    backends = sorted(by_backend.keys())
    if not backends:
        print("no results", file=sys.stderr)
        return

    for metric, label in [("ttft_ms", "TTFT (ms)"),
                          ("tpot_ms", "TPOT (ms/tok)"),
                          ("e2e_ms",  "e2e (ms)"),
                          ("throughput_out_tok_per_s", "out tok/s")]:
        print(f"\n### {label}\n")
        header = "| C |" + "".join(
            f" {b} avg | {b} p50 | {b} p95 |" if metric != "throughput_out_tok_per_s"
            else f" {b} |"
            for b in backends
        )
        sep = "|---|" + "".join(
            "---|---|---|" if metric != "throughput_out_tok_per_s" else "---|"
            for _ in backends
        )
        print(header)
        print(sep)
        for c in all_c:
            row = [str(c)]
            for b in backends:
                s = by_backend[b].get(c)
                if not s:
                    if metric == "throughput_out_tok_per_s":
                        row.append("-")
                    else:
                        row.extend(["-", "-", "-"])
                    continue
                if metric == "throughput_out_tok_per_s":
                    row.append(f"{s.get(metric, 0):.1f}")
                else:
                    st = s.get(metric, {})
                    row.extend([f"{st.get('avg', 0):.1f}",
                                f"{st.get('p50', 0):.1f}",
                                f"{st.get('p95', 0):.1f}"])
            print("| " + " | ".join(row) + " |")

    # 简单比值行
    if set(backends) == {"omniflow", "sglang"}:
        print("\n### omniflow / sglang 比值 (>1 表示 omniflow 更慢/更差)\n")
        print("| C | TTFT avg | TPOT avg | e2e avg | tok/s |")
        print("|---|---|---|---|---|")
        for c in all_c:
            of = by_backend["omniflow"].get(c)
            sg = by_backend["sglang"].get(c)
            if not of or not sg:
                continue
            def r(a, b):
                return f"{a/b:.2f}" if b else "-"
            row = [
                str(c),
                r(of["ttft_ms"]["avg"], sg["ttft_ms"]["avg"]),
                r(of["tpot_ms"]["avg"], sg["tpot_ms"]["avg"]),
                r(of["e2e_ms"]["avg"], sg["e2e_ms"]["avg"]),
                r(of["throughput_out_tok_per_s"], sg["throughput_out_tok_per_s"]),
            ]
            print("| " + " | ".join(row) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dir", nargs="?", default="results")
    args = ap.parse_args()
    by = load_all(args.result_dir)
    if not by:
        print(f"no results under {args.result_dir}", file=sys.stderr)
        return 1
    print(f"# 1P1D 对比: omniflow vs sglang\n")
    print(f"backends: {list(by.keys())}\n")
    emit_table(by)
    return 0


if __name__ == "__main__":
    sys.exit(main())
