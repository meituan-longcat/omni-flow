#!/usr/bin/env python3
"""
verify_layerwise_publish.py —— 分层（按层）KV 发布功能的端到端日志校验助手。

用法：
  # 1) 起 PD 服务（两卡单机 PD，共享 MemoryManager）
  bash omni_flow/examples/deepseek_v2_llm_only/start_pd_1node.sh
  # 2) 发多轮请求，触发跨轮 KV prefix 复用（分层发布 + 订阅端分片预取）
  bash omni_flow/examples/deepseek_v2_llm_only/request_multi_round.sh
  # 3) 校验日志
  python omni_flow/data_flow/global_params_memory_pool/verify_layerwise_publish.py \
      omni_flow/examples/deepseek_v2_llm_only/omni_flow.log

校验点（对应 LAYERWISE_KV_PUBLISH.md）：
  [S1] 发布端入队：           [kv-publish] enqueue prefill ...
  [S2] 后台 worker 完成：      [kv-publish-worker] done(full)/done/cancelled ...
                              （chunk 模式为 done(full) layers=N；layer 模式为 done published=N/M）
  [S3] 分片累加→凑齐晋升：     [publish_partial][name] ... promoted=N/M
  [S4] 晋升即通知订阅端：      [preload] notify subscriber ...
  [S5] 订阅端预取完成：        [preload] done ...（有订阅者时才有）

退出码：0 = 关键信号（S1~S4）齐全；非 0 = 有缺失，打印诊断。
"""

import re
import sys
from collections import Counter

# (标签, 是否关键, 正则)
CHECKS = [
    ("S1_enqueue",   True,  re.compile(r"\[kv-publish\] enqueue prefill .*?rid=(\S+).*?pages=(\d+)")),
    # chunk 模式：done(full) ... layers=N；layer 模式：done/cancelled ... published=N/M。
    # done 是 done(full) 的前缀、cancelled 是 cancelled(before-full) 的前缀，故这两个
    # 词即可覆盖全部完成态，且不会误配 "[kv-publish-worker] error"。
    ("S2_worker",    True,  re.compile(r"\[kv-publish-worker\] (?:done|cancelled)")),
    ("S3_promote",   True,  re.compile(r"\[publish_partial\]\[(\w+)\].*?promoted=(\d+)/(\d+)")),
    ("S4_notify",    True,  re.compile(r"\[preload\] notify subscriber .*?session_id=(\S+)")),
    ("S5_preload",   False, re.compile(r"\[preload\] done name=(\S+) session_id=(\S+)")),
    # 反例：不该出现的错误
    ("ERR_worker",   None,  re.compile(r"\[kv-publish-worker\] error")),
    ("ERR_publish",  None,  re.compile(r"\[publish_partial\].*cannot derive")),
]


def main(path: str) -> int:
    counts: Counter = Counter()
    samples: dict = {}
    with open(path, "r", errors="ignore") as f:
        for line in f:
            for tag, _crit, rx in CHECKS:
                if rx.search(line):
                    counts[tag] += 1
                    samples.setdefault(tag, line.strip()[-200:])

    print("=" * 70)
    print("分层 KV 发布 端到端日志校验")
    print("=" * 70)
    ok = True
    for tag, crit, _rx in CHECKS:
        n = counts.get(tag, 0)
        if crit is True:
            mark = "OK " if n > 0 else "MISS"
            if n == 0:
                ok = False
            print(f"[{mark}] {tag:14s} x{n}")
            if n:
                print(f"        e.g. …{samples[tag]}")
        elif crit is False:
            print(f"[opt] {tag:14s} x{n} (有订阅者时才出现)")
        else:  # 反例
            if n > 0:
                ok = False
                print(f"[ERR] {tag:14s} x{n}  <-- 不应出现！")
                print(f"        e.g. …{samples[tag]}")
            else:
                print(f"[OK ] {tag:14s} x0 (无错误)")

    print("-" * 70)
    if ok:
        print("结论：关键信号 S1~S4 齐全且无错误 → 分层发布链路正常。")
    else:
        print("结论：存在缺失或错误，请对照 LAYERWISE_KV_PUBLISH.md 排查。")
        print("常见原因：enable_request_cache != 2；未走 prefill；订阅关系未建立。")
    print("=" * 70)
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
