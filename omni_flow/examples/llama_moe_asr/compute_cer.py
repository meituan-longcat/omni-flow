#!/usr/bin/env python3
"""
计算 CER（字符错误率）
用法:
    python compute_cer.py <ref_file> <hyp_file>

文件格式（与 wav.scp 相同）:
    utt_id  文本内容
"""
import sys
import re


def load_scp_text(path):
    data = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            if not line.strip():
                continue
            parts = line.split(None, 1)
            utt_id = parts[0]
            text = parts[1] if len(parts) > 1 else ''
            data[utt_id] = text
    return data


def normalize(text):
    """去除空格、标点，转小写（英文），保留中文字符和字母数字"""
    # 去掉全角/半角标点和空白
    text = re.sub(r'[\s\u3000]+', '', text)
    text = re.sub(
        r'[，。！？、；：""''（）【】《》〈〉「」『』…—～·,.!?;:\'"()\[\]{}<>]',
        '', text
    )
    return text.lower()


def edit_distance(r, h):
    """计算两个字符列表之间的编辑距离（插入/删除/替换各计 1）"""
    n, m = len(r), len(h)
    # 滚动数组节省内存
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        for j in range(1, m + 1):
            if r[i - 1] == h[j - 1]:
                curr[j] = prev[j - 1]
            else:
                curr[j] = 1 + min(prev[j],    # 删除
                                   curr[j - 1], # 插入
                                   prev[j - 1]) # 替换
        prev = curr
    return prev[m]


def compute_cer(ref_file, hyp_file):
    refs = load_scp_text(ref_file)
    hyps = load_scp_text(hyp_file)

    total_chars  = 0
    total_errors = 0
    missing      = 0
    details      = []  # (utt_id, ref_chars, hyp_chars, errors, cer)

    for utt_id, ref_text in refs.items():
        ref_norm = normalize(ref_text)
        if utt_id not in hyps:
            # 整条缺失，算作全部删除错误
            missing += 1
            err = len(ref_norm)
            total_chars  += len(ref_norm)
            total_errors += err
            details.append((utt_id, len(ref_norm), 0, err, 1.0))
            continue

        hyp_norm = normalize(hyps[utt_id])
        err = edit_distance(list(ref_norm), list(hyp_norm))
        n   = len(ref_norm)
        cer = err / n if n > 0 else (0.0 if len(hyp_norm) == 0 else 1.0)

        total_chars  += n
        total_errors += err
        details.append((utt_id, n, len(hyp_norm), err, cer))

    overall_cer = total_errors / total_chars if total_chars > 0 else 0.0

    # ── 打印汇总 ──────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  REF : {ref_file}")
    print(f"  HYP : {hyp_file}")
    print(f"{'='*60}")
    print(f"  总句数      : {len(refs)}")
    print(f"  HYP 缺失句  : {missing}")
    print(f"  总字符数    : {total_chars}")
    print(f"  总错误数    : {total_errors}")
    print(f"  整体 CER    : {overall_cer*100:.2f}%")
    print(f"{'='*60}\n")

    # ── 打印 worst-10 ─────────────────────────────────────────
    worst = sorted(details, key=lambda x: x[4], reverse=True)[:10]
    print("Top-10 CER 最高句:")
    print(f"  {'utt_id':<40} {'ref_len':>7} {'hyp_len':>7} {'errors':>7} {'CER':>7}")
    print("  " + "-" * 72)
    for utt_id, rn, hn, err, cer in worst:
        print(f"  {utt_id:<40} {rn:>7} {hn:>7} {err:>7} {cer*100:>6.1f}%")
    print()

    return overall_cer


if __name__ == '__main__':
    if len(sys.argv) != 3:
        print(f"用法: python {sys.argv[0]} <ref_file> <hyp_file>")
        sys.exit(1)
    compute_cer(sys.argv[1], sys.argv[2])
