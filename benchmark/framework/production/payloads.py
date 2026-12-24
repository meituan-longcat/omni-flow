#!/usr/bin/env python3
"""Generate real HTTP request bodies only; the existing Rust client sends them.

Seed requests finish through production callbacks. Append uses the existing
step contract to remove the seed's generated token before adding 4096 IDs.
No requests, MM operations, cursor creation or fake completion are performed.
"""
import argparse
import json
from pathlib import Path
import random


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--sessions', type=int, default=1)
    p.add_argument('--session-prefix', default='production-history')
    p.add_argument('--seed-rows', type=int, default=61440)
    p.add_argument('--append-rows', type=int, default=4096)
    p.add_argument('--decode', type=int, default=256)
    p.add_argument('--vocab-size', type=int, required=True)
    p.add_argument('--bos-id', type=int, required=True)
    p.add_argument('--random-seed', type=int, default=20261124)
    p.add_argument('--seed-policy', choices=('shared', 'independent'), default='shared',
                   help='shared token prefix permits real content reuse; every session still seeds through production')
    p.add_argument('--model', default='deepseek-v2-llm-only-chat')
    a = p.parse_args()
    if min(a.sessions, a.seed_rows, a.append_rows, a.decode) < 1:
        p.error('all workload sizes must be positive')
    if not 0 <= a.bos_id < a.vocab_size <= 2147483648:
        p.error('require 0 <= bos-id < vocab-size <= int32_max+1')
    if a.vocab_size < 2:
        p.error('need at least one non-BOS token')
    a.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.random_seed)

    def ids(n):
        # graph.py strips a leading BOS on append; exclude it to keep exact rows.
        result = []
        for _ in range(n):
            value = rng.randrange(a.vocab_size - 1)
            result.append(value + (value >= a.bos_id))
        return result

    seed, append, expected = [], [], []
    shared_seed = ids(a.seed_rows) if a.seed_policy == 'shared' else None
    for index in range(a.sessions):
        sid = f'{a.session_prefix}-{index:06d}'
        common = dict(model=a.model, stream=True, session_id=sid)
        seed.append(dict(common, step=0,
            input_ids=shared_seed if shared_seed is not None else ids(a.seed_rows),
            sampling_params=dict(max_new_tokens=1, temperature=0.0, top_k=1, ignore_eos=True)))
        append.append(dict(common, step=a.seed_rows, input_ids=ids(a.append_rows),
            sampling_params=dict(max_new_tokens=a.decode, temperature=0.0, top_k=1, ignore_eos=True)))
        expected.append(dict(session_id=sid, seed_input_rows=a.seed_rows,
            seed_generated_rows=1, truncate_before_append=a.seed_rows,
            append_input_rows=a.append_rows, total_input_rows=a.seed_rows+a.append_rows,
            required_kv_prefix=a.seed_rows, generated_rows=a.decode))
    for name, rows in [('seed', seed), ('append', append), ('expected', expected)]:
        (a.out / f'{name}.jsonl').write_text(''.join(json.dumps(row, separators=(',', ':'))+'\n' for row in rows))
    (a.out / 'manifest.json').write_text(json.dumps(dict(
        endpoint='/v1/chat/completions', payload_only=True, random_seed=a.random_seed,
        sessions=a.sessions, vocabulary=a.vocab_size, excluded_leading_bos=a.bos_id,
        seed_policy=a.seed_policy,
        seed_before_append=True, require_seed_final_receipts=True,
        require_native_observed_prefix=True,
        step_contract='top-level request control; entry passthrough required; parser strips nested fallback from engine sampling',
        note='Embedding density follows actual role input_embedding_lookup configuration; payload IDs alone do not create tensors.'), indent=2)+'\n')


if __name__ == '__main__':
    main()
