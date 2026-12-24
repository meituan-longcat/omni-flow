#!/usr/bin/env python3
"""Offline text fixture preparation; runtime requests are sent by the Rust client.

Uses the production Rust RequestCodec to verify rendered token lengths. Never
ships input_ids, bypasses tokenization, or asserts a cache hit from text alone.
"""
import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--requests', type=int, default=512)
    p.add_argument('--warmup', type=int, default=128)
    p.add_argument('--tokens', type=int, default=65536)
    p.add_argument('--prefix-tokens', type=int, default=61440)
    p.add_argument('--decode', type=int, default=256)
    p.add_argument('--seed', type=int, default=20261126)
    p.add_argument('--session-prefix', default='text-benchmark')
    a = p.parse_args()
    if not 0 < a.prefix_tokens < a.tokens or min(a.requests, a.decode) < 1:
        p.error('require 0 < prefix-tokens < tokens and positive counts')
    if not 0 <= a.warmup <= a.requests:
        p.error('require 0 <= warmup <= requests')
    from omni_flow_preprocess_rust import BatchTokenizer
    config = json.loads((a.checkpoint / 'tokenizer_config.json').read_text())
    template = config.get('chat_template')
    if not isinstance(template, str):
        p.error('checkpoint must declare a single chat template')
    tokenizer_json = (a.checkpoint / 'tokenizer.json').read_text()
    codec = BatchTokenizer(tokenizer_json, template, threads=1, max_batch_size=1)
    specials = {k: (v.get('content') if isinstance(v, dict) else v)
                for k, v in config.items() if k.endswith('_token') and v is not None}

    def encode(text):
        context = dict(specials, messages=[dict(role='user', content=text)],
                       add_generation_prompt=True)
        return json.loads(codec.process_batch([json.dumps(dict(context=context))])[0])['input_ids']

    rng = random.Random(a.seed)
    words = 'the time people work city water green blue road tree light book music river morning small large new old good world data system model memory request output'.split()
    # Random word sequences provide varied text, not a repeated single-token fill.
    def fit(prefix, target):
        parts = []
        count = len(encode(prefix))
        for _ in range(64):
            if count == target:
                return prefix + ''.join(parts)
            if count < target:
                parts.extend(' ' + rng.choice(words) for _ in range(target - count))
            elif parts:
                del parts[-min(len(parts), count - target):]
            else:
                raise ValueError('prefix exceeds requested token length')
            count = len(encode(prefix + ''.join(parts)))
        raise ValueError('could not construct exact length; refusing approximate load')

    a.out.mkdir(parents=True, exist_ok=False)
    try:
        shared = fit('Read the following records:', a.prefix_tokens)
        # Template suffix is not shared when new content is appended. Calibrate
        # the actual token prefix, rather than counting the closing template.
        for _ in range(8):
            left, right = encode(shared + ' apple'), encode(shared + ' river')
            common = next((n for n, (x, y) in enumerate(zip(left, right)) if x != y), min(len(left), len(right)))
            if common == a.prefix_tokens:
                break
            if common > a.prefix_tokens:
                raise ValueError('prefix overshoot; refusing a changed cache workload')
            shared = fit(shared, len(encode(shared)) + a.prefix_tokens - common)
        else:
            raise ValueError('could not calibrate token prefix')
        first = None
        minimum_common = a.tokens
        payload_hash = hashlib.sha256()
        with (a.out / 'text.jsonl').open('w') as output:
            for i in range(a.requests):
                text = fit(shared, a.tokens)
                ids = encode(text)
                assert len(ids) == a.tokens
                if first is None:
                    first = ids
                else:
                    common = next((n for n, (x, y) in enumerate(zip(first, ids)) if x != y), len(ids))
                    minimum_common = min(minimum_common, common)
                row = dict(model=a.model, stream=True, session_id=f'{a.session_prefix}-{i:06d}',
                           step=0, messages=[dict(role='user', content=text)],
                           sampling_params=dict(max_new_tokens=a.decode, temperature=0.0,
                                                top_k=1, ignore_eos=True))
                line = json.dumps(row, separators=(',', ':')) + '\n'
                payload_hash.update(line.encode())
                output.write(line)
        if a.requests > 1 and minimum_common != a.prefix_tokens:
            raise ValueError(f'expected common prefix {a.prefix_tokens}, got {minimum_common}')
        manifest = dict(input_format='messages', runtime_client='rust', runtime_tokenizer='rust',
                        preparation_only=True, requests=a.requests, tokens=a.tokens,
                        requested_prefix_tokens=a.prefix_tokens, observed_min_common_prefix=minimum_common,
                        common_full_pages_64=minimum_common // 64, seed=a.seed,
                        tokenizer_sha256=hashlib.sha256(tokenizer_json.encode()).hexdigest(),
                        template_sha256=hashlib.sha256(template.encode()).hexdigest(),
                        payload_sha256=payload_hash.hexdigest(),
                        cache_hits='must be measured from real allocation; shared text is not proof of hit')
        client_path = a.out / 'client.jsonl'
        with client_path.open('w') as client, (a.out / 'text.jsonl').open() as formal:
            for _ in range(a.warmup):
                row = json.loads(next(formal))
                row['session_id'] = 'warmup-' + row['session_id']
                client.write(json.dumps(row, separators=(',', ':')) + '\n')
            formal.seek(0)
            shutil.copyfileobj(formal, client)
        with client_path.open('rb') as client:
            client_hash = hashlib.file_digest(client, 'sha256').hexdigest()
        manifest.update(warmup=a.warmup, client_rows=a.warmup + a.requests,
                        client_payload_sha256=client_hash)
        (a.out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        print(json.dumps(manifest), flush=True)
    finally:
        codec.close()


if __name__ == '__main__':
    main()
