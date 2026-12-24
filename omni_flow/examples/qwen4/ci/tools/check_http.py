"""Exercise deployed text Graph, catalog, causal history and disconnect/recovery."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import time
import urllib.error
import urllib.request
import uuid

from omni_flow.utils.client.batch import http_spec, openai_result, run_sequences


def _post_chat_sync(base: str, model: str, messages: list, *, max_tokens: int = 32, timeout_s: float = 180.0) -> tuple[str, float]:
    payload = json.dumps({
        'model': model,
        'messages': messages,
        'temperature': 0,
        'max_tokens': max_tokens,
        'chat_template_kwargs': {'enable_thinking': False},
        'stream': False,
    }).encode('utf-8')
    req = urllib.request.Request(
        f'{base}/v1/chat/completions',
        data=payload,
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode('utf-8'))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode('utf-8', errors='replace')
        raise RuntimeError(f'HTTP {exc.code} from {req.full_url}: {err_body}') from exc
    text = body['choices'][0]['message']['content']
    assert isinstance(text, str) and text.strip(), body
    return text, time.monotonic() - started


def _make_solid_png_b64(width: int, height: int, color: tuple[int, int, int]) -> str:
    from PIL import Image

    img = Image.new('RGB', (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('ascii')


def _run_extra_epd_checks(
    base: str,
    model: str,
    *,
    check_multimodal: bool,
    check_long_fallback: bool,
    check_reverse_feedback: bool = False,
    check_large_multimodal: bool = False,
    check_mixed_burst: bool = False,
) -> dict:
    extra: dict = {}
    if check_long_fallback:
        long_prompt = (
            'Carefully read the following facts: The secret code is BLUE-FALCON-42. '
            + ('Background context sentence about distributed inference scheduling and cache-aware routing. ' * 25)
            + 'Question: What is the secret code mentioned at the beginning?'
        )
        cold_text, cold_s = _post_chat_sync(base, model, [{'role': 'user', 'content': long_prompt}], max_tokens=48)
        assert 'BLUE-FALCON-42' in cold_text or '42' in cold_text, cold_text
        warm_text, warm_s = _post_chat_sync(base, model, [{'role': 'user', 'content': long_prompt}], max_tokens=48)
        assert 'BLUE-FALCON-42' in warm_text or '42' in warm_text, warm_text
        extra['long_fallback'] = {
            'cold_text': cold_text,
            'cold_elapsed_s': cold_s,
            'warm_text': warm_text,
            'warm_elapsed_s': warm_s,
        }
    if check_reverse_feedback:
        shared_doc = (
            '=== RELEASE ARCHITECTURE SUMMARY ===\n'
            'Service Alpha: The HTTP gateway listens on port 8443 in region us-west-2.\n'
            'Service Beta: The metrics exporter listens on port 9102 in region eu-central-1.\n'
            + ''.join(
                f'Section {idx:02d}: Distributed heterogeneous EPD inference routes short and warm prefixes '
                f'to TP=2 short prefill while routing cold long prefixes to QCP=2 long prefill, then '
                f'streams KV and hybrid linear states to TP=1 decode and feeds cold prefixes back.\n'
                for idx in range(1, 38)
            )
        )
        turn1_text, turn1_s = _post_chat_sync(
            base,
            model,
            [{'role': 'user', 'content': shared_doc + '\nQuestion 1: Which port does Service Alpha listen on? Reply briefly.'}],
            max_tokens=48,
        )
        assert '8443' in turn1_text, turn1_text
        turn2_text, turn2_s = _post_chat_sync(
            base,
            model,
            [{'role': 'user', 'content': shared_doc + '\nQuestion 2: Which port does Service Beta listen on? Reply briefly.'}],
            max_tokens=48,
        )
        assert '9102' in turn2_text, turn2_text
        extra['reverse_feedback'] = {
            'turn1_text': turn1_text,
            'turn1_elapsed_s': turn1_s,
            'turn2_text': turn2_text,
            'turn2_elapsed_s': turn2_s,
        }
    if check_multimodal:
        b64 = _make_solid_png_b64(224, 224, (220, 30, 30))
        mm_text, mm_s = _post_chat_sync(
            base,
            model,
            [{
                'role': 'user',
                'content': [
                    {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{b64}'}},
                    {'type': 'text', 'text': 'What solid color is this image? Reply in one word.'},
                ],
            }],
            max_tokens=32,
        )
        extra['multimodal'] = {'text': mm_text, 'elapsed_s': mm_s}
    if check_large_multimodal:
        large_b64 = _make_solid_png_b64(1024, 1024, (30, 80, 220))
        large_text, large_s = _post_chat_sync(
            base,
            model,
            [{
                'role': 'user',
                'content': [
                    {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{large_b64}'}},
                    {'type': 'text', 'text': 'What single dominant color is this image? Reply in one word.'},
                ],
            }],
            max_tokens=32,
        )
        assert 'blue' in large_text.lower(), large_text
        extra['large_multimodal'] = {'text': large_text, 'elapsed_s': large_s}
    if check_mixed_burst:
        warm_prefix = (
            'Warm burst prefix: verification key is GAMMA-4401-NOVA.\n'
            + ('Distributed KV cache sharing across heterogeneous prefill and decode pools. ' * 45)
        )
        _post_chat_sync(base, model, [{'role': 'user', 'content': warm_prefix + '\nState the verification key.'}], max_tokens=24)
        burst_prompts = (
            [f'Compute {20 + idx} + {30 + idx}. Answer with only the number.' for idx in range(8)]
            + [warm_prefix + f'\nBurst follow-up {idx}: State the verification key.' for idx in range(4)]
            + [
                f'Cold burst doc #{idx}: secret is DELTA-{9100 + idx}-LYNX.\n'
                + (f'Context line {idx} for cold long prefill routing under concurrency. ' * 45)
                + '\nState the secret verbatim.'
                for idx in range(4)
            ]
        )
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [
                pool.submit(_post_chat_sync, base, model, [{'role': 'user', 'content': text}], max_tokens=32)
                for text in burst_prompts
            ]
            results = [fut.result() for fut in futures]
        extra['mixed_burst'] = {
            'count': len(results),
            'elapsed_s': time.monotonic() - started,
        }
    if any((check_multimodal, check_long_fallback, check_reverse_feedback, check_large_multimodal, check_mixed_burst)):
        with urllib.request.urlopen(f'{base}/resources/snapshot', timeout=15) as resp:
            snap = json.loads(resp.read().decode('utf-8'))
        assert snap.get('success') is True, snap
        extra['snapshot_roles'] = {
            r.get('role') or r.get('name'): (r.get('summary') or {}).get('replicas', len(r.get('instances', [])))
            for r in snap.get('roles', [])
        }
    return extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8181')
    parser.add_argument('--model', default='qwen4-35b-a3b')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-multimodal', action='store_true')
    parser.add_argument('--check-long-fallback', action='store_true')
    parser.add_argument('--check-reverse-feedback', action='store_true')
    parser.add_argument('--check-large-multimodal', action='store_true')
    parser.add_argument('--check-mixed-burst', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / 'http.json'
    result_path.unlink(missing_ok=True)
    base = args.url.rstrip('/')
    model = args.model
    session = 'http-ci-' + uuid.uuid4().hex
    prompt = [{'role': 'user', 'content': 'What is 2 + 2? Answer with only the number.'}]

    def get(route):
        return dict(url=base+route,method='GET',headers={},body=b'',framing='json',terminal=None)

    def chat(messages, *, stream=False, disconnect=False, identity=session):
        payload = dict(model=model,messages=messages,session_id=identity,temperature=0,
            max_tokens=1024 if disconnect else 128,chat_template_kwargs={'enable_thinking':False},stream=stream)
        spec = http_spec(base+'/v1/chat/completions',payload)
        if not stream:
            spec.update(framing='json',terminal=None,output_json_pointers=['/choices/0/message/content'])
        if disconnect: spec['disconnect_after_output'] = True
        return spec

    first = chat(prompt)
    first['output_contract'] = dict(json_pointer='/choices/0/message/content',remove_whitespace=True,equals='4')
    history = prompt + [{'role':'assistant','content':''},
        {'role':'user','content':'Add one to your previous answer. Answer with only the number.'}]
    continuation = chat(history)
    continuation['response_bindings'] = [dict(source_request=0,
        source_json_pointer='/choices/0/message/content',destination_json_pointer='/messages/1/content')]
    sequences = [[first,chat(prompt,stream=True),continuation]]
    sequences.extend([[chat(prompt,identity=f'{session}-{i}')] for i in range(4)])
    sequences.append([chat([{'role':'user','content':'Count from 1 to 500, one number per line.'}],
        stream=True,disconnect=True,identity=session+'-cancel'),chat(prompt,identity=session+'-cancel')])
    native = run_sequences(sequences,[[get('/health'),get('/webui/config'),get('/v1/models')]],
        concurrency=2,warmup_concurrency=1,timeout_s=180,
        sequence_stages=[[0],[1,2,3,4],[5]],directory=args.output/('native-'+uuid.uuid4().hex))
    def response(row):
        if row.get('error'): raise RuntimeError(row['error'])
        return json.loads(b''.join(base64.b64decode(event['data_base64']) for event in row['events']))
    warmup = sorted(native['warmup'],key=lambda row:int(row['id'].rsplit('-',1)[1]))
    assert len(warmup)==3 and response(warmup[0])['status']=='healthy'
    catalog = response(warmup[1])
    assert any(row['id']==model for row in catalog['models'])
    assert any(row['id']==model for row in response(warmup[2])['data'])
    records=[]
    rows={int(row['id'].rsplit('-',1)[1]):row for row in native['requests']}
    assert native['passed'] and len(rows)==9, native
    for index in range(9):
        row=rows[index];stream=index in (1,7);disconnect=index==7
        if stream:
            value=openai_result(row);assert value['ok'],value;text=value['text']
        else: text=response(row)['choices'][0]['message']['content']
        assert isinstance(text,str) and text.strip(),text
        records.append(dict(text=text,stream=stream,disconnected=disconnect,
            elapsed_s=(row['drained_ns']-row['start_ns'])/1e9))
    assert records[0]['text'].strip()=='4',records[0]
    assert records[1]['text']==records[0]['text'],records[:2]
    assert records[2]['text'].strip()=='5',records[2]
    assert all(row['text']==records[0]['text'] for row in records[3:7]),records[3:7]
    assert records[8]['text']==records[0]['text'],records[8]
    extra = _run_extra_epd_checks(
        base,
        model,
        check_multimodal=args.check_multimodal,
        check_long_fallback=args.check_long_fallback,
        check_reverse_feedback=args.check_reverse_feedback,
        check_large_multimodal=args.check_large_multimodal,
        check_mixed_burst=args.check_mixed_burst,
    )
    payload = dict(
        passed=True,
        records=records,
        catalog=catalog,
        native_events=native['raw_events_file'],
        timing_identity=native['timing_identity'],
    )
    if extra:
        payload['epd_checks'] = extra
    result_path.write_text(json.dumps(payload, indent=2) + '\n')
    print('PASS catalog, Graph HTTP, SSE, multi-turn, concurrent repeat and disconnect/recovery')


if __name__ == '__main__':
    main()
