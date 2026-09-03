#!/usr/bin/env bash
set -euo pipefail

: "${EVAL_DIR:?set EVAL_DIR to the evaluation toolkit directory}"
: "${REF:?set REF to the reference transcript file}"
OUT_DIR=/tmp/tingxie_cer
mkdir -p "$OUT_DIR"

# output.json (key text) + ref text  ->  hyp jsonl
python3 -c "import json,sys; ref={sp[0]:sp[1] for line in open(sys.argv[1],encoding='utf-8') if line.strip() and len(sp:=line.rstrip('\n').split(None,1))==2}; w=open(sys.argv[3],'w',encoding='utf-8'); [w.write(json.dumps({'dataset':'tingxie_2604','key':(sp:=line.rstrip('\n').split(None,1))[0],'ref':ref.get(sp[0],''),'hyp':(sp[1] if len(sp)>1 else ''),'lang':'zh'},ensure_ascii=False)+'\n') for line in open(sys.argv[2],encoding='utf-8') if line.strip()]; w.close()" "$REF" output.json "$OUT_DIR/hyp.rank0.jsonl"

# 计算指标（等价于 run_eval_all.sh 里的那行 compute_metrics.py 调用）
python3 "$EVAL_DIR/compute_metrics.py" --hyp_jsonl "$OUT_DIR/hyp.rank0.jsonl" --out_dir "$OUT_DIR"
