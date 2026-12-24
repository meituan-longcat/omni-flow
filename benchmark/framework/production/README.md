# Production HTTP workload

This entry uses the original deployment, HTTP Rust client, graph, native
GenerateOwner, request cache, KV/history provider, publication receipts and
shutdown fences. The plugin replaces only numerical `model.forward` inside
SGLang's original forward lifecycle. It loads the real model/weights and keeps
the original sampler and embedding lookup. This is a framework measurement,
not model accuracy validation.

The mask supports unquantized full MLA BF16/F16 storage, one participant and
disabled CUDA graphs. Unsupported geometry/layouts fail. It writes actual GPU
KV rows and validates the actual pool capacity. No model name selects its
algorithm. The configuration generator targets the existing LLM example as a
workload declaration; it does not install substitute roles or lifecycle code.

## Prepare a matching environment

Set `OMNI_FLOW_SOURCE_DIR` to the frozen checkout and source a matching native
bundle environment through `PRODUCTION_ENV`. Do not combine Python from a dirty
checkout with older native libraries. Record source, SGLang and all seven native
component hashes. The validated SGLang interface is commit
`941803bf66e70209f05d9416d89d0644b7e516a3`.

`PRODUCTION_DIAGNOSTICS=true` enables the existing probes in the launcher/MM
as well as the configured roles. Role-only settings omit MM prefix/allocation
timings. OFF runs require diagnostic variables to be absent and fail validation
if inherited switches would contaminate the measurement.

```bash
export PRODUCTION_ENV=/your/frozen/env.sh
source "$PRODUCTION_ENV"
tools="$OMNI_FLOW_SOURCE_DIR/benchmark/framework/production"
export PRODUCTION_PLUGIN_DIR="$PWD/production-plugin"
python -m pip install --no-deps --no-build-isolation --target "$PRODUCTION_PLUGIN_DIR" "$tools/plugin"
export PRODUCTION_PLAN_DIR="$PWD/history-c1-config"
python "$tools/prepare_config.py" --source "$OMNI_FLOW_SOURCE_DIR" \
  --plugin "$PRODUCTION_PLUGIN_DIR" --output "$PRODUCTION_PLAN_DIR" \
  --history --random-dense-input --input-content-seed 17 --verify-random-input --verify-writes --trace-batches --diagnostics
```

The overlay declares page64, 10000 usable GPU KV pages, max running 128, context
66048 (including engine reserves), prompt 65536 and decode 256. KV CPU/SSD tiers
are disabled. History declares 160000 Host pages; this is addressable capacity,
not RSS. `--history` retains the original history graph with input embedding
lookup disabled. `--random-dense-input` explicitly enables native preprocessing
in the original parse Forward and writes an audited derivative graph that adds
only existing tensor facets to the original generate inputs. Without this flag,
ordinary parse has no random generation, extra MM read or write. Without
`--history`, the original KV-only graph is used.

## Real 60K seed and 4K append

```bash
payloads="$PWD/history-c1-payloads"
python "$tools/payloads.py" --out "$payloads" --sessions 1 \
  --session-prefix history-c1 --vocab-size 102400 --bos-id 100000
export PRODUCTION_LOG="$PWD/history-c1.log"
export OMNI_FLOW_ENTRY_PORT=18181 REDIS_PORT=16379
export OMNI_FLOW_SHM_PREFIX=/dev/shm/omni_history_c1
export PRODUCTION_VERIFY_WRITES=true PRODUCTION_TRACE_BATCHES=true PRODUCTION_DIAGNOSTICS=true
bash "$tools/run.sh"
```

Run requests from another shell with the same environment, after `/health`
returns 200. Set `client` to the matching `omni-framework-benchmark` Rust binary:

```bash
"$client" --url http://127.0.0.1:18181 --path /v1/chat/completions \
  --payloads "$payloads/seed.jsonl" --protocol sse \
  --token-pointer /choices/0/delta/content --token-event output_tokens \
  --token-mode delta --expected-token-start 1 --output seed-result \
  --concurrency 1 --requests 1 --warmup 0 --stream-items 1 --stream-start 1 --timeout 600
"$client" --url http://127.0.0.1:18181 --path /v1/chat/completions \
  --payloads "$payloads/append.jsonl" --protocol sse \
  --token-pointer /choices/0/delta/content --token-event output_tokens \
  --token-mode delta --expected-token-start 1 --output append-result \
  --concurrency 1 --requests 1 --warmup 0 --stream-items 256 --stream-start 1 --timeout 600
```

The first request genuinely commits 61440 input rows and one sampled row.
The same session's second request supplies only 4096 IDs with top-level
`step:61440`; the original truncate contract removes the seed's sampled row.
The actual model input must be 65536 and observed KV prefix 61440. IDs exclude
the example's leading BOS transformation. Payload generation does no MM IO,
cursor creation or cache seeding itself.

Input content with `--random-dense-input` is a **random dense tensor**, not a
model token embedding or a final transformer hidden state. Its dtype and width
come from the existing request-cache input schema. The feature currently
requires exactly one floating input field with one trailing width; unsupported
or ambiguous declarations fail preparation. The native implementation accepts
BF16/F16/F32/F64, checks context and byte bounds at startup, and uses the existing
CPU lane and OutputBridge owned Futures. Tensor bytes never travel as JSON.
The parser preserves its original token IDs; aligned pad IDs must equal them,
while an explicitly supplied distinct same-length hash identity is preserved.

`max_rows` bounds the complete context (`request_step + current rows`), not only
the current tensor. Exact-ID payloads supply no repeated BOS, so only this dense
workload graph explicitly sets `strip_bos_on_append=False`; ordinary production
graph defaults remain unchanged. The explicit step is used as a content offset,
not as a fabricated history cursor. Configured seed plus absolute element
position determines finite random bytes: equal seed/position across sessions
produces equal content. This is reproducible data, not independent session
sampling or an identity-dependent optimization.

All generation and transport are **inside TTFT**. Native parse projects IDs
before their normal publication; it does not publish then read them back just
to create tensor content. Payload chunks are bounded by actual dtype/width and
the shared32MiB ABI frame. BF16[4096,2048] fits one16MiB chunk; the real61440-row
seed uses multiple native publishes and existing concatenate_rows with actual
MM copy/completion. Seed preparation and concatenation costs are reported
separately. The original tmp request owner keeps partial/completed sources until
graph ACK or real failure/cancel cleanup; the generator has no history allocator,
cursor, ownership registry or lifecycle. Generate's normal sample outputs,
history feedback and publication receipts remain active.

When first-output diagnostics are enabled, one `[detail.entry.dense_input]`
record per parsed frame reports local identity projection, generation-await,
publish-await, concatenation and total wall time. These include queues and
native service work, not pure CPU/GPU copy. The RAII record marks incomplete
cancellation/failure and is not a physical completion receipt. OFF neither
hashes tensor contents nor samples clocks for these records.

**Validation status:** this random-input revision is not yet compiled or
validated with real MM. Previous successful C1 content checks used the retired
embedding-lookup input path and do not validate this revision. HTTP success is
insufficient because masked forward does not consume input values. A separate
correctness read must compare the complete newly published `[61440,65536)`
16MiB interval against the deterministic source, verify dtype/shape/nonzero
content and preserve the original61440 token/hash prefix. It must use original
session read leases and close them after real IO; it cannot fabricate published
rows. Existing bounded tail-read only returns≤256KiB and does not by itself
prove this full range. `--verify-random-input` declares a separate `read_history_digest` graph and
fixed POST `/verify/history` route. Only that plan is exposed; request and
session resource identity come from the original graph owner, never the read
body. Its strict bounded `range_digest` service uses the existing provider and
snapshot cleanup. Ordinary performance graphs omit this flag and route.
The new revision still requires the focused native/MM/HTTP gates and real C1.

After real seed and append complete, prepare the independent read payload:

```bash
python "$tools/verify_range.py" --plan "$plan/plan.json" \
  --seed "$payloads/seed.jsonl" --append "$payloads/append.jsonl" \
  --session "$session" --field "$input_field" --write-request "$payloads/read.jsonl"
"$native/rust-client" --url http://127.0.0.1:8181 --path /verify/history \
  --payloads "$payloads/read.jsonl" --protocol ndjson \
  --token-pointer /data/history_digest/spec/shape --token-mode delta \
  --output "$read_result" --concurrency 1 --requests 1 --warmup 0 \
  --stream-items 2 --stream-start 1 --timeout 600
python "$tools/verify_range.py" --plan "$plan/plan.json" \
  --seed "$payloads/seed.jsonl" --append "$payloads/append.jsonl" \
  --session "$session" --field "$input_field" --result "$read_result/requests.jsonl" \
  --output "$read_result/content-verification.json"
```

The offline verifier independently reconstructs every PRNG byte at the absolute
append position and hashes original token/hash identities as little-endian
signed 128-bit values. It needs NumPy and BLAKE3 (`blake3` package or explicit
`--hash-command`). An offline stdin helper source `blake3_stdin.rs` can link the
pinned build's `libblake3` via rustc; it performs no HTTP or resource operations.
Readback and hashing are correctness costs and are excluded from normal runs.
The `spec/shape` pointer counts two integer dimensions only to satisfy the
existing Rust stream client; the saved full response is independently checked.

Before stopping the service, preserve the existing buffers:

```bash
python "$tools/export_snapshots.py" --launch-log "$PRODUCTION_LOG" \
  --requests-jsonl seed-result/requests.jsonl \
  --requests-jsonl append-result/requests.jsonl --output snapshots
python "$tools/analyze_snapshots.py" --snapshots snapshots \
  --requests-jsonl seed-result/requests.jsonl \
  --requests-jsonl append-result/requests.jsonl --llm-log "$PRODUCTION_LOG" \
  --output analysis
python "$tools/analyze_stages.py" --joined-ingress analysis/joined.json \
  --llm-log "$PRODUCTION_LOG" --output stages
```

Correlate by PID and original `gc_id`, not session alone. Export completeness
and zero active counters are not physical drain proofs. Stop the foreground
launcher using Ctrl+C (or TERM its exact owned CLI PID) and require the original
`Launch Role process drain confirmed` and `Launch MM process drain confirmed`
messages, launcher exit0 and closed endpoint. Do not broadly kill shared Ray
or unrelated processes.

`analyze_stages.py` partitions client TTFT through the original generate call's
first preparation and first scheduler response, retaining nested history/KV
windows separately. It rejects missing identities or malformed stage logs;
later preparation activations cannot overwrite the first-output boundary.
Both analyzers run offline and add no Python work to the measured request path.

## Performance and C128

Generate a fresh plan without `--verify-writes`, `--trace-batches`,
or `--diagnostics`; set all three launcher validation
flags to `false` and **unset** diagnostic environment variables. Never treat
readback/hash/trace overhead as an optimization result. Report seed cost
separately. Preserve end-to-end TTFT and TPOT as well as nested stage windows;
do not add nested timers twice or call reported forward a pure GPU kernel.

For 128 warmup  + 512 formal independent sessions, generate 640 payload pairs and
submit all 640 real seeds through HTTP before using append bodies with
`--warmup 128 --requests 512 --concurrency 128`. The generator defaults to a shared
real token prefix for actual KV reuse. Each session still needs a successful
real seed. History physical IDs include owner, request, producer, field and
page, so separate HTTP seeds do **not** deduplicate their history pages even
when token IDs match. The seed phase needs 615040 pages including one sampled
row per session. Completed appends require 657920 pages, exceeding the C1
configuration's 160000 pages. Use an explicitly declared larger capacity
(for example `--history-pages 700000`, approximately 172.57 GiB of total schema
address space), and verify actual allocation watermarks and peak usage before
accepting that run. This capacity is separate from the KV CPU-tier ratio and
must accompany results. Check every actual 61440 KV hit; never infer it from
shared inputs. No production HTTP branch/fork endpoint is assumed. Do not
fabricate session cursors to bypass seeding.

Earlier lookup-input C1 runs passed their content comparisons, successful Finish
and normal Role/MM drain. Those results do not cover random-input preprocessing.
The new revision, C128 capacity/sharing and model accuracy are separate gates;
this entry does not claim they have passed.

### Streaming timing boundaries

With lifecycle diagnostics enabled, the Rust generate owner emits one bounded `stream_timing` record per scheduler stream. It separates the first response from later responses and records count, interrupted count, total and maximum wall time for scheduler-next, receipt ingestion, output identity reads, cursor conversion, graph consumption/ACK, stop policy and scheduler-terminal join. These are serial owner windows, not GPU times; response count can differ from token count. The terminal join is not the final Data Flow publication fence. Diagnostics are observers and do not change cancellation, output batching, ownership or waits.

The existing numerical hook's `trace_batches` option additionally emits `production.mask.timing` with host monotonic boundaries for validation, KV write launches, logits launches and actual sleep wall time. GPU work may be asynchronous; sleep includes scheduling and interpreter reacquisition, while sampler and logging costs remain outside this window. Do not label the remainder GIL or GPU time without separate evidence. Normal performance runs keep both diagnostic options disabled.

`trace_batches` writes the existing batch line plus one timing line per successful numerical batch; it can perturb latency and is diagnostic only. The write host window includes readback when `verify_writes` is enabled. Failed numerical batches do not have a completed timing record; do not analyze successful records as a complete failed run. Rust `stream_timing` remains one aggregate record per stream, including exceptional exit.

With batch tracing, `production.sample.timing` additionally observes the original
`ModelRunner.sample` invocation without changing its return value or numerical
behavior. This is host-call wall time, not GPU kernel time; no CUDA join is added.
Startup batches without request owners are excluded. The extra log itself is
outside the measured sampling window but perturbs the surrounding run, so these
records are diagnostic only and must not be used as probe-off performance acceptance.

The same switch emits `production.boundary.timing` for the original generation
worker, complete model-runner forward, sample-generation adapter, input resolution
and external-result consumption. Outer `run_batch`/`process_result` and inner
`raw_forward` spans further separate engine preparation and output processing;
observing scheduler boundaries does not change scheduling or bring scheduler
policy into the optimization scope. Each record includes its thread, start/end,
batch cardinality and success flag. These calls can nest: use same-process,
same-thread interval subtraction to attribute a gap, never add their wall times.
Sample-generation includes any model-owned sample adapter and RequestCache
writeback after the inner sampler. Result consumption retains the original CUDA
copy-completion join; the observer adds none. Uncovered scheduler/output work
remains a mixed window, not evidence of GIL contention or MM blocking.

### Text input for staged benchmarks

For text-path measurements, prepare `messages` fixtures instead of transporting
64K integer `input_ids` arrays over HTTP:

```bash
python benchmark/framework/production/text_payloads.py \
  --checkpoint /path/to/checkpoint --model serving-model-name \
  --out /tmp/text-workload --requests 512 --tokens 65536 --prefix-tokens 61440
```

Run preparation in the built framework environment (`omni_flow_preprocess_rust`
required). This is an **offline** utility; it uses the production Rust
`RequestCodec`, template and tokenizer to check every rendered input length and
the shared token prefix. It creates formal `text.jsonl`, `client.jsonl` (128 warmup + 512 formal
requests by default, with separate warmup session IDs), and a hash/length manifest. Text
is reproducible random word sequences, not representative natural conversation.
The Rust HTTP benchmark client sends `client.jsonl` with `--payloads`; Entry performs
real Rust tokenization per request and retains its normal tmp-tensor output.
No `input_ids` or precomputed tokenization result is sent by the client.

A shared prefix establishes only the possible cache reuse. Real KV allocation
must report its observed hits; an empty-generate cutoff does not exercise KV.
Treat text input as a new workload, not a speedup over the old pretokenized JSON
baseline. Keep the chosen cutoff, delay, allocator settings, warmup and request
counts in the run record. `payloads.py` remains the explicit pretokenized
seed/append fixture for existing history range correctness tests; this text
utility does not silently reinterpret that incremental history protocol.

To isolate tokenization during a text-path benchmark, a benchmark build supports
`benchmark_fixed_token_tensor: {tokens: 65536, token_id: 1}` in the shared text
`parse_request` **graph config**. The HTTP client still sends text. This replaces
text/tokenization semantics with fixed I64 bytes and retains the original CPU
worker, tmp allocation/publication, cancellation and downstream lifetime. It
requires request-tmp output and rejects custom parsers, inline storage and dense
input hooks. It is not a production optimization or a KV hit-rate fixture: every
request has identical fixed token content. Omit the option for real tokenization;
non-benchmark builds reject it. Do not use this mask to claim model correctness.
