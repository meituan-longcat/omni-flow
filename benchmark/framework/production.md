# Real serving endpoints

The Rust client can load exact HTTP bodies from JSONL and consume the production
SSE or graph NDJSON protocol. This does not replace the server graph or its resource
lifecycle. Existing empty/KV/history diagnostic modes remain available.

Supply one JSON object per line: the first `warmup` bodies are
warmup (`--warmup 0` disables that phase), followed by exactly `requests` measured bodies. Bodies are sent unchanged;
include distinct session IDs where independent requests are intended. Prepare actual
cache/history seed requests separately through the production API. A generated
prefix or an input length alone does **not** prove a cache hit.

Example for an existing OpenAI endpoint configured to expose `output_tokens` via
its supported extension fields:

```sh
omni-framework-benchmark \
  --url http://127.0.0.1:8181 --path /v1/chat/completions \
  --payloads requests.jsonl --protocol sse \
  --token-pointer /choices/0/delta/content --token-event output_tokens \
  --token-mode delta --expected-token-start 1 --output results \
  --concurrency 128 --requests 512 --warmup 128 \
  --stream-items 256 --stream-start 1 --timeout 600
```

For native SGLang `/generate`, use `--token-pointer /output_ids` and
`--token-mode cumulative`, omitting `--token-event`. Check the deployed endpoint's
actual cumulative/delta setting; the client rejects changed or regressed cumulative
IDs. For the native graph NDJSON protocol, use `--protocol ndjson` and the actual
route, `--token-pointer /data/output_tokens --token-mode delta`.

`--stream-items` is the required generated token count. `--stream-start` only
validates the legacy empty-graph sequence; production mode records actual IDs. Optional `--expected-token-start` validates a
consecutive output sequence and rejects duplicate/reordered delta IDs; omit it for
unmasked model output.
Token accounting uses explicit IDs, never text chunks or SSE message counts.
TTFT ends at the first explicit token event; TPOT excludes the whole first token
batch from its denominator. A single output batch has null TPOT. SSE requires
`[DONE]`; NDJSON requires `kind=finish` and the exact graph marker
`data.__system_finish__=[]`. A business finish carries no physical completion
proof. Invalid marker values or marker placement, error frames, mismatched final
token IDs, duplicate terminal frames and frames after physical completion fail.
The shared client declares the exact terminal JSON constraints, then still joins
HTTP EOF; a system marker before a truncated HTTP body does not pass. Truncated records, server
errors, missing terminal markers and wrong token totals fail the run.

The output retains exact request bodies and timestamped response frames. The
framework CLI is a body/event adapter over `benchmark/client`: its shared
Rust owner handles connections, warmup, admission, signals, deadlines, framing,
terminal recognition and transport drain. There is no second HTTP or framing
implementation. The upstream `--plan`, `--ws-plan`, `--grpc-script` and
`--serve-queue` CLI modes remain available.

The client preloads/parses request JSONL before execution. The shared timing
identity is `rust-client-send-to-drain-v1` with `CLOCK_MONOTONIC` on the client host.
Request start follows body/header/connection preparation and immediately precedes
HTTP send; explicit-token TTFT uses the shared event's arrival time, TPOT excludes
the complete first token batch, and EOF uses the shared transport-drained boundary.
Application token/schema validation and compatibility artifact conversion run in
Rust after IO has drained, using the recorded arrival clocks. Initialization,
warmup and final connection cleanup have separate raw-report boundaries.

The shared owner initializes connections once, reuses eligible connections and
performs fixed warmup waves before the bounded measured phase. This replaces the
old framework client's per-phase connection barrier and warmup scheduling; compare
only matched arrival schedules and timing identities. Production warmup zero stays
zero. Seed remains a separate real serving invocation; body/session/step values are
not manufactured by the client. `OMNI_FLOW_FIRST_OUTPUT_DIAGNOSTICS=1` enables
arrival/parse probes; `0`, false and an absent value do not.

`native-framework/plan.json` records framing and immutable bodies;
`native-framework/events.json` retains the complete shared report, including
transport errors/interruption/lifecycle errors. `requests.jsonl` retains all parsed
frames, actual token counts, exact session identity, and both native and protocol
failures. Per-frame and response byte bounds are explicit in the plan. Independent
history range-read correctness calls are not generation TTFT/TPOT samples. CPU tokenization/model numerical work masked by a server hook must be
reported separately; hook measurements are not full-model accuracy/latency results.
