# Native batch preprocessing

The consolidated model migration inventory, implementation boundaries, and
reference performance baseline are documented in
[MIGRATION_AND_BASELINE.md](MIGRATION_AND_BASELINE.md).

`omni_flow_preprocess_rust` lives with Compute Flow, separately from the
Control Flow runtime and the retained MemoryManager ZMQ extension.

## Configuration

```yaml
llm:
  max_running_requests: 16
  preprocess:
    threads: 4
    max_batch_size: 32
    max_wait_ms: 1
    template_mode: rust
```

All interfaces use the resolved `max_running_requests` budget independently.
The Role's Rust-owned Python callback pool has that many workers; there is no
`python_workers`, per-interface serial mode, affinity mode or concurrency override.
Session/resource locks remain the responsibility of the state-owning component.
`preprocess.threads` controls a **different**, GIL-free Rayon compute pool. Increasing
the request budget does not automatically increase tokenizer CPU parallelism.
The bounded tokenizer mailbox defaults to the Role request budget. Full mailboxes
wait outside the GIL; they do not allocate an unbounded backlog or fall back to Python.

## Entry execution and model policies

```text
graph request admission
  → Rust request materialization using the original MM service
  → example Rust RequestParser policy / shared text or multimodal policy
  → native template + tokenizer worker
  → typed graph outputs with original request identity
```

Entry graph nodes declare a native implementation. Startup Python exports
immutable tokenizer/template/model assets; request-time Python parsing and the
Entry process pool are removed. A custom Python parsing override that would be
silently bypassed is rejected at startup. Implement model input semantics in its
example Rust crate and reuse the shared graph adapter, IO and runtime owner.

Graph-call result bindings own request-local text/reasoning/tool decoding.
`graph_results.<call>.decode_text` can disable conversion; there is no separate
send-result or detokenizer graph node. Cancellation and SystemFinish retire the
same request-owned formatter through the original graph owner.

The legacy `RequestParsingMixin` remains for model Compute helpers and
reference tests, not as an Entry runtime fallback. The historical benchmark
notes linked above describe the pre-migration baseline. Current boundaries and
validation are in [MIGRATION_AND_BASELINE.md](MIGRATION_AND_BASELINE.md).

The native `BatchTokenizer.process_batch` API accepts JSON jobs with either
`text` or `context` (messages, special tokens, template variables), and returns
one JSON result per input, in input order. Results contain `text`, `input_ids`,
`render_ns`, `encode_ns`, or an isolated `error`. `submit_wait(job)` feeds
the native microbatcher and waits on a shared native promise without the GIL.
Only explicit `submit(job, Future)` callers retain a Python completion callback.
Production Python item hooks use `NativeRequestTokenizer`;
their synchronous waits happen on business workers, not the event loop.
Direct batch calls retain their ordered/full-result default. Jobs can explicitly
set `return_text=false` and `return_attention_mask=false`; the shared Python
wrapper requests only the outputs its caller needs. IDs-only chat calls avoid
allocating an unused `BatchEncoding`/mask. Render-only calls still return text,
and padded/tensor calls preserve the IDs and attention-mask contract.

Output alignment is explicit. `return_attention_mask` is a boolean defaulting
to `false` in raw codec jobs, callable and chat-template adapters. Only callers
that consume a mask request `true`; SmolVLA declares this at its Rust parser
call site. When disabled, the codec does not allocate or return its output mask;
the upstream Encoding retains its internal auxiliary columns. Setting
`return_offsets_mapping=true` additionally returns
`offset_mapping`: half-open Unicode character ranges in the rendered input text,
matching fast-tokenizer character offsets, not byte offsets or media token
indices. Its default is `false`. Special and padding tokens use `(0, 0)`;
truncation and padding apply to IDs, offsets and masks together. Both options
are available in JSON jobs and the thin Python callable adapter; tokenization
and alignment remain native Rust. IDs-only helpers return only IDs and disable
both optional columns. Multimodal adapters' image/video token positions remain
derived from the final token sequence and are independent of text offsets.

The shared parser caches successful content-format analysis by template text
(bounded to 128 templates), warmed during preprocessing initialization. Failed
analysis is not cached. Models with no modality token IDs, media payloads or
segment override use a constant-time text-run classification; malformed media
still raises through the normal validator. Custom hooks/layouts are not cached
or bypassed, and there are no example-name branches.

## Supported boundary and explicit errors

- Fast tokenizers must export `backend_tokenizer.to_str()`. The native tokenizer
  is an immutable snapshot, not the mutable SGLang Python tokenizer object.
- Custom Python `encode`/`__call__` implementations require an explicit
  `export_native_tokenizer()` capability. The shared Llama SentencePiece and
  GPT-2 BPE wrappers provide it for OpenVLA/OFT and SmolVLA. Export runs once;
  request encoding uses the native mailbox without a Python encoding fallback.
  OpenVLA requires the matching `tokenizer.model` and `tokenizer.json`; literal
  control-token strings preserve the SentencePiece wrapper's behavior.
- Default template mode is Rust. Templates compile once. An initialization-time
  differential smoke compares representative rendered chats against Transformers;
  this is not a proof of parity for every tool/multimodal/request-specific context.
- Unsupported native features currently include `tojson`, time-dependent templates,
  assistant-mask generation blocks, continuation, chat padding/truncation and arbitrary
  tokenizer kwargs. Single-text calls support explicit max-length padding and
  truncation, including left/right sides and attention masks, inside Rust.
  Errors are explicit. Custom template methods are not silently
  replaced with ordinary Jinja rendering.
- Template rendering and encoding use Rust only. `template_mode: python` is rejected.
  Custom template semantics require an explicit native adapter; no Python renderer
  fallback is retained.
- Templates cannot change after initialization. Startup must finish initializing
  shared model state before accepting concurrent requests.

## Threading, cancellation, and shutdown

Rust enters Python callbacks with the GIL. Pure Python computation is still
serialized by the GIL; I/O/native waits can overlap. Template/encoding jobs run
without Python callbacks on the private native compute pool. Python Futures are
completed only after native processing; lifecycle/queue locks are not held across
Python callbacks or GIL reacquisition.

Batch members retain their own invocation context. One failure or cancellation
does not cancel peers. Cancellation cannot forcibly stop arbitrary Python/C code;
physical work drains before its resource lease is released. Shutdown closes input,
drains accepted jobs/direct calls, and releases the native thread pool. Reentrant
submission/close from the tokenizer's own completion callback is rejected instead
of deadlocking. Synchronous encoding on an asyncio owner loop is also rejected.
Initialized Python runtime/tokenizer objects reject reuse after `fork` before
acquiring inherited locks. Use `spawn` and initialize each process independently.

`stats()` exposes native `maximum_active`, `maximum_batch`, `completed`, and current
`active` counts for functional verification. `compute_cpu_ns` sums per-thread CPU
time inside native jobs; `compute_wall_ns` sums native compute windows, excluding
mailbox waits and Python completion callbacks. For the sequential production batch
collector, CPU/wall greater than one demonstrates multi-core native computation.
Subtract the initialization baseline (including template validation jobs) before
measuring requests. Concurrent direct `process_batch` calls have overlapping wall
windows, so their aggregate ratio is not the same utilization measure. Neither
overlap counters nor CPU/wall ratios are a throughput or model latency benchmark.

## Build and tests

`docker/install.sh` builds the required native extensions with `--release
--locked`, including when examples are disabled; `docker/verify_env.py` checks their
imports. For an isolated local build:

```bash
python -m maturin build --release --locked \
  --manifest-path omni_flow/compute_flow/entry/preprocess/native/Cargo.toml
```

Tests: `test_native_tokenizer.py`, `test_parse_batch_e2e.py`, and
`test_native_vla_tokenizer.py`, `test_parse_optimizations.py`, plus
`control_flow/tests/test_request_batch.py`.
The VLA tests compare exact IDs and masks against existing encoders, including
Unicode, literal special tokens, truncation and padding with local assets.
The parse end-to-end test exercises the
real graph/Role/RequestParsingMixin/native executor/native tokenizer/Python continuation
with 16 requests and both 1 and 4 native threads. It checks request identity and
exact token IDs, using WordLevel and, when available, local DeepSeek tokenizer assets.
Memory is an in-process test implementation; GPU generation, HTTP/ZMQ transport,
multi-node execution and model TTFT/TPOT are **not** covered by this parse-only test.

Dependencies: [tokenizers](https://docs.rs/tokenizers/0.22.2/tokenizers/),
[MiniJinja](https://docs.rs/minijinja/2.24.0/minijinja/),
[Python-method compatibility](https://docs.rs/minijinja-contrib/2.24.0/minijinja_contrib/pycompat/).

### Async Entry parsing

Entry `parse_request`, the default `_parse_request_item`, `_parse_request`, and
`_messages_to_prompt_ids` expose asynchronous interfaces. Request normalization
and prompt-tokenization overrides must implement the same async hook names;
synchronous overrides are rejected, and there are no separate `_async` aliases.
Input decoding and native render/encode waits suspend outside Python business
workers. CPU normalization and frame assembly use shared business steps. The
unchanged default prompt program is composed directly inside request parsing:
one CPU preparation submission, a native tokenizer wait, and one CPU completion
submission. Actual async overrides retain their invocation boundary.

Existing complete custom `_parse_request_item` implementations are a separate
migration scope; eight example implementations still use their existing shared
business isolation. This change does not claim all parsing interfaces are async-only.

`BatchTokenizer.submit_async(input, event_loop, port)` uses this extension's
`NativeCompletionPort` and shared owned Future. Sync and async submissions share
one bounded admission semaphore and one tokenizer mailbox/batcher. Admission
waits yield natively; cancellation of the Python observer does not abort accepted
work. `NativeRequestTokenizer.encode_async` and `apply_chat_template_async` join
physical completion before propagating cancellation. Their synchronous APIs
remain for existing compute business callers pending their interface migration.
Python template rendering has been removed; startup reference validation is retained.

Explicit parser subprocess mode runs asynchronous parsing on one runner created
at process initialization. Requests reuse the loop with fresh ContextVars contexts;
worker shutdown closes the runner. Its parent uses the shared owned completion
adapter and joins process completion on cancellation. Process
creation/lifecycle remains existing compatibility code. Parent CPU tensor
publication uses shared adapter steps: native async output allocation, CPU copy
on the business worker, and native async publication. This change does not claim
process management has migrated to Rust. The existing microbatch delay is unchanged.

## Decode boundary audit

`NativeRequestTokenizer.decode_async` now uses the existing native codec mailbox
for whole-span decoding; `decode` is its worker-only paired adapter. Custom Python
decoding and implicit `batch_decode` fallback are rejected. This does **not** wire
streaming detokenization or function calling into Entry HTTP. See
[MIGRATION_AND_BASELINE.md](MIGRATION_AND_BASELINE.md) for the pinned SGLang
comparison, remaining Python boundaries, proposed native hooks, and validation gaps.


## Complete request and dependency version

The Rust codec is pinned to tokenizers **0.23.2**, matching the bundled SGLang
manifest. The differential validation environment uses Transformers 5.19.0;
Transformers 5.6 rejects this tokenizer version. Rebuild the extension when updating.
Named `default`/`tool_use` chat templates follow HF request selection.

Entry's shared Rust `chat_request` module preserves the full request and prepares
messages, tools and template context. Grammar is normalized into the existing
`sampling_params` fields and forwarded through the existing graph to the SGLang
adapter. See [MIGRATION_AND_BASELINE.md](MIGRATION_AND_BASELINE.md) for precedence,
custom hook boundaries, actual tests and remaining output-side work.

## Python Entry cleanup

Entry startup classes now inherit only `RequestAssets`; Hunyuan startup assets
are separate from its Compute request hooks. Python request execution is absent
from those classes and regression tests enforce this boundary. Still-used Compute
helpers and their dedicated tests/benchmark moved to `compute_flow/llm`; this is
an ownership cleanup, not a claim that those Compute helpers became Rust.
`entry/preprocess/parsing.py` retains only the thin async callback import needed
by excluded Triton callers. Request execution, scheduling and MM ownership are
unchanged by this cleanup.

## Immutable encode/decode clients

`tokenizer_asset.py` explicitly exports the actual consumer's HF object at startup.
The producer snapshots its effective backend (including normalization and added
special-token flags), actual whole-span cleanup defaults, and bounded source
provenance. It rejects custom/instance encoding or decoding methods. It does not
substitute a server's differently configured tokenizer merely because paths match.

The v1 envelope contains `payload_json` and `sha256`: the digest covers the exact
UTF-8 bytes of that string, including codec schema, capabilities, full effective
JSON, defaults and provenance. Consumers validate those bytes before parsing;
Python/Rust JSON float spellings and object ordering cannot change the digest.
Source files/class names are audit records, never warm reconstruction inputs.
Atomic hard-link publication refuses replacement; identical publication is
idempotent. The caller owns the immutable artifact and removes it only after all
consumers have exited. There is no automatic cache lifecycle or silent fallback.

The native `FrozenTokenizer` reads and validates the asset, holds `RequestCodec`
and defaults, and implements synchronous CPU encode/decode without an executor,
Rayon pool, mailbox or Python callback. Calls hold shared Rust read leases and
release the GIL. `close` obtains the exclusive lease outside the GIL, waits for
entered calls, then drops the codec; subsequent calls fail. PID checks precede
all lock access after fork. Framework callers must execute this synchronous CPU
API under their existing business-worker contract. Python supplies only startup
export and constructor parameter adaptation. The capability is **encode/decode**,
not a replacement for all HF template/batch/tensor APIs. Decode uses whole-span
HF semantics, including independent incomplete UTF-8 replacement; it is not the
Entry streaming output protocol and does not implicitly remove EOS/stop tokens.

Clients may explicitly set `OMNI_FLOW_TOKENIZER_ASSET` to a compatible artifact.
Every fresh CLI still owns and closes its codec; builders and callbacks share
that owner. Missing, damaged or mismatched declared assets fail closed. Performance
reports must retain the original subprocess start-to-exit request boundary and
also report the complete cold batch wall including one export process. Warm
reuse of a file alone is insufficient evidence of cold end-to-end benefit.
