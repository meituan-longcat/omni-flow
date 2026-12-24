# Entry compute node

`EntryImpl` is the reusable external HTTP boundary for OmniFlow graphs. It
owns Entry startup, optional `webui/model.yaml` publication, model discovery,
timeline routes, and the default streaming graph-call NDJSON adapter.

Examples normally inherit `EntryImpl` and customize class attributes or
hooks:

- `WEBUI_API`
- `graph_http_output_text()`
- `graph_http_finish_payload()`

## Native HTTP conversion

Bind `RustImplementation("entry.chat_envelope", config)` directly as the
prepared-chat converter to keep request conversion in Rust. Python may declare
the binding at startup; the HTTP owner invokes the native transform without a
Python callback. Actual custom route/converter overrides still follow their
explicit binding, rather than being selected by model or class name.

The optional `text_only: true` declares a text endpoint: message parts become
text (image/audio URL parts retain their textual markers), unknown message roles
become `user`, and exact nonnegative int32 `input_ids` are accepted instead of
messages. Pretokenized inputs reject tools and tokenization controls; catalog
raw-text defaults do not re-encode those IDs. Explicit OpenAI sampling aliases
outrank nested values for this text contract. `step` remains a request control.
Tools select template rendering unless the request explicitly supplies raw-text
behavior. The default `text_only: false` retains structured messages and its
existing nested-sampling precedence. All policies share the same Rust graph
owner, timeout, cancellation and output protocol.

HTTP and independently callable graph parsing share `validate_input_ids`.
Validation at both boundaries is intentional: a graph call may bypass HTTP.
No model name, role name or benchmark identity enables this capability.

## Request parsing

`EntryImpl.parse_request` is a startup marker for a typed native graph interface.
Each graph must declare `request_parser.implementation`; `preprocess.processes`
must be zero. Startup may load/export immutable tokenizer assets through Python,
but requests execute the bound Rust parser on native workers. There is no
per-request Python parser process pool or fallback. Actual overridden hooks
require an explicit native implementation and cannot be silently ignored.

Each graph binds a request-only parser and the role whose checkpoint settings
it consumes:

```python
entry.parse_request(
    inputs_or=[[input_request]],
    config={
        "join_mode": True,
        "request_parser": {
            "class": "omni_flow.compute_flow.entry.preprocess.runtime.RequestParser",
            "source_role": "llm",
            "implementation": "entry.parse_text_request",
        },
    },
)
```

Entry resolves `source_role` from `global_config`, including `__extends__`,
and copies its checkpoint/tokenizer/model-specific settings. `entry.preprocess`
overrides the source role's tokenizer concurrency and template settings. The
parser class and source role identify a parser instance, so a multi-graph Entry
can host separate generator, reasoner, prefill or talker parsers.

Native parser nodes default to `tensor_output_storage: request_tmp`, which
supplies MM-backed tensor references. A graph with a long-lived source can
declare `tensor_output_storage: inline` when its consumers accept source-free
typed tensors. This keeps each parser frame out of request-owned Tmp storage.

Request execution lives in `entry/graph_native` and each example's Rust crate.
`preprocess/runtime.py` and `assets.py` only initialize and export immutable
assets; they do not inherit Python parsing methods. Graph nodes must declare
`request_parser.implementation`. Actual custom Python hooks are rejected instead
of silently bypassed. There is no Entry parser process pool or Python fallback.

Encoder fan-in, history, KV admission and model computation remain on their
original Compute workers. Their still-used Python request helpers live in
`llm/request_preparation.py`; Entry does not dispatch them. The old
`preprocess/parsing.py` path exports only an async callback adapter for Triton,
which is outside this migration's scope.

Distributed cache-aware routing (weight-free shared modality layout computation,
macro-page probing, and `requests_kv_cache_aware` routing policy) is documented in
[Cache-aware routing](CACHE_AWARE_ROUTING_PLAN.md).

## Streaming audio responses

`TtsEntry` binds `entry.speech_http` with the graph name, sample rate and
conditioning/splitting policy. The shared Rust policy converts requests into
ordered segments, invokes the original GraphClient for each, reads native MM
audio output and produces WAV, PCM or NDJSON. Original graph ACK, cancellation,
physical drain and Unknown ownership remain with that GraphClient. Successful
EOF is withheld until all segment calls physically drain; a late drain error
cannot become a successful WAV. The former Python `graph_audio_response` body
is removed and its old direct entry point rejects calls.

The same native `entry.speech_request` transform exposes request segmentation
to thin/offline callers. Python TTS segmentation and result callback loops are
not runtime fallback options. Numerical audio sample conversion and file/media
IO are native, using the same output capabilities as other Entry policies.

## Session lifetime

An HTTP response ending is not a session-lifetime signal. Entry therefore does
not purge global-parameter pages or expose a per-example cleanup-page list.
Session lifetime is owned by an explicit external lifecycle controller; request
admission limits protect capacity independently of HTTP connection lifetime.


### 启动期 Python 堆

`EntryImpl.start_outer_http()` 在公开 HTTP 服务开始监听前，通过共享
`omni_flow.utils.startup` 应用 `freeze_gc_on_start`，默认 `true`，
与 SglangBackend 使用相同的严格 boolean 配置和解释器操作。每个 Entry
owner 只执行一次。自定义入口应通过 `extra_routes` 声明路由并复用此启动
方法；直接启动自行创建的 HTTP server 不会自动获得该策略。

该操作仅适用于独立服务进程的启动阶段：既有 tracked 对象进入 permanent
generation，生命周期为进程级；自动 GC 的开关状态保持不变，之后创建的
请求对象及引用环仍正常回收。它不增加每请求回调、后台 GC 线程或另一套
资源生命周期。需要同进程热重载或共享解释器的调用方应显式设置
`freeze_gc_on_start: false`，停服时不全局 unfreeze。

## Native Entry boundaries

`native` owns transport-independent business policies: playback checkpoints,
PCM framing, OpenAI response formatting/token accounting, and transcription
input parsing. It does not own graph execution, MM resources, or cancellation.
The existing Control Flow Python extension statically links these policies;
its bindings only convert values and delegate. Compatibility exports under
Control Flow keep existing Rust callers working without duplicating state.

`realtime_native` owns shared WebSocket business orchestration and the typed
business factory/actions. It calls Control Flow's public transport, session,
queue and `GraphClient` interfaces. Graph completion and cancellation retain
the original physical-drain fence. PersonaPlex is connected through its example-owned Rust protocol crate.
Admission explicitly selects waiting or rejection; existing wait/credit
protocols must not be silently replaced with rejection. Qwen/MiniCPM
WebSocket protocol adapters remain migration work.

Model-specific event policies belong in each example. External Triton Server
adapters are outside the current migration scope. No Rust trait object may
cross separately compiled dynamic-library boundaries; production external
registration needs the versioned native service ABI.

Run the native policy and executor tests from this directory:

```sh
cargo test -p omni-flow-compute-entry -p omni-flow-compute-entry-realtime
```

Python binding changes also require rebuilding `control_flow` with its
`extension-module` feature and testing against that matching extension. Rust unit tests
alone do not validate model CI or performance.

`control_flow/bindings` contains the framework Python integration.
`examples/native_bundle` owns static application composition and example
registration. Compute Entry crates depend on framework contracts and shared SDKs;
framework crates do not enumerate business examples. Registration is explicit at
startup; implementation names never select framework optimization algorithms.

`RustHttpRoute` preserves actual subclass and instance HTTP overrides. A
native route rejects incompatible Python graph-call overrides at startup.
`SERIALIZE_GRAPH_CALLS` orders graph invocations per session across native and
SDK callers until the existing physical-drain fence; it does not add MM
resource ownership. `DEFAULT_CANCEL_PRE_CALL` declares whether a new request
preempts earlier calls when the caller does not explicitly choose otherwise.

## Graph HTTP completion

NDJSON uses `finish` for both business results and physical completion. Business
finish frames remain visible, and may be followed by more results or an error.
Exactly one successful physical finish ends the stream: its data contains
`"__system_finish__": []`. The server generates that reserved marker from the
typed `ResultEnvelope.kind == SystemFinish`; business fields cannot supply it.
The HTTP state stages that frame and commits it only after the original graph
owner confirms physical drain. A later drain error replaces the staged success.
EOF after only a business finish is incomplete. An error, cancellation, duplicate
physical finish, or any frame after physical completion fails strict validation.

`GraphHttpTerminalPolicy` selects business fields from the last matching WAIT.
The physical finish retains those fields plus the system marker. It does not
turn a business result into physical completion. OpenAI chat and transcription
produce their final response only after the original graph owner drains.

`GraphCallResult.from_envelope` preserves the envelope kind. Direct internal
construction defaults to a business WAIT/finish (or error); trusted synthetic
system results must explicitly pass `kind="system_finish"`. A business dictionary
containing the reserved marker does not change result classification.
`to_dict()` includes this explicit kind so reconstruction preserves it; the
readonly `kind`/`is_system_finish` properties never reclassify mutable fields.

## Native-only inference contract (implementation pending unified validation)

Entry inference declarations require actual native HTTP/transform bindings,
including arbitrary custom paths. Python overrides, converters, materializers,
media callbacks and middleware cannot be used as inference fallback. Startup
binding checks the actual implementation and dependency effects; native request
execution repeats those checks before side effects. Local Entry dependencies
reject model-compute effects. Reachable GraphClients are checked separately to
preserve the explicitly allowed SGLang numerical boundary.

Default media conversion freezes the MIME declaration once at startup and runs
nested candidate selection, home/path expansion, image/video data URLs, native
file reads and base64 conversion through owned native operations. No Python
OpenAI response owner is exported. WebUI/health/observability administrative
routes remain distinct from inference.

This source package is not yet evidence of a fully native Entry lifecycle.
Shared Role/GraphStartPlan cleanup/preload/media-release closure is coordinated
with Control Flow migration. The existing realtime VAD/video compute provider
still executes Python and is now rejected by strict Entry bindings; preserving
that default function requires a complete native TEN/Silero/video provider and
numerical/state/lifetime validation. Refusal alone is not a feature migration.
All native/provider and real-model/integration gates must use the unified fresh
bundle; earlier fallback-preserving tests do not validate this contract.
