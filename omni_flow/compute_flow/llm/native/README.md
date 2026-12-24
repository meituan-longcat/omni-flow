# Native LLM engine migration boundary

Production `LlmBackend` now installs this Rust streaming generate service at startup.
Control Flow calls the retained native service directly; the Python generate and cancel
orchestration bodies have been removed. Python remains for startup and SGLang internals.
This is an incomplete collaboration migration, not full model compatibility.
See `.agents/plans/delivery.md` (and `.agents/plans/history.md` for historical notes) for unsupported contracts and validation.
No model CI or performance improvement is claimed by the CPU protocol tests.
Literal `stop` strings (scalar/list, including inherited sampling policy) use
request-owned Rust decoding and the shared text codec. The startup binding resolves
an immutable canonical decoder JSON and EOS list using Entry's effective
tokenizer exporter, including added tokens and library normalization. Rust parses
this export once on the first literal-stop request. Token-only requests perform
no runtime decoder parse or decoding. Missing export capability fails explicitly
for string stops; there is no raw-tokenizer-file fallback.
`stop_regex` remains unsupported. Low-level TokenEngine calls must not bypass the
production stop owner: their wire adapter rejects unowned literal stop policies.

Entry uses the same incremental decoder, token exclusion policy and stop-prefix withholding for streamed
text, including Unicode byte fallback, stops split across frames, final unmatched
prefix flush, and `no_stop_trim`. The native owner stops through the existing
scheduler abort/drain contract and joins all receipt/resource fences. Real sampled
token and history cursors are retained even when displayed text is trimmed or a
scheduler packet contains tokens beyond a match. A prefill handoff records its
single sampled-token decoding origin in existing generation metadata. KV-only
P/D graphs restore the same origin through their existing explicit
`prefill_len == input_len` and `kv_prefix_len + 1 == prefill_len` handoff controls,
independent of the receiver's actual cold/hot cache hit. Both fields are required;
ordinary cache reuse alone cannot seed generated text. History continuations can
also restore a matching policy at the same input frontier, consuming the marker.
A stop sampled by prefill projects zero remaining public output budget to decode;
its existing zero-budget forward/suppressed-sample contract is unchanged.
EOS and `stop_token_ids` are removed before literal matching when trimming is
enabled. The pinned scheduler's `ignore_eos=true` disables both EOS and explicit
token-ID stops, so both owners retain these IDs as text for literal matching.
`no_stop_trim` likewise retains them. The mask is shared in both owners.
Explicit `skip_special_tokens` wins; native generation uses the same default
`true` as production Entry bindings. Entry without literal stops allocates no matcher and directly
consumes decoder deltas, avoiding stop-prefix scanning and a second text copy.
CPU protocol tests cover these contracts; affected model CI remains required.

## Ordered input concatenation

A graph node can declare `assembled_input_concat_map`, for example
`{"ids": ["prefix_ids", "next_ids"]}`. The shared Rust planner concatenates
those row occurrences in the declared order before history or direct-input
layout preparation, prompt hooks and cache matching. It moves the original
values and tensor capabilities; it does not copy tensor or inline payload bytes.

Each source field must exist and may be consumed only once. A target must be
absent or be one of its own sources. Invalid declarations leave all original
facets unchanged. The usual dtype, shape, identity, length and physical IO
checks still apply to the resulting rows. No concatenation occurs without a
declaration, and the existing ordered alias mapping retains its semantics.

## Verified partial-page rollback

History inputs may supply `kv_clip_source_len` equal to a positive `request_step`.
This requests the existing history preparation to retain an eligible source page
before truncation. Native prefix preparation reads the original provider registry
record, verifies its content/hashes, and uses the original COW allocation protocol.
It does not force a cache hit; missing/ineligible sources retain the cold path.
History without KV rejects the control. Source leases use the original request
cleanup, including cancellation and failed preparation.

## Request-selected auxiliary outputs

`auxiliary_output_controls` maps a startup-declared auxiliary field (`hidden_states`,
`routed_experts`, or `indexer_topk`) to a key in `input_extra_infos`. Missing controls
preserve capture. Null, false, zero, and empty strings/arrays/objects disable it;
other values enable the already declared capability. Selection changes both scheduler
options and native output allocation, before submission. No runtime schema or producer
ownership changes. An undeclared field or empty control key is rejected at startup.

History and direct-input preparation use the same selector. Explicit `forward_only`
requires full-prompt hidden output and therefore overrides a disabled hidden control.
A model adapter exporting a prompt bridge must use the same control for its
`prefill_input_export.enabled_control`. Unconfigured callers keep their original behavior.
This adds no Control Flow, MM lifecycle, or SGLang scheduler branch.

## Immutable writer descriptor reuse

The Data Flow native `WorkerGuard` retains the component-placement projection of
its original allocation and the original wire form of its validated completion
templates. Repeated activations on that same owner can reuse these immutable
values. A new allocation/span has a new owner and validates independently.
Placement queries still reject unprepared, closed, recorded or checkpoint-pending
workers. Template replay still checks the live writer and exact base offset;
different bytes take the full parse/authority/semantic-equality checks. An exact
replay avoids that repeated CPU work, not resource admission or physical fences.
All history-backed and KV-only callers use this behavior without configuration.
This retains descriptor bytes for the writer lifetime, never another MM lease,
mutable cursor, lifecycle registry or publication authority.

The master shares its already validated completion templates as `Arc<Vec<_>>`.
Grouped transport envelopes move owned JSON nodes into their enclosing objects
and arrays; they do not serialize an existing JSON tree back into another tree.
Both changes retain the existing wire schema. Mutable sequence authority,
publication versions and cursors are still captured from their live owners.

Publication completion joins independent local component grants through the
existing native bounded collector and client IO limit. A sibling failure does
not stop the other joins; only after all outcomes are known does the original
owner resolve its receipt or run its unchanged cancellation/drain path. The
captured compute-stream proof remains mandatory before attaching completion.

## Actual launch topology

`TokenEngine::bind` owns exactly one primary `PUSH.bind(scheduler_input_ipc_name)`
and one `PULL.bind(tokenizer_ipc_name)` for its launch. Scheduler rank zero and the
DP controller use `PULL.connect` on the former; skip-tokenizer schedulers use
`PUSH.connect` on the latter. DP-controller internal worker sockets and routing
policy remain SGLang-owned. Requests carry `http_worker_ipc=None`; the shared Rust
receiver routes batch rows by `rid`, retaining the original batch with its row
index instead of incorrectly slicing opaque metadata.

This matches `scheduler_components/ipc_channels.py::SchedulerIpcChannels.create`
and `data_parallel_controller.py::__init__`. A normal single-worker
`TokenizerManager.init_ipc_channels` binds those same primary endpoints. The
Rust owner must replace that startup component, not connect a second PUSH to its
already-bound PUSH socket. `skip_tokenizer_init` alone does not skip Python
TokenizerManager/Detokenizer construction in `Engine._launch_subprocesses`.
The shared Compute Flow SGLang adapter defaults `SGLANG_USE_PICKLE_IPC=0`
before importing SGLang: this boundary speaks MessagePack, never pickle.
Explicit environment settings are preserved; incompatible values fail startup.
Callers importing SGLang first must set this value before that import. The explicit external-frontend launcher must confirm successful Rust binding
before spawning scheduler processes, skip the Python frontend, and retain the
Rust process in the existing startup rollback/shutdown ledger.

`bind` rejects configurations without skip-tokenizer mode or with more than one
frontend worker. It supports validated, already-tokenized greedy requests (including zero-sample prefill protocol),
explicit DP rank and routing affinity. Native resource descriptions are carried
under `omni_flow.resources`, keyed by the registered history/KV resource name.
The Compute Flow SGLang adapter projects these original grants into the existing
worker view; it neither allocates resources nor creates another lifecycle authority.
The unused standalone slot protocol and receipt tracker have been removed. Their
positional wire columns accept only null so later metadata columns remain stable.
Real writer completion and MM publication receipts remain mandatory.
Sampling validation and wire projection live in the Compute Flow Rust SGLang
adapter; SGLang GPU sampling and its Rust server modules are unchanged.
Production startup rejects unsupported contracts instead of falling back to Python.
History-backed single-DP token-page KV (or no KV) uses native lifecycle preparation;
held continuation and custom business adapters remain pending.

## Ownership, backpressure and validation

Transport uses the native-runtime owned tasks and readiness reactor. Its ZMQ
endpoint explicitly supports only unidirectional PUSH/PULL, and validates the
operation direction. Socket HWM bounds each socket, not engine admission.
The Rust map owns active transport requests; MM request/session admission and
resource authority remain with Data Flow/global_param and are not implemented
by this map. Duplicate active request IDs are rejected. Correlation remains active until
both terminal reception and all accepted outbound submission/cancel sends finish,
so a late AbortReq cannot race reuse of an already-retired request ID.

`Generation::next` yields bounded native output rows. Without scheduler wire
credits, a full application channel explicitly cancels that request and preserves
its drain ownership. The shared receiver never waits on one full application
channel, so sibling cancellation/terminal messages can still progress. This is
an overload cancellation policy, not a claim of scheduler credit-based streaming.
Cancel/drop emits AbortReq, and the independently owned task waits for validated
scheduler token termination. Engine drop closes admission and cancels all active
requests, retaining sockets until their terminal responses arrive.

The wire decoder checks required schema length, per-request column cardinality,
token buffer extensions, and actual `length`/`stop`/`abort` finish reason fields.
A four-field array or an empty reason map is not completion. Slot output receipts
are rejected on this token-only path. Malformed or unknown output poisons new
admission, cancels active requests, and continues receiving valid terminal rows.
An unrecoverable transport error retains the owned state until process teardown;
recovery/process-fence reconciliation is still missing. No token terminal or
transport failure is treated as an external-tensor physical completion receipt.

## Actual history writer

`history::submit_history_copy` (implemented in `data_flow/v2/client/rust/history.rs`) consumes Data Flow SDK typed field/span/page
geometry and original Host producer grants. It preserves COW prefix rows,
initializes remaining rows, and scatters owned source tensors directly into
allocated pages. Dense, sparse and reserved layouts use the same copy algorithm.
The CPU constructor retains an Arc-backed source. The unsafe external constructor
requires a real immutable backing owner and the actual producer-stream fence.
Unknown device completion retains backing and reader rather than freeing them.
CPU scatter runs on the existing native history-copy worker, not the IO readiness loop.
This API has no independent queued-source byte admission: the integrating engine
must apply the existing request/global admission and retained-byte contract before
submitting work. The new crate alone does not establish a total source-memory bound.

On copy/source-join failure, the writer first submits and awaits canonical
`cancel_input_failure_async`; only then may physically joined Host grants close.
If cancellation is unconfirmed, grants/channels stay quarantined without sending
a successful D fence. This matters for already-sealed reserved producers with
pending publication. Source unknown-fence retention and destination grant
lifetime are separate obligations.

Submission rejection returns `HistorySubmissionError { writer, sources, reason }`;
the caller can drain each source and cancel the original request without losing
ownership. Accepted observer drop does not abandon copying, but does **not**
retire MM resources: the engine must retain the original prepared/request owner
through final completion or cancellation. Successful copy returns the original
writer for canonical completion, publication receipt checks and retirement.
The API creates no allocator, cache lifetime, publication ledger or alternate
cancellation authority. The production descriptor adapter now delegates its four
tensor history write paths to this shared implementation. Real daemon history
tests passed 63 cases with GPU1 and TCP enabled, including source stream fences,
sparse/COW and reserved pages. This does not validate the scheduler decode slot
consumer, which remains unbound, or model accuracy/performance.

## Production call graph and minimal safe switch

Current production path:

1. `SglangStartup.create_engine` -> `SglangEngineAdapter.create` -> Python SGLang
   `Engine`, native worker registration and serving-layout discovery.
2. `LlmBackend.generate` -> `_generate_with_inputs` acquires/prepares the canonical
   sequence, history/KV grants and forward guards. It builds `input_extra_infos`
   containing `native_forward_handoff`, `native_input_views`, auxiliary output
   streams and other typed/legacy metadata.
3. `SglangEngineAdapter.generate` calls `engine.async_generate`; PP uses
   `pipeline_generation.generate_pipeline`. A separate direct-forward path uses
   `forward_prepared_request` and native collective RPC, not token scheduling.
4. `GenerationBridge`/`RequestCache` apply worker-side metadata, group admission,
   KV ownership and output protocols. The Python backend drains generation,
   validates publications and releases request/session ownership.

Replacing step 3 alone with `TokenEngine::generate` would discard metadata,
forward handoff, sampling semantics, MM fences and PP behavior. It is prohibited.
The smallest production switch must therefore be an explicitly bound Rust
implementation of the shared prepared-request path, delivered in this order:

1. Export startup-resolved ports, serving participant identities/layouts and
   native Data Flow client binding. Transfer primary endpoint ownership once via
   the external-frontend launcher. Verify launch PID/incarnation and capabilities.
2. Add a versioned native prepared-request envelope that preserves the actual
   native input views, canonical forward grants, sample settings and output
   declarations. Bind its scheduler consumer explicitly. Unsupported metadata,
   sampling, PP or layout must fail startup; no fallback that strips fields.
3. Retain the existing admission/`NativePreparedSequence`/global_param owner in
   the Rust request operation. Use the Compute history writer for prefill and
   canonical device grants for decode. Join all physical accesses and validate
   every publication receipt before request completion. Cancellation must reach
   worker callbacks and wait for their real physical fence, even between active
   graph activations.
4. Bind native forward/cancel through the existing strongly typed Control Flow
   implementation registry (`extensions::Implementation`, `RoleForward`, and
   `CancelBinding`), using `AsyncEmit` for the existing ACK/backpressure contract.
   For separately loaded libraries reuse native_runtime's retained ServiceV1 C
   table, not Rust trait objects. Its current single-result request/reply ABI
   does not itself describe stream credits, emission ACKs or cancel-drained
   termination: a versioned streaming service contract is still required before
   exposing this engine as a cross-library Forward provider. No fake callable
   or Python callback trampoline is registered by this crate.
5. Switch only explicitly migrated bound implementations. Identify actual
   inherited/instance overrides through the established binding resolver; never
   infer language from class, model or example names. Preserve existing business
   cancellation and cleanup callbacks until they are migrated.

TTS remains a real business override: `tts/backend.py::_generate_with_inputs`
filters semantic EOS, chunks codec frames and calls `_codec_frame`; conditioning,
output dtype/layout and sequence numbering are observable behavior. Move generic
chunk state and output storage to the same Rust owner while retaining only model
computation/adaptation. CFG requires atomic grouped admission, group cancellation
and DP affinity in the existing SGLang controller; do not expand one group into
independent TokenEngine calls. Segmented example/session state must survive across
activations with its existing release callback. None of these paths is migrated
by the restricted token frontend.

## Reproducible probes and evidence limits

`cargo test -p omni-flow-llm-engine` covers real ZMQ primary bind/connect routing,
AbortReq drain, malformed schema, full-A/terminal-B multiplexing, and owned-source
CPU scatter. Data Flow's `sequence_output` integration tests invoke this actual
writer for dense/sparse/COW/reserved grants and publication gates. The failure
fixture exercises validation failure with pending publication; a fault after
partial copying and uncertain GPU completion still require targeted tests.

`cargo run -p omni-flow-llm-engine --example wire_fixture` emits a request decoded
successfully by the complete SGLang `io_struct.msgpack_decode` in the matching
`/opt/omni-flow/cu129-sglang0522/venv` environment, without mocked message classes.

The `token_frontend_smoke` example is an actual native startup caller:

```
token_frontend_smoke --scheduler-input ipc:///tmp/input --tokenizer-output ipc:///tmp/output
```

It binds both endpoints and prints one flushed JSON `event=ready` record including
protocol version and exact endpoint names. Keep stdin open; each subsequent JSON
line supplies `rid`, `input_ids`, `max_new_tokens`, `vocab_size`, `context_len` and
optional `routed_dp_rank`/`routing_key`. Rust emits output rows as MessagePack hex
and a completed record. The launcher only starts/registers this native process
and checks its initial readiness; it does not orchestrate requests in Python.
This sequential probe is for CPU wire and future model validation, not the
production role interface. Current tests establish neither model accuracy nor
GPU fences, multi-node DP/TP/PP readiness or performance benefit.


## Generation arithmetic migration

`accounting` validates cumulative output counts before advancing local cursors.
The latest sampled token belongs to history but has no KV until forwarded;
lookahead and intermediate whole-page publication retain their separate bounds.
This module is not yet wired into production generation. The differential test
executes the current Python bookkeeper's original methods (720 configurations,
3,600 observations), without importing a model or faking native MM completion.
It does not validate prefix selection, budget resolution, held activations,
tensor schema, resource publication, or the full generate lifecycle.

The slot writer also accepts scalar row layouts (`post_shape=[]`). CUDA lane
allocation uses shared native CPU work admission. Dropping a request submits
canonical cancellation before awaiting an outstanding compute fence; source and
grants remain retained through actual completion. These are local correctness
changes, not evidence of model integration or latency improvement.


`planning` separates logical generation budget, physical engine samples and
allocation reserve. The budget oracle runs original Python resolver statements
for explicit/inherited budget, retained sessions and prefill variants. Input
splits validate the leased prefix and retained unforwarded tail; Data Flow still
owns COW and allocations. These calculations are not a production request owner
and do not yet apply persisted sampling metadata or model prefix-policy hooks.

`HeldCapacity` computes retained-session growth with checked arithmetic and the
same reserve-chunk/page-rounding policy as Python. An oracle executes the actual
Python resolver demand statements across 3,200 cases. `sampling` implements
persisted option inheritance and publication metadata separately from execution
sampling. These helpers still need integration into the production owner; they
do not broaden the greedy-only token transport's advertised capability.

Slot binding runtime tests cover Python tensor retention through physical drain,
fork-child rejection before locks/queues, and same-stream CUDA source overwrite.
Six real daemon slot tests include rejected CUDA shape: with a valid registered
device/stream, the failed operation records a source-only fence and cancels
before waiting for physical drain. Descriptors without a valid stream/device
proof remain quarantined; this is not a generally recoverable invalid-input path.

## Request metadata graph exports

`request_metadata_output_fields` maps cumulative scheduler request-metadata names
onto graph output names. For example, `{"prefill_token_scores": "scores"}` carries
model-authored scalar score rows through the native generate path. This does not
select a model, compute heads, or trigger decode; those remain business semantics.

The sources `usage.cached_tokens`, `usage.prompt_tokens`, and
`usage.reasoning_tokens` export the existing parsed scheduler accounting; they
do not query MM or change prefix selection. A scheduler metadata key colliding
with a selected usage source is rejected.

The default empty map exports nothing. Selected JSON values accompany existing
generation/terminal frames, including metadata received only at termination.
Missing fields are omitted until received and retain their latest value within
one round; each new round resets the snapshot. Unselected fields stay in the original batch and are not projected. The wire
validator still rejects opaque/non-portable metadata before this projection. Destinations cannot replace standard
generation controls, trigger outputs or prepared tensors. Existing terminal field
mappings still apply last. This adds no output occurrence or publication wait.


Model-owned `sample` output dictionaries may include batch-aligned JSON columns
beside their registered tensor fields. The RequestCache adapter snapshots these
columns into the existing request metadata; `request_metadata_output_fields`
selects their public graph fields. Model-specific classification, token selectors
and chunk deduplication stay in the model implementation. No hidden states are
transported for this contract. The existing prompt hook's `prefix_limit` can
require recomputation when a model needs a value unavailable from cached KV.

A zero-token intermediate round with selected request metadata emits one empty
token/text frame through the existing graph output and ACK path. Its cursor and
history include only supplied input rows, and final publication validation still
runs. Positive-budget generation retains the normal sample/history behavior.

`kv_capacity_output_field` optionally names a first-output scalar containing the
original execution's allocated token slots times its KV page size. It defaults
to absent, is zero without token-page KV, and includes retained capacity on a
session-hold continuation. It is neither cache-hit length nor free pool space.
It shares the metadata export collision checks and output owner, and adds
no tensor copy, resource allocation, publication wait, or output occurrence.


`completion_metadata_output_fields` maps keys of the parsed input
`input_extra_infos` object to graph output fields. The default empty map emits
nothing. Configured keys are required before scheduler admission and their JSON
values are captured for this activation. A separate completion occurrence is
emitted only after scheduler drain, publication verification and activation
resource cleanup succeed; token terminal output alone cannot trigger it.
Cancellation or cleanup failure suppresses it. Retained session capacity keeps
its ordinary session owner. The occurrence uses the existing graph ACK/backpressure
contract, and a failed delivery still closes retained execution through the
normal error path. It contains JSON metadata only, so it does not borrow tensors
from the already retired activation inputs.


### Native model prompt transform

`LlmBackend._native_prompt_hook()` is startup-only and returns `(declaration,
service_capsule)` or `None`. `declaration` contains `controls`,
`history_tail_fields`, `output_fields`, and `metadata_fields`. The capsule uses
`native_runtime::service_abi` v1; the declaration and capsule must both be present.
Outputs must name registered non-identity history columns. No Control Flow hook
registry, Python request callback, or new MM owner is introduced.

For raw `full_text_ids` assembly the model service receives JSON:
`{version:1, assembled:false, field_tails:{}, input_ids:[...], controls:{field:[occurrences...]}, history_rows:N,
history:{field:[[last_row...]]}}`. Controls retain graph occurrence order.
The original provider supplies a snapshot before append; history values are read
through native field-range IO after physical input completion. No hook may infer
an unreadable held tail from token count. The result is
`{version:1, fields:{column:typed_nested_values}, metadata:{key:value}}`, or
`{version:1,error:message}`. Output/metadata key sets must exactly match the
startup declaration. Framework schema determines dtype and `[rows,*post_shape]`;
the hook cannot replace input/hash IDs or existing input data. Metadata conflicts
fail rather than overwrite request options. The original generate owner joins the
service completion and all subsequent writes/publications/cancellation.

This is a bounded small-control transform (service ABI limit 16 MiB), not an
embedding transport. Embedding/companion tensor data retain their source owners.
Already assembled input columns invoke the same service with `assembled:true`
and `field_tails:{column:[[last_row...]]}`. Each declared output must be supplied
as one tensor matching its complete history schema and input row count. Only its
last row is read through the original source owner and IO fence; the full column
remains unchanged for the history writer. The service must return empty `fields`
and the same declared metadata keys. It must not recompute or replace input columns. Missing native model semantics
remain startup errors; declaring a prompt service does not waive the business
hook checks.

Qwen3 Omni's optional model extension is built by
`bash docker/build_native.sh examples` (wheel `omni-flow-qwen3-omni-input`). It owns
position arithmetic and decode-base generation, including float32 vision time and
history offsets. Its current contract matches the model adapter's
`use_audio_in_video=False`. Deepstack/Talker hooks and held-tail end-to-end
validation remain pending; the original unsupported-hook startup gate is retained.

`prompt_hook.companions` optionally declares tensor columns that accompany a
primary embedding facet. Each declaration supplies `source`, `token_ids`, and
`outputs:[{name,dtype,post_shape:[width]}]`. Token IDs select the content spans
whose encoder result requires this payload; they do not select a model or an
optimization algorithm. Each output must be a registered non-identity vector
field, with a common dtype and disjoint destination names. Columns partition the
source matrix in declaration order.

A facet may also supply `modality_token_ids` (one integer vector per embedding
occurrence) and `modality_source_context` (a two-element vector of prefix/suffix
template token counts to replace along with the original pad span). Both fields
are required together. The original span must contain only its scalar
`pad_token_id`; the expanded source contexts must remain inside the template and
must not overlap another facet. Each occurrence of that pad ID in the supplied
token vector consumes one original embedding row, in order. Their count must
exactly equal the embedding row count. All other IDs are ordinary text tokens;
they retain token hash identity and have a false embedding mask. Embedding hashes
use the same scalar content identity and original row index as dense facets.

This lets processor adapters preserve timestamp/boundary text interleaved with
visual or audio rows. The shared Rust assembler projects the original embedding
and companion rows as sparse spans; external tensors remain owned strided views.
It does not pad encoder tensors with fake text embeddings or change MM ownership.
Facets without this declaration keep their scalar/aligned token contract.

Companions must be in the same graph facet as their primary embedding. Their rows
may be separate occurrences or one packed matrix covering the selected primary
occurrences. Primary facet order is retained through template sorting and BOS
adjustment. Missing or mismatched selected payloads fail before history mutation.
Unselected spans use the existing sparse-history zero fill, including empty spans
for a text/audio turn with no selected visual input. External tensors are projected
as strided views retaining the original resource owner; they are not materialized
by Python or sent through the JSON model hook. The original Compute history writer
owns the eventual copy and its physical fence. Inline CPU values use bounded
native column extraction. Qwen's startup declaration maps its encoder deepstack
matrix into the registered layer columns using this shared contract.

Retained resource capacity uses the same `ResourcePolicy` for history-backed and
KV-only generation. Token pages retain their normal incremental allocation.
Non-token groups are admitted once for the engine context/chunk/draft bounds,
because later held spans allocate token pages only and continue using the
original window/state/workspace owners. A short first prompt therefore cannot
under-reserve scratch for a later longer activation. Non-held requests retain
per-request bounds; checkpoint restore proof requirements remain unchanged.
This can increase initial hybrid admission compared with a short-prompt bound;
capacity failure is reported through normal global-param admission.

## Native derived-generate adaptation (in progress)

`LlmBackend._native_business_hook` is a startup-only service binding. Its input,
output, cancel and finish calls replace derived Python generate hooks; they do
not implement activation or scheduling. `BusinessAdapter` forwards the existing
Control Flow `activation_id`. The original Invocation owns cancellation and final
physical drain, and every transformed output waits for the original graph ACK.
Prepare may fail or race cancellation; Finish must join accepted adapter IO and
be idempotent. Idle-request cleanup runs only after original request owners drain.
Tensor descriptors retain their original resource owners; new storage must use
native Data Flow resource interfaces. There is no model switch in this protocol.
MiniCPM Thinker now binds its native speech bridge and declares per-row content
references. Those cursors are captured before scheduler dispatch, because terminal
publication may advance the original history before output emission. Cross-frame
hidden slices use the native resource concatenate_rows interface to preserve one
dense tensor for downstream callers. Qwen Thinker/Talker and MiniCPM Talker
bindings remain pending. Existing startup checks still reject their unmigrated
Python overrides; no full-model compatibility claim follows from this interface.

### Completion-only result delivery

`output_after_completion` defaults to `false`. A caller whose output represents
a completed transaction may set it at startup. Native business projections still
run under the original activation, but their graph frames are retained until
scheduler drain, publication validation, input/worker closes and provider cleanup
succeed. Cancellation or any failure discards pending frames; successful delivery
uses the original graph ACK and backpressure mechanism. Ordinary streaming calls
keep their existing publication submission and first-output behavior.

OpenVLA uses this contract for its fixed-size token result, matching the former
Python wrapper's delivery after the underlying generate iterator finished. The
output tensor is an independent MM temporary owned by the graph request, not a
view of the sequence lease that was closed. Integration coverage for cancellation
during output copy and for downstream consumption after cleanup remains pending.

Prefill calls emit `kv_prefix_len` as a standard post-cleanup output after their
original publication/resource fences succeed. It is the frozen prepared input
length, including successful cold only-prefill calls that emit no token frames.
It is not allocated capacity, sampled output length or an early KV publication
ACK. Missing input history cannot produce a positive completed prefix. Sampled
tokens/text still stream immediately; a downstream graph depends on
`kv_prefix_len` when it needs the completed boundary. No backend configuration or
model adapter output switch is needed. Redis discovery propagation and actual
cross-host copy remain separate obligations.

### Native generate diagnostic boundaries

`OMNI_FLOW_RPC_STAGE_DIAGNOSTICS=1`, set before the first generate call,
enables `[detail.llm.generate]` JSON records. `(pid, call)` distinguishes repeated
requests on a held session; request/session names are correlation fields only.
The host monotonic clock matches the native MM diagnostics. Records delimit
submission, owner execution, session admission, lifecycle preparation, scheduler
submission, first scheduler response, and first business delivery/return.
Preparation includes assembly and MM waits; delivery return includes downstream
ACK wait. Neither is exclusive CPU time, and the first scheduler response is not
necessarily the first useful client output. The records are observations, never
resource completion proofs. Diagnostic stderr IO can perturb timings: disable it
for normal-state acceptance. Default execution does not allocate a trace record.

The `scope` field distinguishes `generate`, `preparation`, and
`history_preparation`. Each has its own diagnostic call ID; do not equate IDs
across scopes. Preparation scopes split assembly, sequence delivery (including
its graph ACK), and resource preparation. History scopes additionally delimit
held-state handling, input capture, plan construction/execution, prefix/KV
preparation and forward preparation. These nested intervals are not additive.
Missing return records on early failure must remain incomplete intervals, not
zero-cost stages. Correlation across scopes requires matching request/session
and enclosing timestamps; it is not an ownership relationship.

## Preprocessed multimodal scheduler inputs

`scheduler_multimodal_inputs` declares tensors consumed by SGLang's existing
`MultimodalProcessorOutput` protocol, separately from token-aligned history and
request-cache columns. Each binding names `source`, `modality` (`image`, `video`,
`audio`), optional `precomputed_embeddings` (default false), and optional JSON
`model_specific_data`. Bindings may not duplicate or replace identity/history/
direct-input columns. Empty configuration preserves ordinary token requests.

Each occurrence becomes one multimodal item. No declared fields in an activation
means no new multimodal payload (for example retained decode); partially present
bindings are rejected. Model-specific requirements, such as mandatory audio on
an initial encoder-decoder request, remain in the example's native business
adapter. The finalized request IDs supply processor input IDs. Prompt expansion,
content hashing and valid prefix boundaries must be completed before matching.

External tensor reads await the existing native source owner. Contiguous packing
and inline strided gathers use the shared CPU worker and retain their byte owner
until completion. Encoding uses SGLang's existing tensor extension 2 with CPU
bytes; no Python serialization, new MM allocator or scheduler hook is introduced.
The adapter currently covers feature/precomputed-embedding items, not every
optional processor field. Compilation is not evidence of model or cancellation
parity; integration and model CI remain required.

## Timed history writes and role cancellation queries

The shared Compute IO `submit_history_copy` entry collects request-level history
writers under one 4096-slot native semaphore covering preparation, ready queue
and physical copying. Per-request Rust Futures await native MM allocation/grants
and source readiness on the shared continuation executor; they never create
per-request OS threads. Only IO-ready requests enter the 5 ms collection window.
One persistent `history-copy` thread submits the whole ready batch to
`ExternalTensorRead::copy_to_host_batch`. The first batch collects for 5 ms;
subsequent batch starts are at least 5 ms apart and never overlap. A slow physical
predecessor queues later work; after it finishes an overdue batch starts without
adding another full 5 ms wait. This is a minimum monotonic-clock interval, not an
OS real-time scheduling guarantee. Capacity/source waiters therefore cannot
prevent ready copies from finishing and releasing their existing MM resources. Rejection
returns the untouched writer/sources. This does not introduce per-token decode
writes or change when the engine submits a request's history copy.

The batch operator submits one byte-scatter CUDA download per source device
context. Different sizes, strides and fields share that launch into packed pinned
staging. After its actual stream fence, CPU scatter writes the original sparse
MM destinations; Host inputs and zero holes are handled in the same native batch.
MM Host grants are never registered as CUDA targets. CPU-only
batches use native vector IO (split only at Linux IOV_MAX). There is no scalar
CUDA download fallback. CUDA execution requires the shared `byte_scatter_v1`
kernel ABI, built with `python omni_flow/data_flow/kernels/build_kernels.py --auto`;
`OMNI_FLOW_DATA_FLOW_KERNEL_LIBRARY` can select the built library. The existing
NativeWave stream callback and quarantine rules remain the physical fence.
Descriptor/device-payload staging reuses existing WavePool capacity (four 1 MiB
mapped lanes per context); larger batches have an owned allocation. Host sources
use CPU copies after the device fence. No per-batch Host registration/unregistration
or registration exclusion lane is required. The original Host grant remains the
only slot owner. Unknown physical completion quarantines the pending staging
wave and retains the original source backing and grants. The
first batch incurs one collection window plus preparation/copy time; later idle
arrivals may start immediately once the previous start is older than 5 ms.
No Python worker wraps synchronous MM calls. Engines declaring CUDA history
validate the required kernel ABI at startup. Operator errors and caught panics
produce failed per-request receipts; final generate validation raises instead of
accepting a partial history write.

Every original sparse/COW plan, grant close and per-writer result is retained.
Publication remains asynchronous with final generate receipt checks. Accepted
copies continue after observer loss. CPU daemon integration and actual CUDA
operator tests cover bytes and source-stream waiting; model E2E/TTFT/TPOT and
precision CI still require separate runs. Local operator timing excludes MM
preparation and the 5 ms collection window, and cold pinned-wave allocation must be
reported separately from warm results.

Control Flow `ActiveCancelInterfaces` owns one lazily started, persistent
`role-cancel-query` thread per role instance, shared by its requests and engines.
It collects checks for 1 ms, atomically pipelines required route registrations
and one MGET, then resolves each native waiter. Query waits occupy neither forward
workers nor cancel-hook workers. Native role admission resumes synchronous
forward start on the engine's existing business pool, so a blocked forward cannot
occupy the native Future workers that advance cancellation. The thread runs native Redis Futures through the
shared runtime; it never invokes Python business hooks. Explicit startup binding
runs the default framework cancellation and registered Rust business hooks
directly in Rust; actual Python business overrides retain their callback bridge.
Queue capacity includes
pending/in-flight checks (4096). Query failures reject admission; local marks win
races against stale remote replies. Business cancellation hooks retain their
execution and physical-cleanup fences. Actual local and endpoint hook invocations
share the role's `max_concurrent_cancel_hooks` budget (positive integer, default
32), independent of forward admission and periodic queries. Available slots run
concurrently; excess calls await slots as native Futures. Timeout or observer
drop does not release an executing hook's slot before physical completion. The separate endpoint drain task
does not hold this budget. Python admission uses the shared
CompletionPort, owned Future and cancellation ticket. Cancellation explicitly
revokes an unclaimed admission and joins the accepted registry operation, so a
retained Python cancellation traceback cannot delay membership release until GC.
`take()` explicitly hands a completed admission token to the forward window. Registries require native async batch checks; there is no synchronous
Python fallback. Synchronous inspection helpers remain exported for explicit SDK
consumers; production role admission uses `enter_async`. Unsupported synchronous
registry adapters fail before asynchronous engine admission is configured.

Local follow-up validation covers minimum copy cadence, serial physical batches,
role-wide concurrent cancellation, observer loss and injected GPU registration,
launch and callback failures. Model CI is deliberately deferred by user request;
these local checks do not establish end-to-end latency or precision results.


## History-free resident input

`append_inputs=true` accepts raw joined prompt deltas on a held KV-only session.
The original MM allocation and `Sessions` owner retain slot authority. The engine
retains token/dependency identities and only the model hook's declared last-row
tails; it does not persist historical embedding tensors. `request_step` must
match the resident logical cursor. The previous activation's unforwarded sample
is prepended and forwarded with the new input. Model position continuation is
handled by the native prompt service using `history_rows` and
`history_tail_rows`; there is no per-request Python callback or MM history read.
The scheduler sees the full token IDs and explicit current tensor interval
`[input_start_len, prefill_len)`. Missing/changed resident prefixes fail explicitly:
without history the caller must reopen and resend complete input to recompute.
Cancellation, growth, publication receipts and physical drain use the same
original KV-only owner as full-input generation.

`session_hold` alone never disables a declared history resource. History is still
required for cross-consumer reads, rollback or recomputation that needs omitted
inputs. Resident append is an explicit input protocol, not a model identity
switch. Its local bookkeeping is not a second page/slot ownership authority.

Segmented sampling can declare `input_extra_infos.generation_sampling` as
`{"kind":"start","scope":"..."}` or `{"kind":"continue","scope":"..."}`.
Start marks the current prompt end; Continue requires the same healthy resident
held Execution and unchanged canonical generated IDs. The original owner keeps
only scope/start/accepted-end, and SGLang seeds repetition, presence and frequency
penalties from its full canonical input `[start,end)`; it does not copy a token
ledger or inherit `min_new_tokens`, stopping state or generation budgets. Initial
virtual prompt rows are excluded. Inserting prompt rows or changing an accepted
token requires Start. A same-owner rewind can retain only an unchanged generated
prefix; cold continuation or continuation after execution reset fails explicitly.
Explicit boundaries on deferred, suppressed-sample, prefill-role or forward-only
execution are rejected. Successful graph cancellation drains the original owner
and removes its range; failed drain retains that owner for cleanup, not reuse.
This contract does not establish model CI acceptance for callers not validated
with it.

A held-slot failure is a request error. MM prefix discovery returns its actual
pinned prefix. The required `kv_recomputable` compute capability controls consumer
validation: a consumer unable to reconstruct a required prefix fails before
forward; explicit prefix zero permits cold production. History defaults to its
committed KV extent. The engine chooses a valid replay boundary from available
inputs; the MM resource registration flag does not decide that boundary. Subscription or
primary routing changes do not prove that destination slots contain data. Exact
acquisition, transfer completion and final publication validation remain owned by
Data Flow, including physical drain on cancellation and failure.


## Held publication completion and page cadence

`held_publication: {async_completion: true, page_stride: 4}` configures retained
history/KV completion across activations. Async completion is enabled by default.
When page_stride is omitted, its token interval is the smaller of eight pages
and the held allocation window (allocation_chunk, or context capacity when no
chunk is declared), rounded to complete pages with a one-page minimum. A stride above one requires async
completion. Non-held requests retain their ordinary final completion fence.

Submission still awaits native admission and necessary data dependencies. Current
input views can feed forward while original history copy Futures run; generated
history uses the same logical/physical input pair with output intent, preserving
the original input length, generation budget, output ranges and physical producer
validation. Only completed full KV pages are published during a held execution;
a page cadence boundary batches previously private pages. History rows may be
staged without publishing a visible manifest. Below the cumulative full-page
threshold, no publication is activated; necessary local input copies and cleanup
still retain their original physical fences. Non-held generate completion confirms
all accepted publication receipts. No new slot or lifetime registry
is introduced: the original MM lease owns allocations, copy receipts, staged
history and the publication version.

Each activation hands completion observation, obsolete cursor retirement and
current input-borrow cleanup to the shared bounded Rust OrderedLane. Backpressure
at its capacity is a native Future. Session close/reset/cancel joins the lane,
flushes the final partial tail when appropriate, validates all original receipts
and drains actual writers/copies. Asynchronous errors remain sticky on the same
execution, reject subsequent activation preparation, and preserve failed input
handles for cleanup retry. A generate completion in this mode acknowledges the
activation, not durable history/KV publication; consumers requiring a published
manifest must await their actual Data Flow dependency. Historical payload reads,
checkpoint dependencies, overwrite hazards and capacity waits are not bypassed.

At session exit, pending complete pages are flushed and confirmed before the
retained parent is sealed for its partial tail. Frozen page children borrow that
parent; their proofs must not be replaced by the parent proof. Lookahead-limited
tails preserve existing component proofs and fill only missing slots. These
dependency waits occur at session exit, not at each held generate completion.

This path was first pushed for collaboration before integration CI under the
2026-11-16 user authorization. Compile/static review is not model or cancellation
acceptance; exercise history+KV, KV-only, cadence boundaries and failure/close
before declaring deployment acceptance. The subsequent user instruction enables
the feature by default; disabling it explicitly preserves per-activation drain.
