# Native SDK extension assembly

This crate only assembles one Python extension and its shared value adapters.
Domain implementations live with their owners:

- Data Flow SDK: `omni_flow/data_flow/client/native`.
- Shared abort bindings: `omni_flow/utils/native_sdk/abort.rs`.
- Encoder shutdown bindings: `omni_flow/compute_flow/encoder/native`.
- Diffusion V2 bindings: `omni_flow/compute_flow/diffusion/native/bindings`.
- LLM execution: `omni_flow/compute_flow/llm/native/bindings`.
- SGLang adapter: `omni_flow/compute_flow/llm/backends/sglang/native`.

Rust `#[path]` modules preserve one PyO3 type graph and the existing import ABI;
no resource authority, executor or lifecycle is introduced by this assembly.
The `benchmark` feature remains opt-in. It does not change production dispatch.

This assembly belongs under `utils` because it is shared packaging and language
binding glue, not a Control/Data/Compute execution layer. Keep it separate from
`utils/native_runtime`: that lower-level crate provides owned futures, completion
ports, callback adapters and the native service ABI, and is depended on by domain
crates. Making it assemble those same domain crates would reverse that dependency
direction. Domain algorithms, admission, cache state and resource lifecycle code
must remain in their owning modules; this directory only registers those bindings,
adapts shared values and defines the extension build. Benchmark bindings are
explicitly opt-in and must not add production execution policy.

# Shared MM / Compute Python SDK integration

The `omni-flow-python-sdk` crate owns the integrated PyO3 type graph. Its
historical import name, `omni_flow_data_flow_v2_native`, calls the V2 Rust library/core directly. No V1
module, MM RPC or fallback participates. `data_flow/client/sequence/identity.py`
now imports this module. `derive_page_ids`, contiguous read/COW/private planning
and slot binding share the actual V2 algorithms; Python holds no storage state.

The resource-owning sequence/tensor provider now has dedicated real MM/Redis,
Host/Device and cross-process gates. Kernel tests alone do not establish complete
provider coverage or model acceptance; outstanding work is tracked in
[the current checkpoint](../../data_flow/v2/RESUME_CHECKPOINT.md).
Incremental history checkpoints live in Rust session versions, not in a Python
ID cache. History storage IDs are not KV content IDs.

Build the wheel from a complete repository checkout with its shared lockfile:


```bash
python3 -m maturin build --locked --release \
  --manifest-path omni_flow/utils/native_sdk/Cargo.toml
```

For a source distribution, use the PEP 517 backend from this directory:

```bash
python3 -m build --sdist omni_flow/utils/native_sdk --outdir /tmp/native-sdk-sdist
```

The thin source-packaging hook delegates to maturin, then includes Rust modules
from the Data Flow client and SGLang adapter owners, including their shared
sampling module, at their existing workspace paths. Cargo already includes the Compute Flow binding owners through its path
dependencies. The source archive also carries the backend so wheel and metadata
hooks work after unpacking. Compilation, wheel layout and metadata still use
maturin directly. `maturin sdist` bypasses this PEP 517 hook; use the command above
to produce a complete source archive. No Rust source is copied in the checkout.

Isolated build, ABI/concurrency/Compute import verification, no global install:

```bash
bash omni_flow/data_flow/v2/scripts/ci_native_kernels.sh /tmp/NEW-ARTIFACT-DIRECTORY
```

The gate requires maturin and cached Cargo dependencies for `--offline` and uses
a debug build. Docker installation also builds/installs this wheel. The old
extension remains solely for not-yet-migrated V1 consumers, not as a V2 bridge.

Run the native provider suites together with one frozen daemon/extension pair:

```bash
bash omni_flow/data_flow/v2/scripts/ci_native_sdk.sh /tmp/NEW-SDK-ARTIFACTS cpu
```

`cuda` also runs actual GPU/rank cases; `full` additionally requires
`OMNI_FLOW_V2_TRANSFER_LIBRARY` and runs the typed resource and media remote TCP cases.
Media storage is included in all modes. Python adapter tests inherit the same
frozen extension via `PYTHONPATH` and daemon via `OMNI_FLOW_V2_TEST_DAEMON`.
CPU mode's
GPU/TCP skips are not evidence for those paths. Hardware suites must not overlap
model runs. The default build profile is release; use
`OMNI_FLOW_V2_BUILD_PROFILE=debug` for diagnostic runs. The script records source
and binary hashes and fails if sources change during acceptance. A successful
provider gate still does not replace DeepSeek/Qwen/diffusion model CI.

## Forward preparation

Per-request adapters use native owned asynchronous preparation. The SGLang
publication path does not call synchronous `Client.prepare_forward`: the original
worker's `publication.plan(slots, pool, parent)` only derives immutable geometry
and reserves an operation from the original delegated range. The existing TP/PP
envelope carries the exact plan. Each original worker then calls
`submit_publication_completion(descriptor, completion_stream)` without an MM join.

`completion_stream` is required: host workers receive `None`; device workers
receive the actual current computation boundary, containing all writes covered
by the publication, on the worker's device/context. A compute bundle joins its
collaborating streams and makes that joined stream current. The original bound
writer stream cannot stand in for this possibly broader boundary. Rust captures
the callback before returning, retains the receipt on the original WorkerOwner,
and asynchronously admits/attaches/completes the same MM child. Only after that
callback completes does the IPC completion event use an independent stream;
later model work does not extend the captured boundary. Controller sealing may
arrive first: its planned ticket admits the identical original child operation.
Terminal/checkpoint drain still validates every receipt and real IO fence.

Activation fences declare `joined_completion`: all component accesses on each
rank/device precede its one joined-stream completion record. MM may coalesce
their completion-only CUDA channels, as for held request writers, and returns
the actual physical participants. The logical component/slot coverage, parent
authority, per-component retention and final publication checks remain intact.
Different ranks/devices and Host channels stay independent. Ordinary planned
publications keep their independent-channel contract; this declaration is part
of the original operation's replay identity and cannot be changed on replay.

The retained physical receipts and the existing ordered `PublicationWriter`
serve different obligations on the same original owner. Receipts join local
compute/attach/ACK even when there is no delegate or a caller cancels observation.
The ordered lane serializes logical history publication/version progression.
Putting physical child completion behind a logical publication waiting for that
child would form a dependency cycle. Neither is an additional MM allocation,
permission or publication ledger; the daemon's original request ledger remains
authoritative. Runtime submission failure retains the failed receipt and owner;
it does not manufacture a successful physical drain.

The older synchronous `Client.prepare_forward(operations, ordinal=0, host=False,
attach=True)` remains an explicit SDK/testing entry for local writers, remote
controller authority and imported capabilities. It blocks on native IO and is
not an approved per-request asynchronous adapter path. Its native asynchronous
counterpart uses the same implementation. Other SDK/adapter migrations are not
claimed complete by the SGLang change. An operation is
`(source, slots, local_pool, participant_rank)`:

- With slots, source is a KV or history lease; history uses `local_pool=None`.
  Rust splits writable slots into bounded 256-page operations. `rank=None`
  selects all participants, while an explicit rank selects only that worker.
- With `slots=None`, source is a native capability carrier or wire JSON. This
  imports existing authority and requires `attach=True` and `local_pool=None`.

Each result is `(producers_or_exceptions, grants_or_exceptions)`, in input order.
Results within a row retain original chunk/component order. Callers must retain
successful producers and adopt/drain every successful grant, including successes
next to a failed row. Success is not a publication or completion ACK.

Partial source preparation uses the same native group cleanup as exported
sources: signal every original request, then observe every submitted operation's
physical fence. A lost cancellation acknowledgement remains an error but does
not skip these observations. Retained source handles stay with the original
worker guard until cleanup has established completion; dropping a Python handle
does not establish that IO has stopped.

A request may coalesce several logical components into one physical completion
channel on the same rank/device. Its capability list describes those channels,
not the full component inventory. Child publication must select pools from the
original producer's logical component indices. Routing checks preserve the
original owner/request/parent and rank set; native attachment verifies the actual
parent relationship and exact child event coverage. Neither matching rank counts
nor a client-supplied component list substitutes for that native validation.

Producer creation and component attachment share four in-flight IO permits per
call. Futures run on the calling compute worker with the GIL released; CUDA
imports keep that worker's context. This synchronous compute boundary creates
no Python thread pool or additional executor and must not block an asyncio owner
loop. Its budget is not a global limit on model request concurrency.

For multi-rank execution, prepare with `attach=False`, broadcast capabilities
with the existing failure protocol, then call the same entry with capability
rows on each rank. Actual rank broadcasts, batch-wide failure agreement and
physical completion fences are required protocol boundaries.

`prepare_forward_accesses` adopts a whole local or remote batch. LLM adaptation,
diffusion v2 scratch/cold-prefix/canonical preparation, old diffusion scratch and
worker imports share the native scheduler/parser. The low-level
`attach_owned_grants` API remains for resource readers and imported grants,
including read-only imports; it delegates to the same native implementation.
There is no legacy producer loop, capability-merge API or separate forward
attachment-batch implementation.

### Inline FP8 scalar conversion

`NativeResources` accepts `inline_e4m3fn_overflow`: `non_finite` (the native
SDK default) or `saturate_finite`. This selects overflow conversion for inline
E4M3FN numeric values only. Existing tensor storage is copied without recoding;
other dtypes and resource ownership are unaffected. Unknown values are rejected.
The shared PyTorch adapter determines its numeric library's CPU conversion
behavior once at initialization and passes that explicit contract to Rust.
Neither the model identity nor a Torch version string selects the algorithm.
No Python conversion or policy lookup is added to the per-request native IO path.

### Named request family retirement

A child name remains associated with its original family until the parent has
physically retired, even if the child itself has already finished. The Rust SDK
rejects rebinding that absent child alias while the family index retains it;
otherwise delayed parent cleanup could close or remove a successor request.
The alias can be admitted again after the original family retires. This uses
the existing family projection and does not create another lifecycle ledger.

Cancellation and release waiting for admission capture the original native
request ID before suspending. If another observer completes that generation's
retirement and the external name is reused, the old waiter must not fence the
successor or its children. Request-change notifications only wake observers;
they never authorize resolving a new generation for an old cleanup operation.

Generated child aliases are projections, not a reserved user-name namespace.
Family creation checks all proposed aliases against live requests and retained
family projections before changing the parent. A collision fails without
replacing another request or leaving the parent pending; consumed native IDs
are not reused.

Whole-family cleanup snapshots each child's original native request ID before
its first await, not only the child aliases. A concurrent observer may retire
the parent and make those aliases reusable while cleanup waits on a sibling.
Both cancellation and release retain the snapshot identities and cannot fence
or release a later request admitted under a retired child's name.

Cleanup of serving, shared-weight and mapping requests that have no external
name must also await the original native retirement ledger after a release ACK
is lost. A confirmed drain does not erase the original mutation error. Failure
to establish retirement leaves cleanup unconfirmed; callers retain their
original resource state.

Async request cleanup requires explicit async business overrides for
`prepare_request_release_async` and `release_tmp_cache_async`. A sync-only
override, including a synchronous body installed under an `_async` name, is
rejected before native cleanup submission. Default hooks still call the Rust
cleanup owner directly; actual async overrides join that same physical fence.
