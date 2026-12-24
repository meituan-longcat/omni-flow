# Rust control flow

Rust owns graph compilation, reducers, execution scheduling, transport,
discovery, cancellation, admission and resource lifetimes. The required native
extension is the only control-flow implementation used by services; there is
no backend selector or Python fallback. The old `omni_flow/control_flow` Python runtime has been removed. Historical
test inputs used by interoperability adapters live in `tests/fixtures/reference_cases`;
they are not a runtime fallback.

## Redis request scheduling

Discovery owns a 2 ms command batch over the shared Rust Redis SDK. Commands
retain submission order; business Lua operations remain indivisible, and each
caller awaits its own Redis result. Dropping an observer does not discard an
accepted mutation. A transport failure is reported without replay. Existing
business pipelines, including cancellation-check batches and Data Flow metadata
transactions, keep their own batching boundaries. Cancellation checks use a
separate 2 ms batch, without a second command-batch delay.

Role inventory and deployment readiness use a refresh timer capped at 50 ms when
background querying is enabled (explicit faster intervals are preserved; IO
and scheduling can delay completion). Readiness cache validity is capped at 50 ms.
Readiness observations retain exact member boot identities and expire no later
than the earliest member heartbeat. Hot routing reads local observations;
cold, expired, or mismatched observations use a batched Redis query. This admits
bounded status staleness; explicit nonpositive query intervals disable caching.
Heartbeat and load reporting retain their own publication cadence.

Graph-call registration is awaited before dispatch. Session graph indexes support
cross-instance cancellation discovery even without business cancel hooks; they
are distinct from interface cancel routes, which are registered only when the
interface has an actual hook. Cancel marks, graph registration and removal use
the same ordered command owner within each registry. Cross-registry dependencies
still await publication receipts. Graph-index lookup and stale-index repair form
one atomic operation so cleanup cannot overtake a newly published registration.

## Input devices

Graph inputs without `.attr(...)` use `auto` residency. CPU tensors stay on CPU;
accelerator tensors go to the consumer role's local rank-zero accelerator when
that device has a registered temporary buffer pool, otherwise to CPU. Producer
physical ordinals are never used to select the consumer device. Non-tensor values
remain on CPU. The shared Rust input planner applies this to all graph callers.

Use `value.attr("cpu")` or `value.attr("accelerator")` to override residency;
`value.attr(device="accelerator")` remains supported. An explicit accelerator
request fails if the consumer has no accelerator temporary pool. The graph
compiler preserves this policy until source metadata is available at runtime.
Existing serialized graphs with explicit `cpu` entries retain that policy;
regenerate them to adopt the new defaults.

Producer placement is separate from consumer placement: shared audio, vision,
VAE, text and action encoders preserve the computed tensor's device by default,
and use CPU when that source device has no temporary pool. Explicit encoder
output declarations remain checked overrides. Cached tensors use the same
placement rule as uncached tensors; host cache indexes and JSON descriptors
stay on CPU. These encoder adapters still use the existing Python resource
programs over Rust-owned MM Futures; this is not a full Rust cache migration.

MM device pool keys are remapped once from MM visibility to the role's visibility
order. For example, MM `[4,1,7]` and role `[7,4]` maps role `cuda:0` to physical
GPU 7's pools. A weight-only rank zero does not borrow rank one's temporary pool.
`native_device_tmp_gb=0` disables device temporary pools; omission retains the
existing 1 GiB deployment default. Fallback uses actual registered pool
capabilities, not merely the existence of GPU weights or a CUDA runtime.

The current native MM materialization backend remains CPU/CUDA-only. NPU
placement policy tests do not establish NPU transport support.

## Layout and boundaries

| Path | Responsibility |
| --- | --- |
| `core/Cargo.toml` | Reusable Rust crate, whose library entry is `src/lib.rs`; owns mechanism unit tests. |
| `Cargo.toml` / `bindings/` | Framework Python integration; no dependencies on example applications. |
| `../examples/native_bundle/` | Application composition that links and registers the example entries. |
| `src/` | Native domain modules and shared error types; see [architecture](docs/architecture.md). |
| `src/bindings/` | Domain-grouped PyO3 adapters and registration; `python_*.rs` files are Rust source. |
| `sdk/*.py` | Flat Python SDK modules for graph source capture, business callbacks, asyncio consumers, ContextVars, service startup and MemoryManager/Torch integration. |
| `__init__.py` | Package initialization and native-extension loading. |
| `tests/` | Native/SDK regressions, frozen graph fixtures and explicit historical-test adapters. |
| `tools/` | Development and fixture-export utilities. |

Graph values, compiled plans, protocol events, runtime actions, metadata,
transport codecs and timeline statistics are native objects. Opaque Python
business values retain their identity. Python still executes graph modules and
business code and adapts async generators, ContextVars and external SDK objects.
Native graph-call owners manage admission, cancellation, result ACK and physical
drain; Python methods only bind these owners to business values and loops.
Default HTTP graph routes and registered native handlers execute in Rust; actual
Python route overrides retain their business callbacks. `GroupedInputs` retains
Python list/mapping behavior. Launching Python Compute Flow roles still requires
the Python SDK; this is not a standalone all-Rust inference service.

Idle remote retirement releases the participant's resources but retains its
physical cleanup receipt in the native ingress lifecycle. Other participants
may run longer than the terminal retry TTL, so elapsed time cannot invalidate
that receipt before the graph owner joins cleanup. A successful owner cleanup
handshake starts the receipt's retry-retention clock; a new binding or bootstrap
invalidates the old incarnation's receipt. Logical cancellation alone does not
prove physical cleanup. If the owner disappears without cleanup, the small
unacknowledged receipt remains until transport shutdown rather than inventing
an abandonment or completion fence.

Production callers use `omni_flow.control_flow.sdk` modules or the native
extension directly. Removed module paths have no compatibility aliases. Test
observations and Redis mock adapters live under `tests/`; they do not replace
production scheduling, Redis connections or resource ownership.

See [the functional source map](docs/architecture.md#功能目录导航第二轮整理) and
[Python code responsibilities and removals](docs/python-boundary.md).

## Discovery, Resource Planning & Observability Boundaries

- **`discovery/cluster_scheduler.rs`**: Leader-fenced Redis state for Ray-free node discovery, monotonic epoch leases, atomic multi-node Gang allocations (enforcing node liveness, non-draining checks, CPU microcore bounds, and advertised accelerator existence), atomic `deregister_node`, single-key TTL command receipts (`EX 3600`), and `ratio_auto` / scale-in deletion-cost planning.
- **`discovery/resource_operations.rs` & `discovery/resource_planner.rs`**: Dynamic role conversion reservation, atomic phase/control state machine (`status_summary` via single atomic Lua read), `/resources/{snapshot,convert,operations,scheduling,cluster_policy}` Entry HTTP handlers, and fail-closed `503` on Redis read errors before policy mutation.
- **`discovery/balance.rs` & `discovery/policy.rs`**: Keyed session affinity with `ASSIGN_AFFINITY` O(1) preferred fast-path & bounds check, load-skew/overload migration, and `requests_kv_cache_aware` macro-page cache-aware routing.
- **`observability/{mod,http,profiler}.rs`**: Shared export path containment (`validate_export_target`) for `/timeline`, `/timeline/profile`, and `/profiler/control` restricting writes to configured roots (`OMNI_WEBUI_TIMELINE_PROFILE_DIR`, `OMNI_FLOW_PROFILER_DIR`, `OMNI_FLOW_OBSERVABILITY_EXPORT_DIR`, or system temp dir), disallowing `..` traversal, and validating `.json`/`.txt` extensions on HTTP report export.

## Build and test

Run from the repository root. Control Flow depends on the shared Rust Data Flow
SDK in `omni_flow/data_flow`, so both crates must be present. The container
installer builds the package; an existing development environment can install it
with:

```bash
python -m pip install ./omni_flow/control_flow
```

To test a local debug extension without replacing the installed wheel:

```bash
source omni_flow/deploy/create_env.sh
source docker/rust_build_env.sh
cargo build --features python --manifest-path omni_flow/control_flow/Cargo.toml
export OMNI_FLOW_TEST_NATIVE_LIBRARY="$CARGO_TARGET_DIR/debug/libomni_flow_control.so"
python -m pytest -q omni_flow/control_flow/tests
cargo test -p omni-flow-control-core -p omni-flow-control
python omni_flow/control_flow/tests/check_protocol_compat.py \
  --native-library "$OMNI_FLOW_TEST_NATIVE_LIBRARY"
```

Both crates must be selected: testing only the application manifest does not
run core unit tests. Build and test commands above share the workspace cache.

See [tests/README.md](tests/README.md) for test selection, architecture-aware
adaptations and environment requirements. Test results belong to the source and
native binary actually tested; collection alone does not establish correctness.

## Streaming result ownership

Role graph calls retain local resources while results are queued or a callback
is consuming them. Advancing the async iterator acknowledges its preceding
result: finish using borrowed tensors before advancing. Closing the iterator
abandons unread results. Cancellation intent alone does not release an active
callback's borrow.

`wait()` and `drain()` are terminal observations: they abandon pending result
borrows and return metadata. Consume borrowed tensor payloads through async
iteration, and do not make terminal observations concurrently with a callback
using borrowed data. Direct `ControlFlowEngine` callers can enable this contract
with `retain_results=True`.

## Performance measurements

Install a release build before running the real Role benchmark:

```bash
source omni_flow/deploy/create_env.sh
python -m benchmark.control_flow.benchmark \
  --control-only --concurrency 1 4 8 16 32 64 128 256 512 \
  --requests 896 --warmup 128 --repeats 5 \
  --output artifacts/control-flow-rust-measurement
```

Each repetition starts a fresh service and alternates concurrency order. Preserve
source/binary fingerprints, resource configuration, CPU affinity, all request
results and physical cleanup records. Control-only mode excludes compute/data
work; its results do not establish model inference performance. Raw historical
measurements remain under repository `artifacts/` and are not claims about a
later build.

## Extension and protocol documentation

- [Native implementation registry](../../.agents/plans/business-runtime.md): typed forward, cancel, HTTP and transform bindings, original MM ownership and ABI restrictions.
- [Protocol semantics](docs/token-path-semantics.md): retained token-path design.
- [Performance guide](docs/performance-guide.md) and [Compute observation boundaries](docs/compute-observability.md).

Default request initialization binds the original native Data Flow request and
cleanup services, and discovery binds `NativeServiceRegistry`. Python session
lease factories, lifecycle overrides and the former preload register/unregister
hooks are rejected at startup. Empty parameter sets do not bypass that check:
a custom business scope can own state even without a named parameter.

The native graph projects subscriber destinations into framework metadata.
Payload admission submits them through `ClientCommand::PreloadSubscribers` to
the same Data Flow request. Its original operations and child requests own the
preload IO and cancellation fence. Idle Prepare/Release may preserve those
operations across activations. Finalize invokes native Cleanup::Finish, which
joins the request's physical retirement before releasing graph admission and
acknowledging terminal completion. The per-generation CF Preloads phase owns no
separate subscriber registry and must not end a later activation's request.

The old Python preload callback backend, subscriber reference ledger and
endpoint-priming API have been removed. The discovery diagnostic lock remains a
local metadata lock and carries no preload resource ownership. Low-level legacy
session-lease SDK helpers remain migration items; they are not default Role
request initialization and cannot be installed as request lifecycle callbacks.

### Physical DATA waits and RPC liveness

Native DATA delivery uses `rpc::request_physical_async`. The caller explicitly
negotiates versioned progress frames with a per-exchange token. An owned native
async handler sends these frames while its operation is pending; a matching
frame renews the existing peer inactivity deadline. Input materialization may
therefore wait for MM capacity without being confused with an unresponsive peer.
Graph cancellation and graph deadlines still govern business execution.

Progress is not an ACK: the caller's receipt, retained input, server ingress
permit and shutdown fence remain pending until the actual final reply. Socket
reuse also requires that reply. Invalid progress tokens discard the socket.
Peers that do not support progress retain the previous timeout behavior;
ordinary RPCs and injected SDK transports retain their existing contracts.

本轮移除同步扩展回退和无用 Python 包装后的接口说明见 [架构](docs/architecture.md)，
实测 TTFT/TPOT、逐启动波动、局部线程收益及验证限制见
[单接口 1～128 报告](../../.agents/skills/omni-flow-performance-optimization/references/findings.md)。

## Field affinity and downstream load

详细配置、资源语义与异机部署步骤见 [字段亲和调度与负载上报](docs/field-affinity-load-routing.md)。

Declare content affinity on the consuming interface:

```python
load_balance=KeyedLoadBalance(input_key_name="hash_id")
```

The field must occur in **every** original `inputs_or` alternative (including
`activate_by_count` alternatives). Values are `int` or `str`; booleans, floating
point values and tensors are rejected. Integer `7` and string `"7"` are different
keys. Inline native scalar descriptors are read without fetching tensor data.
A single physical instance with one DP routes directly without reading the key
or installing a binding. A process with multiple DPs still needs selection.

Affinity uses the supplied value as an opaque identity in the shared binding
store. A previously unseen identity chooses the lowest effective load; subsequent
calls reuse its binding. Interfaces of the same role automatically share bindings
when their `input_key_name` is equal; Session interfaces share session bindings.
Different input-key names have separate namespaces; round selection has no binding.
This is load-aware affinity, so it does not promise a
fixed modulo/hash-to-instance mapping after bindings expire or topology changes.
Session routing keeps its session identity and never moves a live binding merely
for load: private streaming state cannot migrate without a state-transfer protocol.
Stateless example encoders use `hash_id`; PersonaPlex Mimi retains session affinity.

Each upstream Role owns a native discovery cache, refreshed by
`server_register_query_interval` (default `0.1` seconds). Every Role configuration
can set:

```yaml
scheduling:
  enabled: true
  report_interval_ms: 100
  request_load_pct: 1.0
  load_factor: 1.0
  selection_margin_pct: 10.0   # score points above minimum eligible for new assignments
  migration_threshold_pct: 90.0
  migration_margin_pct: 10.0
  migration_percentile: 0.9
load_reporting:
  source: auto                 # auto, requests, slots
  dp_devices:                 # optional; explicitly map TP/PP ranks for each DP
    "0": [0, 1]
    "1": [2, 3]
```

Effective load is `reported_load * load_factor + local_dispatch_estimate`.
Each dispatch adds `request_load_pct`; a new sample resets the estimate, while
rereading the same cached sample does not. A previously valid sample that stalls
for ten sampling intervals (at least one second) is treated as 100% load. Estimates are scoped to physical boot
identity and DP. Different interfaces of the same role share this accounting.
New assignments rotate among replicas whose effective score is at most
`minimum_score + selection_margin_pct` (inclusive; default 10 percentage points).
RoundRobin retains its local cursor; keyed assignments use one atomic Redis cursor
per role/affinity namespace, shared across upstreams, in the existing assignment
transaction. Existing bindings do not advance that cursor. A zero margin restricts
rotation to the lowest-score replicas, including all ties. Disabling scheduling
restores the original round-robin and binding-count selection.

Input affinity with `keep_sequential_order=true` is rejected during graph validation:
changing input keys can select different replicas, which cannot observe each other's
session predecessor. Use session affinity for ordered state or unordered input affinity.
The direct discovery API also never migrates an explicitly ordered binding.

A stateless binding can move on its next dispatch when its effective load exceeds
all of the absolute threshold, configured percentile and `p50 + margin`, and the
lowest-load destination is better by more than the margin. Already prepared sends,
retries and physical readers retain their original destination. Terminal controls
reach all destinations touched by a field-routed stream before retirement.

`requests` reports `100 * active_requests / max_running_requests` (clamped to 100;
an unlimited request limit contributes zero). `auto` uses bound MM pools when
available and otherwise request utilization. `slots` treats missing pool capacity
as 100% load. Native sequence/KV bindings used by SGLang and diffusion automatically
register their physical history/KV pools. Shared pools are counted once, and the
highest pressure among history, KV and all TP devices is the DP's load, equivalent
to choosing the smaller remaining-capacity percentage. CPU history pools constrain
all DPs. Without `dp_devices`, DP=1 uses all devices; otherwise GPU ordinal equals
DP index. Multi-GPU-per-DP deployments must declare the mapping.

The MM `pool_load` control operation reports exact capacity, available slots,
remaining percentage, location/epoch and smoothed pressure. Pressure increases
immediately; decreases use the daemon's `load_smoothing_ms` (default 300; zero
turns smoothing off). Sampling uses native asynchronous MM IO; admission and page
ownership remain in the existing MM resource machinery.

A first `GlobalParameters("history", subscribers=["prefill", "decode"])`
declaration can specify the complete consumer-role roster; references inherit it
when the graph collection is assembled. Without a declaration the compiler infers
all consuming roles. Unknown roles, conflicting declarations and omitted consumers
are rejected. The upstream transport attaches the full physical subscriber roster,
including boot identities, DP sizes, loads and MM endpoints, to native framework
metadata before delivery. These are potential consumers, not permission to allocate
or retain pages on every replica. Actual subscriptions and release remain scoped to
the selected downstream's native MM request owner; no Entry-owned canonical route
or additional global-param lifetime authority is introduced. The inventory and
resource metadata can support future cache-aware selection without changing the
ownership contract.

### External input waits without temporary resources

A streaming business activation can declare a paired external-input boundary
with `async with role.temporary_resource_idle(): ...`. The activation must hold
no temporary tensors, mapped inputs or pending MM IO across this boundary and
must perform no MM operations inside it. Socket/control state and ordinary
inline values may remain live. This is explicit resource ownership, not an
inference from a role/model name or from an arbitrary suspended coroutine.

The native graph owner keeps the activation counted for cancellation and graph
drain, but excludes this declared wait from temporary-resource idle admission.
Other active work, retained coordinator data, unconsumed results and physical
fences still block cleanup. On exit, the resource holder is restored before
joining any admitted cleanup; exceptions/cancellation join the same native
owned Future. Global parameters continue to use their existing session hold
and finalization rules. Ordinary business activations retain the default
conservative cleanup behavior.

The same idle fence retires origin media scopes after inbound media consumers
drain. A subsequent activation stages into a fresh scope under the same graph
request; terminal cleanup remains idempotent. This prevents streaming input
blobs from accumulating until the connection closes.
