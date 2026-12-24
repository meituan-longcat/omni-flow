# Control-flow validation

The SDK tests exercise native owners through Python business and asyncio
boundaries. Rust unit/integration tests cover the compiler, reducers, transport,
discovery and resource mechanisms. Frozen graph oracles retain historical
expected values; updating implementations does not authorize changing goldens.
Build instructions are in the [package README](../README.md).

## Historical assertions

`check_*_compat.py` runners copy archived tests into temporary directories, adapt
imports and explicit implementation observations, then execute them against the
requested native extension. They never edit `omni_flow/control_flow`. Production
startup neither imports those tests nor installs old module aliases.

For example, select original paths relative to the archived tests directory:

```bash
python omni_flow/control_flow/tests/check_full_compat.py \
  --native-library "$OMNI_FLOW_TEST_NATIVE_LIBRARY" \
  --test test_graph_compiler.py --test test_protocol_events.py \
  --junitxml=artifacts/control-flow-selected.xml
```

`--test` is repeatable; remaining options go to pytest. Some adapters execute
native Rust test cases and accept `--native-test-binary` to reuse a built test
binary. A selected pass is not a full-suite pass. Record the complete selection,
excluded files, skips, failures and extension fingerprint with each run.

Some archived fixtures require removed Data Flow V1 private dispatch, allocation
or client-ownership APIs. They cannot be validated by aliasing V2 objects to V1
names. Report these cases explicitly and validate the real V2 boundary
separately. Historical production-graph inventories can also differ from current
example graphs; compare against a frozen baseline before attributing failures
to a control-flow change. Do not silently skip or weaken their assertions.

Retired V1 assertions and their current boundary coverage:

- `test_entry_backpressure_cancel.py` patched the removed V1 client's
  `_send_resource_request` retry protocol (18 parameter combinations). Native
  HTTP disconnect/timeout and physical drain are exercised by
  `test_native_http.py` and `test_native_graph_origin.py`; actual V2 capacity
  resume/cancel and copy ownership are exercised by
  `../../data_flow/v2/tests/native_python/test_native_resources.py` with
  `--cuda --tcp`. These are separate boundaries, not a claim of the same
  HTTP-to-model end-to-end coverage.
- The V1 `TmpBufferMemoryPool` private offset/refcount test was removed from
  `test_resource_admission.py`. V2 streaming create/copy/release and retained
  grants are covered by the same real-daemon resource suite.
- V1 Python MM RPC timeline propagation and the two MM Torch worker-profiler
  cases no longer describe the Rust daemon. `test_native_mm_observer.py` checks
  actual daemon identity and observation failures; `test_python_payload.py`
  checks MM request timeline propagation and failure restoration. Encoder,
  decoder and diffusion worker-profiler cases remain.
- The Python collector mount/broadcast mock was replaced by the existing
  `test_native_rust_bindings.py` real-socket route/idempotence/rollback test and
  `observability.rs` partial-start/failed-cleanup coordinator contracts.
  Legacy Entry mount-independence assertions now run in that real-socket test;
  duplicate replica completeness mocks are covered by
  `src/observability/http_tests.rs::backend_profile_uses_route_capability_and_keeps_failed_replica`.

The live example ABC manifest now identifies `generate` as the assembly node
where examples removed `join_input`; field thresholds, facet counts and result
port assertions are unchanged. Frozen graph oracles were not edited.

The fake `_Engine` / `_EngineHandle` Role fixture has also been retired. Its
synthetic `started`/`handles` maps and patched Python engine dispatch no longer
exercise the typed native graph-call owner. Resource-only assertions were
migrated to the actual native coordinator; graph and cancellation assertions
which exercise real engines remain. The removed fixture scenarios map to:

| Retired fixture scenarios | Active native coverage |
| --- | --- |
| Result iteration, request metadata, callback false/error and queued result cancellation | `test_native_graph_origin.py`, `test_python_execution.py`, `roles/graph_call/tests.rs::consumer_success_false_and_failure_have_one_physical_terminal_owner` |
| Pre-cancel, registration, lifecycle admission cancellation and rollback | `roles/graph_call/tests.rs` preparation/rollback tests, `test_python_lease.py` managed-scope and Role-boundary tests |
| Cancellation endpoint ACK, cross-loop hooks and physical drain | `roles/cancellation/coordinator.rs`, `test_python_role_forward_scheduling.py`, `test_native_graph_origin.py` |
| Admission waiting, shutdown claims, concurrent shutdown and retry | `test_python_shutdown.py`, `roles/lifecycle/shutdown.rs`, retained Role limiter/resource barrier tests |
| Origin capacity while terminal callbacks drain | `test_native_graph_origin.py::test_native_consumer_joins_business_finally_before_resource_drain` (now also checks admission remains held) |
| V1 attachment staging/rollback, inbound media and batch source-release aliases | Real-daemon `test_native_media.py` (including TCP), `test_python_payload.py`, `test_python_resources.py`, retained dynamic batch resource-admission and localized cache-hit tests |
| V1 MM-client construction order and Python registry readiness spies | Real-process `cluster/test_real_role_cluster.py`, `test_python_discovery_values.py`, `roles/lifecycle/startup.rs::replica_barrier_only_waits_lower_roles_and_counts_resource_groups` |
| Monkeypatched fake-engine transport adapter constructor | `test_python_payload.py::test_native_payload_roundtrip_and_explicit_wire_adapters` and retained real-RPC materialization tests |

Request-time MM callbacks require explicit async adapters; synchronous IO
fallback is rejected. Pure computation runs on business workers. Cancelled observers
still await physical completion, with a physical error retained as the
`CancelledError` cause; tests check the original exception identity. Neither
contract requires restoring the former Python executor or request maps.

The process-assembly fixture now compiles two real graphs and checks concurrent
bootstrap against native contexts and registered handlers, including unknown
graphs and foreign-role rejection. It no longer sends result envelopes to a
fake interface handler. Actual first-packet dispatch and remote execution remain
covered by `test_execution_remote_bootstrap.py` and the real-process cluster
suite.

## Architecture-aware adaptations

These adapters are explicit test infrastructure, not alternate production
implementations:

- Private Python actor Tasks, coordinator maps, locks and worker proxies are
  observed through actual native state, snapshots, worker identities and physical
  drain. Tests do not create idle Python owners just to satisfy a spy.
- Resource retry, admission, cancellation and retirement injections target real
  native reservations, blocked business/MM cleanup and native fences. Business
  outputs, exception identity, terminal status and cleanup assertions remain.
- Native values use their real constructors, `replace` and explicit export
  methods where archived tests used dataclass helpers. This does not restore
  dataclasses or reflective compatibility wrappers in production.
- Redis mock tests use `discovery_diagnostics` and explicitly injected
  `RedisSDKRegistry` owners. Their Python Redis calls are test seams; real service
  registration and routing use `NativeServiceRegistry` and Rust Redis connections.
  Shared native value/route-key conversion helpers are also used in production.
- The historical synchronous ABC arrival fixture explicitly uses one business
  worker to retain the original single-event-loop completion order. Its graph,
  inputs and assertions are unchanged. Non-sequential asynchronous forwards may
  complete out of order in both implementations; production concurrency is not
  reduced to satisfy this fixture.
- Timeline configuration uses native setters with restoration. Recorder/profiler
  injection helpers observe real recording, tracing and cleanup boundaries.

The transformation entry point is `compat_imports.py`; specialized
`architecture_*`, `*_diagnostic_imports.py` and observation helpers document
individual mechanisms. `deterministic_runtime.py` drives native reducers for
controlled parity tests; live services use the native execution scheduler.

## External services and evidence

Redis, native RPC, Data Flow daemon, Ray, cluster and slow resource-soak checks
have additional environment requirements. Report unavailable prerequisites
separately from semantic failures. An in-memory or mock pass does not establish
real network, daemon, GPU or model correctness.

Keep logs/XML, exact test selections and source/native fingerprints under
`artifacts/`. Correctness checks and fixed-release service benchmarks provide
different evidence; historical checkpoint counts do not validate current source.

## Required test layers after source reorganization

Run from the workspace root:

```bash
source docker/rust_build_env.sh
# Core unit tests AND application integration tests; neither subsumes the other.
cargo test -p omni-flow-control-core -p omni-flow-control --no-fail-fast
cargo build -p omni-flow-control --features python
export OMNI_FLOW_TEST_NATIVE_LIBRARY="$CARGO_TARGET_DIR/debug/libomni_flow_control.so"
python -m pytest -q omni_flow/control_flow/tests \
  omni_flow/testing/test_control_flow_imports.py
python omni_flow/control_flow/tests/check_full_compat.py \
  --native-library "$OMNI_FLOW_TEST_NATIVE_LIBRARY" \
  --test test_graph_compiler.py --test test_protocol_events.py
```

The tests' `conftest.py` loads the selected native library before collection;
subprocess helpers load that same explicit library. Without the override,
Python uses the installed extension. A missing library is an error, not a skip
or fallback. Do not reuse a running Python process after rebuilding its library.

Discovery tests launch isolated Redis processes. Put an executable
`redis-server` on PATH for Python tests; Rust tests also accept
`OMNI_FLOW_REDIS_SERVER` as an explicit binary path. This differs from tests
marked `redis_integration`, which require `OMNI_FLOW_TEST_REDIS_URL` for a running
service. Source `omni_flow/deploy/create_env.sh` when model dependencies or the
container Redis library paths are needed.

Coverage is layered, not complete merely because every test file collects:

- Default Rust tests do not compile Python-feature-only test bodies. Use
  `cargo check -p omni-flow-control-core --features python --tests` to check those
  bodies; SDK behavior still requires running the Python regressions.
- Plain pytest excludes archived assertions. Run compatibility selections
  explicitly and report the exact selection.
- Real Data Flow daemon/CUDA, multi-process cluster and DeepSeek/Qwen3 Omni model
  CI remain independent acceptance evidence. Unit tests cannot replace them.
- Frozen fixtures validate recorded behavior; they are not another supported
  runtime and must not be rewritten to make a refactor pass.


Python resource/exit regressions also import `omni_flow_data_flow_v2_native`;
install/build that extension from `omni_flow/utils/native_sdk` before
running the suite. For opt-in real-MM tests, prepare a directory containing the
installed native wheel (or a flat extension) and `omni-data-flow-v2` daemon, then set:

```bash
export OMNI_FLOW_V2_NATIVE_PYTHONPATH=/absolute/path/to/native-test-directory
export PYTHONPATH="$OMNI_FLOW_V2_NATIVE_PYTHONPATH:${PYTHONPATH:-}"
export OMNI_FLOW_V2_TEST_NATIVE_LIBRARY="$("${PYTHON:-python3}" -c \
  'import omni_flow_data_flow_v2_native as p; print(getattr(p, "omni_flow_data_flow_v2_native", p).__file__)')"
export OMNI_FLOW_V2_DAEMON="$OMNI_FLOW_V2_NATIVE_PYTHONPATH/omni-data-flow-v2"
```

Build those artifacts with `cargo build -p omni-flow-python-sdk` and
`cargo build -p omni-flow-data-flow-v2 --bin omni-data-flow-v2`. A CPU daemon pass
does not establish CUDA or model CI coverage.

## Failure-path regressions added by the deep audit

- `roles/cancellation/coordinator.rs`: endpoint Future construction/polling panics must
  complete a failed physical receipt and release coordinator activity. Repeated
  endpoint admission remains single-flight until its actual drain.
- `support/worker.rs`: failure to start a later worker must wake and join workers
  already started by the constructor.
- `roles/resources/manager.rs`: custom scheduler rejection/panic, including invoking a
  job before returning an error, must not begin physical release. The same native
  session barrier can retry after failure without double release.

Engine tests moved to `src/execution/engine/tests/engine_tests.rs` while retaining their Rust
module names. Binding source layout is now domain-grouped under `src/bindings/`.

## 2026-10-14 async-only contract update

`Forward::start` and every execution transport IO method now return an owned
Future; a transport cannot opt into a synchronous fallback. `ResourceRelease`
and Python resource callbacks use the async release contract. Tests inject
blocking external fault gates through the test-only `transport_fixture` adapter;
production has no counterpart. The old queued-control-worker fence test now
proves native fence progress while that worker is occupied, physical owner
retention, and no resend after duplicate cancellation.

Python constructors and resource hold callers are migrated together. Negative
binding tests reject sync-only resource callbacks before invoking them. The
shared runtime timer tests require `--features io`:

```bash
cargo test -p omni-native-runtime --features io io::timer --lib
```

Historical compatibility runners are not acceptance requirements for this change.
Protocol/ordering/ownership assertions remain in the current suite. Model CI is
excluded at the user's request; the empty graph benchmark is framework evidence
only. Earlier checkpoint counts above do not validate these later API changes.

### Batching async input release (2026-10-14)

`test_python_batching.py` covers pending native/custom release, peer progress,
close fences, cancellation during release, original exception identity,
reservation scheduling rejection and callback-loop teardown. Custom leases
implement `async release_async()`; synchronous lease callbacks are rejected.
`support::batching::tests` additionally checks release Future panic settlement.
The post-`e17721c5` snapshot passed 505 Python tests and 324 Rust core unit tests
(1 explicit allocation/timing ignore); these results do not replace model CI
or a batching performance comparison.

The subsequent close-boundary audit reproduces cancelled/repeated-close
failures and adds concurrent close, rejection after shutdown and reentrant stop
during lease validation. On base `f35bd530`, the full Python suite passed 509
cases; after adding the reentrancy case, the batching suite passed 24 cases.
Rust core passed 324 tests with 1 explicit ignore. The original 505-case result
above belongs to the preceding snapshot.

Final push candidate on `fc590a07` / SGLang `9c80899ad0`: 510 Python tests
passed; both Rust crates passed 444 tests with 2 explicit timing/allocation
ignores. Redis discovery initially failed to execute the default Redis binary;
rerunning the full suite with the documented `OMNI_FLOW_REDIS_SERVER` succeeded.
