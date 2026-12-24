# Legacy support migration matrix

This matrix accounts for every test collected from the old discovery, roles,
and timeline support packages.  The baseline is:

```text
discovery: 311
roles:      72
timeline:   29
total:     412
```

The formal single-stack suite collects 420 tests: all 412 legacy scenarios, one additional
RequestKey lock-isolation regression, one symmetric resource-cleanup regression,
two function-tracing regressions, and four public API contract tests.

## Source-file accounting

| Old source | Old count | Formal-stack coverage | Migration disposition |
|---|---:|---|---|
| `discovery/test_register.py` | included in discovery 311 | `legacy_support/discovery/test_register.py` | Full module rebound to the formal implementation. Covers registry keys and metadata, heartbeat health/TTL, cache refresh, topology changes, RR/Broadcast/Keyed/Session routing, route-key resolution, scalar/list KV, codec, lifecycle, concurrency, and Redis-error behavior. |
| `discovery/test_load_balance_strategy.py` | included in discovery 311 | `legacy_support/discovery/test_load_balance_strategy.py` | Full module rebound to the formal implementation. Covers RR slot/cursor changes, Broadcast fanout, Session affinity/release/TTL/rebuild, deterministic ordering, and concurrent update/balance. |
| `roles/test_entry_impl.py` | 24 | `legacy_support/roles/test_entry_impl.py` | Full module rebound to the formal implementation. Token/text splitting, Entry timeline collection/report routes, role-scoped endpoint discovery, and preload owner/refcount tests are retained. Preload ownership assertions now use `(session_id, gc_id)` `RequestKey`. Route discovery additionally asserts that it does not eagerly call the canonical Redis route installer. |
| `roles/test_session_lock.py` | 1 | `legacy_support/roles/test_session_lock.py` | Original tuple-key collision regression retained; one new test proves two GCs in one session have distinct request-scoped state. |
| `roles/test_timeline_recycle.py` | 11 | `legacy_support/roles/test_timeline_recycle.py` | Full module rebound to the formal implementation. Covers Role timeline status/control routes and acquire/renew/reacquire/release of all global params in one call, late/multiple MM discovery, fail-fast acquire, lease-loss callback/cancel, and release on exception. |
| `roles/batching_strategy/test_dynamic_batching.py` | 35 | `legacy_support/roles/test_dynamic_batching.py` | Full module rebound through the legacy import facade. Covers size/timeout batching, unique dispatch IDs for duplicate GC IDs, multi-frame merge, exceptions, sync/async normalization, cross-thread enqueue, concurrency limits, graph configuration, task retention, and cleanup. |
| `roles/batching_strategy/test_stop_inflight.py` | 1 | `legacy_support/roles/test_stop_inflight.py` | Full in-flight stop regression retained; stop drains queued work but lets an active backend batch finish. |
| `timeline/test_timeline_core.py` | 26 | `legacy_support/timeline/test_timeline_core.py` | Full module rebound to the formal implementation. Covers TDigest/stat math, interval naming, recorder clamp/profile/no-op rules, dual/cross-role aggregation, OR-group split, snapshots, concurrent flush, and report data. |
| `timeline/test_cross_role_hop.py` | 3 | `legacy_support/timeline/test_cross_role_hop.py` | Business scenario rewritten against `DataEvent` plus the token-path codec. It proves `_tl_send_wall` survives wire encoding, produces the cross-role metric, and remains absent for graph-entry events. The removed `FrameMessage/CtrlKind` shape is intentionally not preserved. |

No legacy test is unaccounted for or skipped.  There are no environment-only
omissions: Redis, HTTP/ZMQ, and memory-manager behavior in this support slice
is exercised with the same deterministic fakes used by the old suite.  Live
multi-process transport and real Redis cancellation belong to the formal
transport/cancel integration suites rather than this matrix.

## Public import and signature contract

`legacy_support/test_api_compatibility.py` is the executable cut-over contract.
It asserts behavior and signature compatibility for:

- DSL and graph symbols: `Graph`, `Role`, `RoleRef`, `GlobalParameters`,
  `GlobalParametersRef`, `Placeholder`, batching enums, and all LB declarations;
- discovery: `ServiceRegistry`, heartbeat/routing methods, RR, Broadcast, Keyed,
  and Session strategies;
- roles: constructor/env-compatible parameters, `graph_call_with_cancel`,
  `EntryImpl`, `RequestMeta`, `GraphCallResult`, and `GraphCallHandle`;
- support: session/request locks, request limiting, Dynamic/Continue/No batching;
- observability: timeline and function-tracing entry points.

Session locking and batching now use their canonical support modules directly:

```text
omni_flow.control_flow.support.session_lock
omni_flow.control_flow.support.batching
```

The former `control_flow.roles` compatibility modules have been removed. No
other module-level import-surface gap was found in the audited
discovery/roles/timeline tests.

## Additional formal-stack regressions

- `timeline/test_function_tracing.py` proves request-scoped metadata and global
  cross-role flow IDs are exported, and a mismatched trace context cannot
  contaminate the active trace.
- The preload tests prove two GCs share an endpoint subscription by reference
  count, a wrong session cannot release another owner, failed cleanup is
  retryable, and endpoint registration never fixes a canonical GC route early.
- The global-parameter tests prove owner identity remains a complete
  `RequestKey`, late subscriber discovery is refreshed on renew, lease loss
  invokes the unified cancellation callback, and resource release happens once.
- The batching tests prove active forward tasks are strongly referenced and
  per-GC cancellation does not cancel other members of a mixed batch.

## Verification commands

```bash
python3 -m pytest -q omni_flow/control_flow/tests/legacy_support
python3 -m pytest -q omni_flow/control_flow/tests
```

Expected collection for the first command is 420 tests with no skip or xfail.
