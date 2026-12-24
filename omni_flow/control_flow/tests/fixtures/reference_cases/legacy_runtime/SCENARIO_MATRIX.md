# Legacy graph/runtime scenario migration matrix

## Audit contract

This matrix accounts for the test inventory collected on 2026-08-03:

- `omni_flow/control_flow/graph`: **52** tests.
- `omni_flow/control_flow/runtime`: **301** tests.
- total audited legacy inventory: **353** tests.

Rows are grouped by legacy test class; the count column makes the inventory
reconcilable without pretending that old implementation assertions are public
behaviour.  A row covers every collected test in the named class.

Per-file collection ledger:

| Legacy file | Collected |
|---|---:|
| `graph/test_static_plan.py` | 52 |
| `runtime/test_activate_by_count_cross_group_dynamic_e2e.py` | 5 |
| `runtime/test_activate_by_count_cross_group_e2e.py` | 1 |
| `runtime/test_activate_by_count_same_src_multi_group_e2e.py` | 1 |
| `runtime/test_activation_slb_controller.py` | 16 |
| `runtime/test_activity.py` | 7 |
| `runtime/test_bucket.py` | 64 |
| `runtime/test_cancel_e2e.py` | 2 |
| `runtime/test_controller_e2e.py` | 18 |
| `runtime/test_cross_request_stale_context.py` | 15 |
| `runtime/test_e2e_ported.py` | 93 |
| `runtime/test_examples_e2e.py` | 6 |
| `runtime/test_gc_scheduler.py` | 8 |
| `runtime/test_graph_call_api.py` | 11 |
| `runtime/test_graph_call_sink_results.py` | 5 |
| `runtime/test_multi_yield_e2e.py` | 5 |
| `runtime/test_nested_diamond_e2e.py` | 5 |
| `runtime/test_nested_graph_call.py` | 2 |
| `runtime/test_ordered_streaming.py` | 8 |
| `runtime/test_phase3_abc.py` | 5 |
| `runtime/test_presink_accumulation.py` | 8 |
| `runtime/test_pressure.py` | 3 |
| `runtime/test_reason_finalize.py` | 9 |
| `runtime/test_timeline_hooks_e2e.py` | 2 |
| `runtime/test_unreachable_dedup_reason.py` | 2 |
| **graph subtotal** | **52** |
| **runtime subtotal** | **301** |

Coverage labels:

- **E2E-v2**: migrated to a black-box test using the real
  `ControlFlowEngine` or `RoleImpl` facade.
- **Invariant-v2**: the scenario is covered by the new token-path, LCP,
  predecessor, causal-lease, tombstone or lifecycle invariant.  These tests do
  not retain the old bucket/wire implementation vocabulary.
- **Compat-v2**: public DSL, Role, transport or support behaviour is covered by
  the v2 compatibility suite.
- **Removed-internal**: an old-only assertion is deliberately not copied; the
  row identifies the replacement invariant.

The real-engine regressions added in this directory are:

- `test_engine_business_scenarios.py`: nested/overlapping joins,
  multi-producer graph-call sinks, ABC, multi-yield cancel, empty/error
  recovery, cross-request isolation, finite loop, nested graph call and
  pressure/cleanup.
- `test_name_mapping_passthrough.py`: conditional map ordering and
  passthrough semantics across real multi-yield execution.
- `test_role_resource_cleanup.py`: Role/global-parameter/tmp-cache cleanup on
  success, failure and cancellation.
- `test_timeline_engine_hooks.py`: actual engine lifecycle hooks and
  request-scoped context isolation.

The 18 test functions contain **33 independently asserted scenario branches**
(a single setup often validates several old axes without copying its harness):

| New module | Tests | Asserted branches | Normalized legacy dimensions |
|---|---:|---:|---|
| `test_name_mapping_passthrough.py` | 3 | 5 | triggered/untriggered pair maps, precedence, multi-yield passthrough, missing-None, conflict |
| `test_engine_business_scenarios.py` | 11 | 19 | nested/overlap, wait+finish, impossible/error/cancel, ABC, recovery, request isolation, finite loop, nested call, serial/concurrent pressure |
| `test_timeline_engine_hooks.py` | 3 | 6 | normal multi-yield/user marks, error, cancel, nested and concurrent contexts |
| `test_role_resource_cleanup.py` | 1 | 3 | success, failure and cancellation cleanup |
| **Total** | **18** | **33** | real engine/Role execution, not reducer-only simulation |

This is intentionally not presented as “18 replacements for 18 old test IDs”.
The 353-item audit is many-to-many: old tests repeatedly combined topology,
outcome and request-order axes with old internal wire assertions.  The table
above states the normalized executable scenarios; the class-level tables below
account for every old ID and point to the additional invariant/compatibility
tests that cover the orthogonal dimensions.

## Graph compiler inventory — 52/52

| Legacy class | Count | Disposition and replacement |
|---|---:|---|
| `TestCtrlEdgeKindConsistency` | 1 | **Removed-internal**: `CtrlEdgeKind` no longer exists. `test_graph_compiler.py` validates typed activation ports and independent wait/finish groups. |
| `TestGraphModuleIsolation` | 3 | **Compat-v2**: parser/module isolation is retained by the migrated parser; `test_production_graphs_compile.py` compiles the complete fixture inventory, and `legacy_support` covers public graph imports. |
| `TestSimpleLLM` | 16 | **Invariant-v2**: old bucket roots, critical slots and ctrl-edge tables are replaced by `GroupPlan`, `JoinScope`, field mappings and `target_slice` assertions in `test_graph_compiler.py`; the full business chain is exercised by real-engine tests. |
| `TestLinearChainFive` | 2 | **Invariant-v2/E2E-v2**: direct-vs-prefix classification is checked by `test_graph_compiler.py`; actual linear execution and first-frame propagation are checked by `test_execution_engine.py`. |
| `TestStaticPlanBaseline` | 1 | **Removed-internal**: the serialized old `StaticPlan` baseline is intentionally not retained. The replacement baseline is the compiled token-path plan exercised by all compiler tests. |
| `TestMutilModalLoopFull` | 6 | **Invariant-v2/E2E-v2**: rooted SCC acceptance and dead SCC rejection live in `test_graph_compiler.py`; runtime echo is replaced by the explicit N=4 loop in `test_engine_business_scenarios.py`. |
| `TestMutilModalLoop` | 2 | **Invariant-v2/E2E-v2**: rooted cycle compilation plus finite business termination; no assertion on old bucket absence is copied. |
| `TestActivateByCountStatic` | 3 | **Invariant-v2**: `ABC_MERGE_GROUP`, field-level thresholds and source slots in `test_graph_compiler.py`. |
| `TestActivateByCountDynamic` | 3 | **Invariant-v2/E2E-v2**: dynamic count-field identity in compiler tests and real cross-group/cross-occurrence resolution in `test_engine_business_scenarios.py`. |
| `TestActivateByCountValidation` | 1 | **Invariant-v2**: negative threshold rejected by compiler and production-fixture tests. |
| `TestActivateByCountOnGraphCall` | 3 | **Invariant-v2**: graph-call ABC input remains independent of wait/finish sink ports in `test_graph_compiler.py`. |
| `TestActivateByCountKeysValidation` | 4 | **Invariant-v2**: trigger fields and independent threshold normalization in compiler/runtime ABC tests. Old “expand whole group” mechanics are not copied. |
| `TestDynamicCountFieldMustBeSlot` | 2 | **Invariant-v2**: compiler rejects dynamic fields absent from the group and accepts declared fields. |
| `TestMultiCallSiteNameMapMerge` | 2 | **Compat-v2/E2E-v2**: parser merge is covered by compiler fixtures; execution ordering and conditional output mapping are covered by `test_name_mapping_passthrough.py`. |
| `TestAbcMergeDownstreamDedup` | 3 | **Invariant-v2**: field-level event/facet dedup and a single compiled downstream slot are covered by `test_runtime_groups.py` and production graph compilation. |

## Runtime inventory — 301/301

### ABC and accumulation — 84 tests

| Legacy class | Count | Disposition and replacement |
|---|---:|---|
| `TestActivateByCountCrossGroupDynamic` | 5 | **E2E-v2/Invariant-v2**: dynamic 0/1/N, invalid values, cross-group accumulation and failure are covered by `test_engine_business_scenarios.py`, `test_runtime_groups.py` and production graph tests. |
| `TestActivateByCountCrossGroupGate` | 1 | **E2E-v2**: ABC crosses groups and fires once per GC. |
| `TestActivateByCountSameSrcMultiGroup` | 1 | **Invariant-v2**: logical event is deduplicated per trigger field, while distinct group facets retain fields (`test_runtime_groups.py`). |
| `TestBucketIdAndActivationId` | 6 | **Removed-internal**: old four-tuple BucketId/diamond activation IDs are replaced by deterministic RequestKey, event, delivery, occurrence and prefix/ABC activation IDs in `test_protocol_ids.py`. |
| `TestBucketPayloadMerge` | 6 | **Invariant-v2**: `ContributionStore` preserves duplicate values and business order; ABC first-N aggregation is covered by runtime group tests. |
| `TestBucketCanFire` | 11 | **Removed-internal/Invariant-v2**: ARRIVED+EOS predicates are replaced by field coverage plus causal root-lease resolution in `test_runtime_groups.py` and `test_runtime_ledgers.py`. |
| `TestBucketCountThreshold` | 11 | **Invariant-v2**: per-field static/dynamic 0/1/N thresholds are covered by ABC reducer and real-engine ABC tests; EOS is intentionally irrelevant. |
| `TestBucketRegistry` | 16 | **Removed-internal/Invariant-v2**: lazy old bucket creation, EOS reversal and old tombstones become stable occurrence keys, DECLARE/SEAL, exact retry dedup and request cleanup in `test_runtime_groups.py`. |
| `TestAbcMergeFieldGate` | 6 | **Invariant-v2**: required/optional/dynamic fields and same-source facets in `test_runtime_groups.py` plus production graph thresholds. |
| `TestAbcMergeSoftUnreachableSurvives` | 4 | **Invariant-v2**: no-payload settlement is distinct from lease closure; alternate providers can still contribute until scope resolution. |
| `TestAbcMergeRealAutoDitTopology` | 1 | **Compat-v2**: all seven production ABC graphs compile; Hunyuan 0/1/N variants are explicitly parameterized in `test_production_graphs_compile.py`. |
| `TestAbcMergeSingleSlotSoftUnreachableFix` | 3 | **Invariant-v2**: exact settlement outcome and one-shot tombstone replace old soft/hard unreachable flags. |
| `TestSourceMultiYieldSplitsBuckets` | 1 | **E2E-v2**: root yields create separate occurrences in engine/compiler regressions. |
| `TestPresinkMultiYieldAccumulates` | 1 | **E2E-v2**: repeated inner outputs remain in one outer slot in `test_engine_business_scenarios.py`. |
| `TestPresinkPartialFieldsThenLastFrameComplete` | 1 | **Invariant-v2**: contribution store waits for coverage and causal closure. |
| `TestPresinkTwoFieldLastFrameSLB` | 2 | **Invariant-v2**: SLB waits for activation settlement, not EOS or arrival sequence. |
| `TestPresinkInterspersedHitMissAccumulatesAll` | 3 | **Invariant-v2**: matched contributions and explicit SKIPPED settlements use separate facets and predecessor stages. |
| `TestCrossGCIsolation` | 1 | **E2E-v2**: ABC registries and tombstones are scoped by the complete RequestKey. |
| `TestDynamicSourceIdentity` | 1 | **Invariant-v2**: deterministic event/occurrence identity is per activation and GC; no first-yield classification is cached across requests. |
| `TestMultiYieldSLBSerialOrder` | 1 | **E2E-v2/Invariant-v2**: explicit predecessor and activation settlement preserve SLB business order. |
| `TestMultiYieldSourceAutoBucketing` | 1 | **E2E-v2**: each root yield opens a distinct occurrence bucket. |
| `TestZeroBusinessNegligence` | 1 | **Compat-v2**: complete graph-fixture compilation plus bounded representative real-engine executions replace the old pure-echo sweep. |

### Ordering, activity and old wire internals — 38 tests

| Legacy class | Count | Disposition and replacement |
|---|---:|---|
| `TestActivationSLB` | 16 | **Removed-internal/Invariant-v2**: `seq_id`, `first_seq` and contiguous-range queues are not migrated. Explicit predecessor delivery IDs, parallel-group barriers and `ACTIVATION_SETTLED` are tested by `test_runtime_ledgers.py`, `test_runtime_groups.py` and the real SLB engine test. |
| `TestActivityTracker` | 7 | **Removed-internal/Invariant-v2**: the polling tracker is replaced by event-driven `ActivityLedger`; completion/error/fence cleanup is covered by lifecycle and pressure tests. |
| `TestArrivedImpliesEosWire` | 4 | **Removed-internal**: ARRIVED/SLOT_EOS skeleton and backwards defaults are forbidden by token-path/v1. Every new signal family round-trips independently in `test_protocol_codec.py`. |
| `TestOrderedSettlementBuffer` | 1 | **Invariant-v2**: explicit predecessor milestones replace numeric contiguous release. |
| `TestGraphCallSinkOrdering` | 3 | **Invariant-v2/E2E-v2**: result stream sequence and final SYSTEM_FINISH are checked by transport/lifecycle and real multi-producer sink tests. |
| `TestSendWindow` | 3 | **Compat-v2**: transport inflight/flush and bounded batching are covered by transport and `legacy_support`; old helper identity is not retained. |
| `TestCrossLoopEnqueueBarrier` | 1 | **Invariant-v2**: owner-loop dispatch uses thread-safe enqueue without polling in runtime/transport tests. |
| `TestDefaultCountDecode` | 1 | **Compat-v2**: AllocationInfo/TensorMeta explicit adapters are covered by Role and codec tests. |
| `TestDeadBucketPreservesRoutingMeta` | 1 | **Invariant-v2**: RequestKey/user/framework metadata travel on typed settlement and lease messages. |
| `TestUnreachableDedupDoesNotDropErrorReason` | 1 | **Invariant-v2**: duplicate identity and conflicting outcome handling are covered by protocol codec; error reason is retained by final lifecycle. |

### Controller/business flow — 25 tests

| Legacy class | Count | Disposition and replacement |
|---|---:|---|
| `TestSimpleLLMHappy` | 1 | **E2E-v2**: real linear graph produces business results and one final SYSTEM_FINISH. |
| `TestSimpleLLMError` | 1 | **E2E-v2**: hard failure fences the GC and terminates once. |
| `TestSimpleLLMEmpty` | 1 | **E2E-v2**: zero-yield terminal settlement closes the graph without a business frame. |
| `TestDiamondMultiIndirect` | 1 | **E2E-v2**: nested/overlapping real joins fire once with complete payload. |
| `TestLinearChainHappy` | 1 | **E2E-v2**: linear real-engine execution. |
| `TestNameMap` | 3 | **Compat-v2/E2E-v2**: shallow input/output rename and compiled metadata; actual output mapping precedes downstream group matching. |
| `TestPassthroughKeys` | 2 | **E2E-v2**: present/missing-None injection and conflict failure in `test_name_mapping_passthrough.py`. |
| `TestPassthroughKeysE2E` | 1 | **E2E-v2**: passthrough is captured after input rename, applied on every yield before output mapping and does not alter token identity. |
| `TestNameMapPairs` | 2 | **E2E-v2**: trigger uses original input; pair input/output maps run before unconditional maps; absent source does not trigger. |
| `TestSimpleMultiYield` | 1 | **E2E-v2**: incremental result stream and immediate first frame. |
| `TestDiamondMultiIndirectMultiYield` | 1 | **E2E-v2**: occurrence isolation and join activation. |
| `TestLinearChainMultiYield` | 1 | **E2E-v2**: every yield propagates independently. |
| `TestDirectNodeMissSendsUnreachable` | 2 | **Invariant-v2**: partial direct frames produce SKIPPED settlement and never stitch. |
| `TestDiamondNestedChain` | 2 | **E2E-v2**: nested causal leases and LCP. |
| `TestDiamondNestedSameSource` | 1 | **E2E-v2/Invariant-v2**: shared producer facets remain independent but share occurrence. |
| `TestMutilModalLoop` | 1 | **E2E-v2**: explicit finite loop replaces idle echo. |
| `TestMutilModalLoopFull` | 1 | **E2E-v2**: explicit finite loop plus rooted SCC validation. |
| `TestNestedGraphCall` | 2 | **E2E-v2**: parent/child RequestKeys and result streams are isolated in `test_engine_business_scenarios.py`. |

### Request lifecycle, routing, cancellation and result API — 41 tests

| Legacy class | Count | Disposition and replacement |
|---|---:|---|
| `TestCrossRequestStaleContext` | 3 | **E2E-v2/Invariant-v2**: full RequestKey keys handler and runtime state; same gc_id in different sessions is exercised concurrently. |
| `TestInMemoryTransportFlush` | 2 | **Invariant-v2**: real inflight barrier and manual delivery are covered by `test_transport_in_memory.py`. |
| `TestZmqTransportGcRouting` | 8 | **Invariant-v2/Compat-v2**: canonical route cache, boot ID, origin return and cleanup are covered by transport routing/ZMQ and cluster tests. |
| `TestWorkerCtxIdleCleanup` | 2 | **Removed-internal/Invariant-v2**: no TTL-polled worker context; exact terminal cleanup discards request reducers and tombstones. |
| `TestGCSchedulerBasic` | 4 | **Invariant-v2**: request-local GCScheduler provides per-session FIFO and cross-session independence. |
| `TestGCSchedulerCancelSkip` | 1 | **Invariant-v2**: finish/cancel is keyed by RequestKey, not queue head assumptions. |
| `TestGCSchedulerNoneSession` | 1 | **Removed-internal**: v2 rejects an empty session in Role facade; implicit `None` normalization is not retained. |
| `TestGCSchedulerPriorGcIds` | 2 | **Invariant-v2**: Role snapshots local/Redis active prior GC IDs and `cancel_pre_call` drains them before admission. |
| `TestGraphCallRequestMeta` | 1 | **Compat-v2**: `RequestMeta` carries RequestKey through a real engine Role invocation without payload pollution. |
| `TestGraphCallHappy` | 1 | **E2E-v2**: wait/finish/system-finish result shape. |
| `TestGraphCallConcurrentSinkOrdering` | 3 | **Invariant-v2/E2E-v2**: ResultStream sequence and SYSTEM_FINISH-last; multi-producer sinks use causal closure. |
| `TestGraphCallError` | 1 | **E2E-v2**: error result and final status. |
| `TestGraphCallWithCancel` | 1 | **Compat-v2**: callback false cancels, drains resources, then ends with ERROR and no SYSTEM_FINISH. |
| `TestGraphCallTimeout` | 1 | **Compat-v2**: timeout cancels and releases the actual engine exactly once. |
| `TestGCSchedulerSerializesGraphCalls` | 1 | **Invariant-v2**: same-session FIFO via request-local GCScheduler. |
| `TestCancelPreCall` | 2 | **Invariant-v2**: true cancels/drains prior head; false preserves it. |
| `TestStaticPlanGcSinkKind` | 2 | **Invariant-v2**: typed graph-call wait/finish activation ports. |
| `TestGraphCallSinkNameMaps` | 1 | **Compat-v2**: wait and finish maps remain separate and apply at sink execution. |
| `TestMultiProducerSinkPushesResult` | 1 | **E2E-v2**: real multi-producer wait+finish prefix sinks and exact causal lease closure. |
| `TestSingleProducerSinkPushesResult` | 1 | **E2E-v2**: direct sink execution in engine tests. |
| `TestCancelMidYield` | 1 | **E2E-v2**: cancellation fences later generator frames. |
| `TestCancelBeforeAnyYield` | 1 | **Invariant-v2**: CANCELLED terminal settlement and final result are covered by execution/lifecycle tests. |

### Ported topologies, failures and examples — 99 tests

| Legacy class/group | Count | Disposition and replacement |
|---|---:|---|
| `TestGraphFlowDeepseekV2LLMOnly` | 10 | **Compat-v2/E2E-v2**: production fixture compilation, direct/prefix engine paths, streaming sinks, empty result and request isolation. Old per-hop ctrl-message assertions are not copied. |
| `TestSeqDepE2E`, `TestSeqDepException`, `TestSeqDepIntraGCYieldOrder` | 9 | **Invariant-v2/E2E-v2**: explicit predecessor milestones, SLB activation settlement, FIFO GC recovery and real error tests replace numeric sequencing. |
| `TestMultiTimingMarkChain`, `TestDelayedDeliveryTiming`, `TestCrossLayerOutOfOrderE2E` | 7 | **Invariant-v2**: deterministic transport reordering plus predecessor/lease reducer tests replace wall-clock submission assumptions. |
| `TestThreeLayerSupplementE2E`, `TestThreeLayerNestedDependency`, `TestThreeConsecutiveGCSeqDep` | 5 | **E2E-v2/Invariant-v2**: nested joins, FIFO admission, failure recovery and cross-session isolation. |
| `TestDiamondAbnormalE2E`, `TestCombinedAbnormalE2E` | 6 | **E2E-v2**: impossible bucket closure, hard failure fence, next-GC recovery and no lease residue. |
| `TestDiamondMultiIndirectE2E`, `TestDiamondNestedChainE2E`, `TestDiamondNestedSameSourceE2E`, `TestDiamondNestedChainAuditE2E` | 15 | **E2E-v2/Invariant-v2**: real nested/overlapping joins plus reducer tests for root occurrence isolation and child leases. |
| `TestDiamondEmptyReturnBE2E`, `TestDiamondEmptyReturnDeepChainE2E` | 4 | **E2E-v2**: empty/partial causal branches resolve the occurrence as impossible without hanging. |
| `TestMultiModalLoopGraph`, `TestFullLoopGraph` | 4 | **E2E-v2**: old unbounded echo cases are replaced by an explicit N-round loop; empty branch completion is retained. |
| `TestMidNodeForwardException`, `TestArbitraryNodeCrash`, `TestMidExceptionFineGrained`, `TestCrashFineGrained` | 13 | **E2E-v2**: failures before/after yield, parallel request isolation, cleanup and later GC recovery. |
| `TestMidNodeEmptyReturn`, `TestEmptyReturnFineGrained` | 7 | **E2E-v2/Invariant-v2**: EMPTY settlement and causal lease resolution prevent deadlock without pretending missing data exists. |
| `TestGetReachableNodesDeepseekV2` | 9 | **Compat-v2**: parser reachability remains the source for Role global-resource acquisition; production compilation and real Role cleanup test validate the consumer contract. |
| `TestInterruptGeneratePropagation` | 4 | **E2E-v2**: real cancellation/error fencing, complete input and cross-request cleanup. |
| `TestExampleDeepseek`, `TestExampleFlux`, `TestExampleHunyuanUnd` | 3 | **Compat-v2**: complete legacy fixture inventory parses/compiles; representative real chains execute via the same engine. |
| `TestHunyuanUndMultiYield` | 2 | **E2E-v2/Invariant-v2**: multi-yield fanout, predecessor facets and contribution accumulation. |
| `TestMultiModalJoinBucketSLB` | 1 | **E2E-v2**: real nested join plus SLB activation-settlement coverage. |

### Pressure, terminal reasons, timeline and resources — 14 tests

| Legacy class | Count | Disposition and replacement |
|---|---:|---|
| `TestSequentialGCs` | 1 | **E2E-v2**: 30 bounded sequential calls plus exact context cleanup. The smaller count keeps CI deterministic; semantic cleanup assertions replace repetition as evidence. |
| `TestConcurrentSessions` | 1 | **E2E-v2**: ten concurrent sessions plus an explicit overlap assertion. |
| `TestBucketCleanup` | 1 | **E2E-v2/Invariant-v2**: engine context, lease, dedup and tombstone cleanup assertions. |
| `TestReasonPriority` | 8 | **Invariant-v2**: terminal arbitration is `cancel > error > empty/normal`; fail→cancel, cancel→fail and empty→late-fail races are exercised through real lifecycle paths. |
| `TestErrorReasonInE2E` | 1 | **E2E-v2**: the first structured forward exception payload reaches the final ERROR; failure/cancel emit no SYSTEM_FINISH. |
| `TestTimelineHooks` | 2 | **E2E-v2**: real engine emits `_dep_ready`, `_activate`, `_yield`, `_send`, `_end`; user marks work and disabled recorder remains a no-op in timeline unit coverage. Error/cancel close exactly once. |

Runtime subtotal reconciliation:

```text
ABC/accumulation                         84
ordering/activity/old wire               38
controller/business                      25
request/routing/cancel/result API         41
ported topologies/failures/examples       99
pressure/reasons/timeline                 14
                                         ---
                                         301
```

## Explicitly prohibited legacy assertions

The following names may appear only in this audit/documentation or the old
package; no v2 regression may assert their behaviour:

- `diamond_roots`, old `BucketId`, old activation hash layout;
- `ARRIVED`, `SLOT_EOS`, `arrived_implies_eos`, old UNREACHABLE multiplexing;
- `seq_id`, `first_seq`, integer gaps/ranges and global producer order;
- cached first yield or “single vs multi” prefetch classification;
- 20 ms polling activity/cancel waits;
- unbounded `runs_to_idle_echo` fixtures.

Their replacements are respectively structured `PathToken`/LCP occurrence
identity, typed data/settlement/lease messages, explicit predecessor
milestones, immediate yield emission, event-driven activity, and explicitly
bounded business loops.
