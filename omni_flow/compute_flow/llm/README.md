# LLM engine boundary

`LlmBackend` supports pluggable LLM serving engines selected once at startup via
`OMNI_FLOW_LLM_ENGINE` (`sglang` default), sharing
startup/adapter bases (`backends/common.py`), page-slot projection
(`backends/slot_projection.py`), sparse-state planning (`sparse_state.py`), and
DP token budget fallback (`dp_token_budget.py`). Importing the LLM engine
contract does not import either serving runtime or initialize resources.

## Runtime modules

- `engine.py`: engine selection, startup routing and shared integration errors.
  `OMNI_FLOW_LLM_ENGINE` defaults to `sglang`; selection is frozen at startup.
- `llm_backend.py`: common orchestration. Callers import this implementation directly; the old module alias is removed.
- `request_schema.py`, `engine_outputs.py`, `sampling.py`: request declarations,
  output projections and sampling over native-owned request families.
- `serving.py`: immutable startup worker identities and native admission binding.
  It owns no MM lifecycle and provides no online model installation API.
- `backends/common.py`, `backends/slot_projection.py`: shared `BaseEngineStartup`,
  `BaseEngineAdapter`, and vectorized `SlotProjector` (page-slot-only wire contract;
  stay inside `RequestCache`).
- `backends/sglang/`: SGLang v0.5.22 startup, scheduler callbacks, request cache,
  KV layouts, slot views, direct/resident forward, and completion handoff.


SGLang serving/bootstrap integration remains in `backends/sglang/`. Shared
numerical adaptation lives independently in `compute_flow/utils/modeling/`. Shared model construction defaults to SGLang and accepts explicitly bound
numerical adapters without inspecting the LLM environment.

## Resource boundary

Rust Data Flow owns allocation, capacity, transfer, publication, cancellation
and physical retirement. Each adapter translates already granted resources to
its engine's actual tensor layout and process groups. It must not infer resource
ownership from request IDs or substitute a second Python allocator.

Per-request MM work awaits native asynchronous operations. Startup registration
may be synchronous. Abort submission and metadata delivery are not completion
fences. Shared-weight storage and global-parameter lifecycle remain reusable
outside LLM; engine-specific TP/EP binding stays in the adapters.

## Delivery scope and limits

SGLang targets 0.5.22 with the historical Omni functionality and model coverage.
Distributed admission, production preload wiring and PP resource fences remain
subject to the functional completion plan and integration acceptance. Unit tests
and dummy-model probes do not certify checkpoint accuracy or all distributed
the default production serving engine. Native slot submission (`native/src/python.rs`)
uses the shared `omni_native_runtime::accelerator::ComputeDevice` parser so CPU,
CUDA, and NPU tensors share the same worker device contract.

## Directory organization

Root runtime modules contain LLM orchestration, engine routing, request/output
contracts and modality-independent helpers. Engine implementations live together
under `backends/sglang`; importing the router does not load the serving runtime. TTS and VLA retain their modality contracts. MM remains the
single resource owner.

Tests, native probes and manual runners live in `backends/tests`, with
SGLang-specific cases in its `sglang` subdirectory. No old-path
forwarding modules are retained. Update external launch configuration to the new
`REQUEST_CACHE_MODULE_PATH=omni_flow.compute_flow.llm.backends.sglang.request_cache`
(or `external_forward_cache` in the same package).

### SGLang adapter responsibilities

Files formerly named `sglang_*.py` now use the directory to identify their engine:

| Modules in `backends/sglang` | Responsibility |
| --- | --- |
| `initialization`, `runtime`, `runtime_contract`, `engine` | Startup, dependency/capability checks and serving operations |
| `adapter`, `layer_provider` | Shared cache adapter, resource topology, model construction and shared-weight binding |
| `request_cache`, `request_bridge`, `input_preparation`, `async_rpc` | SRT request adaptation, scheduler hooks and native IO completion |
| `forward`, `forward_batch`, `external_forward`, `external_forward_cache` | Native lease authorization and direct model-forward transport/batch views |
| `slots`, `padding`, `resource_demands` | Slot/address translation, private padding and capacity projections; no MM allocation ownership |
| `pipeline` | Scheduler completion agreement; callers use SGLang process-group APIs directly |
| `resident_*` | Resident execution; shared model definitions are supplied by utils |

`request_cache` and `input_preparation` belong here despite their old generic
own implementations. Shared tensor schemas, outputs and session contracts stay
in the parent LLM package.

The obsolete `sglang_backend.py` module alias and `sglang_layers.py` re-export
facade are removed. Callers import `llm_backend` and the owning SGLang layer
modules directly. Input preparation reuses native-runtime exception-frame
cleanup instead of maintaining a duplicate implementation.

`llm_backend.py` still contains substantial generation and KV-publication logic.
Splitting its request ownership/finalization needs separate review and regression
coverage; this cleanup does not claim to have simplified that state machine or
completed the remaining model/distributed acceptance work.

Both SGLang cache implementations reuse `adapter.SglangCacheAdapter` for
startup singleton lookup, custom-mask dispatch and shared-weight/layout binding.
Its registry remains the existing SharedKVAndWeightManager registry, keyed by
the actual cache class. The former `parallel` re-export module is removed.
