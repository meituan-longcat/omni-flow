# Original Gloo group bridge (static implementation, not yet validated)

Build explicitly with native-runtime feature `torch-collective`,
`OMNI_FLOW_TORCH_PREFIX` pointing to the **same** installed Torch prefix used at
startup, and `PYO3_PYTHON` selecting its Python development installation. Shared
`build.rs` invokes this CMake project with one build job; default runtime builds
have no libtorch dependency. No model/example build rule creates this bridge.

The selected pybind11 headers must also match the ABI of `libtorch_python`,
including its internals registry version. A same-version Torch wheel from a
different distribution is not sufficient evidence. When the distribution ships
pybind11 separately, set `OMNI_FLOW_PYBIND11_INCLUDE_DIR` to the directory
containing its `pybind11/` headers. This is a build dependency selection, not a
runtime compatibility bypass. Startup checks for the registered ProcessGroup
type before extracting it and reports the bridge registry on mismatch.

Installation replaces the library atomically in its destination directory.
Already loaded processes keep the previous inode while new loads see the complete
replacement. The standalone install contract tests require only `rustc`:
`rustc --edition=2024 --test install.rs -o /tmp/omni-collective-install-tests && /tmp/omni-collective-install-tests`.

At startup the shared future registration exports:

```python
binding = native.NativeCollectiveGroup(
    coordinator.cpu_group, coordinator.ranks, coordinator.rank_in_group,
    max_pending=original_owner_capacity,
)
service = binding.export_service()
```

The binding extracts the original registered native ProcessGroup and exact CPU
Gloo backend into C++ intrusive references, validates actual rank/size, then checks
members against Torch's original `get_process_group_ranks` startup registration.
It creates no group/store and does not retain a Python group wrapper. Unsupported
Python/derived ProcessGroups, a non-Gloo backend, an actual CPU-backend replacement,
pre/post/backend hooks, and mismatched loaded Torch/header versions are rejected.
The Gloo type check uses libtorch's registered C++ `type_info` and actual RTTI,
not a user method named gloo. Protected hook containers are read through a standard
C++ member-pointer inspector compiled against the official installed header; no
layout cast/private table guess is used. This version-specific inspection needs
an explicit real build gate. Debug wrapper/custom backends are not silently
unwrapped. Hooks added later are rejected before submitting work.

A `CollectiveClient::bind(NativeService)` consumer crosses existing service ABI v2.
Native operations are allgather bytes and signed-i64 MAX only. Payloads are
framework data, not pickle/Python objects. Generic framing checks original ordered
members, rank, kind, caller sequence, count and byte bounds across all ranks. The
fixed header allgather precedes payload work, so an ordinary shape/bound disagreement
is agreed before any differently sized payload is launched. Empty MAX still runs
the real group header collective. `DEFAULT_MAX_FRAME_BYTES` bounds header/output;
metadata group sizes whose complete identity headers exceed it are rejected.

The original scheduler cohort owner must submit **one command at a time and await
its receipt before the next command**, in the same original order on every rank.
It must also join each required resource agreement **before** allowing another
SGLang operation to use the same cpu_group. The existing service ABI schedules
provider calls asynchronously: parallel calls may arrive at this provider in a
different order, so the bridge cannot promise caller-side FIFO across that ABI.
Its lane covers provider admission order and not external direct ProcessGroup
calls. Mixing an in-flight bridge operation with an independently submitted
scheduler collective is unsupported. No new_group or independent communicator
hides this integration requirement. `sequence` is the existing caller's operation
coordinate, never a request/resource authority.

Headers do **not** prove logical request identity/order: two same-kind, same-length
requests swapped across ranks can have identical headers, including sequence.
The actual agreement consumer must encode and validate the original full cohort
request identity and order in the gathered payload before accepting any resource
decision. The MAX operation is only for an already validated same-cohort vector;
it cannot establish cohort identity by reducing numeric flags.

Provider admission enters the existing shared OrderedLane synchronously before
its own background first-poll scheduling. One lane spans length/header,
payload submission and actual completion. `max_pending` bounds only this shared
execution queue and should use the existing owner's limit. Tensor allocation/copy
and nonblocking native launch run via shared `task::submit_cpu`; C10 Work Future
`addCallback` completes the shared Rust promise. There is **no Work.wait, poll timer,
blocking IO worker or runtime Python collective**. Thin optional Python await
methods are parameter/result bridges for SDK tests; production framework callers
use the Rust consumer.

The native callback owns its original group, Work and tensor buffers until the
original Future completes. Observer cancellation affects delivery only. Missing or
failed completion poisons the binding and keeps the actual work/buffers on that
same binding; it never destroys/aborts the ProcessGroup or grants MM retirement.
A deliberate same-original-group quarantine reference prevents unknown work from
being destructed merely because a caller disappears. Reply loss is unconfirmed,
not successful agreement. RTLD_NODELETE protects callback code through the last
foreign stack return; the loaded library mapping is process-resident. The original
framework owner must still retain request resources until its own full terminal
receipt and TP agreement; this module stores no request map/error ledger.

This local bridge currently supports Linux little-endian native Gloo. Actual
Work Future support and callback behavior, strict native type/hook checks, ABI
version/size, libtorch/Python linkage, failure and TP2 drain require unified build
and tests. Tests are authored, **none have run** in this iteration. TP1 or frame-only
Rust tests are not TP2 correctness/performance evidence. No performance benefit is
claimed.
