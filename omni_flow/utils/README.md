# Shared infrastructure

Only cross-subsystem infrastructure lives at this level. Protocol clients,
Entry business adapters and diagnostic fixtures live with their owners.

| Area | Code | Responsibility and current users | Decision |
|---|---|---|---|
| Native runtime | `native_runtime/` | Rust IO/owned Futures, CompletionPort, callbacks, cancellation/drain and versioned ABI; Control/Data/Compute/client all depend on it | Keep shared; Python files are required boundary adapters |
| Native clients | `client/` | Rust HTTP(S)/WS(S)/gRPC, native Python binding, batch input/output adapters, OpenAI framing, model discovery and token accounting; examples, CI and WebUI | Keep as one independent client directory |
| Redis infrastructure | `redis_management/` | Rust connection discovery and deployment lifecycle shared by launchers, Control and Data Flow | Keep shared; deployment scripts remain with this capability |
| Configuration | `config_utils.py` | Environment/YAML expansion, inheritance and CLI values; deployment, SDK role startup and backend initialization | Keep shared |
| Logging | `logging.py` | Logging configuration and logger adapters used across all subsystems | Keep shared |
| Host resources | `cpu_affinity.py`, `ib_device.py` | CPU placement and usable RDMA device discovery; role startup, launchers and scripts | Keep shared; these are startup/host functions |
| Startup | `startup.py` | Interpreter heap/GC setup for process-lifetime owners; Entry and backend | Keep shared |
| Audio metadata | `audio_metadata.py` | Dependency-free RIFF WAV metadata parser used by request clients, benchmarks and CI | Keep shared |
| Error values | `backpressure.py`, `exception_notes.py` | Native capacity/ownership error values and preserving cleanup diagnostics; Rust imports some classes by module path | Keep shared; no Python retry/executor implementation |
| Stable identity | `hashing.py` | Deterministic integer content IDs shared by Data and Compute Flow | Keep; hash bytes and integer conversion are unchanged |

## Removed or relocated

- Entry HTTP business adapters moved from `http_server.py` to
  `compute_flow/entry/http_adapter.py`; HTTP IO remains native.
- OpenAI framing, model-discovery values and token accounting moved into
  `client/{openai,catalog,tokens}.py` with their client tests.
- The old `http_client.py` Python connection pool was removed. Its only two
  remaining production callers were asset preparation downloads, which now use
  standard `urllib.request.urlopen` directly. Their redirect/proxy/range and
  checksum/publish policies remain intact. This is not a claim that all asset IO
  or model business code has migrated to Rust.
- The misspelled `dataclass_dict_convet.py` had only diagnostic-test consumers;
  its recursive conversion reference now lives in
  `control_flow/tests/discovery_diagnostics/conversion.py`.
- The catch-all `utils.py` was split into shared `hashing.py` and LLM-owned
  `compute_flow/llm/dtypes.py`. Unused imports were removed, and unsupported
  dtype names now raise `NotImplementedError` rather than trying to call the
  `NotImplemented` singleton.
- Entry media, PCM/realtime and realtime compute bindings now live under
  `compute_flow/entry/native/src/python/`. Control Flow's extension composes
  their registration and retains the existing Python export names.

There are no old-path compatibility forwarding files. Reference checks include
Python imports, embedded diagnostic scripts, shell entry points and Rust string
imports; absence of a Python import alone does not make a native ABI adapter dead.
