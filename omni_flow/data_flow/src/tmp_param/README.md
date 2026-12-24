# Temporary Parameter Store (`tmp_param`)

`tmp_param` manages request-scoped immutable temporary outputs, cross-request sharing/handoff, and optional bounded LRU caching. `tmp_param` and `global_param` keep strictly independent physical pools and capacity budgets with zero cross-pool lending. See [../../ARCHITECTURE.md](../../ARCHITECTURE.md) for overall Data Flow boundaries.

## Module Layout

- `types.rs`: shared lifecycle owner identity, limits, and batch input/binding contracts.
- `buffer.rs`: immutable storage and last-reader byte accounting (`BufferLease`).
- `blob.rs`: sealed/mapped host backing storage for zero-copy IPC reads.
- `tensor.rs`: typed tensor metadata, layout validation, and device/IPC tensor views.
- `store.rs`: owner registry, batch publication, request-scoped cleanup, and permanent close.
- `store/sharing.rs`: canonical lock order for handoff, multi-consumer fan-out (`share`), and binding-safe release.
- `store/caching.rs`: cache publication, query-only lookup, and LRU reclamation sharing the same `BufferLease` references.
- `cache.rs`: bounded LRU indexes and cache alias counts (`max_cache_entries` in `0` or `1..=4096`).
- `service/tmp.rs`: daemon wire adapter (no duplicated resource policy).

## Storage Paths & Wire Modes

1. **Zero-copy IPC / Device Tensors (`blob.rs` + `tensor.rs`)**: production graph inputs/outputs and multi-worker sharded tensors allocate from the daemon's `tmp_param` host/device pools and exchange sealed fd / IPC tensor views directly without copying payloads over JSON.
2. **Inline Control-Plane Blobs (`publish` / `read`)**: small metadata/test byte payloads can be published and read directly through the bounded JSON RPC frame (subject to frame and byte-budget limits).

## Core Ownership & Lock Invariants

- **Owner Lifecycle**: daemon binds one empty Tmp scope per `.owner` connection; owner EOF or `transfer.close_owner` immediately fences new publications while letting existing `BufferLease` readers and handed-off targets finish cleanly.
- **Lock Hierarchy**: strictly `registry` (read) → clone `Arc<Owner>` → drop `registry` → `owner` (ascending `owner_id` for `handoff`/`share`) → `cache`. Buffer allocations and drops always execute outside all locks.
- **Atomic All-or-Nothing Batches**: `publish`, `handoff`, `share` (≤ 256 targets / 4096 names), `release`, and `publish_cache` prevalidate all names, counts, and byte budgets before mutating state; `handoff`/`share`/`cache_restore` move/clone `Arc<BufferLease>` without copying bytes or double-charging.
- **Read-Only Probes**: `cache_get` checks key presence without perturbing LRU order; `cache_restore` promotes references into the target owner; `check_admission_resources` surfaces `tmp_blocked = true` under saturation without evicting `global_param`.
- **Strictly Local**: zero Redis dependency; `tmp` + host pools + `weight_share` must fit within `native_max_host_gb`.
