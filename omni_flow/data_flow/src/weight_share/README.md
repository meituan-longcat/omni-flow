# Shared Weight Lifecycle (`weight_share`)

`weight_share` provides same-node read-only model weight sharing across co-located roles/workers, backed by sealed `memfd` mappings and typed tensor descriptors under an independent daemon budget (`weight_used_bytes`). See [../../ARCHITECTURE.md](../../ARCHITECTURE.md) for overall Data Flow boundaries.

## Module Layout

- `types.rs`: model/revision/tensor identity, dense dtype/shape contracts, limits, and epoch-bound loading authority.
- `registry.rs`: single-loader state machine (`loading -> committing -> ready -> retired`) and last-reader byte accounting.
- `mapped.rs`: kernel-sealed `memfd` storage (`WRITE | SHRINK | GROW | SEAL`, reopened read-only for shared mapping).
- `tensor.rs`: typed tensor metadata, placement, and shared zero-copy access descriptors.
- `service/weights.rs`: daemon wire adapter.

## Core Invariants

- **Single-Loader Domain**: non-blocking try-acquire bound to the shared `.owner` connection (no TTL); followers poll `status`/`read` without blocking scheduler workers. Every load attempt gets a monotonic ticket; stale epochs, previous loaders, aborted attempts, and duplicate commits are rejected.
- **Owner EOF Fence**: closing the `.owner` connection or calling `transfer.close_owner` revokes pending loads and releases the loader domain via the shared owner drain lane without evicting `Ready` weights or active readers.
- **Immutability & Retirement**: `Ready` weights cannot be overwritten; readers validate expected dtype/shape. `retire_revision` hides lookup visibility while keeping acquired reader charges alive until the last reader drops; retired revisions cannot be republished in the same daemon epoch.
- **Budget Isolation**: each reservation rounds up to host page size (`weight_used_bytes`); `weight_capacity + tmp_capacity + host_pool_capacity` must fit `native_max_host_gb`. Local weights never publish to `global_param` Redis metadata.
- **Lock Discipline**: storage creation, sealing, mapping, and large destruction run outside the registry mutex.
