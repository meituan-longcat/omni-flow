//! One generation/free-list authority shared by physical storage adapters.
//! No backing bytes, IO, Redis, or capacity waits under arena metadata locks.
//! Atomic groups acquire only addressed arena locks, in stable identity order.
mod slots;
mod packed_state;
pub use slots::{AlignedSlotGate, ReplicaPhase, Access, ArenaError, SlotArena, SlotContent, SlotKey, SlotPin, SlotRetention, TryReserve};
pub use packed_state::{
    derive_canonical_manifest, execute_grouped_packed_transform_host,
    execute_packed_transform_host, pack_layered_containers, plan_grouped_packed_transform,
    plan_packed_transform, GroupedPackedCopyRun, GroupedPackedTransformPlan,
    IndexedPackedContainer, LayeredFieldInput, LinearPackingPolicy, PackedContainerManifest,
    PackedCopyRun, PackedFieldPartition, PackedFieldSpec, PackedStateRange, PackedTransformPlan,
};
