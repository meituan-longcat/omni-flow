//! Validated, rank-independent tensor layouts and whole-batch reshard plans.
//! No page identity, slot, pointer, lease, or allocator lives in a cached plan.
//! Host execution uses borrowed byte buffers. Device/IPC/TE adapters must bind
//! registered allocations and completion events before using these plans.
mod schema;
mod plan;
mod host;
mod cache;

pub use schema::{Atom, Codec, DType, Digest, Layout, LayoutInterpreterKind, LayoutLimits, LayoutSpec, TensorSchema};
pub use plan::{BoundPlan, Peer, Placement, ReshardPlan, ShardSpec, StridedCopy2D, TargetRoute};
pub use host::HostPage;
pub use cache::{PlanBuild, PlanCache, PlanCacheLimits, PlanLookup, PlanTicket};
