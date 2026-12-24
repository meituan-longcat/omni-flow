//! Physical replica lifecycle, independent of cache temperature and scheduling
//! priority. Native transports must report uncertain completion explicitly.
mod store;
pub mod prefix_topology;
mod selected;
pub(crate) use selected::{SelectedReplicaSource, SelectedReplicaSources};
pub mod types;


pub use store::{ReplicaLease, ReplicaStore, AllocationPlan, ResolvedPageHandle};
pub use store::macro_page;
pub(crate) use store::OffloadRetirement;
pub(crate) use store::ColdTemplateResolution;
pub(crate) use store::{SessionPageProtection,handoff_protection_ttl,ReplicaAddress,is_definite_pre_execution_oom};
pub use store::ReshardRequest;
pub(crate) use store::PrivateBatch;
pub(crate) use store::PrivateCharge;
pub(crate) use store::{IncomingReplicas, SourceLease, StagedIncomingReservation, StagedReservationSlot, staged_stream_ttl};
pub(crate) use store::StagingBuffers;
pub(crate) use store::ReplicaScanCursor;
pub use types::*;

/// Shared hard bounds for authenticated typed remote transformations.
pub fn layout_limits()->crate::core::layout::LayoutLimits {store::layout_limits()}

pub(crate) use crate::global_param::limits::DEFAULT_INVENTORY_LIMIT as MAX_EVICTION_ROWS;

/// Temporary physical source ownership keyed by the canonical local page.
pub(crate) type ReplicaSources=std::collections::HashMap<ReplicaAddress,std::sync::Arc<ReplicaLease>>;
