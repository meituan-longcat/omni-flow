//! General paged resources, sequence page/boundary contracts (`sequence`), and
//! sparse sequence checkpoint contracts (`checkpoint`); this module has no
//! model identity branches.
pub mod limits;
pub mod sequence;
pub mod checkpoint;
pub mod local_transport;
pub mod replicas;
pub use crate::memory::FileDurability;
pub mod policy;
pub mod tier_cost;
pub mod metadata;
pub mod transfers;
pub mod sessions;
pub mod allocation_plan;
pub mod read_pages;
pub(crate) mod discovery_rows;
pub mod resource_prepare;
pub mod resource_policy;
#[path="requests/mod.rs"]
pub mod request_refs;
pub mod allocation_group;
pub mod session_allocation;
pub mod peer_session;

/// Functional domain views clarifying subsystem boundaries without breaking
/// existing module paths:
/// - `slot_management`: physical slot/replica lifecycle, allocation plans & request refs
/// - `multi_tier`: multi-tier storage policies & background offload/tiering maintenance
/// - `meta_management`: distributed/local metadata, directory matching & session publication
/// - `session_management`: versioned session streams, page holders & capacity
/// - `preload`: cross-node / session preload push & pull pipelines
/// - `upload`: producer staging, publication context, joint/direct upload & fences
/// - `transfer_runtime`: full scheduler, IO & transport facade
pub mod domains {
    pub mod slot_management {
        pub use crate::global_param::{
            allocation_group, allocation_plan, read_pages, replicas, request_refs,
            session_allocation,
        };
    }
    pub mod multi_tier {
        pub use crate::global_param::transfers::{LayoutMergePolicy, TierMaintenance, TierPolicy, TierTick};
    }
    pub mod meta_management {
        pub use crate::global_param::{metadata, policy, resource_policy};
    }
    pub mod session_management {
        pub use crate::global_param::sessions;
    }
    pub mod preload {
        pub use crate::global_param::transfers::{
            PreloadBinding, PreloadDirection, PreloadPlacement, PreloadProducer,
            PreloadSourceAssignment, PreloadSourceMember, PreloadTarget,
            ProductionStageSchedule, ProductionStageSpec, StageStepCounter,
            target_uses_staged_preload,
        };
    }
    pub mod upload {
        pub use crate::global_param::transfers::{
            ProducedMember, ProducedPage, ProducerPlan, ProducerProgress, ProducerSpec,
            ProducerToken, PublicationAllocation, PublicationAllocationExpectation,
            PublicationCompletion, PublicationContextDeclaration, PublicationContextLane,
            PublicationContextRef, PublicationDomain, PublicationDrain, PublicationIdentity,
            PublicationKind, PublicationLane, PublicationRange, PublicationReport,
            PublicationRetirement, PublicationSlotRange,
        };
    }
    pub mod transfer_runtime {
        pub use crate::global_param::{local_transport, transfers};
    }
}
