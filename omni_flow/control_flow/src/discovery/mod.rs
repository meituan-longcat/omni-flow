//! Native Redis discovery, routing, cancellation fences and shared metadata.
pub mod deployment;
pub mod balance;
pub mod cluster_scheduler;
pub mod load;
pub mod metrics;
pub mod policy;
pub mod prefix_affinity;
pub mod codec;
mod redis_pool;
pub mod registry;
pub mod resource_operations;
pub mod resource_plan;
pub mod resource_planner;
pub mod resource_receiver;
#[cfg(unix)]
pub mod resolver;
pub mod sdk_balance;
pub mod utils;
pub mod verification;
pub mod version;
pub use balance::{
    BalanceFuture, BalanceSelectionOutcome, BalanceSelectionRequest, LoadBalanceSpec,
    LoadBalanceStrategy, LoadBalanceStrategyFactory, RouteAddress, RouteCommitAction,
    RouteDecisionCommit, StrategyBuildContext,
};
pub use registry::{RegistryConfig, RouteSelection, ServiceRegistry};
pub use utils::{RoleMeta, RoleRouteCandidate};
pub use version::{
    KeySpace, RoleReadinessCount, VersionPurgeReport, VersionReadiness, VersionRecord,
    VersionRegistrationSpec, VersionRegistry, VersionState,
};

#[derive(Debug, thiserror::Error)]
pub enum DiscoveryError {
    #[error("Redis: {0}")]
    Redis(#[from] redis::RedisError),
    #[error("{0}")]
    Invalid(String),
    #[error("discovery state lock poisoned")]
    Poisoned,
}
pub type Result<T> = std::result::Result<T, DiscoveryError>;
