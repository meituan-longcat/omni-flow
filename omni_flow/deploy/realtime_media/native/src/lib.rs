//! Deployment-side raw-media preprocessing before the prepared Entry contract.
//! Uses the existing websocket/graph owner; it owns no graph/session registry.
pub mod frontend;
#[cfg(feature = "python-affinity")]
pub mod provider;
