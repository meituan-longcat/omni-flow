//! Sparse sequence checkpoint geometry, identity, manifest, retention, and restore contracts.
//! Note: `metadata.rs` is mounted into `global_param::metadata::redis` via `#[path]`.
pub mod geometry;
pub mod identity;
pub mod manifest;
pub mod restore;
pub mod retention;
