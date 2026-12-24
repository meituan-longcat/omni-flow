//! Request-owned typed tensors backed by the common physical pools and grants.
pub mod blob;
mod tensor;
pub use tensor::{TensorSpec, TensorLease, TensorArena, TensorWriteBatch, TensorRead};
pub(crate) use tensor::TensorRemoteBatch;
#[cfg(test)] mod tensor_tests;
mod buffer;
mod cache;
mod store;
mod types;
pub use buffer::BufferLease;
pub use store::TmpParams;
pub use types::{OwnerId, TmpLimits, TmpOutput, TmpBinding, TmpLease, ShareTarget, CachePublication, CacheQuery, CacheHit, NamedTensor};
