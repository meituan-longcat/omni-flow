//! Native client-side adapters. The daemon remains the sole resource authority.
//! RPC sockets are transient transport, never an owner lifetime or GPU fence.
mod rpc;
mod requests;
mod child_batch;
pub use child_batch::NativeChildBatch;
pub mod admission;
pub mod serving;
mod operations;
pub use operations::wait_async as wait_operation_async;
mod pool;
pub mod pool_owner;
pub mod host;
pub mod grant;
pub use crate::diagnostics as history_diagnostics;
pub mod json_validation;
pub mod blob;
pub mod sequence;
pub mod sequence_cleanup;
pub mod allocation_result;
pub mod sequence_snapshot;
pub mod preload;
pub mod kv_sequence;
pub mod peer_session;
pub mod sequence_producer;
pub mod resource_prepare;
pub mod kv_receipt;
pub use pool::NativePool;
pub(crate) mod ancillary;
pub use rpc::{RpcClient, RpcLimits, RpcCallOutcome, RpcCallProgress};

pub mod bridge;

pub mod publication;
pub mod publication_context;
pub mod publication_owner;
pub mod publication_completion;
pub mod forward_projection;
pub mod forward_owner;

pub mod input;
pub mod sharded_tmp;

pub mod metadata;

pub mod output;
pub mod graph_output;

pub mod landing;
pub mod frozen_source;
pub mod frozen_child;

pub mod checkpoint;

#[cfg(test)]
pub(crate) mod observation_test_peer;

pub mod output_batch;

pub mod output_rows;
