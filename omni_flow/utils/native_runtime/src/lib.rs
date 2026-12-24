//! Native execution, IO and versioned service contracts with optional Python bindings.
//! Domains retain operation/resource ownership; each cdylib owns its runtime.
mod allocator;
pub mod limits;
/// Shared bound for native service and framed control messages.
pub use limits::DEFAULT_MAX_FRAME_BYTES;
pub mod promise;
pub mod keyed_gate;
pub mod task;
pub mod execution_domain;
pub mod fair_queue;
pub mod process;
pub mod activity;
pub mod service_abi;
pub mod close_service;
pub mod host_group;
pub mod abort;
pub mod accelerator;
#[cfg(feature = "protocols")]
pub mod graph_protocol;
#[cfg(feature = "protocols")]
pub mod lifecycle_protocol;
#[cfg(feature = "protocols")]
pub mod metrics;
#[cfg(unix)]
pub mod completion_port;
#[cfg(unix)]
pub mod unix_mailbox;
#[cfg(feature = "io")]
pub mod io;
#[cfg(all(feature = "io", target_os = "linux"))]
pub mod subprocess;
#[cfg(all(feature = "io", unix))]
pub mod cuda_stream;

/// Optional Python bindings over the same native ownership and completion contracts.
#[cfg(feature = "python")]
pub mod bindings;

// The byte-only consumer is usable without linking/building libtorch. The
// optional provider and Python startup extractor remain feature-gated inside.
#[cfg(all(feature = "io", target_os = "linux"))]
pub mod torch_collective;

#[cfg(feature = "io")]
pub mod media_scope;

#[cfg(all(feature="io",unix))]
pub mod scheduler_transport;

#[cfg(feature = "text-codec")]
pub mod text_codec;
