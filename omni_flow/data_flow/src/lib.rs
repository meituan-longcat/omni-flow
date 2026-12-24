//! OmniFlow Data Flow V2.
//!
//! Python-free daemon/library crate. The PyO3 client cdylib is built separately
//! from `client/native/`; this crate does not compile it.
//! The daemon uses the physical replica registry and transfer scheduler.

pub mod global_param;
pub mod memory;
pub mod lifecycle;
pub mod tmp_param;
pub mod weight_share;
#[path="common/protocol.rs"] pub mod protocol;
#[path="memory/transport.rs"] pub mod transport;
#[path="common/types.rs"] pub mod types;
#[path="common/diagnostics.rs"] pub mod diagnostics;
#[path="common/util.rs"] pub(crate) mod util;
pub mod service;
#[path="../client/rust/mod.rs"] pub mod sdk;

pub use transport::Transport;
pub use types::{DataFlowError, Result};
#[path="memory/transfer_engine/mod.rs"] pub mod transfer_engine;

/// Pure contracts and planners; not a second residency/allocator authority.
#[path="common/core.rs"] pub mod core;
