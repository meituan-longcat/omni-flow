//! Shared lifecycle reducer. No IO, timers, allocator, or process-global lock.
//! The service serializes each incarnation's in-memory commands and executes
//! effects outside the owner shard. No state is recovered after MM restart.
//! The physical scheduler uses the same execution reducer. Owner/request
//! identity routing into that scheduler is still being migrated.
mod operation;
mod request;

pub use operation::{Event, ExecutionState, Progress, Snapshot};
pub use request::{ClientState, Command, PreparedCommand, Limits, OperationSpec, Transition};
