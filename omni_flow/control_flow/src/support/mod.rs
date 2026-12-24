//! Native request admission, session locking, FIFO scheduling and batching.
pub mod batching;
pub(crate) mod deadline;
pub mod gc_scheduler;
pub use omni_native_runtime::promise;
pub mod request_limit;
pub mod session_lock;
pub(crate) mod task;
pub mod value;

pub(crate) mod worker;
