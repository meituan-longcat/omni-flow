//! Domain error conversion; executor mechanics live in the shared bridge.
use std::future::Future;
pub(crate) use omni_native_runtime::task::{block_on, yield_once, Task};

/// Catch a panic on any poll while allowing the owner to run its cleanup path.
pub(crate) async fn catch_result<T>(
    future: impl Future<Output = crate::Result<T>>,
    message: &'static str,
) -> crate::Result<T> {
    omni_native_runtime::task::catch_unwind(future).await
        .unwrap_or_else(|_|Err(crate::Error::Runtime(message.into())))
}
