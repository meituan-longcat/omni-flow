use super::engine::GraphCallContext;
pub use crate::protocol::{LeaseMembership, OrderMembership};
use crate::protocol::{RequestKey, ResultEnvelope};
use crate::Result;
use std::sync::Arc;

#[derive(Clone)]
pub struct GraphCallHandle {
    pub(crate) context: Arc<GraphCallContext>,
    pub request: RequestKey,
}
impl GraphCallHandle {
    pub fn results(&self) -> Vec<ResultEnvelope> {
        self.context.results()
    }
    pub fn next_result(
        &self,
        index: usize,
    ) -> crate::support::promise::Promise<Option<ResultEnvelope>> {
        self.context.wait_result(index)
    }
    pub async fn wait(&self) -> Vec<ResultEnvelope> {
        self.context
            .wait_finished()
            .await
            .unwrap_or_else(|| self.results())
    }
    /// Wait for the original context's physical cleanup without copying outputs.
    pub async fn wait_physical(&self) -> Result<()> {
        self.context.wait_drained().await.unwrap_or_else(|| {
            Err(crate::Error::Runtime(
                "request cleanup coordinator stopped".into(),
            ))
        })
    }
    pub async fn drain(&self) -> Result<Vec<ResultEnvelope>> {
        self.wait_physical().await?;
        Ok(self.results())
    }
    pub async fn cancel(&self, reason: &str) -> Vec<ResultEnvelope> {
        self.context.cancel(reason);
        self.wait().await
    }
    pub fn request_cancel(&self, reason: &str) {
        self.context.cancel(reason);
    }
    pub async fn wait_started(&self) -> bool {
        self.context.wait_started().await.unwrap_or(false)
    }
    pub fn register_pre_finish_finalizer(
        &self,
        finalizer: impl FnOnce() -> Result<()> + Send + 'static,
    ) -> Result<()> {
        self.context.register_finalizer(Box::new(finalizer))
    }
}
