//! Submission and physical completion of the original publication operation.
//! Both native compute and language bindings observe this same retained receipt;
//! no token terminal, timeout or dropped observer can retire its resources.
use super::kv_receipt::KvReceipt;
use crate::DataFlowError;
use omni_native_runtime::{io::receipt::Receipt, promise::Promise};
use std::sync::Arc;

pub enum Published {
    Kv(KvReceipt),
    /// The checkpoint submitter has already joined its physical publication.
    Checkpoint(String),
}
pub enum Value {
    Json(String),
    Boolean(bool),
}
/// Parameter adaptation errors remain owned by their caller's binding. Native
/// runtime errors never acquire a language lock to construct an exception.
pub enum Failure<E> {
    Submission(Arc<E>),
    Native(Arc<DataFlowError>),
}
impl<E> From<DataFlowError> for Failure<E> {
    fn from(error: DataFlowError) -> Self {
        Self::Native(Arc::new(error))
    }
}
impl<E> From<Arc<DataFlowError>> for Failure<E> {
    fn from(error: Arc<DataFlowError>) -> Self {
        Self::Native(error)
    }
}
pub type Submission<E = DataFlowError> = Result<Arc<Published>, Arc<E>>;

pub struct Completion<E = DataFlowError> {
    receipt: Receipt<Submission<E>>,
    operation: Option<u64>,
}
impl<E> Clone for Completion<E> {
    fn clone(&self) -> Self {
        Self {
            receipt: self.receipt.clone(),
            operation: self.operation,
        }
    }
}
impl<E: Send + Sync + 'static> Completion<E> {
    pub fn new(pending: Promise<Submission<E>>) -> Self {
        Self {
            receipt: Receipt::new(pending),
            operation: None,
        }
    }
    pub fn with_operation(mut self, operation: u64) -> Self {
        self.operation = Some(operation);
        self
    }
    pub fn operation(&self) -> Option<u64> {
        self.operation
    }
    pub async fn submitted(&self, wait: bool) -> Result<Option<Arc<Published>>, Failure<E>> {
        match self
            .receipt
            .observe(wait)
            .await
            .map_err(DataFlowError::Io)?
        {
            None => Ok(None),
            Some(Ok(value)) => Ok(Some(value)),
            Some(Err(error)) => Err(Failure::Submission(error)),
        }
    }
    pub async fn observe(&self, wait: bool) -> Result<Option<Value>, Failure<E>> {
        let Some(receipt) = self.submitted(wait).await? else {
            return Ok(None);
        };
        match receipt.as_ref() {
            Published::Checkpoint(value) => Ok(Some(Value::Json(value.clone()))),
            Published::Kv(receipt) => Ok(receipt
                .observe(wait)
                .await?
                .map(|v| Value::Json(v.to_string()))),
        }
    }
    /// Every length comes from this operation's immutable acknowledgement,
    /// never a mutable session cursor which may already name its successor.
    pub async fn lengths(&self) -> Result<Option<(usize, usize)>, Failure<E>> {
        if self.observe(true).await?.is_none() {
            return Err(DataFlowError::Quarantined("publication completion absent".into()).into());
        }
        match self.submitted(true).await?.as_deref() {
            Some(Published::Kv(_) | Published::Checkpoint(_)) => Ok(None),
            None => Err(DataFlowError::Quarantined("publication submission absent".into()).into()),
        }
    }
    /// Cancellation still joins accepted submission; canonical request cleanup
    /// must drain the resulting producers. This is not a physical-release ACK.
    /// Normal completion validates the original native receipt, without a JSON
    /// roundtrip through a Python completion/validation callback.
    pub async fn join(&self, cancel: bool) -> Result<(), Failure<E>> {
        let receipt = self
            .submitted(true)
            .await?
            .ok_or_else(|| DataFlowError::Quarantined("publication submission absent".into()))?;
        if cancel {
            return Ok(());
        }
        match receipt.as_ref() {
            Published::Checkpoint(_) => Ok(()),
            Published::Kv(receipt) => Ok(receipt.confirm().await?),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        future::Future,
        task::{Context, Poll, Waker},
    };
    #[test]
    fn cancelled_observer_joins_submission_and_preserves_original_error() {
        let (resolve, pending) = omni_native_runtime::promise::promise();
        let completion = Completion::<DataFlowError>::new(pending);
        let mut join = Box::pin(completion.join(true));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(matches!(join.as_mut().poll(&mut cx), Poll::Pending));
        drop(join);
        let failure = Arc::new(DataFlowError::Cancelled);
        resolve.resolve(Err(failure.clone()));
        for _ in 0..2 {
            match omni_native_runtime::task::block_on(completion.join(true)) {
                Err(Failure::Submission(error)) => assert!(Arc::ptr_eq(&error, &failure)),
                _ => panic!("lost original submission error"),
            }
        }
    }
    #[test]
    fn confirmed_checkpoint_has_no_invented_history_lengths() {
        let (resolve, pending) = omni_native_runtime::promise::promise();
        let completion = Completion::<DataFlowError>::new(pending).with_operation(7);
        resolve.resolve(Ok(Arc::new(Published::Checkpoint("{}".into()))));
        assert_eq!(completion.operation(), Some(7));
        omni_native_runtime::task::block_on(async {
            assert!(completion.join(false).await.is_ok());
            assert!(matches!(completion.lengths().await, Ok(None)));
        });
    }
}
