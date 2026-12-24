//! Cleanup over the original Data Flow handles. This is shared by native LLM
//! lifecycles and SDK bindings; no Python handle, exception or callback is needed
//! to join input IO or release allocations. MM remains the lifetime authority.
use crate::{
    sdk::{
        kv_sequence::KvLease,
        preload::NativePreload,
    },
    Result,
};
use std::sync::Arc;

#[derive(Clone)]
pub enum Handle {
    Kv(Arc<KvLease>),
    Preload(Arc<NativePreload>),
}
impl Handle {
    pub async fn join_inputs(&self) -> Result<()> {
        Ok(())
    }
    pub async fn close(&self) -> Result<()> {
        match self {
            Self::Kv(lease) => lease.close_async().await.map(|_| ()),
            Self::Preload(lease) => lease.close_async().await.map(|_| ()),
        }
    }
}
/// Poll all accepted handle closes, preserving individual results. A failed
/// sibling cannot short circuit the physical drain or fabricate an ACK. The
/// caller retains failed handles for the same canonical owner's retry.
pub async fn close_handles(handles: Vec<Handle>) -> Vec<Result<()>> {
    let Some(limit) = std::num::NonZeroUsize::new(handles.len()) else {
        return vec![];
    };
    omni_native_runtime::task::collect_bounded(
        handles
            .into_iter()
            .map(|handle| async move { handle.close().await }),
        limit,
    )
    .await
}

/// Original physical completions. Cancelling publication waits for accepted KV
/// submission, then canonical handle closure drains its producers; it does not
/// turn a token terminal into a publication ACK.
pub enum Completion<E = crate::DataFlowError> {
    Publication(crate::sdk::publication_completion::Completion<E>),
    Kv(crate::sdk::kv_receipt::KvReceipt),
}
// Clone only original receipts; submission errors need not implement Clone.
impl<E> Clone for Completion<E> {
    fn clone(&self) -> Self {
        match self {
            Self::Publication(value) => Self::Publication(value.clone()),
            Self::Kv(value) => Self::Kv(value.clone()),
        }
    }
}
impl<E: Send + Sync + 'static> Completion<E> {
    pub async fn join(
        &self,
        cancelled: bool,
    ) -> std::result::Result<(), crate::sdk::publication_completion::Failure<E>>
    {
        match self {
            Self::Publication(receipt) => receipt.join(cancelled).await,
            Self::Kv(receipt) if cancelled => {
                receipt.submitted(true).await?;
                Ok(())
            }
            Self::Kv(receipt) => receipt.confirm().await.map_err(Into::into),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        sdk::publication_completion::{Completion as Publication, Failure, Published},
        DataFlowError,
    };
    use std::{
        future::Future,
        task::{Context, Poll, Waker},
    };

    #[test]
    fn cancelled_observation_preserves_submission_and_original_failure() {
        let (resolve, pending) = omni_native_runtime::promise::promise();
        let receipt: Completion = Completion::Publication(Publication::new(pending));
        let retry = receipt.clone();
        let mut observed = Box::pin(receipt.join(true));
        let mut context = Context::from_waker(Waker::noop());
        assert!(matches!(
            observed.as_mut().poll(&mut context),
            Poll::Pending
        ));
        drop(observed);
        let failure = Arc::new(DataFlowError::Transfer("accepted copy failed".into()));
        resolve.resolve(Err(failure.clone()));
        for cancel in [true, false] {
            match omni_native_runtime::task::block_on(retry.join(cancel)) {
                Err(Failure::Submission(error)) => assert!(Arc::ptr_eq(&error, &failure)),
                _ => panic!("lost the original accepted submission error"),
            }
        }
    }

    #[test]
    fn completed_checkpoint_reuses_its_original_receipt() {
        let (resolve, pending) = omni_native_runtime::promise::promise();
        let receipt: Completion = Completion::Publication(Publication::new(pending));
        resolve.resolve(Ok(Arc::new(Published::Checkpoint("{}".into()))));
        for cancel in [false, true, false] {
            assert!(omni_native_runtime::task::block_on(receipt.join(cancel)).is_ok());
        }
    }
}
