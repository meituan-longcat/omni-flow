//! Original KV publication receipt and retirement cache shared by native
//! callers and the Python handle. Submission, physical completion and retirement
//! ACK are distinct; retry never polls an already retired operation again.
use super::kv_sequence as sdk;
use crate::{
    service::observability::{OperationIdentity, OperationOutcome, OperationSpan},
    DataFlowError,
};
use omni_native_runtime::io::AsyncMutex;
use serde_json::{json, Value};
use std::{sync::Arc, task::Poll};
#[derive(Clone)]
pub struct KvReceipt {
    lease: Arc<sdk::KvLease>,
    result: Arc<AsyncMutex<KvObservation>>,
    submission: Arc<AsyncMutex<KvSubmission>>,
    retire_private: bool,
}
struct KvObservation {
    value: Option<Value>,
    retired: bool,
    timing: Option<OperationSpan>,
}
struct KvSubmission {
    pending: Option<
        omni_native_runtime::promise::Promise<Result<sdk::KvPublication, Arc<DataFlowError>>>,
    >,
    outcome: Option<Result<sdk::KvPublication, Arc<DataFlowError>>>,
}
pub fn publication_timing(lease: &sdk::KvLease, phase: &'static str) -> Option<OperationSpan> {
    // Parent allocation identity links the original producer/group spans. This
    // diagnostic does not own/cancel any producer or manufacture its receipt.
    let owner = lease.client.owner().ok()?;
    OperationSpan::sdk(
        OperationIdentity {
            owner,
            request: lease.request,
            operation: lease.operation,
        },
        phase,
    )
}
impl KvReceipt {
    /// Validate the original completion envelope after physical observation and
    /// retirement ACK, without round-tripping a JSON string through Python.
    pub async fn confirm(&self) -> Result<(), Arc<DataFlowError>> {
        let value = self.observe(true).await?.ok_or_else(|| {
            Arc::new(DataFlowError::Invalid(
                "missing native publication ACK".into(),
            ))
        })?;
        validate_publication(&value).map_err(Arc::new)
    }
    pub fn new(lease: Arc<sdk::KvLease>, operations: Vec<u64>, retire_private: bool) -> Self {
        Self::from_publication(
            lease,
            sdk::KvPublication {
                operations,
                batch: None,
            },
            retire_private,
        )
    }
    pub fn from_publication(
        lease: Arc<sdk::KvLease>,
        operations: sdk::KvPublication,
        retire_private: bool,
    ) -> Self {
        let timing = publication_timing(&lease, "publication_observe_to_receipt_for_allocation");
        Self {
            lease,
            result: Arc::new(AsyncMutex::new(KvObservation {
                value: None,
                retired: false,
                timing,
            })),
            submission: Arc::new(AsyncMutex::new(KvSubmission {
                pending: None,
                outcome: Some(Ok(operations)),
            })),
            retire_private,
        }
    }
    pub fn from_submission(
        lease: Arc<sdk::KvLease>,
        pending: omni_native_runtime::promise::Promise<
            Result<sdk::KvPublication, Arc<DataFlowError>>,
        >,
        timing: Option<OperationSpan>,
    ) -> Self {
        Self {
            lease,
            retire_private: false,
            result: Arc::new(AsyncMutex::new(KvObservation {
                value: None,
                retired: false,
                timing,
            })),
            submission: Arc::new(AsyncMutex::new(KvSubmission {
                pending: Some(pending),
                outcome: None,
            })),
        }
    }
    pub async fn submitted(
        &self,
        wait: bool,
    ) -> Result<Option<sdk::KvPublication>, Arc<DataFlowError>> {
        let mut state = if wait {
            self.submission.lock().await
        } else {
            match self.submission.try_lock() {
                Ok(guard) => guard,
                Err(_) => return Ok(None),
            }
        };
        if let Some(pending) = state.pending.as_mut() {
            if !wait && !pending.is_ready() {
                return Ok(None);
            }
            let result = pending
                .await
                .unwrap_or_else(|| Err(Arc::new(DataFlowError::Stopping)));
            state.pending = None;
            state.outcome = Some(result);
        }
        state
            .outcome
            .as_ref()
            .expect("submission outcome")
            .clone()
            .map(Some)
    }
    pub async fn observe(&self, wait: bool) -> Result<Option<Value>, Arc<DataFlowError>> {
        let result = self.observe_inner(wait).await;
        if result.is_err() {
            if let Some(mut timing) = self.result.lock().await.timing.take() {
                timing.finish(OperationOutcome::ObservationError);
            }
        }
        result
    }
    async fn observe_inner(&self, wait: bool) -> Result<Option<Value>, Arc<DataFlowError>> {
        let Some(publication) = self.submitted(wait).await? else {
            return Ok(None);
        };
        let operations = &publication.operations;
        let lease = &self.lease;
        let mut cached = if wait {
            self.result.lock().await
        } else {
            match self.result.try_lock() {
                Ok(guard) => guard,
                Err(_) => return Ok(None),
            }
        };
        if cached.value.is_none() {
            let results = if wait {
                sdk::wait_many_async(lease, &operations).await?
            } else {
                match sdk::poll_many_async(lease, &operations).await? {
                    Poll::Pending => return Ok(None),
                    Poll::Ready(values) => values,
                }
            };
            if self.retire_private
                && results
                    .iter()
                    .any(|value| value["page_count"].as_u64() != Some(0))
            {
                return Err(Arc::new(DataFlowError::Invalid(
                    "private completion unexpectedly published pages".into(),
                )));
            }
            let page_count = results
                .iter()
                .try_fold(0u64, |count, result| {
                    result["page_count"]
                        .as_u64()
                        .and_then(|n| count.checked_add(n))
                })
                .ok_or_else(|| DataFlowError::Invalid("native publication count".into()))?;
            if publication
                .observe_batch(lease, wait, page_count)
                .await?
                .is_pending()
            {
                return Ok(None);
            }
            cached.value = Some(if results.len() == 1 {
                results.into_iter().next().unwrap()
            } else {
                json!({"state":"native_produced","page_count":page_count,"operations":operations,"results":results})
            });
        }
        // Cache before ACK. A timed out/lost ACK never forces a second poll of
        // a retired operation; the next observer retries only the idempotent ACK.
        if !cached.retired {
            let mut retire = if self.retire_private {
                operations.clone()
            } else {
                Vec::new()
            };
            retire.extend(publication.batch);
            if !retire.is_empty() {
                lease.retire_native_operations_async(&retire).await?;
            }
            cached.retired = true;
            if let Some(mut timing) = cached.timing.take() {
                timing.finish(OperationOutcome::Completed);
            }
        }
        Ok(cached.value.clone())
    }
}

pub fn validate_publication(value: &Value) -> crate::Result<()> {
    fn valid(value: &Value) -> bool {
        value.is_object()
            && value["state"] == "native_produced"
            && match value.get("page_count") {
                Some(count) => count.as_u64().is_some(),
                None => value.get("pages").is_some_and(Value::is_array),
            }
    }
    if !valid(value)
        || value
            .get("results")
            .filter(|rows| !rows.is_null())
            .is_some_and(|rows| {
                !rows
                    .as_array()
                    .is_some_and(|rows| !rows.is_empty() && rows.iter().all(valid))
            })
    {
        return Err(DataFlowError::Invalid(
            "malformed native publication ACK".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn completion_envelope_requires_every_constituent_receipt() {
        for value in [
            json!({"state":"native_produced","page_count":0}),
            json!({"state":"native_produced","pages":[]}),
            json!({"state":"native_produced","page_count":2,"results":[
                {"state":"native_produced","page_count":2}]}),
        ] {
            assert!(validate_publication(&value).is_ok());
        }
        for value in [
            json!(true),
            json!({"state":"joint_published","page_count":1}),
            json!({"state":"native_produced","page_count":true}),
            json!({"state":"native_produced","page_count":-1}),
            json!({"state":"native_produced","page_count":1.0}),
            json!({"state":"native_produced","page_count":1,"results":[]}),
            json!({"state":"native_produced","page_count":1,"results":[{"state":"pending"}]}),
        ] {
            assert!(validate_publication(&value).is_err());
        }
    }
}
