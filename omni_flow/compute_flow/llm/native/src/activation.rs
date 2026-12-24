//! Completion-only activation producers. Retain their original receipts across
//! retries; MM and the session owner remain the resource authorities.
use omni_flow_data_flow_v2::{
    sdk::forward_owner::Producer,
    DataFlowError,
};
use omni_native_runtime::io::StateMutex;
use std::sync::Arc;
struct Row {
    producer: Producer,
    private: crate::prefill::PrivateReceipts,
    private_started: bool,
    done: bool,
}
pub struct ActivationCompletion {
    rows: StateMutex<Vec<Row>>,
}
impl ActivationCompletion {
    pub fn new(producers: Vec<Producer>) -> Self {
        Self {
            rows: StateMutex::new(
                producers
                    .into_iter()
                    .map(|producer| Row {
                        private: crate::prefill::PrivateReceipts::new(vec![producer.clone()]),
                        producer,
                        private_started: false,
                        done: false,
                    })
                    .collect(),
            ),
        }
    }
    pub async fn finish(&self, cancel: bool) -> Vec<Arc<DataFlowError>> {
        let mut rows = self.rows.lock_async().await;
        let mut errors = Vec::new();
        for row in rows.iter_mut().filter(|row| !row.done) {
            let mut failed = false;
            if cancel {
                let result = row.producer.cancel_and_drain().await;
                if let Err(error) = result {
                    errors.push(Arc::new(error));
                    failed = true;
                }
            }
            // A failed earlier normal completion must not be hidden by cancel.
            if !cancel || row.private_started {
                row.private_started = true;
                if let Err(error) = row.private.finish(false).await {
                    errors.push(error);
                    failed = true;
                }
            }
            row.done = !failed;
        }
        errors
    }
}
/// One activation owns preparation results before publishing descriptors. No
/// producer crosses a language boundary to be handed back for completion.
#[derive(Clone)]
pub struct FenceInput {
    pub lease: omni_flow_data_flow_v2::sdk::forward_owner::Lease,
    pub guard: omni_flow_data_flow_v2::sdk::forward_owner::ProducerGuard,
    pub slot: u32,
    pub pool: String,
}
struct Prepared {
    closed: bool,
    completion: Option<ActivationCompletion>,
    capabilities: Vec<String>,
    failures: Vec<Arc<DataFlowError>>,
}
pub struct Preparation {
    inputs: Vec<(FenceInput, u64)>,
    serving_request: u64,
    epoch: u64,
    state: StateMutex<Prepared>,
}
impl Preparation {
    pub fn new(
        inputs: Vec<FenceInput>,
        serving_request: u64,
        epoch: u64,
    ) -> omni_flow_data_flow_v2::Result<Self> {
        if serving_request == 0 || epoch == 0 {
            return Err(DataFlowError::Invalid(
                "activation fence requires a serving epoch".into(),
            ));
        }
        let inputs = inputs
            .into_iter()
            .map(|input| {
                let producer = input.guard.producer()?;
                if !input.lease.owns(&producer) {
                    return Err(DataFlowError::Invalid(
                        "activation parent belongs to another lease".into(),
                    ));
                }
                let parent = match producer {
                    Producer::Kv(value) => value.operation,
                };
                if parent == 0 || input.pool.is_empty() {
                    return Err(DataFlowError::Invalid(
                        "activation parent/pool is invalid".into(),
                    ));
                }
                Ok((input, parent))
            })
            .collect::<omni_flow_data_flow_v2::Result<Vec<_>>>()?;
        Ok(Self {
            inputs,
            serving_request,
            epoch,
            state: StateMutex::new(Prepared {
                closed: false,
                completion: None,
                capabilities: Vec::new(),
                failures: Vec::new(),
            }),
        })
    }
    pub async fn prepare(&self) -> std::result::Result<Vec<String>, Vec<Arc<DataFlowError>>> {
        use omni_flow_data_flow_v2::sdk::{
            forward_owner::Lease, kv_sequence::ForwardPurpose,
        };
        let mut state = self.state.lock_async().await;
        if state.closed {
            return Err(vec![Arc::new(DataFlowError::Stale(
                "activation preparation already completed".into(),
            ))]);
        }
        if state.completion.is_none() {
            // Same bounded producer admission as the shared forward pipeline.
            let serving_request = self.serving_request;
            let epoch = self.epoch;
            let results = omni_native_runtime::task::collect_bounded(
                self.inputs
                    .clone()
                    .into_iter()
                    .map(move |(input, parent)| async move {
                        let purpose = ForwardPurpose::Activation {
                            parent,
                            serving_request,
                            epoch,
                        };
                        match &input.lease {
                            Lease::Kv(lease) => lease
                                .begin_forward_for_pool_async(
                                    vec![input.slot],
                                    &input.pool,
                                    purpose,
                                )
                                .await
                                .map(Producer::Kv),
                        }
                    }),
                std::num::NonZeroUsize::new(8).unwrap(),
            )
            .await;
            let mut producers = Vec::new();
            for result in results {
                match result {
                    Ok(producer) => producers.push(producer),
                    Err(error) => state.failures.push(Arc::new(error)),
                }
            }
            // Retain accepted producers before fallible descriptor projection.
            state.completion = Some(ActivationCompletion::new(producers.clone()));
            for producer in producers {
                match serde_json::to_string(producer.capabilities()) {
                    Ok(value) => state.capabilities.push(value),
                    Err(error) => state.failures.push(Arc::new(error.into())),
                }
            }
        }
        if state.failures.is_empty() {
            Ok(state.capabilities.clone())
        } else {
            Err(state.failures.clone())
        }
    }
    pub async fn finish(&self, cancel: bool) -> Vec<Arc<DataFlowError>> {
        let mut state = self.state.lock_async().await;
        if state.closed {
            return Vec::new();
        }
        let errors = match &state.completion {
            Some(completion) => {
                completion
                    .finish(cancel || !state.failures.is_empty())
                    .await
            }
            None => Vec::new(),
        };
        if errors.is_empty() {
            state.closed = true;
        }
        errors
    }
}
