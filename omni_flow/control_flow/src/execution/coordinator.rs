//! Request/node bindings select one reducer partition for the whole request.
//! Compiled plans are shared; no callback or IO runs while reducers are locked.
use crate::protocol::{ActivationOutcome, Event, RequestKey};
use crate::runtime::{models::RuntimeAction, node::NodeRuntime};
use crate::{Error, Result};
use std::sync::{Arc, Mutex};

#[derive(Clone)]
pub struct NodeExecutionCoordinator {
    pub request: RequestKey,
    pub node_key: String,
    pub runtime: Arc<Mutex<NodeRuntime>>,
}
impl NodeExecutionCoordinator {
    pub fn receive(&self, event: Event) -> Result<Vec<RuntimeAction>> {
        self.receive_with_inlines(event, Vec::new(), Vec::new())
    }
    pub fn receive_with_inlines(
        &self,
        event: Event,
        inline_settlements: Vec<crate::protocol::DeliverySettlement>,
        inline_seals: Vec<crate::protocol::LeaseSeal>,
    ) -> Result<Vec<RuntimeAction>> {
        if event.request() != &self.request {
            return Err(Error::Runtime(
                "request binding received another request".into(),
            ));
        }
        let (result, messages, sink) = {
            let mut runtime = self.runtime.lock().unwrap();
            let mut result = runtime.handle(event);
            if let Ok(actions) = &mut result {
                for settlement in inline_settlements {
                    match runtime.handle(Event::DeliverySettlement(settlement)) {
                        Ok(more) => actions.extend(more),
                        Err(err) => {
                            result = Err(err);
                            break;
                        }
                    }
                }
            }
            if let Ok(actions) = &mut result {
                if !inline_seals.is_empty() {
                    match runtime.handle_validated_lease_seals(inline_seals) {
                        Ok(more) => actions.extend(more),
                        Err(err) => result = Err(err),
                    }
                }
            }
            let sink = runtime.diagnostic_sink.clone();
            let messages = if sink.is_some() {
                runtime.drain_diagnostics()
            } else {
                vec![]
            };
            (result, messages, sink)
        };
        if !messages.is_empty() {
            if let Some(sink) = sink {
                sink(messages);
            }
        }
        result
    }
    pub fn receive_batch(
        &self,
        items: Vec<(
            Event,
            Vec<crate::protocol::DeliverySettlement>,
            Vec<crate::protocol::LeaseSeal>,
        )>,
    ) -> Result<Vec<RuntimeAction>> {
        for (event, _, _) in &items {
            if event.request() != &self.request {
                return Err(Error::Runtime(
                    "request binding received another request".into(),
                ));
            }
        }
        let (result, messages, sink) = {
            let mut runtime = self.runtime.lock().unwrap();
            let mut all_actions = Vec::new();
            let mut outcome: Result<()> = Ok(());
            'items: for (event, inline_settlements, inline_seals) in items {
                match runtime.handle(event) {
                    Ok(more) => all_actions.extend(more),
                    Err(err) => {
                        outcome = Err(err);
                        break 'items;
                    }
                }
                for settlement in inline_settlements {
                    match runtime.handle(Event::DeliverySettlement(settlement)) {
                        Ok(more) => all_actions.extend(more),
                        Err(err) => {
                            outcome = Err(err);
                            break 'items;
                        }
                    }
                }
                if !inline_seals.is_empty() {
                    match runtime.handle_validated_lease_seals(inline_seals) {
                        Ok(more) => all_actions.extend(more),
                        Err(err) => {
                            outcome = Err(err);
                            break 'items;
                        }
                    }
                }
            }
            let sink = runtime.diagnostic_sink.clone();
            let messages = if sink.is_some() {
                runtime.drain_diagnostics()
            } else {
                vec![]
            };
            (outcome.map(|()| all_actions), messages, sink)
        };
        if !messages.is_empty() {
            if let Some(sink) = sink {
                sink(messages);
            }
        }
        result
    }
    pub fn complete(
        &self,
        activation: &str,
        outcome: ActivationOutcome,
        reason: Option<&str>,
    ) -> Result<Vec<RuntimeAction>> {
        let (result, messages, sink, retired) = {
            let mut runtime = self.runtime.lock().unwrap();
            let (result,retired) =
                runtime.complete_activation_retaining(activation, outcome, reason, Some(&self.request));
            let sink = runtime.diagnostic_sink.clone();
            let messages = if sink.is_some() {
                runtime.drain_diagnostics()
            } else {
                vec![]
            };
            (result, messages, sink, retired)
        };
        drop(retired);
        if !messages.is_empty() {
            if let Some(sink) = sink {
                sink(messages);
            }
        }
        result
    }
    pub fn complete_batch(
        &self,
        activations: &[String],
        outcome: ActivationOutcome,
        reason: Option<&str>,
    ) -> Result<Vec<RuntimeAction>> {
        let (result, messages, sink, retired_all) = {
            let mut runtime = self.runtime.lock().unwrap();
            let mut all_actions = Vec::new();
            let mut retired_all = Vec::new();
            let mut status: Result<()> = Ok(());
            for activation in activations {
                let (res, retired) = runtime.complete_activation_retaining(
                    activation,
                    outcome,
                    reason,
                    Some(&self.request),
                );
                retired_all.push(retired);
                match res {
                    Ok(actions) => all_actions.extend(actions),
                    Err(err) => {
                        status = Err(err);
                        break;
                    }
                }
            }
            let sink = runtime.diagnostic_sink.clone();
            let messages = if sink.is_some() {
                runtime.drain_diagnostics()
            } else {
                vec![]
            };
            (status.map(|()| all_actions), messages, sink, retired_all)
        };
        drop(retired_all);
        if !messages.is_empty() {
            if let Some(sink) = sink {
                sink(messages);
            }
        }
        result
    }
    pub fn fence(&self, outcome: ActivationOutcome, reason: String) {
        self.runtime
            .lock()
            .unwrap()
            .fence_request(&self.request, outcome, Some(reason));
    }
}

/// Partition a node's request-isolated state without changing its lifecycle.
/// This owns the same reducer records/tombstones as the former single runtime;
/// failed discards remain visible even after a graph context has been removed.
/// A coordinator caches its partition, so event handling adds no hash/lookup.
pub(crate) struct NodeRuntimePartitions {
    partitions: Vec<Arc<Mutex<NodeRuntime>>>,
}
impl NodeRuntimePartitions {
    pub(crate) fn new(template: NodeRuntime, count: usize) -> Self {
        assert!(count > 0);
        let mut partitions = (1..count)
            .map(|_| Arc::new(Mutex::new(template.fork_empty())))
            .collect::<Vec<_>>();
        partitions.push(Arc::new(Mutex::new(template)));
        Self { partitions }
    }
    #[inline]
    pub(crate) fn for_request(&self, request: &RequestKey) -> Arc<Mutex<NodeRuntime>> {
        self.partitions[(request.fast_hash() as usize) % self.partitions.len()].clone()
    }
    pub(crate) fn iter(&self) -> impl Iterator<Item = &Arc<Mutex<NodeRuntime>>> {
        self.partitions.iter()
    }
    pub(crate) fn snapshot(&self) -> serde_json::Value {
        let mut result = self.partitions[0].lock().unwrap().snapshot();
        for partition in &self.partitions[1..] {
            let snapshot = partition.lock().unwrap().snapshot();
            for (field, value) in snapshot.as_object().unwrap() {
                if let Some(count) = value.as_u64() {
                    let previous = result[field].as_u64().unwrap_or_default();
                    result[field] = (previous + count).into();
                }
            }
        }
        result
    }
}
