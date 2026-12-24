//! Standalone deterministic executor and manually pumpable wire.
//!
//! This is the semantic test executor. Production transport, discovery and
//! service lifecycle are distinct from this deliberately controllable transport.
use super::forward::{ForwardRoute, ForwardRunResult, ForwardRunner};
use super::models::{ActivationPayload, ActivationRequest, Fields, RuntimeAction};
use super::node::NodeRuntime;
use crate::graph::compiler::{CompiledGraph, DATA_FORWARD};
use crate::protocol::events::{ActivationOutcome, Event, LeaseOutcome};
use crate::{Error, Result};
use indexmap::IndexMap;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;

pub use crate::protocol::constants::{
    ROUTE_CANCEL_GRAPH_CALL, ROUTE_GRAPH_CALL_CALLBACK, ROUTE_OMNI_FLOW, ROUTE_STATUS,
    ROUTE_TIMELINE_CTRL, ROUTE_TIMELINE_DUMP, ROUTE_TIMELINE_REQUEST_TRACE,
};

#[derive(Clone, Debug, Default)]
pub struct DeterministicTransport {
    pub pending: Vec<Event>,
    pub delivered: Vec<Event>,
}
impl DeterministicTransport {
    pub fn send(&mut self, message: Event) {
        self.pending.push(message);
    }
    fn index(&self, index: isize) -> Result<usize> {
        let index = if index < 0 {
            self.pending.len() as isize + index
        } else {
            index
        };
        if index < 0 || index as usize >= self.pending.len() {
            return Err(Error::Runtime(
                "transport pending index out of range".into(),
            ));
        }
        Ok(index as usize)
    }
    pub fn deliver<T>(
        &mut self,
        receiver: impl FnOnce(Event) -> Result<T>,
        index: isize,
    ) -> Result<T> {
        let index = self.index(index)?;
        let message = self.pending.remove(index);
        let result = receiver(message.clone())?;
        self.delivered.push(message);
        Ok(result)
    }
    pub fn deliver_all<T>(
        &mut self,
        mut receiver: impl FnMut(Event) -> Result<T>,
        reverse: bool,
    ) -> Result<Vec<T>> {
        let mut results = Vec::new();
        while !self.pending.is_empty() {
            results.push(self.deliver(&mut receiver, if reverse { -1 } else { 0 })?);
        }
        Ok(results)
    }
    pub fn duplicate(&mut self, index: isize) -> Result<()> {
        let actual = self.index(index)?;
        // Python's insert(index + 1, value) has a distinct position for -1:
        // insert(0, pending[-1]). Preserve that reordering control too.
        let insert = index + 1;
        let insert = if insert < 0 {
            (self.pending.len() as isize + insert).max(0) as usize
        } else {
            (insert as usize).min(self.pending.len())
        };
        self.pending.insert(insert, self.pending[actual].clone());
        Ok(())
    }
}

pub type ForwardFrames = Box<dyn Iterator<Item = Result<Fields>> + Send>;
pub type Handler = Arc<dyn Fn(&ActivationPayload) -> Result<ForwardFrames> + Send + Sync>;

pub fn once_handler(
    function: impl Fn(&ActivationPayload) -> Result<Fields> + Send + Sync + 'static,
) -> Handler {
    Arc::new(move |payload| Ok(Box::new(std::iter::once(function(payload))) as ForwardFrames))
}
pub fn stream_handler(
    function: impl Fn(&ActivationPayload) -> Result<ForwardFrames> + Send + Sync + 'static,
) -> Handler {
    Arc::new(function)
}

pub struct DeterministicEngine {
    pub plan: Arc<CompiledGraph>,
    pub handlers: IndexMap<String, Handler>,
    pub runtime: NodeRuntime,
    pub transport: DeterministicTransport,
    pub actions: VecDeque<ActivationRequest>,
    pub completed: Vec<ActivationRequest>,
}
impl DeterministicEngine {
    pub fn new(plan: Arc<CompiledGraph>, handlers: IndexMap<String, Handler>) -> Self {
        Self {
            runtime: NodeRuntime::new(plan.clone(), None),
            plan,
            handlers,
            transport: DeterministicTransport::default(),
            actions: VecDeque::new(),
            completed: Vec::new(),
        }
    }
    pub fn close(&mut self) {
        self.runtime.close();
    }
    fn collect_activations(&mut self, actions: &[RuntimeAction]) {
        self.actions
            .extend(actions.iter().filter_map(|action| match action {
                RuntimeAction::Activation(action) => Some(action.clone()),
                _ => None,
            }));
    }
    pub fn receive(&mut self, event: Event) -> Result<Vec<RuntimeAction>> {
        let actions = self.runtime.handle(event)?;
        self.collect_activations(&actions);
        Ok(actions)
    }
    pub fn deliver(&mut self, index: isize) -> Result<Vec<RuntimeAction>> {
        let runtime = &mut self.runtime;
        let actions = self
            .transport
            .deliver(|event| runtime.handle(event), index)?;
        self.collect_activations(&actions);
        Ok(actions)
    }
    pub fn deliver_all(&mut self, reverse: bool) -> Result<Vec<Vec<RuntimeAction>>> {
        let mut results = Vec::new();
        while !self.transport.pending.is_empty() {
            results.push(self.deliver(if reverse { -1 } else { 0 })?);
        }
        Ok(results)
    }
    pub fn execute(&mut self, action: ActivationRequest) -> Result<ForwardRunResult> {
        let handler = self
            .handlers
            .get(&action.node_key)
            .ok_or_else(|| Error::Runtime(format!("no handler for {:?}", action.node_key)))?;
        let frames = handler(&action.payload)?;
        let routes = self.routes_from(&action.node_key)?;
        let mut runner = ForwardRunner::new(
            action.request.clone(),
            action.activation_id.clone(),
            action.node_key.clone(),
            action.base_path.clone(),
            routes,
            HashMap::new(),
            None,
        );
        let mut error = None;
        for frame in frames {
            match frame {
                Ok(payload) => {
                    if let Err(failure) = runner.push_yield(&payload, |event| {
                        self.transport.send(event);
                        Ok(())
                    }) {
                        error = Some(failure.to_string());
                        break;
                    }
                }
                Err(failure) => {
                    error = Some(failure.to_string());
                    break;
                }
            }
        }
        let outcome = if error.is_some() {
            LeaseOutcome::Failed
        } else {
            LeaseOutcome::Success
        };
        let run = runner.finish(outcome, error, |event| {
            self.transport.send(event);
            Ok(())
        })?;
        if self
            .runtime
            .running_activations()
            .any(|running| running.activation_id == action.activation_id)
        {
            let released = self.runtime.complete_activation(
                &action.activation_id,
                if run.error.is_some() {
                    ActivationOutcome::Failed
                } else {
                    ActivationOutcome::Done
                },
                None,
                None,
            )?;
            self.collect_activations(&released);
        }
        self.completed.push(action);
        Ok(run)
    }
    pub fn run_ready(&mut self) -> Result<()> {
        while let Some(action) = self.actions.pop_front() {
            self.execute(action)?;
        }
        Ok(())
    }
    pub fn routes_from(&self, source_node: &str) -> Result<Vec<ForwardRoute>> {
        let mut grouped = BTreeMap::<(String, String, String), Vec<_>>::new();
        for edge in self
            .plan
            .edges_out_of
            .get(source_node)
            .into_iter()
            .flatten()
            .filter(|edge| edge.signal_kind == DATA_FORWARD)
        {
            let plan = self
                .plan
                .group_plan(&edge.target_port.node_key, &edge.target_port.group_id)?;
            for slot in plan.slots.iter().filter(|slot| {
                slot.source_node == source_node && slot.fields.contains(&edge.field_mapping)
            }) {
                grouped
                    .entry((
                        edge.target_port.node_key.clone(),
                        edge.target_port.group_id.clone(),
                        slot.slot_id.clone(),
                    ))
                    .or_default()
                    .push(edge);
            }
        }
        let mut routes = Vec::new();
        for ((target_node, group_id, slot_id), edges) in grouped {
            let mut identities: Vec<_> = edges.iter().map(|edge| edge.edge_id.as_str()).collect();
            identities.sort();
            let field_mapping = edges
                .iter()
                .map(|edge| {
                    (
                        edge.field_mapping.source_field.clone(),
                        edge.field_mapping.target_field.clone(),
                    )
                })
                .collect();
            routes.push(ForwardRoute {
                route_id: identities.join("|"),
                order_lane_id: format!("{source_node}->{target_node}#{group_id}/{slot_id}"),
                target_node,
                group_id,
                slot_id,
                field_mapping,
                broadcast_ordinal: 0u64.into(),
                lease_id: None,
                order_event_id: None,
                user_meta: Fields::new(),
                framework_meta: Fields::new(),
            });
        }
        Ok(routes)
    }
}
