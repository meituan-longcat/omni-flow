//! Native consumer of the original compute-control Entry.
//!
//! A versioned service can export these operations from this exact Owner. It
//! must not pass Rust objects across cdylibs. A numerical SGLang Req is attached
//! only after ready; neither admission nor terminal invokes a Python callback.
use super::{accepted, Entry, Owner, Phase};
use crate::{
    client::Client,
    forward_handoff::WorkerFactory,
    request_plan::{Device, RequestPlan, WorkerBinding},
    retained_forward::{
        request_binding::ResolvedWorkspaceBinding, request_preparation::RequestPreparation,
        request_state::PreparedRequestState, request_workers::ComputeContext,
    },
    sequence_cleanup::Failure,
};
use omni_flow_data_flow_v2::types::{DataFlowError, Result as NativeResult};
use omni_native_runtime::io::receipt::Receipt;
use serde_json::{Map, Value};
use std::{collections::BTreeMap, sync::Arc};

pub(crate) type ReadyReceipt = Receipt<Result<Arc<PreparedRequestState>, Failure>>;
pub(crate) type TerminalReceipt = Receipt<Result<Arc<NativeTerminal>, Failure>>;

/// A reader operation has one revocation/drain owner. Participant projection
/// cannot split that ownership; release_native_readers addresses the operation.
pub(super) type HistoryReaderIdentity = (u64, u64, u64, u64);

fn history_reader_identities(plan: &RequestPlan) -> Vec<HistoryReaderIdentity> {
    plan.history.reader_capabilities().into_iter().map(|cap|
        (cap.owner.epoch, cap.owner.id, cap.request, cap.operation))
        .collect::<std::collections::BTreeSet<_>>().into_iter().collect()
}

fn history_reader_conflict<'a>(readers: &[HistoryReaderIdentity],
    mut entries: impl Iterator<Item = &'a Entry>) -> bool {
    if readers.is_empty() { return false; }
    entries.any(|entry| entry.native_history_readers.iter().any(|reader| readers.contains(reader)))
}

/// Transport identity scoped to the exact exported Owner. This is not an MM
/// request/capability lookup and cannot grant access to another service owner.
#[derive(Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OwnedRequestIdentity {
    pub(crate) rid: String,
    pub(crate) group: Option<(String, String)>,
}

/// Immutable topology and the actual numerical device's stream projection,
/// captured at startup. Async preparation never discovers thread-local streams.
pub(crate) struct OwnedLaunch {
    pub(crate) binding: WorkerBinding,
    streams: BTreeMap<u32, u64>,
    pub(crate) context: Option<ComputeContext>,
    pub(crate) factory: WorkerFactory,
}
impl OwnedLaunch {
    pub(crate) fn capture(
        client: &Client,
        binding: WorkerBinding,
        streams: Vec<(u32, u64)>,
        context: Option<ComputeContext>,
        resources: Option<&crate::resources::NativeResources>,
    ) -> NativeResult<Self> {
        if binding.page_size == 0 || binding.tp_size == 0 || binding.attn_tp_size == 0 {
            return Err(DataFlowError::Invalid(
                "positive request topology required".into(),
            ));
        }
        let mut actual = BTreeMap::new();
        for (ordinal, stream) in streams {
            if actual.insert(ordinal, stream).is_some() {
                return Err(DataFlowError::Invalid(
                    "duplicate actual device stream".into(),
                ));
            }
        }
        if let Some(context) = &context {
            if context.rank != binding.rank
                || context.page_size != binding.page_size
                || context.host && context.stream != 0
                || !context.host && actual.get(&context.ordinal) != Some(&context.stream)
            {
                return Err(DataFlowError::Invalid(
                    "compute context differs from request topology/stream".into(),
                ));
            }
        }
        Ok(Self {
            binding,
            streams: actual,
            context,
            factory: client.worker_factory_owned(resources)?,
        })
    }
    fn resolve(&self, plan: &RequestPlan) -> NativeResult<Vec<ResolvedWorkspaceBinding>> {
        if self.context.is_none()
            && (!plan.writers.is_empty() || !plan.activation_capabilities.is_empty())
        {
            return Err(DataFlowError::Invalid(
                "workers require an actual numerical compute context".into(),
            ));
        }
        plan.workspaces
            .iter()
            .map(|workspace| {
                let (ordinal, host, stream) = match workspace.device {
                    Device::Cpu => (0, true, 0),
                    Device::Accelerator(_, ordinal) => (
                        ordinal,
                        false,
                        *self.streams.get(&ordinal).ok_or_else(|| {
                            DataFlowError::Invalid("actual workspace stream missing".into())
                        })?,
                    ),
                };
                Ok(ResolvedWorkspaceBinding {
                    ordinal,
                    host,
                    stream,
                    read_only: workspace.read_only,
                })
            })
            .collect()
    }
}

/// This references the original Entry/receipt; dropping an observer does not
/// cancel accepted preparation. Original Registry/WorkerOwner anchors survive.
pub(crate) struct OwnedAdmission {
    owner: Arc<Owner>,
    pub(crate) id: u64,
    ready: ReadyReceipt,
    ready_observation: omni_native_runtime::bindings::async_loop::NativeObservation,
}
impl OwnedAdmission {
    pub(crate) async fn ready_owned(&self) -> Result<Arc<PreparedRequestState>, Failure> {
        let result = self
            .ready
            .observe(true)
            .await
            .map_err(|error| {
                DataFlowError::Quarantined(format!(
                    "request preparation receipt unconfirmed: {error}"
                ))
            })?
            .ok_or_else(|| {
                DataFlowError::Quarantined("request preparation receipt absent".into())
            })?;
        let unknown = {
            let state = self.owner.state.lock().unwrap();
            let entry = state
                .entries
                .get(&self.id)
                .ok_or_else(|| DataFlowError::Stale("original admission Entry retired".into()))?;
            entry.unknown.clone()
        };
        // Terminal may already have replaced Entry.observation. Consume only
        // the exact ready notification, never that later terminal observation.
        self.ready_observation.observed();
        if let Some(unknown) = unknown {
            return Err(DataFlowError::Quarantined(unknown).into());
        }
        result
    }
}

/// Primary request failure is separate from the physical terminal result. A
/// known failed request can drain successfully; an Unknown physical fence can
/// never authorize the original transport's final ACK or slot reuse.
pub(crate) struct NativeTerminal {
    pub(crate) primary: Vec<Failure>,
    pub(crate) cancelled: bool,
    pub(crate) publication_errors: Vec<String>,
    pub(crate) output_metadata: Value,
}


impl Entry {
    fn complete_terminal(&mut self, result: Result<(bool, Vec<String>, Value), Failure>)
        -> Result<Arc<NativeTerminal>, Failure>
    {
        let result = result.and_then(|(cancelled, publication_errors, mut output_metadata)| {
            if let Some(unknown) = &self.unknown {
                return Err(DataFlowError::Quarantined(unknown.clone()).into());
            }
            let cancelled = cancelled || self.aborted;
            if cancelled || !self.native_primary.is_empty() || !publication_errors.is_empty() {
                if let Some(metadata) = output_metadata.as_object_mut() {
                    metadata.remove("native_state_checkpoint");
                }
            }
            Ok(Arc::new(NativeTerminal {
                primary: self.native_primary.clone(), cancelled,
                publication_errors, output_metadata,
            }))
        });
        self.physical_ok = result.is_ok();
        self.phase = if result.is_ok() { Phase::Terminal } else { Phase::Unknown };
        if let Err(error) = &result {
            self.unknown = Some(error.diagnostic_owned());
        }
        result
    }
}

impl Owner {
    pub(crate) fn check_native(&self) -> NativeResult<()> {
        if self.pid != std::process::id() {
            return Err(DataFlowError::Quarantined(
                "compute owner inherited across fork".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn record_native_uncertainty(&self,id:u64,message:String) {
        self.unknown(id,message);
    }
    pub(crate) fn numerical_context_owned(&self)->NativeResult<(ComputeContext,bool)> {
        self.check_native()?;
        let launch=self.launch.get().ok_or_else(||DataFlowError::Invalid("native generation launch is unbound".into()))?;
        if launch.binding.tp_size!=1 || launch.binding.attn_tp_size!=1 || launch.binding.rank!=0 {
            return Err(DataFlowError::Invalid("local numerical adapter requires one actual worker/rank".into()));
        }
        Ok((launch.context.ok_or_else(||DataFlowError::Invalid("native numerical context is unbound".into()))?,launch.binding.kv_enabled))
    }
    /// Seal admission and await the exact original Entries. This observes
    /// running owned Futures; it never cancels/drops them or substitutes an ACK.
    pub(crate) async fn close_numerical_owned(&self)->NativeResult<()> {
        self.check_native()?;
        loop {
            let mut notified=std::pin::pin!(self.registry.changed.notified());notified.as_mut().enable();
            {
                let mut state=self.state.lock().unwrap();state.accepting=false;
                if let Some(unknown)=state.entries.values().find_map(|entry|entry.unknown.clone()) {
                    return Err(DataFlowError::Quarantined(unknown));
                }
                if state.entries.is_empty() {return Ok(());}
            }
            notified.await;
        }
    }
    /// Same terminal receipt observation used by the versioned generation ABI.
    pub(crate) async fn observe_terminal_owned(self:&Arc<Self>,id:u64,cancelled:bool)->Result<Arc<NativeTerminal>,Failure> {
        let observed=self.terminal_owned(id,cancelled)?.observe(true).await;
        let observation=self.state.lock().unwrap().entries.get(&id).and_then(|entry|entry.observation.clone());
        if let Some(observation)=observation {observation.observed();}
        self.registry.changed.notify_waiters();
        let result=observed.map_err(|error|DataFlowError::Quarantined(format!("native terminal receipt unconfirmed: {error}")))?
            .ok_or_else(||DataFlowError::Quarantined("native terminal receipt absent".into()))??;
        let mut state=self.state.lock().unwrap();
        let entry=state.entries.get_mut(&id).ok_or_else(||DataFlowError::Stale("terminal Entry retired before observation".into()))?;
        if let Some(unknown)=&entry.unknown {return Err(DataFlowError::Quarantined(unknown.clone()).into());}
        entry.terminal_observed=true;drop(state);
        self.registry.changed.notify_waiters();
        Ok(result)
    }
    pub(crate) fn local_session_client(&self)->Client {
        Client{retained_forwards:self.registry.clone(),inner:self.client.clone(),completions:self.completions.clone(),streams:std::sync::OnceLock::new()}
    }
    pub(crate) fn bind_launch_owned(&self, launch: OwnedLaunch) -> NativeResult<()> {
        self.check_native()?;
        let state = self.state.lock().unwrap();
        if !state.accepting || !state.entries.is_empty() {
            return Err(DataFlowError::Busy(
                "bind native generation before request admission".into(),
            ));
        }
        self.launch
            .set(Arc::new(launch))
            .map_err(|_| DataFlowError::Invalid("generation launch was already bound".into()))
    }

    pub(crate) fn admit_owned(self:&Arc<Self>,identity:OwnedRequestIdentity,
        metadata:Map<String,Value>)->Result<OwnedAdmission,Failure> {
        self.admit_channel_owned(identity,metadata,false)
    }
    pub(super) fn admit_scheduler_owned(self:&Arc<Self>,identity:OwnedRequestIdentity,
        metadata:Map<String,Value>)->Result<OwnedAdmission,Failure> {
        self.admit_channel_owned(identity,metadata,true)
    }
    fn admit_channel_owned(
        self: &Arc<Self>,
        identity: OwnedRequestIdentity,
        metadata: Map<String, Value>,
        scheduler:bool,
    ) -> Result<OwnedAdmission, Failure> {
        self.check_native()?;
        if identity.rid.is_empty()
            || identity
                .group
                .as_ref()
                .is_some_and(|(owner, call)| owner.is_empty() || call.is_empty())
        {
            return Err(DataFlowError::Invalid(
                "native admission requires exact transport identity".into(),
            )
            .into());
        }
        let launch =
            self.launch.get().cloned().ok_or_else(|| {
                DataFlowError::Invalid("native generation launch is unbound".into())
            })?;
        // Parsing is local and creates no resource work. Preserve malformed
        // input as this Entry's ordinary preparation failure below.
        let trace_rid=omni_flow_llm_engine::generate::GenerateTrace::output_diagnostics_enabled().then(||identity.rid.clone());
        if let Some(rid)=&trace_rid {omni_flow_llm_engine::generate::GenerateTrace::request_event("prepare.parse_begin",rid,None,None);}
        let mut plan = RequestPlan::parse_owned(metadata, &launch.binding).map(Arc::new);
        let trace_input_len=plan.as_ref().ok().map(|plan|plan.prefill_len);
        if let Some(rid)=&trace_rid {omni_flow_llm_engine::generate::GenerateTrace::request_event("prepare.parse_end",rid,None,trace_input_len);}
        let mut history_readers = plan.as_ref().map(|plan| history_reader_identities(plan))
            .unwrap_or_default();
        let (resolver, pending) = omni_native_runtime::promise::promise();
        let ready = ReadyReceipt::new(pending);
        // Reserve notification before committing the Entry. An observation
        // failure leaves no partially accepted request or Closing phase.
        let observation = self
            .progress
            .observe()
            .map_err(DataFlowError::Quarantined)?;
        let id = {
            let mut state = self.state.lock().unwrap();
            state.check_scheduler_channel(scheduler)?;
            if !state.accepting || state.entries.len() >= self.capacity {
                return Err(DataFlowError::Capacity("compute owner closed/full".into()).into());
            }
            if state
                .entries
                .values()
                .any(|entry| entry.rid == identity.rid)
            {
                return Err(
                    DataFlowError::Busy("duplicate active transport identity".into()).into(),
                );
            }
            // Same-owner admission is serialized by the ORIGINAL Entry lock.
            // A Preparing Entry need not have request_state yet. Reusing its
            // reader would let a rejected/new terminal revoke another live
            // request's IO. Reject before capture/import, retaining no reader
            // authority on the new failed Entry. This is not a global check
            // across distinct compute owners; exporters must supply a fresh
            // native reader operation for every consumer/worker.
            if history_reader_conflict(&history_readers, state.entries.values()) {
                plan = Err(DataFlowError::Busy(
                    "history reader operation already belongs to another live request; export an independent reader".into()));
                history_readers.clear();
            }
            let id = state.next;
            state.next = id.checked_add(1).ok_or_else(|| {
                DataFlowError::Capacity("compute observation identity exhausted".into())
            })?;
            state.entries.insert(
                id,
                Entry {
                    #[cfg(target_os = "linux")]
                    scheduler: None,
                    rid: identity.rid,
                    group: identity.group,
                    phase: Phase::Preparing,
                    unknown: None,
                    aborted: false,
                    physical_ok: false,
                    terminal_observed: false,
                    observation: Some(observation.clone()),
                    request_state: None,
                    native_history_readers: history_readers,
                    native_ready: Some(ready.clone()),
                    native_ready_observation: Some(observation.clone()),
                    native_terminal: None,
                    native_primary: Vec::new(),
                },
            );
            id
        };
        let preparation = (|| -> NativeResult<RequestPreparation> {
            // Parse once. Only this owned typed plan enters the actual resource
            // preparation; no Python resolver/tuple is captured or re-parsed.
            let plan = plan?;
            let bindings = launch.resolve(&plan)?;
            let preparation = RequestPreparation::capture_owned(
                &self.registry,
                &self.client,
                &self.completions,
                plan,
                bindings,
            )?;
            let request = preparation.state();
            self.state
                .lock()
                .unwrap()
                .entries
                .get_mut(&id)
                .expect("accepted native preparation Entry")
                .request_state = Some(request.clone());
            request.bind_generation_owner(self, id)?;
            request.bind_progress_owned(self.progress.clone())?;
            Ok(preparation.with_owners_owned(launch.factory.clone(), launch.context))
        })();
        let ready_observation = observation.clone();
        let original = self.clone();
        let guard = accepted(original.clone(), id, observation.clone());
        if let Some(rid)=&trace_rid {omni_flow_llm_engine::generate::GenerateTrace::request_event("prepare.submitted",rid,Some(id),trace_input_len);}
        let admitted = omni_native_runtime::task::Task::try_spawn_background(async move {
            if let Some(rid)=&trace_rid {omni_flow_llm_engine::generate::GenerateTrace::request_event("prepare.worker_begin",rid,Some(id),trace_input_len);}
            let (request, failures) = match preparation {
                Ok(preparation) => {
                    let result = preparation.run_owned().await;
                    (Some(result.state), result.errors)
                }
                Err(error) => (None, vec![error.into()]),
            };
            if let Some(rid)=&trace_rid {omni_flow_llm_engine::generate::GenerateTrace::request_event("prepare.worker_prepared",rid,Some(id),trace_input_len);}
            let failure = Failure::combine("native request preparation failed", failures, false)
                .err()
                .map(native_failure);
            let result = {
                let mut state = original.state.lock().unwrap();
                let entry = state
                    .entries
                    .get_mut(&id)
                    .expect("accepted native preparation retained");
                if let Some(failure) = &failure {
                    entry.native_primary.push(failure.clone());
                }
                if entry.phase == Phase::Preparing {
                    entry.phase = Phase::Active;
                }
                match failure {
                    Some(error) => Err(error),
                    None if entry.aborted => Err(DataFlowError::Cancelled.into()),
                    None => request.ok_or_else(|| {
                        Failure::from(DataFlowError::Quarantined(
                            "native preparation returned no original state".into(),
                        ))
                    }),
                }
            };
            // Retain completion before waking the original scheduler. A
            // single nonblocking observer must not consume the notification
            // while the Promise still reports Pending. signal can fail only
            // for an inherited PID; every consumer rejects that same boundary.
            if let Some(rid)=&trace_rid {omni_flow_llm_engine::generate::GenerateTrace::request_event("prepare.resolve_begin",rid,Some(id),trace_input_len);}
            resolver.resolve(result);
            if let Err(error) = observation.signal() {
                original.unknown(id, error);
            }
            guard.confirm();
            if let Some(rid)=&trace_rid {omni_flow_llm_engine::generate::GenerateTrace::request_event("prepare.resolve_end",rid,Some(id),trace_input_len);}
        });
        // The accepted guard records/signal Unknown on rejection or an unpolled
        // task drop. Dropping a ready observer does not drop this physical work.
        let _ = admitted;
        Ok(OwnedAdmission {
            owner: self.clone(),
            id,
            ready,
            ready_observation,
        })
    }

    pub(crate) fn terminal_owned(
        self: &Arc<Self>,
        id: u64,
        cancelled: bool,
    ) -> Result<TerminalReceipt, Failure> {
        self.check_native()?;
        {
            let mut state = self.state.lock().unwrap();
            let entry = state
                .entries
                .get_mut(&id)
                .ok_or_else(|| DataFlowError::Stale("terminal admission Entry retired".into()))?;
            entry.aborted |= cancelled;
            if let Some(receipt) = &entry.native_terminal {
                return Ok(receipt.clone());
            }
            if entry.native_ready.is_none() {
                return Err(
                    DataFlowError::Invalid("terminal requires native admission".into()).into(),
                );
            }
        }
        let observation = self
            .progress
            .observe()
            .map_err(DataFlowError::Quarantined)?;
        let (resolver, pending) = omni_native_runtime::promise::promise();
        let receipt = TerminalReceipt::new(pending);
        let (ready, request, previous) = {
            let mut state = self.state.lock().unwrap();
            let entry = state
                .entries
                .get_mut(&id)
                .ok_or_else(|| DataFlowError::Stale("terminal admission Entry retired".into()))?;
            if let Some(receipt) = &entry.native_terminal {
                return Ok(receipt.clone());
            }
            entry.aborted |= cancelled;
            entry.phase = Phase::Closing;
            entry.native_terminal = Some(receipt.clone());
            let previous = entry.observation.replace(observation.clone());
            (
                entry.native_ready.as_ref().unwrap().clone(),
                entry.request_state.clone(),
                previous,
            )
        };
        if let Some(previous) = previous {
            previous.observed();
        }
        if let Some(request) = request {
            request.close_compute_admission();
        }
        let original = self.clone();
        let guard = accepted(original.clone(), id, observation.clone());
        let admitted = omni_native_runtime::task::Task::try_spawn_background(async move {
            let result=async {
                // Wait for the whole accepted prepare, including import ->
                // claim -> install, before taking its terminal projection.
                let _prepared = ready.observe(true).await.map_err(|error|DataFlowError::Quarantined(format!("preparation before terminal unconfirmed: {error}")))?
                    .ok_or_else(||DataFlowError::Quarantined("preparation before terminal absent".into()))?;
                // One original owner-wide cohort budget. Inner per-request IO
                // remains bounded separately; worst-case fanout is 4 x 4, as
                // in the preceding collector, never 128 independently spawned
                // per-request inner budgets.
                let _permit=original.terminal_budget.acquire().await
                    .map_err(|_|DataFlowError::Quarantined("original terminal budget closed".into()))?;
                let (request,cancelled)={
                    let state=original.state.lock().unwrap();
                    let entry=state.entries.get(&id).expect("accepted native terminal retained");
                    (entry.request_state.clone(),entry.aborted)
                };
                let (resource_cancelled,publication_errors,output_metadata)=match request {
                    Some(request)=> {
                        let outcome=crate::retained_forward::request_preparation::finish_workspace_request_owned(
                            original.registry.clone(),original.client.clone(),request.clone(),cancelled).await?;
                        (outcome.cancelled,outcome.publication_errors,request.terminal_metadata_owned()?)
                    },
                    None=>(false,Vec::new(),Value::Object(Map::new())),
                };
                Ok::<_,Failure>((cancelled||resource_cancelled,publication_errors,output_metadata))
            }.await.map_err(native_failure);
            // Publish the final request outcome and terminal phase under the
            // SAME original Entry lock. A numerical failure/cancel accepted
            // while Closing must never fall between the error snapshot and
            // the phase transition. Existing Unknown remains authoritative.
            let result = {
                let mut state = original.state.lock().unwrap();
                let entry = state.entries.get_mut(&id)
                    .expect("accepted native terminal retained");
                entry.complete_terminal(result)
            };
            // Retain completion before waking the original scheduler. A
            // single nonblocking observer must not consume the notification
            // while the Promise still reports Pending. signal can fail only
            // for an inherited PID; every consumer rejects that same boundary.
            resolver.resolve(result);
            if let Err(error) = observation.signal() {
                original.unknown(id, error);
            }
            guard.confirm();
        });
        let _ = admitted;
        Ok(receipt)
    }

    /// Original transport/TP owner calls this only after observing this exact
    /// terminal result and completing its existing agreement. This is not IO.
    pub(crate) fn retire_owned(&self,id:u64)->NativeResult<()> {self.retire_channel_owned(id,false)}
    pub(super) fn retire_scheduler_owned(&self,id:u64)->NativeResult<()> {self.retire_channel_owned(id,true)}
    fn retire_channel_owned(&self, id: u64,scheduler:bool) -> NativeResult<()> {
        self.check_native()?;
        let removed = {
            let mut state = self.state.lock().unwrap();
            state.check_scheduler_channel(scheduler)?;
            let entry = state
                .entries
                .get(&id)
                .ok_or_else(|| DataFlowError::Stale("native Entry already retired".into()))?;
            if entry.native_terminal.is_none()
                || entry.phase != Phase::Terminal
                || !entry.physical_ok
                || !entry.terminal_observed
                || entry.unknown.is_some()
                || entry
                    .request_state
                    .as_ref()
                    .is_some_and(|state| !state.is_retired())
            {
                return Err(DataFlowError::Quarantined(
                    "native terminal has not physically completed".into(),
                ));
            }
            state.entries.remove(&id).unwrap()
        };
        if let Some(observation) = &removed.observation {
            observation.observed();
        }
        drop(removed); // Tensor/Req finalizers are outside original owner locks.
        self.registry.changed.notify_waiters();
                       // The startup-bound native service retains the original loop root
                       // until explicit close. Retire never reacquires Python for later admit.
        Ok(())
    }
}

/// An owned resource receipt never stores a Python exception. A contract
/// violation is fatal native quarantine; native/group diagnostics remain
/// available without formatting or acquiring the GIL for the foreign branch.
fn native_failure(failure: Failure) -> Failure {
    if let Err(policy) = failure.native_only() {
        DataFlowError::Quarantined(format!("{policy}; {}", failure.diagnostic_owned())).into()
    } else {
        failure
    }
}

impl Owner {
    pub(crate) fn admission_owned(self: &Arc<Self>, id: u64) -> NativeResult<OwnedAdmission> {
        self.check_native()?;
        let (ready, ready_observation) = {
            let state = self.state.lock().unwrap();
            let entry = state
                .entries
                .get(&id)
                .ok_or_else(|| DataFlowError::Stale("native admission Entry retired".into()))?;
            (
                entry.native_ready.clone().ok_or_else(|| {
                    DataFlowError::Invalid("Entry is not a native admission".into())
                })?,
                entry.native_ready_observation.clone().ok_or_else(|| {
                    DataFlowError::Quarantined("native ready notification missing".into())
                })?,
            )
        };
        Ok(OwnedAdmission {
            owner: self.clone(),
            id,
            ready,
            ready_observation,
        })
    }
}

pub(super) fn failure_wire(
    failure: &Failure,
) -> NativeResult<omni_flow_llm_engine::generation_protocol::Failure> {
    use omni_flow_llm_engine::generation_protocol::{ErrorKind as K, Failure as W};
    failure.native_only()?;
    match failure {
        Failure::Native(error) => {
            let kind = match error.as_ref() {
                DataFlowError::Invalid(_) => K::Invalid,
                DataFlowError::Exhausted(_) => K::Exhausted,
                DataFlowError::Capacity(_) => K::Capacity,
                DataFlowError::RemoteBusy(_) => K::RemoteBusy,
                DataFlowError::DeviceCapacity(_) => K::DeviceCapacity,
                DataFlowError::Busy(_) => K::Busy,
                DataFlowError::Stale(_) => K::Stale,
                DataFlowError::NotFound(_) => K::NotFound,
                DataFlowError::MissingReplica => K::MissingReplica,
                DataFlowError::Stopping => K::Stopping,
                DataFlowError::Cancelled => K::Cancelled,
                DataFlowError::Transfer(_) => K::Transfer,
                DataFlowError::OperationFailed(_) => K::OperationFailed,
                DataFlowError::Quarantined(_) => K::Quarantined,
                DataFlowError::Metadata(_) => K::Metadata,
                DataFlowError::Io(_) => K::Io,
                DataFlowError::Protocol(_) => K::Protocol,
            };
            Ok(W::Native {
                kind,
                message: error.to_string(),
            })
        }
        Failure::Group(context, failures) => Ok(W::Group {
            context: (*context).into(),
            failures: failures
                .iter()
                .map(failure_wire)
                .collect::<NativeResult<Vec<_>>>()?,
        }),
        Failure::Python(_) => Err(DataFlowError::Quarantined(
            "non-native generation failure rejected".into(),
        )),
    }
}
fn rejected_wire(failure: Failure) -> omni_flow_llm_engine::generation_protocol::Failure {
    failure_wire(&failure).unwrap_or_else(|error| {
        omni_flow_llm_engine::generation_protocol::Failure::Native {
            kind: omni_flow_llm_engine::generation_protocol::ErrorKind::Quarantined,
            message: error.to_string(),
        }
    })
}

struct GenerationService {
    owner: Arc<Owner>,
}
impl omni_native_runtime::service_abi::Service for GenerationService {
    // Deliberately not advertised NATIVE until all default numerical/transport
    // consumers and strict native provider effects are integrated and reviewed.
    fn call(&self, bytes: Vec<u8>) -> omni_native_runtime::service_abi::ServiceFuture {
        let owner = self.owner.clone();
        Box::pin(async move {
            use omni_flow_llm_engine::generation_protocol::{
                Command, Envelope, Response, PROTOCOL,
            };
            let result = async {
                let request: Envelope = serde_json::from_slice(&bytes)?;
                if request.protocol != PROTOCOL {
                    return Err(Failure::from(DataFlowError::Invalid(
                        "generation protocol version mismatch".into(),
                    )));
                }
                let response = match request.body {
                    Command::Describe {} => Response::Capabilities {
                        protocol: PROTOCOL.into(),
                        owned_admission: true,
                        ready_is_observation: true,
                        physical_terminal: true,
                        explicit_retirement: true,
                    },
                    Command::Admit { identity, metadata } => {
                        let admission = owner.admit_owned(
                            OwnedRequestIdentity {
                                rid: identity.rid,
                                group: identity.group,
                            },
                            metadata,
                        )?;
                        // Admit never waits ready. Loss of this response is a
                        // Submitted/Unknown transport outcome, not rejection.
                        Response::Admitted { id: admission.id }
                    }
                    Command::Ready { id } => match owner.admission_owned(id)?.ready_owned().await {
                        Ok(_) => Response::Ready { id },
                        Err(failure) => {
                            if let Err(error) = failure.native_only() {
                                owner.unknown(id, error.to_string());
                            }
                            Response::PreparationFailed {
                                id,
                                failure: rejected_wire(failure),
                            }
                        }
                    },
                    Command::Terminal { id, cancelled } => {
                        let receipt = owner.terminal_owned(id, cancelled)?;
                        let observed = receipt.observe(true).await;
                        // Consume delivery on both success and failure. This is
                        // never permission to release uncertain resources, and
                        // prevents an observed Unknown from busy-waking wait.
                        let observation = owner
                            .state
                            .lock()
                            .unwrap()
                            .entries
                            .get(&id)
                            .and_then(|entry| entry.observation.clone());
                        if let Some(observation) = observation {
                            observation.observed();
                        }
                        match observed {
                            Ok(Some(Ok(result))) => {
                                let primary = result
                                    .primary
                                    .iter()
                                    .map(failure_wire)
                                    .collect::<NativeResult<Vec<_>>>()?;
                                let cancelled = {
                                    let mut state = owner.state.lock().unwrap();
                                    let entry = state.entries.get_mut(&id).ok_or_else(|| {
                                        DataFlowError::Stale(
                                            "terminal Entry retired before observation".into(),
                                        )
                                    })?;
                                    if let Some(unknown) = &entry.unknown {
                                        return Err(Failure::from(DataFlowError::Quarantined(
                                            unknown.clone(),
                                        )));
                                    }
                                    entry.terminal_observed = true;
                                    entry.aborted || result.cancelled
                                };
                                let mut output_metadata = result.output_metadata.clone();
                                if cancelled {
                                    if let Some(metadata) = output_metadata.as_object_mut() {
                                        metadata.remove("native_state_checkpoint");
                                    }
                                }
                                Response::Terminal {
                                    id,
                                    primary,
                                    cancelled,
                                    publication_errors: result.publication_errors.clone(),
                                    output_metadata,
                                }
                            }
                            Ok(Some(Err(failure))) => Response::TerminalUnconfirmed {
                                id,
                                failure: rejected_wire(failure),
                            },
                            Ok(None) => Response::TerminalUnconfirmed {
                                id,
                                failure: rejected_wire(
                                    DataFlowError::Quarantined(
                                        "native terminal receipt absent".into(),
                                    )
                                    .into(),
                                ),
                            },
                            Err(error) => Response::TerminalUnconfirmed {
                                id,
                                failure: rejected_wire(
                                    DataFlowError::Quarantined(format!(
                                        "native terminal receipt unconfirmed: {error}"
                                    ))
                                    .into(),
                                ),
                            },
                        }
                    }
                    Command::Retire { id } => {
                        owner.retire_owned(id)?;
                        Response::Retired { id }
                    }
                };
                Ok::<_, Failure>(response)
            }
            .await;
            let response = result.unwrap_or_else(|failure| Response::Rejected {
                failure: rejected_wire(failure),
            });
            serde_json::to_vec(&response).expect("typed native generation response")
        })
    }
}

pub(crate) fn export(owner: Arc<Owner>) -> omni_native_runtime::service_abi::ExportedService {
    omni_native_runtime::service_abi::ExportedService::new(Arc::new(GenerationService { owner }))
}

#[cfg(test)]
mod terminal_transition_tests {
    use super::*;

    fn closing() -> Entry {
        Entry {#[cfg(target_os="linux")] scheduler:None,
            rid:"terminal-test".into(),group:None,phase:Phase::Closing,
            unknown:None,aborted:false,physical_ok:false,terminal_observed:false,
            observation:None,request_state:None,native_history_readers:vec![],native_ready:None,
            native_ready_observation:None,native_terminal:None,native_primary:vec![]}
    }

    #[test]
    fn reader_reservation_excludes_preparing_entry_before_request_state_exists() {
        let mut original = closing();
        original.phase = Phase::Preparing;
        original.native_history_readers = vec![(1, 2, 3, 4)];
        assert!(original.request_state.is_none());
        assert!(!history_reader_conflict(&[], [&original].into_iter()
            .inspect(|_| panic!("an empty reader declaration must not scan Entries"))));
        assert!(history_reader_conflict(&[(1, 2, 3, 4)], [&original].into_iter()));
        // The same original snapshot/request may export an independent
        // operation. Content equality is not revocation ownership equality.
        assert!(!history_reader_conflict(&[(1, 2, 3, 5)], [&original].into_iter()));
        original.phase = Phase::Terminal;
        assert!(history_reader_conflict(&[(1, 2, 3, 4)], [&original].into_iter()));
        // Only removal of the original Entry ends its reservation.
        assert!(!history_reader_conflict(&[(1, 2, 3, 4)], std::iter::empty()));
    }

    #[test]
    fn terminal_transition_includes_errors_and_cancel_accepted_during_drain() {
        let mut entry=closing();
        // These arrive after resource draining started but before the single
        // final Entry transition. They are request outcomes, not IO fences.
        entry.native_primary.push(DataFlowError::Invalid("late compute failure".into()).into());
        entry.aborted=true;
        let outcome=entry.complete_terminal(Ok((false,Vec::new(),serde_json::json!({
            "native_state_checkpoint":{"end":4096},"other":"preserved"
        })))).unwrap();
        assert!(outcome.cancelled);
        assert_eq!(outcome.primary.len(),1);
        assert!(outcome.primary[0].diagnostic_owned().contains("late compute failure"));
        assert!(outcome.output_metadata.get("native_state_checkpoint").is_none());
        assert_eq!(outcome.output_metadata["other"],"preserved");
        assert!(entry.phase==Phase::Terminal);
        assert!(entry.physical_ok);
        assert!(!entry.terminal_observed); // Agreement/observation still required.
    }

    #[test]
    fn late_primary_without_cancel_cannot_emit_a_successful_checkpoint() {
        let mut entry=closing();
        entry.native_primary.push(DataFlowError::Invalid("late numerical output failure".into()).into());
        let outcome=entry.complete_terminal(Ok((false,Vec::new(),serde_json::json!({
            "native_state_checkpoint":{"end":64,"row":0},"other":"preserved"
        })))).unwrap();
        assert!(!outcome.cancelled);
        assert_eq!(outcome.primary.len(),1);
        assert!(outcome.output_metadata.get("native_state_checkpoint").is_none());
        assert_eq!(outcome.output_metadata["other"],"preserved");
        assert!(entry.physical_ok); // Physical drain remains independent.
        assert!(!entry.terminal_observed); // No implicit ACK.
    }

    #[test]
    fn completed_resource_drain_cannot_overwrite_an_unknown_original_owner() {
        let mut entry=closing();
        entry.phase=Phase::Unknown;
        entry.unknown=Some("lost physical completion".into());
        let result=entry.complete_terminal(Ok((false,Vec::new(),serde_json::json!({}))));
        assert!(result.is_err());
        assert!(entry.phase==Phase::Unknown);
        assert!(!entry.physical_ok);
        assert!(!entry.terminal_observed);
        assert!(entry.unknown.as_ref().unwrap().contains("lost physical completion"));
    }

    #[test]
    fn settled_publication_errors_strip_checkpoint_without_quarantining_entry() {
        let mut entry=closing();
        let outcome=entry.complete_terminal(Ok((
            false,
            vec!["native publication failed: metadata validation/availability failure: provider heartbeat is not confirmed".into()],
            serde_json::json!({"native_state_checkpoint":{"end":64,"row":0},"other":"preserved"}),
        ))).unwrap();
        assert!(!outcome.cancelled);
        assert_eq!(outcome.publication_errors.len(),1);
        assert!(outcome.publication_errors[0].contains("provider heartbeat is not confirmed"));
        assert!(outcome.output_metadata.get("native_state_checkpoint").is_none());
        assert_eq!(outcome.output_metadata["other"],"preserved");
        assert!(entry.phase==Phase::Terminal);
        assert!(entry.physical_ok);
        assert!(entry.unknown.is_none());
    }
}
