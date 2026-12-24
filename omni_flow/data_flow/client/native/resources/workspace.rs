//! Explicitly prepared request workspace. Model steps receive the owned grant;
//! neither view creation nor local checkpoints allocate or contact the MM.
use super::*;
use crate::grant::{self,NativeGrant};

#[pyclass(name="NativeWorkspace")]
#[derive(Clone)]
pub struct NativeWorkspace {pub(super) inner:Arc<Workspace>}
pub(super) struct Workspace {
    pub(super) resources:NativeResources,
    anchor:std::sync::Weak<ResourceEntryCell>,
    pub(super) bundle:ExternalOutputs,
    peers:Vec<Value>,
    pub(super) grant:NativeGrant,
    pub(super) state:StateMutex<WorkspaceState>,
    pub(super) host:bool,
}
pub(super) struct WorkspaceState {
    pub closed:bool,
    pub retiring:bool,
    pub remote_released:bool,
    pub release:Option<Arc<super::forward_workspace::WorkspaceRelease>>,
    // This is the original allocation's transfer ledger, not a second lifetime
    // owner. Unknown DMA retains its exact source tensors and imported grant.
    pub transfers:Vec<crate::grant::PreparedGrantTransfer>,
    pub failure:Option<crate::sequence_cleanup::Failure>,
}
impl WorkspaceState {
    pub fn check(&self)->Result<()> {
        if self.failure.is_some() {return Err(DataFlowError::Quarantined("workspace has an unconfirmed transaction".into()));}
        if self.closed||self.retiring {return Err(invalid("workspace is retiring or retired"));}Ok(())
    }
}
/// Each entry is one original workspace allocation and its actual peer roster.
/// Numerical packing and model topology remain in Compute Flow.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WorkspaceLayout {
    pub(super) names:Vec<String>, pub(super) specs:Vec<TensorSpec>, pub(super) device:String, pub(super) participants:usize,
}
pub(super) struct WorkspacePreparation {resources:NativeResources,request:u64,pid:u32}
impl WorkspacePreparation {
    pub(super) fn check(&self,resources:&NativeResources,request:u64)->Result<()> {
        // Accepted preparation is allowed to finish after close seals new
        // admission; the live guard prevents close/release of this request.
        resources.client.owner()?;
        if self.pid!=std::process::id() || self.request!=request || !self.resources.same_owner(resources) {
            return Err(DataFlowError::Quarantined("workspace preparation owner mismatch".into()));
        }
        Ok(())
    }
}
impl Drop for WorkspacePreparation {
    fn drop(&mut self) {
        if self.pid!=std::process::id() {std::mem::forget(self.resources.clone());return;}
        let mut state=self.resources.state.lock();
        let count=state.workspace_preparations.get_mut(&self.request).expect("original workspace admission");
        *count-=1;
        if *count==0 {state.workspace_preparations.remove(&self.request);}
    }
}
impl NativeResources {
    pub(crate) async fn prepare_workspaces_owned(&self,request:u64,layouts:Vec<WorkspaceLayout>,
        serving:Option<omni_flow_data_flow_v2::global_param::transfers::ServingBorrow>)->Result<Vec<NativeWorkspace>> {
        if layouts.is_empty() || layouts.len()>256 {return Err(invalid("workspace batch must contain 1..256 allocations"));}
        // Reject malformed topology/extent before accepting the first allocation.
        // Authoritative pool and name validation remains in the original MM.
        for layout in &layouts {
            device(&layout.device)?;
            if layout.names.is_empty() || layout.names.len()!=layout.specs.len()
                || layout.participants==0 || layout.participants>256 {
                return Err(invalid("workspace batch layout/participants"));
            }
            for spec in &layout.specs {spec.byte_len()?;}
        }
        // ONE admission covers every allocation and all rollback awaits. It
        // cannot transiently disappear between arenas or reject this already
        // accepted batch after concurrent close seals subsequent admission.
        let admission=self.admit_workspace_preparation_owned(request)?;
        let mut owners=Vec::with_capacity(layouts.len());
        for layout in layouts {
            match self.prepare_workspace_admitted_owned(&admission,request,layout.names,layout.specs,layout.device,layout.participants,serving).await {
                Ok(owner)=>owners.push(owner),
                Err(failure)=>{
                    let results=omni_native_runtime::task::collect_bounded(
                        owners.into_iter().map(|owner|async move {owner.abort_unexposed_owned().await}),
                        std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap()).await;
                    let errors=results.into_iter().filter_map(Result::err).map(|error|error.to_string()).collect::<Vec<_>>();
                    if !errors.is_empty() {return Err(DataFlowError::Quarantined(format!("{failure}; workspace batch rollback: {}",errors.join("; "))));}
                    return Err(failure);
                }
            }
        }
        Ok(owners)
    }
    pub(crate) async fn prepare_workspace_owned(&self,request:u64,names:Vec<String>,specs:Vec<TensorSpec>,device_name:String,participants:usize,
        serving:Option<omni_flow_data_flow_v2::global_param::transfers::ServingBorrow>)->Result<NativeWorkspace> {
        let admission=self.admit_workspace_preparation_owned(request)?;
        self.prepare_workspace_admitted_owned(&admission,request,names,specs,device_name,participants,serving).await
    }
    fn admit_workspace_preparation_owned(&self,request:u64)->Result<WorkspacePreparation> {
        let mut state=self.state.lock();self.check()?;
        let count=state.workspace_preparations.get(&request).copied().unwrap_or(0)
            .checked_add(1).ok_or_else(||invalid("workspace preparation count overflow"))?;
        state.workspace_preparations.insert(request,count);
        Ok(WorkspacePreparation {resources:self.clone(),request,pid:std::process::id()})
    }
    async fn prepare_workspace_admitted_owned(&self,admission:&WorkspacePreparation,
        request:u64,names:Vec<String>,specs:Vec<TensorSpec>,device_name:String,participants:usize,
        serving:Option<omni_flow_data_flow_v2::global_param::transfers::ServingBorrow>)->Result<NativeWorkspace> {
        admission.check(self,request)?;
        let bundle=self.prepare_external_outputs_workspace_owned(admission,request,names,specs,&device_name,participants,serving).await?;
        let ordinal=device(&device_name)?;
        if ordinal.is_some() {
            let pool=self.pool_name(&device_name,false)?;
            let _=self.pool_mappings.mapping(&pool,ordinal).await;
        }
        let caps=(0..participants).map(|index|ProducerAttach {owner:bundle.owner,request:bundle.request,operation:bundle.operation,
            participant:RankComponent {rank:index as u32,component:0}}).collect::<Vec<_>>();
        let backend=match grant::attach_backend_with_client_async(&self.client,&caps[0],ordinal.unwrap_or(0),ordinal.is_none(),false).await {
            Ok(backend)=>backend,
            Err(failure)=> {
                // Original MM scope retains any uncertain import. Unexposed
                // declared siblings are cancelled by the same canonical job.
                if let Err(cleanup)=self.release_external_outputs_owned(bundle).await {
                    return Err(DataFlowError::Quarantined(format!("{failure}; workspace rollback failed: {cleanup}")));
                }
                return Err(failure);
            }
        };
        let grant=grant::from_backend_owned(self.client.clone(),self.completions.clone(),backend,ordinal.unwrap_or(0),ordinal.is_none(),false);
        if let Err(failure)=grant.prepare_checkpoints_owned() {
            // No tensor view has escaped yet. Complete the imported participant
            // using its real terminal event, then cancel the original job and
            // its never-imported siblings. Never abandon a known safe import.
            let drained=grant.retire_retained_owned(ordinal.is_none(),0).await;
            drop(grant);
            let released=self.release_external_outputs_owned(bundle).await;
            if let Err(cleanup)=drained {
                return Err(DataFlowError::Quarantined(format!("{failure}; workspace participant cleanup failed: {cleanup}; original scope release: {released:?}")));
            }
            if let Err(cleanup)=released {
                return Err(DataFlowError::Quarantined(format!("{failure}; workspace rollback failed: {cleanup}")));
            }
            return Err(failure);
        }
        // Reuse the canonical request/name cell as the ONLY resource root.
        // This keeps the exact original Workspace, including accepted transfer
        // payloads, after its numerical projection or observer is dropped.
        let cell={
            // Accepted completion may mount after shutdown closes new admission.
            // This is the exact already allocated operation, not a new request.
            self.client.owner()?;
            let mut state=self.state.lock();
            state.tmp.entry((request,bundle.names[0].clone())).or_insert_with(||Arc::new(ResourceEntryCell::new())).clone()
        };
        let owner=NativeWorkspace {inner:Arc::new(Workspace {resources:self.clone(),anchor:Arc::downgrade(&cell),bundle,
            peers:caps.into_iter().skip(1).map(|cap|serde_json::to_value(cap).unwrap()).collect(),grant,state:StateMutex::new(WorkspaceState {closed:false,retiring:false,remote_released:false,release:None,transfers:Vec::new(),failure:None}),host:ordinal.is_none()})};
        {
            let mut anchor=cell.workspace.lock();
            if anchor.is_some() {return Err(DataFlowError::Quarantined("workspace canonical anchor already occupied".into()));}
            *anchor=Some(owner.inner.clone());
        }
        Ok(owner)
    }
}
impl NativeWorkspace {
    fn detach_anchor_owned(&self) {
        let removed=self.inner.anchor.upgrade().and_then(|cell| {
            let mut anchor=cell.workspace.lock();
            if anchor.as_ref().is_some_and(|owner|Arc::ptr_eq(owner,&self.inner)){anchor.take()}else{None}
        });
        drop(removed); // Never destruct the resource owner while its cell is locked.
    }
    pub(super) async fn retire_from_resources_owned(&self,streams:&HashMap<u32,u64>)->Result<()> {
        self.inner.resources.client.owner()?;
        let release={let state=self.inner.state.lock_async().await;
            if state.closed {return Ok(());}
            if let Some(failure)=&state.failure {return Err(DataFlowError::Quarantined(failure.diagnostic_owned()));}
            state.release.clone()
        };
        if let Some(release)=release {
            return release.retire_owned(streams).await.map_err(|failure|DataFlowError::Quarantined(failure.diagnostic_owned()));
        }
        let ordinal=device(&self.inner.bundle.device)?;
        let stream=ordinal.map(|ordinal|streams.get(&ordinal).copied().ok_or_else(||invalid("workspace retirement lacks its original device stream"))).transpose()?;
        self.retire_owned(stream).await
    }
    pub(crate) async fn is_retired_owned(&self)->bool {self.inner.state.lock_async().await.closed}
    pub(crate) fn peer_capabilities_owned(&self)->&[Value] {&self.inner.peers}
    pub(crate) fn validate_retirement_stream(&self,stream:Option<u64>)->Result<()> {
        if self.inner.host!=stream.is_none() {
            return Err(invalid("workspace retirement stream/device mismatch"));
        }
        Ok(())
    }
    /// Preparation rollback only: no view or peer capability has escaped, so
    /// the default stream contains no parent numerical accesses to join.
    async fn abort_unexposed_owned(&self)->Result<()> {
        self.retire_owned((!self.inner.host).then_some(0)).await
    }
    pub(crate) async fn retire_owned(&self,stream:Option<u64>)->Result<()> {
        self.inner.resources.client.owner()?;
        let mut state=self.inner.state.lock_async().await;
        let result=self.retire_state_owned(&mut state,stream).await;
        let release=if state.closed {state.release.take()}else{None};
        drop(state);drop(release);result
    }
    pub(super) async fn retire_state_owned(&self,state:&mut WorkspaceState,stream:Option<u64>)->Result<()> {
        let owner=&self.inner;
        if state.closed {return Ok(());}
        if state.failure.is_some() {return Err(DataFlowError::Quarantined("workspace has an unconfirmed transaction".into()));}
        self.validate_retirement_stream(stream)?;
        state.retiring=true;
        owner.grant.retire_retained_owned(owner.host,stream.unwrap_or(0)).await?;
        owner.resources.release_external_outputs_owned(owner.bundle.clone()).await?;
        state.closed=true;
        self.detach_anchor_owned();
        Ok(())
    }
    pub(crate) async fn close_owned(&self)->Result<()> {
        self.inner.resources.client.owner()?;
        let owner=&self.inner;
        let mut state=owner.state.lock_async().await;
        if state.closed {return Ok(());}
        if state.failure.is_some() {return Err(DataFlowError::Quarantined("workspace has an unconfirmed transaction".into()));}
        state.retiring=true;
        owner.grant.complete_recorded_owned(owner.host).await?;
        owner.resources.release_external_outputs_owned(owner.bundle.clone()).await?;
        state.closed=true;
        self.detach_anchor_owned();
        Ok(())
    }
}
#[pymethods]
impl NativeWorkspace {
    #[getter] fn grant(&self)->PyResult<NativeGrant> {
        Ok(self.inner.grant.clone())
    }
    #[getter] fn peer_capabilities(&self)->String {serde_json::to_string(&self.inner.peers).unwrap()}
    #[getter] fn device(&self)->String {self.inner.bundle.device.clone()}
    #[getter] fn specs(&self)->String {serde_json::to_string(&self.inner.bundle.specs).unwrap()}
    /// Call only after all remote participants and parent tensor views drain.
    /// CUDA parent completion must be recorded on its actual submitting thread.
    fn close_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.close_owned().await},|(),py|Ok(py.None()),error,||Ok(()))
    }
    /// Join every independent workspace, including siblings of failed closes.
    /// Each original workspace retains its own lock and physical IO fence.
    #[staticmethod]
    fn retire_many_async(py:Python<'_>,workspaces:Vec<(NativeWorkspace,Option<u64>)>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {
                let results=omni_native_runtime::task::collect_bounded(
                    workspaces.into_iter().map(|(owner,stream)|async move {owner.retire_owned(stream).await}),
                    std::num::NonZeroUsize::new(crate::client::NATIVE_IO_CONCURRENCY).unwrap()).await;
                Ok::<_,DataFlowError>(results.into_iter().filter_map(|result|result.err()).collect::<Vec<_>>())
            },
            |errors,py|Ok(errors.into_iter().map(|e|error(e).into_value(py).into_any()).collect::<Vec<_>>().into_pyobject(py)?.into_any().unbind()),
            error,||Ok(()))
    }

}

impl NativeResources {
    pub(super) async fn retire_workspace_anchors_owned(&self,cells:&[EntryCell],streams:&HashMap<u32,u64>)->Result<()> {
        let mut owners=Vec::new();
        for cell in cells {if let Some(owner)=cell.workspace.lock().clone() {owners.push(NativeWorkspace{inner:owner});}}
        owners.sort_by_key(|owner|Arc::as_ptr(&owner.inner) as usize);
        owners.dedup_by(|a,b|Arc::ptr_eq(&a.inner,&b.inner));
        let mut failures=Vec::new();
        for owner in owners {if let Err(error)=owner.retire_from_resources_owned(streams).await {failures.push(error.to_string());}}
        if failures.is_empty(){Ok(())}else{Err(DataFlowError::Quarantined(format!("workspace resource cleanup unconfirmed: {}",failures.join("; "))))}
    }
}
