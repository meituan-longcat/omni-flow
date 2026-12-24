//! Registration rendezvous for one domain workspace. Allocation, producer
//! fences and reclamation stay in the original global-param scheduler.
use super::*;
use crate::lifecycle::RequestScope;
use crate::sdk::{RpcClient,RpcLimits,kv_sequence::{KvLease,ComponentIntent}};
use crate::service::models::{ModelManifest,NativeKvConfig,NativeKvComponent,NativeResourceGroup,ResourceGroupKind};
use crate::global_param::{allocation_plan::PageAllocationIntent,request_refs::RankComponent};
use std::{collections::{BTreeMap,BTreeSet},future::{Future,poll_fn},task::Poll};

type Member=Vec<String>;
type Domain=Vec<Member>;
type WorkspaceKey=(Domain,String);
#[derive(Default)]
pub(super) struct Workspaces {entries:Mutex<HashMap<WorkspaceKey,Arc<Workspace>>>}
impl Workspaces {
    pub(super) fn authorizes_allocation(&self,owner:crate::lifecycle::OwnerToken,request:u64,pools:&[String])->bool {
        self.entries.lock().values().any(|entry| {
            let state=entry.state.lock();
            state.allocation==Some((owner,request)) && state.result.is_none()
                && pools.len()==entry.members.iter().map(Vec::len).sum::<usize>()
                && entry.members.iter().flatten().all(|pool|pools.contains(pool))
        })
    }
}
struct Claim {scope:Arc<RequestScope>,counts:BTreeMap<String,usize>}
struct State {allocation:Option<(crate::lifecycle::OwnerToken,u64)>,started:bool,claims:BTreeMap<Member,Claim>,departed:BTreeSet<Member>,drained:bool,result:Option<std::result::Result<Value,crate::protocol::Response>>}
struct Workspace {members:Domain,state:Mutex<State>,changed:omni_native_runtime::io::Notify}
fn member(manifest:&ModelManifest)->Member {
    let mut pools=manifest.components.iter().map(|component|component.pool.clone()).collect::<Vec<_>>();
    pools.sort();pools
}
fn invalid(reason:&str)->DataFlowError {DataFlowError::Invalid(format!("model workspace {reason}"))}
impl ServiceRuntime {
    pub(super) async fn release_model_workspace(&self,owner:crate::lifecycle::OwnerToken,request:u64,
        mut pools:Vec<String>,wait_ms:u64,workspace_id:Option<&str>)->Result<Value> {
        if pools.is_empty() || pools.len()>crate::types::MAX_MODEL_COMPONENTS || wait_ms>1000 {
            return Err(invalid("release coverage or observation bound"));
        }
        pools.sort();
        if pools.windows(2).any(|pair|pair[0]==pair[1]) {return Err(invalid("duplicate release pool"));}
        let entries=self.workspaces.entries.lock().iter().filter(|((domain,id),entry)|
            domain.contains(&pools) && workspace_id.is_none_or(|wanted|wanted==id.as_str())
                && entry.state.lock().claims.get(&pools).is_some_and(|claim|
                    claim.scope.owner()==owner && claim.scope.request()==request))
            .map(|(_,entry)|entry.clone()).collect::<Vec<_>>();
        if entries.len()!=1 {return Err(invalid("workspace release has no unique registration"));}
        let entry=entries.into_iter().next().unwrap();
        {
            let mut state=entry.state.lock();
            let claim=state.claims.get(&pools).ok_or_else(||invalid("workspace release member"))?;
            if claim.scope.owner()!=owner || claim.scope.request()!=request {return Err(invalid("workspace release scope"));}
            state.departed.insert(pools);
            // An individual rank must not wait for another rank to enter its
            // close call. The last closer joins the original physical drain.
            if state.departed.len()!=entry.members.len() {return Ok(json!({"released":true}));}
        }
        if wait_ms!=0 {
            let observed=entry.clone();
            omni_native_runtime::io::observe(async move {
                loop {
                    let notified=observed.changed.notified();let mut notified=std::pin::pin!(notified);
                    notified.as_mut().enable();
                    if observed.state.lock().drained {break;}
                    notified.await;
                }
            },Some(Duration::from_millis(wait_ms))).await?;
        }
        let drained=entry.state.lock().drained;
        Ok(json!({"released":drained}))
    }
    pub(super) async fn model_workspace(&self,owner:crate::lifecycle::OwnerToken,request:u64,
        counts:BTreeMap<String,usize>,wait_ms:u64,cohort:Option<Vec<super::super::models::WorkspaceRegistration>>)->Result<Value> {
        if counts.is_empty() || counts.len()>crate::types::MAX_MODEL_COMPONENTS
            || counts.values().any(|count|*count==0 || *count>256) || wait_ms>1000 {
            return Err(invalid("counts or observation bound"));
        }
        let scope=self.transfers.request_scopes(&[(owner,request)])?.remove(0);
        let pools=counts.keys().cloned().collect::<Vec<_>>();
        let mut members=self.registry.workspace_domain(&scope,&pools)?;
        members.sort();
        let cohort=cohort.map(super::super::models::canonical_workspace_cohort).transpose()?;
        let identity=if let Some(rows)=&cohort {
            // Each MM validates its own physical members. Remote epochs are
            // part of cohort identity but cannot claim local backing here.
            let local=rows.iter().filter(|row|row.owner.epoch==self.epoch)
                .map(|row|row.pools.clone()).collect::<Vec<_>>();
            if local!=members || !rows.iter().any(|row|row.owner==owner && row.request==request && row.pools==pools) {
                return Err(invalid("cohort differs from original registration coverage"));
            }
            blake3::hash(&serde_json::to_vec(rows)?).to_hex().to_string()
        } else {String::new()};
        let key=(members.clone(),identity.clone());
        let entry={
            let mut entries=self.workspaces.entries.lock();
            if let Some(entry)=entries.get(&key) {entry.clone()} else {
                if entries.len()>=4096 {return Err(invalid("registration bound"));}
                let entry=Arc::new(Workspace {members,state:Mutex::new(State {allocation:None,started:false,claims:BTreeMap::new(),departed:BTreeSet::new(),drained:false,result:None}),
                    changed:omni_native_runtime::io::Notify::new()});
                entries.insert(key.clone(),entry.clone());entry
            }
        };
        let start={
            let mut state=entry.state.lock();
            if let Some(previous)=state.claims.get(&pools) {
                if !Arc::ptr_eq(&previous.scope,&scope) {return Err(DataFlowError::Busy("workspace member already belongs to another registration scope".into()));}
                if previous.counts!=counts {return Err(invalid("counts are immutable"));}
            } else {
                if state.result.is_some() {return Err(invalid("registration has already settled"));}
                state.claims.insert(pools.clone(),Claim {scope,counts});
            }
            // Start belongs to the first accepted claim, not the caller that
            // happened to insert the registry entry before acquiring this lock.
            let start=!state.started;state.started=true;start
        };
        entry.changed.notify_waiters();
        if start {
            let workspaces=self.workspaces.clone();let socket=self.config.socket.clone();
            let transfers=self.transfers.clone();let timeout=Duration::from_millis(self.config.model_registration_timeout_ms);
            let worker=entry.clone();let registry=self.registry.clone();
            if let Err(error)=omni_native_runtime::io::submit(async move {
                run(workspaces,key,worker,socket,transfers,registry,timeout).await;
            }) {
                entry.settle(Err(std::io::Error::new(error.kind(),error.to_string()).into()));
                return Err(error.into());
            }
        }
        if wait_ms!=0 {
            let observed=entry.clone();
            omni_native_runtime::io::observe(async move {
                let notified=observed.changed.notified();let mut notified=std::pin::pin!(notified);
                notified.as_mut().enable();
                if observed.state.lock().result.is_none() {notified.await;}
            },Some(Duration::from_millis(wait_ms))).await?;
        }
        let state=entry.state.lock();
        match &state.result {
            None=>Ok(json!({"ready":false})),
            Some(Err(crate::protocol::Response::Error {kind,message}))=>Err(DataFlowError::from_wire(kind,message.clone())),
            Some(Err(_))=>Err(invalid("terminal result envelope")),
            Some(Ok(receipt))=>{
                let mut receipt=receipt.clone();
                receipt["workspace_id"]=identity.into();
                for field in ["components","capabilities"] {
                    let rows=receipt[field].as_array_mut().ok_or_else(||invalid("receipt schema"))?;
                    rows.retain(|row|row["pool"].as_str().is_some_and(|pool|pools.iter().any(|local|local==pool)));
                }
                Ok(receipt)
            }
        }
    }
}
impl Workspace {
    async fn joined(&self,transfers:&PhysicalTransfers,registry:&super::super::registry::Registry)->Result<(NativeKvConfig,Vec<ComponentIntent>,Vec<Arc<RequestScope>>)> {
        loop {
            let notified=self.changed.notified();tokio::pin!(notified);notified.as_mut().enable();
            let scopes={
                let state=self.state.lock();
                for claim in state.claims.values() {claim.scope.check()?;}
                if state.claims.len()==self.members.len() {
                    let (pools,claim)=state.claims.first_key_value().unwrap();
                    let mut members=registry.workspace_members(&claim.scope,pools)?;
                    members.sort_by_key(member);
                    return self.plan(&state,&members);
                }
                state.claims.values().map(|claim|claim.scope.clone()).collect::<Vec<_>>()
            };
            let mut ended=Box::pin(transfers.wait_scope_ended(&scopes));
            let outcome=poll_fn(|cx| {
                if let Poll::Ready(result)=ended.as_mut().poll(cx) {return Poll::Ready(result.map(|_|false));}
                if notified.as_mut().poll(cx).is_ready() {return Poll::Ready(Ok(true));}
                Poll::Pending
            }).await?;
            if !outcome {return Err(DataFlowError::Cancelled);}
        }
    }
    fn plan(&self,state:&State,members:&[ModelManifest])->Result<(NativeKvConfig,Vec<ComponentIntent>,Vec<Arc<RequestScope>>)> {
        let mut components=Vec::new();let mut demands=Vec::new();let mut groups=BTreeMap::<String,Vec<u64>>::new();
        let mut group_counts=BTreeMap::new();
        for manifest in members {
            let claim=&state.claims[&member(manifest)];
            for (index,component) in manifest.components.iter().enumerate() {
                let group=match &component.resource_group {
                    group if group.same_slots=>format!("semantic:{}",group.group_id),
                    _=>format!("physical:{}",component.slot_group.as_deref().ok_or_else(||invalid("missing slot group"))?),
                };
                let count=claim.counts[&component.pool];
                let tensor=&component.layout.tensor;
                let prefix=usize::try_from(tensor.dummy_prefix_rows/tensor.page_size)
                    .map_err(|_|invalid("dummy prefix exceeds addressable slots"))?;
                let available=component.slots.checked_sub(prefix).ok_or_else(||invalid("dummy prefix exceeds capacity"))?;
                if count>=available {return Err(invalid("requires remaining request capacity"));}
                if group_counts.insert(group.clone(),count).is_some_and(|previous|previous!=count) {
                    return Err(invalid("counts differ within a logical slot group"));
                }
                let branch=components.len();groups.entry(group).or_default().push(branch as u64);
                // Workspace padding reserves per-pool local physical slots
                // independently of token page striping, so keep page_stripe: None.
                components.push(NativeKvComponent {component:component.component.clone(),pool:component.pool.clone(),
                    rank:RankComponent {rank:manifest.rank,component:index as u32},resource:Some(manifest.resource.name.clone()),
                    page_stripe:None});
                demands.push(ComponentIntent {component_index:branch,intent:PageAllocationIntent {
                    read_page_ids:vec![],cow_source_page_id:None,private_pages:count,cow_valid_bytes:None}});
            }
        }
        let groups=groups.into_iter().map(|(group_id,components)|NativeResourceGroup {group_id,components,
            kind:ResourceGroupKind::WorkspaceSlots}).collect::<Vec<_>>();
        let config=NativeKvConfig {content_lookahead:0,
            resource:members[0].resource.name.clone(),component:String::new(),pool:None,rank:None,components,
            independent_groups:true,resource_groups:groups};
        Ok((config,demands,state.claims.values().map(|claim|claim.scope.clone()).collect()))
    }
    fn settle(&self,result:Result<Value>) {
        self.state.lock().result=Some(result.map_err(|error|crate::protocol::Response::error(&error)));self.changed.notify_waiters();
    }
}
async fn run(workspaces:Arc<Workspaces>,key:WorkspaceKey,entry:Arc<Workspace>,socket:std::path::PathBuf,
    transfers:Arc<PhysicalTransfers>,registry:Arc<super::super::registry::Registry>,timeout:Duration) {
    let mut client=None;let mut request=None;let mut lease=None;
    let initialized=omni_native_runtime::io::timeout(timeout,async {
        let (config,demands,scopes)=entry.joined(&transfers,&registry).await?;
        let connection=Arc::new(RpcClient::connect_async(&socket,RpcLimits::default()).await?);
        let id=connection.next_request_id()?;
        // Establish the original retirement ledger before any cancellable RPC.
        // Even a timeout before allocation admission must have a real release
        // record to join after closing the native owner.
        transfers.request_scopes(&[(connection.owner()?,id)])?;
        client=Some(connection.clone());request=Some(id);
        entry.state.lock().allocation=Some((connection.owner()?,id));
        let root=KvLease::prepare_persistent_components_async(connection.clone(),id,config.clone(),demands.clone()).await?;
        lease=Some(root.clone());
        let operation=connection.next_operation_id(id)?;let owner=connection.owner()?;
        let ranks=config.components.iter().zip(&demands).enumerate().map(|(index,(component,demand))|
            json!({"participant":component.rank,"branch":index,"indices":(0..demand.intent.private_pages).collect::<Vec<_>>()})).collect::<Vec<_>>();
        connection.call_async(json!({"method":"transfer","request":{"operation":"submit_native_producer","owner":owner,
            "request":id,"producer_operation":operation,"allocation_operation":root.operation,"ranks":ranks,"pages":[],"request_staging":true}})).await?;
        connection.call_async(json!({"method":"transfer","request":{"operation":"seal_native_producer","owner":owner,
            "request":id,"producer_operation":operation,"pages":[],"indices":[]}})).await?;
        for scope in &scopes {scope.check()?;}
        let pools=config.components.iter().map(|component|component.pool.clone()).collect::<Vec<_>>();
        let capabilities=config.components.iter().map(|component|json!({"owner":owner,"request":id,
            "operation":operation,"participant":component.rank,"pool":component.pool})).collect::<Vec<_>>();
        let receipt=json!({"ready":true,"owner":owner,"request":id,"operation":operation,
            "components":root.local_component_bindings(&pools)?,"capabilities":capabilities});
        Ok::<_,DataFlowError>((receipt,scopes,operation))
    }).await;
    match initialized {
        Ok(Ok((receipt,scopes,operation)))=>{
            entry.settle(Ok(receipt));
            let connection=client.as_ref().unwrap();let id=request.unwrap();
            let mut completion=Box::pin(crate::sdk::wait_operation_async(connection,connection.owner().unwrap(),id,operation));
            let mut ended=Box::pin(transfers.wait_scope_ended(&scopes));
            let outcome=poll_fn(|cx| {
                if let Poll::Ready(result)=completion.as_mut().poll(cx) {return Poll::Ready(result.map(|_|()));}
                if let Poll::Ready(result)=ended.as_mut().poll(cx) {return Poll::Ready(result.and(Err(DataFlowError::Cancelled)));}
                Poll::Pending
            }).await;
            entry.settle(Err(outcome.err().unwrap_or_else(||DataFlowError::Stale("workspace is closed".into()))));
        },
        Ok(Err(error))=>entry.settle(Err(error)),
        Err(_)=>entry.settle(Err(std::io::Error::new(std::io::ErrorKind::TimedOut,"model workspace registration deadline expired").into())),
    }
    // Cancel/timeout ends admission, never the physical producer obligation.
    // The original owner retains every accepted grant until its real drain.
    if let (Some(connection),Some(id))=(client,request) {
        let owner=match connection.owner() {Ok(owner)=>owner,Err(_)=>return};
        // Owner socket EOF is asynchronous. Submit release on the original
        // scheduler first so observation cannot race an as-yet-live owner.
        let release=transfers.release_request(owner,id);
        connection.close();
        if release.is_err() || transfers.wait_request_released(owner,id).await.is_err() {return;}
    }
    drop(lease);
    entry.state.lock().drained=true;entry.changed.notify_waiters();
    // A terminal registration result is sticky for every live claimant.
    // Otherwise the next observation could silently restart a failed startup
    // or allocate again behind a receipt that was already handed to a rank.
    loop {
        let live=entry.state.lock().claims.values().filter(|claim|
            claim.scope.check().is_ok() && !claim.scope.released())
            .map(|claim|claim.scope.clone()).collect::<Vec<_>>();
        if live.is_empty() {break;}
        if transfers.wait_scope_ended(&live).await.is_err() {return;}
    }
    let mut entries=workspaces.entries.lock();
    if entries.get(&key).is_some_and(|current|Arc::ptr_eq(current,&entry)) {entries.remove(&key);}
}
