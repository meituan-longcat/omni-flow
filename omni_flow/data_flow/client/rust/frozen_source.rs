//! Frozen private KV export stays in the original request's operation ledger.
use super::{RpcClient,sequence::NativeKvComponent};
use crate::{lifecycle::OwnerToken,types::{DataFlowError,Result}};
use serde_json::{Value,json};
use std::sync::Arc;

/// Bounded routing identity, not a source capability or completion proof.
/// The MM subsequently authenticates the full selector against its original
/// operation. Projection deliberately excludes layout/rank/page claims so
/// changing those claims cannot manufacture another instance of the same job.
pub fn source_job_identity_wire(wire:&str)->Result<String> {
    if wire.len()>32*1024*1024 {return Err(DataFlowError::Invalid("source identity wire bound".into()));}
    let selector:Value=serde_json::from_str(wire)?;
    let owner:OwnerToken=serde_json::from_value(selector["owner"].clone())?;
    let request=selector["request"].as_u64().filter(|value|*value>0);
    let operation=selector["operation"].as_u64().filter(|value|*value>0);
    if !selector["owner"].as_object().is_some_and(|owner|owner.len()==2)
        || request.is_none() || operation.is_none() {
        return Err(DataFlowError::Invalid("frozen source job identity is absent".into()));
    }
    let ranges=selector["ranges"].as_array().filter(|rows|!rows.is_empty() && rows.len()<=256)
        .ok_or_else(||DataFlowError::Invalid("frozen source provider coverage bound".into()))?;
    let mut provider=None;
    for row in ranges {
        let location=&row["allocation"]["location"];
        let endpoint=location["endpoint"].as_str().filter(|value|!value.is_empty() && value.len()<=256)
            .ok_or_else(||DataFlowError::Invalid("frozen source provider identity is absent".into()))?;
        let epoch=location["epoch"].as_u64().filter(|value|*value>0)
            .ok_or_else(||DataFlowError::Invalid("frozen source provider identity is absent".into()))?;
        let current=(endpoint,epoch);
        if provider.is_some_and(|previous|previous!=current) {
            return Err(DataFlowError::Invalid("frozen source job spans different provider epochs".into()));
        }
        provider=Some(current);
    }
    Ok(serde_json::to_string(&(provider.unwrap(),owner,request.unwrap(),operation.unwrap()))?)
}

/// Routing declarations only; original MM capabilities still authorize each
/// source and landing. Empty consumers remain members of the actual collective.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceCoverage {
    pub participant:u32,pub expected:Vec<String>,pub selected:Vec<String>,
}
impl SourceCoverage {
    pub fn validate_collective(fragments:&[Self],participants:&[u32])->Result<()> {
        use std::collections::BTreeSet;
        let members=participants.iter().copied().collect::<BTreeSet<_>>();
        if participants.is_empty() || participants.len()>crate::types::MAX_MODEL_COMPONENTS
            || members.len()!=participants.len() || fragments.len()!=participants.len()
            || fragments.iter().map(|fragment|fragment.participant).ne(participants.iter().copied()) {
            return Err(DataFlowError::Invalid("source consumers differ from actual collective coverage/order".into()));
        }
        let expected=&fragments[0].expected;
        let jobs=expected.iter().collect::<BTreeSet<_>>();
        if expected.is_empty() || expected.len()>65536 || jobs.len()!=expected.len()
            || expected.iter().any(|key|key.is_empty()) {
            return Err(DataFlowError::Invalid("source job identity set is invalid".into()));
        }
        let mut selected=BTreeSet::new();
        for fragment in fragments {
            if fragment.expected!=*expected || fragment.selected.len()>expected.len() {
                return Err(DataFlowError::Invalid("source consumers disagree on complete job set".into()));
            }
            for key in &fragment.selected {
                if !jobs.contains(key) || !selected.insert(key) {
                    return Err(DataFlowError::Invalid("source jobs require exactly one consumer: foreign or repeated consumer".into()));
                }
            }
        }
        if selected!=jobs {return Err(DataFlowError::Invalid("source jobs require exactly one consumer: missing consumer".into()));}
        Ok(())
    }
}

fn submitted_selector(value:Value,owner:OwnerToken,request:u64,operation:u64)->Result<crate::service::remote::FrozenRemoteSelector> {
    let source:crate::service::remote::FrozenRemoteSelector=serde_json::from_value(value)?;
    if source.owner!=owner || source.request!=request || source.operation!=operation
        || source.ranges.is_empty() || source.ranges.len()>256
        || source.components.as_ref().is_none_or(|components|components.len()!=source.ranges.len()) {
        return Err(DataFlowError::Invalid("frozen source submission differs from original operation".into()));
    }
    Ok(source)
}

pub struct FrozenSource {
    client:Arc<RpcClient>,owner:OwnerToken,request:u64,operations:Vec<u64>,
    pub sources:Vec<crate::service::remote::FrozenRemoteSelector>,
    completed:omni_native_runtime::io::StateMutex<std::collections::BTreeMap<u64,Value>>,
}
impl FrozenSource {
    /// Observe the full retained source set, not a limited-width queue of
    /// terminal waits. Physical IO admission remains bounded by the MM.
    /// All handles must belong to one logical transfer: failure revokes every
    /// represented original request, then joins its own physical IO fence.
    pub async fn drain_all_async(sources:&[Arc<Self>])->Result<Vec<Value>> {
        Self::observe_all_async(sources,false,false).await
    }
    pub async fn result_all_async(sources:&[Arc<Self>])->Result<Vec<Value>> {
        Self::observe_all_async(sources,true,false).await
    }
    /// Revoke every represented original request before joining any source.
    /// Failed cancellation ACKs do not suppress other signals or observations.
    pub async fn cancel_and_drain_all_async(sources:&[Arc<Self>])->Result<Vec<Value>> {
        Self::observe_all_async(sources,false,true).await
    }
    async fn observe_all_async(sources:&[Arc<Self>],require_success:bool,cancel_first:bool)->Result<Vec<Value>> {
        let limit=std::num::NonZeroUsize::new(sources.len().max(1)).unwrap();
        let cancel_started=std::sync::atomic::AtomicBool::new(false);
        let cancel_started=&cancel_started;
        let cancellation=if cancel_first {Self::cancel_group_async(sources,cancel_started).await} else {Ok(())};
        let results=omni_native_runtime::task::collect_bounded(sources.iter().cloned().map(|source|async move {
            let drained=source.drain_group_async(Some((sources,cancel_started))).await;
            let abort=!drained.as_ref().is_ok_and(|value|source.result_from_drained(value).is_ok());
            let mut result=if require_success {drained.and_then(|value|source.result_from_drained(&value))} else {drained};
            // A terminal failure in one MM must revoke the other original
            // source requests too. Signalling every source is concurrent and
            // independent of its observation mutex; those observers remain
            // alive until their own physical fences complete. This flag only
            // suppresses duplicate signals within this invocation, and is not
            // a cached cancellation or retirement proof.
            if abort {
                if let Err(error)=Self::cancel_group_async(sources,cancel_started).await {
                    if result.as_ref().err().is_none_or(|previous|Self::failure_priority(&error)>Self::failure_priority(previous)) {
                        result=Err(error);
                    }
                }
            }
            result
        }),limit).await;
        // All observers have completed before selecting an error. Unknown
        // drain must dominate terminal failure/cancellation; otherwise a first
        // cancelled source could hide an unfenced later source from the caller.
        let mut failure=cancellation.err();let mut values=Vec::with_capacity(results.len());
        for result in results {match result {
            Ok(value)=>values.push(value),
            Err(error)=>if failure.as_ref().is_none_or(|previous|Self::failure_priority(&error)>Self::failure_priority(previous)) {failure=Some(error);},
        }}
        match failure {Some(error)=>Err(error),None=>Ok(values)}
    }
    fn failure_priority(error:&DataFlowError)->u8 {match error {
        DataFlowError::Quarantined(_)=>3,
        DataFlowError::Cancelled=>0,
        DataFlowError::OperationFailed(_)=>1,
        _=>2,
    }}
    async fn cancel_async(&self)->Result<()> {
        self.client.call_async(json!({"method":"transfer","request":{"operation":"cancel_request",
            "owner":self.owner,"request":self.request}})).await?;
        Ok(())
    }
    async fn cancel_group_async(sources:&[Arc<Self>],started:&std::sync::atomic::AtomicBool)->Result<()> {
        if started.swap(true,std::sync::atomic::Ordering::AcqRel) {return Ok(());}
        let cancelled=omni_native_runtime::task::collect_bounded(sources.iter().cloned().map(|source|async move {source.cancel_async().await}),
            std::num::NonZeroUsize::new(sources.len().max(1)).unwrap()).await;
        let mut failure=None;
        for result in cancelled {if let Err(error)=result {
            if failure.as_ref().is_none_or(|previous|Self::failure_priority(&error)>Self::failure_priority(previous)) {
                failure=Some(error);
            }
        }}
        match failure {Some(error)=>Err(error),None=>Ok(())}
    }
    /// Observe every actual read, retaining unknown work in its original ledger.
    pub async fn drain_async(&self)->Result<Value> {
        self.drain_group_async(None).await
    }
    async fn drain_group_async(&self,group:Option<(&[Arc<Self>],&std::sync::atomic::AtomicBool)>)->Result<Value> {
        let mut completed=self.completed.lock_async().await;
        let mut cancel_sent=false;
        loop {
            let pending=self.operations.iter().copied().filter(|op|!completed.contains_key(op)).collect::<Vec<_>>();
            if pending.is_empty() {break;}
            // Each observation is bounded by the native observation timeout.
            // Do not wait for a terminal result in a limited-width future pool:
            // a failed later source must be observable while earlier IO is live.
            let batches=pending.chunks(256).map(<[u64]>::to_vec).collect::<Vec<_>>();
            let observations=omni_native_runtime::task::collect_bounded(batches.into_iter().map(|operations|async move {
                let response=self.client.call_async(json!({"method":"observe_operations",
                    "owner":self.owner,"request":self.request,"operations":operations,
                    "wait_ms":100,"native_completion":false})).await;
                (operations,response)
            }),std::num::NonZeroUsize::new(16).unwrap()).await;
            let mut failure=None;let mut terminal=Vec::new();
            let mut abort=completed.values().any(|value|value["state"]!="native_read" || value["cancel_requested"]==true);
            for (operations,response) in observations {
                match response {
                    Err(error)=>{abort=true;if failure.is_none(){failure=Some(error);}},
                    Ok(mut response)=>for operation in &operations {
                        let result=match super::operations::operation_status(&mut response,*operation) {
                            Ok(std::task::Poll::Pending)=>continue,
                            Ok(std::task::Poll::Ready(value))=>{
                                if value["state"]!="native_read" || !value["cancel_requested"].is_boolean() {
                                    Err(DataFlowError::Invalid("frozen source terminal state or cancellation receipt".into()))
                                } else {abort|=value["cancel_requested"]==true;Ok(value)}
                            },
                            Err(DataFlowError::OperationFailed(error))=>{abort=true;Ok(json!({"state":"failed","quarantined":false,"error":error}))},
                            Err(DataFlowError::Cancelled)=>{abort=true;Ok(json!({"state":"cancelled"}))},
                            Err(error)=>Err(error),
                        };
                        match result {Ok(value)=>terminal.push((*operation,value)),Err(error)=>{abort=true;if failure.is_none(){failure=Some(error);}}}
                    },
                }
            }
            if abort && !cancel_sent {
                // Revoke the whole retained group on the first observation of
                // failure, before joining this source's remaining physical IO.
                let cancellation=match group {
                    Some((sources,started))=>Self::cancel_group_async(sources,started).await,
                    None=>self.cancel_async().await,
                };
                if let Err(error)=cancellation {
                    // Neither a failed signal nor unknown IO proves drain.
                    return Err(match failure {
                        Some(previous) if Self::failure_priority(&previous)>Self::failure_priority(&error)=>previous,
                        _=>error,
                    });
                }
                cancel_sent=true;
            }
            let mut successful=Vec::new();
            for (operation,value) in terminal {
                if value["state"]=="native_read" {successful.push((operation,value));}
                else {completed.insert(operation,value);}
            }
            for batch in successful.chunks(256) {
                self.client.call_async(json!({"method":"transfer","request":{"operation":"retire_native_operations",
                    "owner":self.owner,"request":self.request,"operations":batch.iter().map(|(operation,_)|*operation).collect::<Vec<_>>()}})).await?;
                completed.extend(batch.iter().cloned());
            }
            // Quarantine and observation failures retain the original pending
            // operations for re-observation; never cache a physical completion.
            if let Some(error)=failure {return Err(error);}
        }
        Ok(json!({"state":"drained","receipts":self.operations.iter().map(|operation|
            json!({"operation":operation,"result":completed[operation]})).collect::<Vec<_>>()}))
    }
    pub async fn result_async(&self)->Result<Value> {
        let drained=self.drain_async().await?;
        self.result_from_drained(&drained)
    }
    fn result_from_drained(&self,drained:&Value)->Result<Value> {
        let receipts=drained["receipts"].as_array().ok_or_else(||DataFlowError::Invalid("source drain receipts".into()))?;
        if let Some(failed)=receipts.iter().map(|receipt|&receipt["result"]).find(|value|value["state"]=="failed") {
            return Err(DataFlowError::OperationFailed(failed.to_string()));
        }
        if receipts.iter().map(|receipt|&receipt["result"]).any(|value|value["cancel_requested"]==true || value["state"]=="cancelled") {return Err(DataFlowError::Cancelled);}
        Ok(json!({"state":"native_read","cancel_requested":false,"operations":self.operations}))
    }
}

/// Failure of source preparation, with completion evidence from the original
/// producer and every accepted export. Error codes alone never prove drain.
#[derive(Debug)]
pub struct PreparationFailure {
    pub error:DataFlowError,
    physical_drained:bool,
}
impl PreparationFailure {
    pub fn physical_drained(&self)->bool {self.physical_drained}
    fn drained(error:DataFlowError)->Self {Self {error,physical_drained:true}}
}
impl From<DataFlowError> for PreparationFailure {
    fn from(error:DataFlowError)->Self {Self {error,physical_drained:false}}
}

// RPC failures remain unknown; only the correlated original terminal status
// can create a drained failure before any source exports have been accepted.
fn preparation_observation(reply:Result<Value>,producer:u64)->std::result::Result<std::task::Poll<Value>,PreparationFailure> {
    let mut reply=reply?;
    super::operations::operation_status(&mut reply,producer).map_err(|error|match error {
        DataFlowError::Cancelled|DataFlowError::OperationFailed(_)=>PreparationFailure::drained(error),
        error=>error.into(),
    })
}

pub(crate) async fn prepare(client:Arc<RpcClient>,owner:OwnerToken,request:u64,producer:u64,
    next_operation:impl Fn()->Result<u64>+Send+Sync,components:&[NativeKvComponent],resource:&str,allowed:&[usize],
    serving_request:u64,epoch:u64,allow_device:bool)->std::result::Result<Arc<FrozenSource>,PreparationFailure> {
    match client.call_async(json!({"method":"transfer","request":{"operation":"seal_native_ranges_for_transfer",
        "owner":owner,"request":request,"producer_operation":producer}})).await {
        Ok(_)=>(),
        // Cancellation may beat the seal. This response is only a signal;
        // join the original child below before acknowledging any receipt.
        Err(DataFlowError::Cancelled)=>(),
        Err(failure)=>return Err(failure.into()),
    }
    let frozen=loop {
        let reply=client.observe_operations_projection_async(owner,request,&[producer],false).await;
        if let std::task::Poll::Ready(value)=preparation_observation(reply,producer)? {break value;}
    };
    if frozen["state"]!="native_ranges_frozen" {return Err(DataFlowError::Invalid("producer is not a frozen private range receipt".into()).into());}
    match frozen["cancel_requested"].as_bool() {Some(false)=>(),Some(true)=> {
        client.call_async(json!({"method":"transfer","request":{"operation":"retire_native_operations",
            "owner":owner,"request":request,"operations":[producer]}})).await?;
        return Err(PreparationFailure::drained(DataFlowError::Cancelled));
    },
        None=>return Err(DataFlowError::Invalid("frozen producer cancellation receipt absent".into()).into())};
    let rows=frozen["ranges"].as_array().ok_or_else(||DataFlowError::Invalid("frozen producer rows absent".into()))?;
    let mut sources=Vec::new();let mut operations=Vec::new();
    let mut submission_uncertain=false;
    let submitted:Result<()>=async {
    for selections in project_batches(rows,components,resource,allowed)? {
        let operation=next_operation()?;
        client.admit_owned_serving_operation_async(owner,request,operation,serving_request,epoch).await?;
        let result=client.call_async(json!({"method":"transfer","request":{"operation":"submit_frozen_remote_source_v1",
            "owner":owner,"request":request,"operation_id":operation,"producer_operation":producer,
            "selections":selections,"allow_device":allow_device}})).await;
        let descriptor=match result {Ok(value)=>value,Err(failure)=> {
            if let Err(cleanup)=client.abort_owned_unsubmitted_serving_operation_async(owner,request,operation,serving_request,epoch).await {
                submission_uncertain=true;
                return Err(DataFlowError::Busy(format!("{failure}; frozen source admission remains uncertain: {cleanup}")));
            }
            return Err(failure);
        }};
        // Record the accepted operation before parsing its response. A malformed
        // reply still owns a live source and must enter cancel/drain cleanup.
        operations.push(operation);
        sources.push(submitted_selector(descriptor,owner,request,operation)?);
    }
    // Every submitted source job holds the capability before retiring the
    // frozen receipt. Partial failures leave all submitted jobs on this request.
    // Bootstrap must be available even when staging is held by earlier
    // sources. Authenticated serve waits for readiness in the original job;
    // the receiver's native materializer handles pre-export RemoteBusy.
    client.call_async(json!({"method":"transfer","request":{"operation":"retire_native_operations",
        "owner":owner,"request":request,"operations":[producer]}})).await?;
    Ok(())
    }.await;
    if let Err(failure)=submitted {
        // A partially created export has no Python handle yet. Its submitted
        // jobs must nevertheless be cancelled and physically retired through
        // the original ledger. Never drop them as an ordinary prepare error.
        let partial=Arc::new(FrozenSource {client:client.clone(),owner,request,operations,
            sources,
            completed:omni_native_runtime::io::StateMutex::new(std::collections::BTreeMap::new())});
        if let Err(cleanup)=FrozenSource::cancel_and_drain_all_async(&[partial]).await {
            return Err(DataFlowError::Quarantined(format!("{failure}; partial frozen source drain unconfirmed: {cleanup}")).into());
        }
        // The frozen producer was completed before submission began; its read
        // children have now retired. An uncertain retirement stays fail-closed.
        if let Err(cleanup)=client.call_async(json!({"method":"transfer","request":{"operation":"retire_native_operations",
            "owner":owner,"request":request,"operations":[producer]}})).await {
            return Err(DataFlowError::Quarantined(format!("{failure}; frozen producer retirement unconfirmed: {cleanup}")).into());
        }
        return Err(if submission_uncertain {failure.into()} else {PreparationFailure::drained(failure)});
    }
    Ok(Arc::new(FrozenSource {client,owner,request,operations,sources,
        completed:omni_native_runtime::io::StateMutex::new(std::collections::BTreeMap::new())}))

}
/// Each export is consumed exactly once. Keep one original registered
/// component (and its physical participant) per source job so a receiving
/// worker never has to partially consume a job shared with another worker.
fn project_batches(rows:&[Value],components:&[NativeKvComponent],resource:&str,allowed:&[usize])->Result<Vec<Vec<Value>>> {
    let selections=project(rows,components,resource,allowed)?;
    let mut groups=std::collections::BTreeMap::<usize,Vec<Value>>::new();
    for (row,selection) in rows.iter().zip(selections) {
        let branch=row["branch"].as_u64().and_then(|value|usize::try_from(value).ok())
            .ok_or_else(||DataFlowError::Invalid("frozen source original branch absent".into()))?;
        groups.entry(branch).or_default().push(selection);
    }
    Ok(groups.into_values().flat_map(|rows|rows.chunks(256).map(<[Value]>::to_vec).collect::<Vec<_>>()).collect())
}
fn project(rows:&[Value],components:&[NativeKvComponent],resource:&str,allowed:&[usize])->Result<Vec<Value>> {
    if rows.is_empty() || rows.len()>65536 {return Err(DataFlowError::Invalid("frozen source rows bound".into()));}
    rows.iter().enumerate().map(|(index,row)| {
        let branch=row["branch"].as_u64().and_then(|v|usize::try_from(v).ok())
            .ok_or_else(||DataFlowError::Invalid("frozen source original branch absent".into()))?;
        let component=components.get(branch).filter(|_|allowed.contains(&branch))
            .ok_or_else(||DataFlowError::Invalid("frozen source branch outside original producer".into()))?;
        if row["participant"]!=serde_json::to_value(component.rank)? {
            return Err(DataFlowError::Invalid("frozen source participant differs from original component".into()));
        }
        Ok(json!({"index":index,"binding":{"resource":component.resource.as_deref().unwrap_or(resource),"component":component.component}}))
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preparation_failure_preserves_original_observation_provenance() {
        use std::{io::{BufRead,BufReader,Read,Write},os::unix::net::UnixListener,thread,time::Duration};
        use crate::service::protocol::{owner_socket,observation_socket};
        for (reply,drained) in [
            (json!({"status":"error","kind":"cancelled","message":"injected observation failure"}),false),
            (json!({"status":"error","kind":"operation_failed","message":"injected observation failure"}),false),
            (json!({"status":"ok","data":{"operations":[{"operation":7,"status":{"state":"cancelled"}}]}}),true),
            (json!({"status":"ok","data":{"operations":[{"operation":7,"status":{"state":"failed","quarantined":false}}]}}),true),
            (json!({"status":"ok","data":{"operations":[{"operation":7,"status":{"state":"failed","quarantined":true}}]}}),false),
            (json!({"status":"ok","data":{"operations":[{"operation":8,"status":{"state":"cancelled"}}]}}),false),
        ] {
            let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");
            let owner=UnixListener::bind(owner_socket(&socket)).unwrap();
            let data=UnixListener::bind(&socket).unwrap();
            let observation=UnixListener::bind(observation_socket(&socket)).unwrap();
            let owner_thread=thread::spawn(move|| {
                let (mut stream,_)=owner.accept().unwrap();
                stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                writeln!(stream,"{}",json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm","wire_revision":crate::protocol::SERVICE_WIRE_REVISION}})).unwrap();
                let _=stream.read(&mut [0]);
            });
            let data_thread=thread::spawn(move|| {
                let (mut stream,_)=data.accept().unwrap();
                stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                let mut line=String::new();BufReader::new(stream.try_clone().unwrap()).read_line(&mut line).unwrap();
                let request:Value=serde_json::from_str(&line).unwrap();
                assert_eq!(request["request"]["operation"],"seal_native_ranges_for_transfer");
                writeln!(stream,"{}",json!({"status":"ok","data":{}})).unwrap();
            });
            let expected_kind=reply["kind"].as_str().map(str::to_owned);
            let observation_thread=thread::spawn(move|| {
                let mut peer=crate::sdk::observation_test_peer::Peer::accept(observation);
                let request=peer.request_optional().expect("original producer observation");
                assert_eq!(request["operations"],json!([7]));
                peer.reply(reply);
            });
            let client=Arc::new(RpcClient::connect(&socket,super::super::RpcLimits::default()).unwrap());
            let failure=omni_native_runtime::task::block_on(omni_native_runtime::io::submit(async move {
                omni_native_runtime::io::timeout(Duration::from_secs(3),prepare(client,OwnerToken {epoch:1,id:1},1,7,
                    ||panic!("failed preparation cannot allocate export IDs"),&[],"kv",&[],2,1,false)).await.unwrap().err().expect("injected failure")
            }).unwrap()).unwrap();
            assert_eq!(failure.physical_drained(),drained,"{failure:?}");
            match expected_kind.as_deref() {
                Some("cancelled")=>assert!(matches!(failure.error,DataFlowError::Cancelled)),
                Some("operation_failed")=>assert!(matches!(failure.error,DataFlowError::OperationFailed(_))),
                _=>{},
            }
            data_thread.join().unwrap();observation_thread.join().unwrap();owner_thread.join().unwrap();
        }
    }
    #[test]
    fn source_submission_requires_original_operation_and_registered_coverage() {
        let owner=OwnerToken {epoch:1,id:2};
        let location=json!({"endpoint":"127.0.0.1:9000","epoch":1,"pool":"pool","storage":{"medium":"host","numa":null,"pinned":false}});
        let source=json!({"owner":owner,"request":3,"operation":4,"ranges":[{
            "participant":{"rank":0,"component":0},"branch":0,"index":0,"canonical_position":0,"immutable_identity":null,
            "replica":{"layout":"layout","location":location},
            "allocation":{"location":location,"slot":0,"generation":1,"bytes":8}}],
            "components":[{"resource":"resource","component":"kv","parameter":"p","revision":"r","schema":"s",
                "layout":{"version":2,"sub_axes":[["k"]],"slice_axes":[["v"]],
                    "tensor":{"page_size":8,"mid_shape":[],"post_shape":[],"dtype":"u8","dummy_prefix_rows":0,"sliding_window":null},"codec":{"kind":"l1_block"}}}]});
        assert_eq!(submitted_selector(source.clone(),owner,3,4).unwrap().ranges.len(),1);
        for field in ["request","operation"] {
            let mut wrong=source.clone();wrong[field]=json!(999);
            assert!(submitted_selector(wrong,owner,3,4).is_err());
        }
        let mut wrong=source.clone();wrong["components"]=json!([]);
        assert!(submitted_selector(wrong,owner,3,4).is_err());
        let mut wrong=source.clone();wrong["owner"]["epoch"]=json!(2);
        assert!(submitted_selector(wrong,owner,3,4).is_err());
        assert!(submitted_selector(json!({"selector":source,"operations":[4]}),owner,3,4).is_err(),"no old wrapper compatibility");
    }
    #[test]
    fn source_identity_includes_provider_but_not_mutable_row_claims() {
        let mut selector=json!({"owner":{"epoch":1,"id":2},"request":3,"operation":4,
            "ranges":[{"allocation":{"location":{"endpoint":"127.0.0.1:9000","epoch":5}}}]});
        let identity=source_job_identity_wire(&selector.to_string()).unwrap();
        selector["ranges"][0]["participant"]=json!({"rank":7,"component":8});
        assert_eq!(source_job_identity_wire(&selector.to_string()).unwrap(),identity);
        selector["ranges"][0]["allocation"]["location"]["endpoint"]=json!("127.0.0.1:9001");
        assert_ne!(source_job_identity_wire(&selector.to_string()).unwrap(),identity);
        selector["ranges"][0]["allocation"]["location"]["endpoint"]=json!("127.0.0.1:9000");
        selector["ranges"][0]["allocation"]["location"]["epoch"]=json!(6);
        assert_ne!(source_job_identity_wire(&selector.to_string()).unwrap(),identity);
        let mut other=selector["ranges"][0].clone();
        other["allocation"]["location"]["epoch"]=json!(7);
        selector["ranges"].as_array_mut().unwrap().push(other);
        assert!(source_job_identity_wire(&selector.to_string()).is_err());
        selector["ranges"].as_array_mut().unwrap().pop();
        selector["operation"]=json!(true);
        assert!(source_job_identity_wire(&selector.to_string()).is_err());
    }
    #[test]
    fn coverage_requires_empty_consumers_and_exactly_one_source_owner() {
        let declaration=|rank,selected:Vec<&str>|SourceCoverage {participant:rank,
            expected:vec!["a".into(),"b".into()],selected:selected.into_iter().map(str::to_owned).collect()};
        let complete=vec![declaration(7,vec!["a","b"]),declaration(3,vec![])];
        assert!(SourceCoverage::validate_collective(&complete,&[7,3]).is_ok());
        assert!(SourceCoverage::validate_collective(&complete[..1],&[7,3]).is_err());
        assert!(SourceCoverage::validate_collective(&complete,&[3,7]).is_err());
        assert!(SourceCoverage::validate_collective(&complete,&[7,3,9]).is_err());
        for other in [vec!["a"],vec!["foreign"]] {
            assert!(SourceCoverage::validate_collective(&[declaration(7,vec!["a","b"]),declaration(3,other)],&[7,3]).is_err());
        }
        assert!(SourceCoverage::validate_collective(&[declaration(7,vec!["a"]),declaration(3,vec![])],&[7,3]).is_err());
    }
    #[test]
    fn later_source_failure_cancels_before_waiting_for_earlier_sources() { source_failure_drain(false,false,false,false,17); }
    #[test]
    fn quarantined_source_never_caches_a_physical_drain_receipt() { source_failure_drain(true,false,false,false,17); }
    #[test]
    fn failed_source_revokes_other_original_requests_before_group_drain() { source_failure_drain(false,true,false,false,17); }
    #[test]
    fn partial_prepare_cancels_all_original_requests_before_observing_drain() { source_failure_drain(false,true,true,false,17); }
    #[test]
    fn lost_cancel_ack_still_observes_all_original_source_fences() { source_failure_drain(false,true,true,true,17); }
    #[test]
    fn failed_later_observation_batch_cancels_live_earlier_batches() {
        for total in [513,4097] {source_failure_drain(false,false,false,false,total);}
    }
    fn source_failure_drain(quarantined:bool,group:bool,cancel_first:bool,lose_cancel_ack:bool,total:u64) {
        use std::{io::{BufRead,BufReader,Write},os::unix::net::UnixListener,
            sync::atomic::{AtomicBool,AtomicUsize,Ordering},thread,time::Duration};
        use crate::service::protocol::{owner_socket,control_socket,observation_socket};
        let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");
        let owner_listener=UnixListener::bind(owner_socket(&socket)).unwrap();
        let control=UnixListener::bind(control_socket(&socket)).unwrap();
        let observation=UnixListener::bind(observation_socket(&socket)).unwrap();
        let cancelled=Arc::new(AtomicBool::new(false));let stop=Arc::new(AtomicBool::new(false));
        let cancelled_requests=Arc::new(parking_lot::Mutex::new(std::collections::BTreeSet::new()));
        let cancels=Arc::new(AtomicUsize::new(0));let after_cancel=Arc::new(AtomicUsize::new(0));
        let owner_thread=thread::spawn(move|| {
            use std::io::Read;
            let (mut stream,_)=owner_listener.accept().unwrap();
            writeln!(stream,"{}",json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm","wire_revision":crate::protocol::SERVICE_WIRE_REVISION}})).unwrap();
            let _=stream.read(&mut [0]);
        });
        let serve=|listener:UnixListener| {
            let cancelled=cancelled.clone();let stop=stop.clone();let cancels=cancels.clone();
            let cancelled_requests=cancelled_requests.clone();
            thread::spawn(move|| {
                listener.set_nonblocking(true).unwrap();let mut workers=Vec::new();
                while !stop.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((mut stream,_))=>{
                            let cancelled=cancelled.clone();let stop=stop.clone();let cancels=cancels.clone();
                            let cancelled_requests=cancelled_requests.clone();
                            workers.push(thread::spawn(move|| {
                                stream.set_read_timeout(Some(Duration::from_millis(100))).unwrap();
                                let mut reader=BufReader::new(stream.try_clone().unwrap());
                                while !stop.load(Ordering::SeqCst) {
                                    let mut line=String::new();
                                    match reader.read_line(&mut line) {
                                        Ok(0)=>break,Ok(_)=>{},Err(e) if matches!(e.kind(),std::io::ErrorKind::WouldBlock|std::io::ErrorKind::TimedOut)=>continue,
                                        Err(_)=>break,
                                    }
                                    let request:Value=serde_json::from_str(&line).unwrap();
                                    assert_eq!(request["request"]["operation"],"cancel_request");
                                    cancelled_requests.lock().insert(request["request"]["request"].as_u64().unwrap());
                                    cancels.fetch_add(1,Ordering::SeqCst);cancelled.store(true,Ordering::SeqCst);
                                    let data=json!({});
                                    if lose_cancel_ack && request["method"]!="observe_operations" {break;}
                                    if writeln!(stream,"{}",json!({"status":"ok","data":data})).is_err() {break;}
                                }
                            }));
                        },
                        Err(e) if e.kind()==std::io::ErrorKind::WouldBlock=>thread::sleep(Duration::from_millis(1)),
                        Err(e)=>panic!("accept: {e}"),
                    }
                }
                for worker in workers {worker.join().unwrap();}
            })
        };
        let control_thread=serve(control);
        let observation_thread={
            let cancelled=cancelled.clone();let stop=stop.clone();let cancels=cancels.clone();let after_cancel=after_cancel.clone();
            thread::spawn(move || {
                let mut peer=crate::sdk::observation_test_peer::Peer::accept(observation);
                while !stop.load(Ordering::SeqCst) {
                    let Some(request)=peer.request_optional() else {break};
                    assert_eq!(request["method"],"observe_operations");
                    assert!(request["wait_ms"].as_u64().is_some_and(|ms|ms>0 && ms<=1000),
                        "bounded batch collection requires bounded observation of live sources");
                    if cancel_first {assert_eq!(cancels.load(Ordering::SeqCst),2,
                        "all source cancellations must be sent before joining any source");}
                    let cancelling=cancelled.load(Ordering::SeqCst);
                    let physical_done=cancelling && cancels.load(Ordering::SeqCst)>=(if group {2} else {1})
                        && after_cancel.fetch_add(1,Ordering::SeqCst)>0;
                    let data=json!({"operations":request["operations"].as_array().unwrap().iter().map(|op|json!({"operation":op,
                        "status":if op.as_u64()==Some(total) {json!({"state":"failed","quarantined":quarantined,"error":"injected source failure"})}
                        else if physical_done {json!({"state":"cancelled"})} else if cancelling {json!({"state":"cancel_requested"})} else {json!({"state":"running"})}})).collect::<Vec<_>>()});
                    peer.reply(json!({"status":"ok","data":data}));
                }
            })
        };
        let client=Arc::new(RpcClient::connect(&socket,super::super::RpcLimits::default()).unwrap());
        let source=Arc::new(FrozenSource {client:client.clone(),owner:client.owner().unwrap(),request:1,operations:(1..=if group {total-1} else {total}).collect(),
            sources:vec![],completed:omni_native_runtime::io::StateMutex::new(Default::default())});
        let observed=source.clone();
        let failed=Arc::new(FrozenSource {client:client.clone(),owner:client.owner().unwrap(),request:2,operations:vec![total],
            sources:vec![],completed:omni_native_runtime::io::StateMutex::new(Default::default())});
        let result=omni_native_runtime::task::block_on(omni_native_runtime::io::submit(async move {
            omni_native_runtime::io::timeout(Duration::from_secs(2),async {
                if group {
                    let sources=[observed,failed];
                    let results=if cancel_first {FrozenSource::cancel_and_drain_all_async(&sources).await?}
                        else {FrozenSource::drain_all_async(&sources).await?};
                    Ok(json!({"receipts":results.iter().flat_map(|value|value["receipts"].as_array().unwrap().iter().cloned()).collect::<Vec<_>>()}))
                } else {observed.drain_async().await}
            }).await
        }).unwrap()).unwrap();
        client.close();stop.store(true,Ordering::SeqCst);owner_thread.join().unwrap();control_thread.join().unwrap();observation_thread.join().unwrap();
        let result=result.expect("later failed source must trigger cancellation, not wait behind sixteen live sources");
        assert_eq!(cancels.load(Ordering::SeqCst),if group {2} else {1});
        assert_eq!(*cancelled_requests.lock(),if group {[1,2].into_iter().collect()} else {[1].into_iter().collect()});
        if lose_cancel_ack {
            assert!(result.is_err(),"physical drain must not hide the lost cancellation acknowledgement");
            assert!(after_cancel.load(Ordering::SeqCst)>=2,"lost cancel ACK must not skip physical observation");
            assert_eq!(omni_native_runtime::task::block_on(async {source.completed.lock_async().await.len()}),(total-1) as usize);
            return;
        }
        if quarantined {
            assert!(matches!(result,Err(DataFlowError::Quarantined(_))));
            assert!(omni_native_runtime::task::block_on(async {source.completed.lock_async().await.is_empty()}));
            return;
        }
        let drained=result.unwrap();
        assert!(after_cancel.load(Ordering::SeqCst)>=2,"cancel ACK cannot stand in for physical completion");
        assert_eq!(drained["receipts"].as_array().unwrap().len(),total as usize);
        assert_eq!(drained["receipts"][total as usize-1]["result"]["state"],"failed");
        assert!(drained["receipts"].as_array().unwrap()[..total as usize-1].iter().all(|row|row["result"]["state"]=="cancelled"));
    }
    #[test]
    fn source_jobs_keep_each_original_component_and_participant_independent() {
        let components=(0..2).map(|rank|NativeKvComponent {component:format!("kv-{rank}"),pool:format!("pool-{rank}"),
            rank:crate::global_param::request_refs::RankComponent {rank,component:0},resource:Some("registered".into()),page_stripe:None}).collect::<Vec<_>>();
        let rows=(0..257).flat_map(|index|(0..2).map(move |rank|json!({"branch":rank,"participant":{"rank":rank,"component":0},"index":index}))).collect::<Vec<_>>();
        let batches=project_batches(&rows,&components,"fallback",&[0,1]).unwrap();
        assert_eq!(batches.iter().map(Vec::len).collect::<Vec<_>>(),vec![256,1,256,1]);
        for batch in &batches {
            assert!(batch.iter().all(|selection|selection["binding"]==batch[0]["binding"]));
        }
        let selected=batches.iter().flatten().map(|selection|selection["index"].as_u64().unwrap()).collect::<std::collections::BTreeSet<_>>();
        assert_eq!(selected,(0..514).collect());
    }
    #[test]
    fn source_metadata_comes_only_from_original_component_bindings() {
        let components=vec![NativeKvComponent {component:"kv".into(),pool:"physical".into(),
            rank:crate::global_param::request_refs::RankComponent {rank:3,component:2},resource:Some("registered".into()),page_stripe:None}];
        let row=json!({"branch":0,"participant":{"rank":3,"component":2},"index":7});
        let projected=project(&[row.clone()],&components,"fallback",&[0]).unwrap();
        assert_eq!(projected[0],json!({"index":0,"binding":{"resource":"registered","component":"kv"}}));
        assert!(project(&[row.clone()],&components,"fallback",&[]).is_err());
        let mut wrong=row.clone();wrong["participant"]["rank"]=json!(2);
        assert!(project(&[wrong],&components,"fallback",&[0]).is_err());
        let mut wrong=row;wrong["branch"]=json!(1);
        assert!(project(&[wrong],&components,"fallback",&[0]).is_err());
        assert!(project(&[],&components,"fallback",&[0]).is_err());
    }
}

/// Export existing immutable read rows, preserving the original request's
/// serving admission and operation ledger exactly as for completed private KV.
pub(crate) async fn prepare_retained(client:Arc<RpcClient>,owner:OwnerToken,request:u64,allocation:u64,
    next_operation:impl Fn()->Result<u64>+Send+Sync,selections:Vec<Vec<Value>>,
    serving_request:u64,epoch:u64,allow_device:bool)->Result<Arc<FrozenSource>> {
    if selections.is_empty() || selections.iter().any(|rows|rows.is_empty() || rows.len()>256) {
        return Err(DataFlowError::Invalid("retained source batch bounds".into()));
    }
    let mut operations=Vec::new();let mut sources=Vec::new();
    let prepared:Result<()>=async {
        for rows in selections {
            let operation=next_operation()?;
            client.admit_owned_serving_operation_async(owner,request,operation,serving_request,epoch).await?;
            let result=client.call_async(json!({"method":"transfer","request":{
                "operation":"submit_retained_remote_source_v1","owner":owner,"request":request,
                "operation_id":operation,"allocation_operation":allocation,"selections":rows,"allow_device":allow_device}})).await;
            let descriptor=match result {Ok(value)=>value,Err(failure)=> {
                if let Err(cleanup)=client.abort_owned_unsubmitted_serving_operation_async(owner,request,operation,serving_request,epoch).await {
                    return Err(DataFlowError::Busy(format!("{failure}; retained source admission remains uncertain: {cleanup}")));
                }
                return Err(failure);
            }};
            // Record acceptance before parsing so malformed replies still drain.
            operations.push(operation);
            sources.push(submitted_selector(descriptor,owner,request,operation)?);
        }
        Ok(())
    }.await;
    let source=Arc::new(FrozenSource {client,owner,request,operations,
        sources,completed:omni_native_runtime::io::StateMutex::new(std::collections::BTreeMap::new())});
    if let Err(failure)=prepared {
        if let Err(cleanup)=FrozenSource::cancel_and_drain_all_async(std::slice::from_ref(&source)).await {
            return Err(DataFlowError::Quarantined(format!("{failure}; retained source partial drain unconfirmed: {cleanup}")));
        }
        return Err(failure);
    }
    Ok(source)
}
