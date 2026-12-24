//! Native management on the ORIGINAL ordered compute-process transport.
//! The current frame is only that transport's in-flight receipt projection;
//! original Registry entries/grants retain all resource and fence authority.
use crate::{client::Client,endpoint_completion::NativeEndpointCompletion,sequence_cleanup::Failure};
use crate::retained_forward::external_endpoint::{NativeExternalWorkerEndpoint,PreparedExternalOperation,PreparedWorkspaceGeometry,ExternalFrameReceipt,bind_external_worker_endpoints};
use crate::external_release::{NativeExternalReleaseEndpoint,PreparedRelease,bind_external_release_endpoints};
use omni_flow_data_flow_v2::DataFlowError;
use omni_native_runtime::{service_abi::{Service,ServiceFuture,FrameV1,NativeService,ExportedService,ExecutionContract},
    bindings::{business_abi::Executor,service_abi::{import_capsule,drop_capsule_service}},torch_collective::CollectiveClient};
use pyo3::{prelude::*,exceptions::PyValueError,types::PyCapsule};
use serde::{Serialize,Deserialize};
use serde_json::{Value,json};
use std::sync::{Arc,Mutex};

type Result<T> = std::result::Result<T,Failure>;
fn invalid(message:impl Into<String>)->Failure {DataFlowError::Invalid(message.into()).into()}
fn unknown(message:impl Into<String>)->Failure {DataFlowError::Quarantined(message.into()).into()}
fn capture(py:Python<'_>,error:PyErr)->Failure {
    let diagnostic=omni_native_runtime::bindings::python::error_diagnostic(py,&error,&[]);
    // A failed invoke/executor observation may already have accepted IO. The
    // actual endpoint receipt is required to prove otherwise, not its text.
    Failure::Group("resident numerical admission unconfirmed",vec![
        DataFlowError::OperationFailed(diagnostic).into(),unknown("native endpoint receipt was not obtained")])
}
async fn on_compute<T:Send+'static>(executor:&Arc<Executor>,work:impl for<'py> FnOnce(Python<'py>)->PyResult<T>+Send+'static)->Result<T> {
    match executor.call(move |py|Ok(work(py).map_err(|e|capture(py,e)))).await {
        Some(Ok(result))=>result,
        Some(Err(_))=>Err(unknown("resident numerical executor admission failed; no receipt available")),
        None=>Err(unknown("resident numerical executor producer stopped")),
    }
}
struct Endpoints {
    prepare:NativeExternalWorkerEndpoint,forward:NativeExternalWorkerEndpoint,
    workspace_release:NativeExternalReleaseEndpoint,kv_release:NativeExternalReleaseEndpoint,
    members:Vec<i64>,rank:usize,collective:Option<Arc<NativeService>>,profiler:Arc<NativeService>,
    registry:Arc<crate::retained_forward::Registry>,
    pool_owner:Option<Arc<omni_flow_data_flow_v2::sdk::pool_owner::NativePoolRegistry>>,
}
/// Startup-only exact typed locator; it never exposes grants/resource maps.
#[pyclass(frozen,name="NativeResidentBinding")]
pub(super) struct NativeResidentBinding {inner:Arc<Endpoints>}
#[pyfunction]
#[pyo3(signature=(client,rank,device,members,kv_enabled,initialize,numerical,profiler,collective=None,resources=None))]
fn bind_resident_worker(py:Python<'_>,client:Py<Client>,rank:usize,device:&str,members:Vec<i64>,kv_enabled:bool,
    initialize:Py<PyAny>,numerical:Py<PyAny>,profiler:&Bound<'_,PyCapsule>,
    collective:Option<&Bound<'_,PyCapsule>>,resources:Option<PyRef<'_,crate::resources::NativeResources>>)->PyResult<NativeResidentBinding> {
    let identity=omni_native_runtime::torch_collective::Identity {rank,members:members.clone()};
    identity.validate().map_err(|e|PyValueError::new_err(e.to_string()))?;
    let collective=collective.map(import_capsule).transpose()?;
    if (members.len()>1)!=collective.is_some() {return Err(PyValueError::new_err("resident requires the exact existing CPU group for multiple ranks"));}
    if let Some(group)=&collective {group.require_native_framework("resident original CPU group",false).map_err(PyValueError::new_err)?;}
    let profiler=import_capsule(profiler)?.native_only("resident process profiler",true).map_err(PyValueError::new_err)?;
    // Scope identity is an internal startup constant, never a Python enum
    // callback or resource route selected at runtime.
    let stage=py.None();
    let registry=client.borrow(py).retained_forwards.clone();
    let pool_owner=resources.map(|r|r.native_pool_owner());
    let (prepare,forward)=bind_external_worker_endpoints(py,client.clone_ref(py),
        u32::try_from(rank).map_err(|_|PyValueError::new_err("resident rank overflow"))?,device,kv_enabled,initialize,numerical,stage.clone_ref(py))?;
    let (kv_release,workspace_release)=bind_external_release_endpoints(py,client,
        rank as u32,stage)?;
    Ok(NativeResidentBinding {inner:Arc::new(Endpoints {prepare,forward,workspace_release,kv_release,members,rank,collective,profiler,registry,pool_owner})})
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Command {version:u32,command:String,arguments:Value}
struct ResidentEndpoints {endpoints:Arc<Endpoints>,collective:Option<CollectiveClient>}
struct Current {sequence:u64,receipt:Option<Arc<NativeEndpointCompletion>>,failure:Option<Failure>,
    frame:Arc<ExternalFrameReceipt>,geometry:Option<Vec<Arc<PreparedWorkspaceGeometry>>>}
impl Drop for Current {
    fn drop(&mut self) {
        // Default service EOF/observer loss must not silently release an
        // unresolved receipt. Its exact original Entry remains fail-closed.
        self.frame.mark_unknown();
    }
}
#[derive(Default)]
struct State {binding:Option<Arc<ResidentEndpoints>>,current:Option<Current>}
struct ResidentService {pid:u32,factory:Arc<Py<PyAny>>,executor:Arc<Executor>,state:Arc<Mutex<State>>}
#[derive(Serialize,Deserialize,Clone,Debug,PartialEq,Eq)]
#[serde(rename_all="snake_case")]
enum Phase {Preflight,Accepted,Completed}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct Agreement {version:u32,sequence:u64,phase:Phase,operation:String,digest:String,rank:usize,
    error:Option<String>,unknown:bool}
fn diagnostic(error:&Failure)->String {
    // Wire diagnostics only. The entire typed tree stays on the original
    // current frame/receipt; this bound cannot classify or authorize release.
    let text=error.diagnostic_owned();
    let mut end=text.len().min(2048);while !text.is_char_boundary(end) {end-=1;}
    if end<text.len(){format!("{} [diagnostic truncated; original failure retained]",&text[..end])}else{text}
}
impl ResidentEndpoints {
    async fn agree(&self,frame:FrameV1,phase:Phase,operation:&str,digest:&str,error:Option<&Failure>,uncertain:bool)->Result<Vec<Agreement>> {
        let local=Agreement {version:1,sequence:frame.sequence,phase:phase.clone(),operation:operation.into(),digest:digest.into(),rank:self.endpoints.rank,
            error:error.map(diagnostic),unknown:uncertain};
        let bytes=serde_json::to_vec(&local).map_err(Failure::from)?;
        // Sequence remains the original pipe sequence. Explicit phase in the
        // agreement detects differing stages without multiplication/overflow
        // or a second counter/group. The original pipe serializes the calls.
        let rows=match &self.collective {
            Some(group)=>group.all_gather_bytes(frame.sequence,&bytes).await.map_err(|e|unknown(e.to_string()))?,
            None=>vec![bytes],
        };
        decode_agreement(&rows,self.endpoints.members.len(),frame,phase,operation,digest)

    }
}
fn decode_agreement(rows:&[Vec<u8>],members:usize,frame:FrameV1,phase:Phase,operation:&str,digest:&str)->Result<Vec<Agreement>> {
        if rows.len()!=members {return Err(unknown("resident rank agreement coverage differs"));}
        rows.iter().enumerate().map(|(rank,bytes)| {
            let row:Agreement=serde_json::from_slice(bytes).map_err(|e|unknown(e.to_string()))?;
            if row.version!=1||row.sequence!=frame.sequence||row.phase!=phase||row.rank!=rank||row.unknown&&row.error.is_none() {
                return Err(unknown("resident original frame/phase/rank differ"));
            }
            if row.operation!=operation||row.digest!=digest {
                return Err(if phase==Phase::Preflight {invalid("resident preflight operation/arguments differ before invocation")}
                    else {unknown("resident accepted operation/arguments differ")});
            }
            Ok(row)
        }).collect()
}
enum Prepared {Worker(bool,PreparedExternalOperation),Release(bool,PreparedRelease),Profiler(Vec<u8>),Shutdown}
impl Endpoints {
    fn validate(&self,command:&Command)->std::result::Result<Prepared,DataFlowError> {
        match command.command.as_str() {
            "shutdown" if command.arguments.as_object().is_some_and(|args|args.is_empty())=>Ok(Prepared::Shutdown),
            "prepare_workspace"=>self.prepare.validate_native(&command.arguments).map(|p|Prepared::Worker(true,p)),
            "forward"=>self.forward.validate_native(&command.arguments).map(|p|Prepared::Worker(false,p)),
            "release_workspace"=>self.workspace_release.validate_native(&command.arguments).map(|p|Prepared::Release(true,p)),
            "release_native_kv"=>self.kv_release.validate_native(&command.arguments).map(|p|Prepared::Release(false,p)),
            "profiler_control"=> {
                let args=command.arguments.as_object().ok_or_else(||DataFlowError::Invalid("profiler arguments must be an object".into()))?;
                let body=args.get("body").filter(|v|v.is_object()).ok_or_else(||DataFlowError::Invalid("profiler body missing".into()))?;
                if args.len()!=1 {return Err(DataFlowError::Invalid("unknown profiler argument".into()));}
                Ok(Prepared::Profiler(serde_json::to_vec(&json!({"version":1,"operation":"control","body":body,"role":format!("resident.tp{}",self.rank)}))?))
            },
            _=>Err(DataFlowError::Invalid("unsupported resident command".into())),
        }
    }
    fn invoke(&self,py:Python<'_>,prepared:Prepared)->PyResult<Arc<NativeEndpointCompletion>> {
        let receipt=match prepared {
            Prepared::Shutdown=>{
                let shutdown=self.registry.shutdown_owned()?;
                if let Some(pools)=self.pool_owner.clone() {
                    return Ok(Arc::new(NativeEndpointCompletion::submit_owned(async move {
                        let outcome=shutdown.observe_owned().await?;
                        outcome.result_owned()?;
                        pools.close().await.map_err(Failure::from)
                    })?));
                }
                return Ok(shutdown);
            },
            Prepared::Worker(true,plan)=>self.prepare.invoke_native(py,plan),
            Prepared::Worker(false,plan)=>self.forward.invoke_native(py,plan),
            Prepared::Release(true,plan)=>self.workspace_release.invoke_native(plan),
            Prepared::Release(false,plan)=>self.kv_release.invoke_native(plan),
            Prepared::Profiler(_)=>unreachable!("profiler has its original service receipt"),
        }?;
        Ok(Arc::new(receipt))
    }
}
fn response(result:Result<Value>,unconfirmed:bool)->Vec<u8> {
    let result=if unconfirmed {match result {Err(error)=>Err(error),Ok(_)=>Err(unknown("resident completion remains unconfirmed"))}}else{result};
    let value=match result {Ok(value)=>json!({"version":1,"completed":true,"success":true,"result":value}),
        Err(failure)=>json!({"version":1,"completed":!unconfirmed,"success":false,"unconfirmed":unconfirmed,"message":diagnostic(&failure)})};
    serde_json::to_vec(&value).expect("resident response Value")
}
fn peer_failure(rows:&[Agreement])->Option<Failure> {
    let failures=rows.iter().enumerate().filter_map(|(rank,row)|row.error.as_ref().map(|message|
        DataFlowError::OperationFailed(format!("resident peer {rank}: {message}")).into())).collect::<Vec<_>>();
    (!failures.is_empty()).then(||Failure::Group("resident all-rank operation rejected",failures))
}
impl ResidentService {
    async fn execute(&self,frame:FrameV1,payload:Vec<u8>)->Vec<u8> {
        if self.pid!=std::process::id() {return response(Err(unknown("resident service inherited across fork")),true);}
        if frame.protocol!=omni_native_runtime::subprocess::VERSION {return response(Err(invalid("resident transport protocol differs")),false);}
        let command=serde_json::from_slice::<Command>(&payload);
        let binding={let mut state=self.state.lock().unwrap();
            if let Some(current)=state.current.as_mut() {
                let error=unknown("resident original frame is active or retained Unknown");
                current.frame.mark_unknown();
                current.failure=Some(match current.failure.take() {Some(primary)=>Failure::Group("resident frame reentry failed",vec![primary,error.clone()]),None=>error.clone()});
                return response(Err(error),true);
            }
            state.current=Some(Current {sequence:frame.sequence,receipt:None,failure:None,frame:ExternalFrameReceipt::new(),geometry:None});
            state.binding.clone()
        };
        if binding.is_none() {
            return self.initialize(frame,command).await;
        }
        let binding=binding.unwrap();
        // All ranks participate even if local parsing/validation fails.
        let digest=blake3::hash(&payload).to_hex().to_string();
        let operation=command.as_ref().map(|c|c.command.as_str()).unwrap_or("invalid").to_owned();
        let validation=match command {
            Ok(command) if command.version==1=>binding.endpoints.validate(&command),
            Ok(_)=>Err(DataFlowError::Invalid("unsupported resident protocol".into())),
            Err(error)=>Err(error.into()),
        };
        let (prepared,error,uncertain)=match validation {
            Ok(plan)=>(Some(plan),None,false),
            Err(error)=>{let uncertain=!matches!(error,DataFlowError::Invalid(_)|DataFlowError::Protocol(_)|DataFlowError::Busy(_));(None,Some(Failure::from(error)),uncertain)},
        };
        let rows=match binding.agree(frame,Phase::Preflight,&operation,&digest,error.as_ref(),uncertain).await {
            Ok(rows)=>rows,Err(error)=>{
                let uncertain=!matches!(&error,Failure::Native(error) if matches!(error.as_ref(),DataFlowError::Invalid(_)));
                return self.finish(frame,Err(error),uncertain);
            },
        };
        if let Some(peers)=peer_failure(&rows) {
            let failure=match error {Some(local)=>Failure::Group("resident validation failed",vec![local,peers]),None=>peers};
            return self.finish(frame,Err(failure),rows.iter().any(|row|row.unknown));
        }
        let prepared=prepared.expect("all-rank preflight success contains local plan");
        // Profiler has the same service callback lifetime but no MM grants.
        // Its original native worker is retained by its startup capability.
        let (receipt,invoke_error,profiler)=match prepared {
            Prepared::Profiler(payload)=>(None,None,Some(payload)),
            prepared=>{
                let projection={self.state.lock().unwrap().current.as_ref().unwrap().frame.clone()};
                let attached=match &prepared {
                    Prepared::Worker(true,plan)=>binding.endpoints.prepare.attach_frame_owned(plan,&projection),
                    Prepared::Worker(false,plan)=>binding.endpoints.forward.attach_frame_owned(plan,&projection),
                    _=>Ok(None),
                };
                if let Err(error)=attached {
                    (None,Some(Failure::from(error)),None)
                }else{
                    self.state.lock().unwrap().current.as_mut().unwrap().geometry=attached.unwrap();
                    let endpoints=binding.endpoints.clone();
                    match on_compute(&self.executor,move |py|endpoints.invoke(py,prepared)).await {
                        Ok(receipt)=>{
                            // This same projection was already mounted in the
                            // original Entry BEFORE invoke could accept IO.
                            projection.retain(receipt.clone());
                            self.state.lock().unwrap().current.as_mut().expect("original current frame").receipt=Some(receipt.clone());
                            (Some(receipt),None,None)
                        },
                        Err(error)=>(None,Some(error),None),
                    }
                }
            }
        };
        // Retain accepted receipts BEFORE this agreement. A peer's failed
        // invocation must not drop a sibling's accepted IO or return early.
        let accepted=match binding.agree(frame,Phase::Accepted,&operation,&digest,invoke_error.as_ref(),invoke_error.is_some()).await {
            Ok(rows)=>rows,Err(error)=>return self.finish(frame,Err(error),true),
        };
        let accepted_failure=peer_failure(&accepted);
        let mut result=Ok(Value::Null);let mut unconfirmed=invoke_error.is_some()||accepted.iter().any(|row|row.unknown);
        if let Some(receipt)=receipt {
            match receipt.observe_owned().await {
                Ok(outcome)=>{
                    unconfirmed|=outcome.unconfirmed_owned();
                    result=outcome.result_owned().map(|()|Value::Null);
                },Err(error)=>{unconfirmed=true;result=Err(error);},
            }
        } else if let Some(payload)=profiler {
            result=match binding.endpoints.profiler.call(&payload).await {
                Some(Ok(bytes))=>serde_json::from_slice(&bytes).map_err(Failure::from),
                Some(Err(error))=>{unconfirmed=true;Err(unknown(error))},
                None=>{unconfirmed=true;Err(unknown("profiler service completion stopped"))},
            };
        }
        let mut failures=Vec::new();
        if let Err(error)=&result {failures.push(error.clone());}
        if let Some(error)=invoke_error {failures.push(error);}
        if let Some(error)=accepted_failure {failures.push(error);}
        if !failures.is_empty() {result=Err(Failure::Group("resident operation completion failed",failures));}
        let completed=match binding.agree(frame,Phase::Completed,&operation,&digest,result.as_ref().err(),unconfirmed).await {
            Ok(rows)=>rows,Err(error)=>return self.finish(frame,Err(error),true),
        };
        unconfirmed|=completed.iter().any(|row|row.unknown);
        if let Some(peers)=peer_failure(&completed) {
            result=Err(match result {Err(local)=>Failure::Group("resident local and peer completion failed",vec![local,peers]),Ok(_)=>peers});
        }
        self.finish(frame,result,unconfirmed)
    }
    async fn initialize(&self,frame:FrameV1,command:std::result::Result<Command,serde_json::Error>)->Vec<u8> {
        // The original first frame is startup only. Python factory executes
        // once; every subsequent management command uses the bound Rust core.
        let command=match command {Ok(command) if frame.sequence==1&&command.version==1&&command.command=="initialize"=>command,
            _=>return self.finish(frame,Err(invalid("resident first frame must initialize exactly once")),false)};
        let args=command.arguments;let factory=self.factory.clone();
        let endpoints=match on_compute(&self.executor,move |py| {
            let args=crate::value::project(py,&args)?;
            let value=factory.call1(py,(args,))?;
            Ok(value.extract::<PyRef<'_,NativeResidentBinding>>(py)?.inner.clone())
        }).await {Ok(binding)=>binding,Err(error)=>return self.finish(frame,Err(error),true)};
        let collective=match &endpoints.collective {
            Some(service)=>match CollectiveClient::bind(service.clone()).await {
                Ok(client) if client.identity.rank==endpoints.rank&&client.identity.members==endpoints.members=>Some(client),
                Ok(_)=>return self.finish(frame,Err(unknown("resident actual CPU group identity differs")),true),
                Err(error)=>return self.finish(frame,Err(unknown(error.to_string())),true),
            },None=>None,
        };
        self.state.lock().unwrap().binding=Some(Arc::new(ResidentEndpoints {endpoints,collective}));
        self.finish(frame,Ok(Value::Null),false)
    }
    fn finish(&self,frame:FrameV1,mut result:Result<Value>,mut unconfirmed:bool)->Vec<u8> {
        let exact={let state=self.state.lock().unwrap();state.current.as_ref()
            .filter(|current|current.sequence==frame.sequence)
            .map(|current|(current.frame.clone(),current.geometry.clone(),current.failure.clone()))};
        if let Some((_,_,Some(error)))=&exact {
            unconfirmed=true;
            result=Err(match result {Err(primary)=>Failure::Group("resident completion remains Unknown",vec![primary,error.clone()]),Ok(_)=>error.clone()});
        }
        if !unconfirmed {
            if let Some((projection,Some(geometries),_))=&exact {
              for geometry in geometries {
                if let Err(error)=geometry.detach_frame_owned(projection) {
                    unconfirmed=true;
                    result=Err(match result {Ok(_)=>error.into(),Err(primary)=>Failure::Group(
                        "resident completion and frame detach failed",vec![primary,error.into()])});
                }
            }
        }
        }
        let removed={let mut state=self.state.lock().unwrap();
            match state.current.as_mut() {
                Some(current) if current.sequence==frame.sequence=>{
                    if unconfirmed {
                        current.frame.mark_unknown();
                        current.failure=Some(result.as_ref().err().cloned().unwrap_or_else(||unknown("resident physical completion unconfirmed")));None
                    }else{state.current.take()}
                },_=>None,
            }
        };
        drop(removed); // Receipt/objects are never destroyed under state lock.
        response(result,unconfirmed)
    }
}
impl Service for ResidentService {
    fn execution_contract(&self)->ExecutionContract {ExecutionContract::MODEL_COMPUTE}
    fn supports_framed(&self)->bool {true}
    fn call(&self,_:Vec<u8>)->ServiceFuture {Box::pin(async {response(Err(invalid("resident requires framed-v1 transport capability")),false)})}
    fn call_framed(&self,frame:FrameV1,payload:Vec<u8>)->ServiceFuture {
        let service=Self {pid:self.pid,factory:self.factory.clone(),executor:self.executor.clone(),state:self.state.clone()};
        Box::pin(async move {service.execute(frame,payload).await})
    }
}
#[pyfunction]
fn export_resident_service<'py>(py:Python<'py>,factory:Py<PyAny>,executor:&Bound<'_,PyAny>)->PyResult<Bound<'py,PyCapsule>> {
    if !factory.bind(py).is_callable() {return Err(PyValueError::new_err("resident startup factory must be callable"));}
    let service=ResidentService {pid:std::process::id(),factory:Arc::new(factory),executor:Executor::import(executor)?,state:Arc::new(Mutex::new(State::default()))};
    PyCapsule::new_with_destructor(py,ExportedService::new(Arc::new(service)),
        Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),|service,_|drop_capsule_service(service))
}
/// Startup-only helper preserving the actual ComputeGroup owner and its
/// original child/pipe lane. Initialization errors cannot be hidden inside an
/// opaque successful byte exchange and then reported as a loaded model.
#[pyfunction]
fn start_resident_group(py:Python<'_>,executable:std::path::PathBuf,rank_args:Vec<Vec<String>>,
    params:&Bound<'_,PyAny>,rendezvous:String,capacity:usize,max_frame_bytes:usize)
    ->PyResult<omni_native_runtime::bindings::adapters::subprocess::NativeComputeGroup> {
    use omni_native_runtime::bindings::python::PythonBoundary as _;
    let params=crate::value::capture(params)?;
    if !params.is_object()||rendezvous.is_empty() {return Err(PyValueError::new_err("resident startup parameters/rendezvous invalid"));}
    let count=rank_args.len();
    let payloads=(0..count).map(|rank|serde_json::to_vec(&json!({"version":1,"command":"initialize",
        "arguments":{"params":params,"rank":rank,"rendezvous":rendezvous}}))).collect::<std::result::Result<Vec<_>,_>>()
        .map_err(|e|PyValueError::new_err(e.to_string()))?;
    let started=omni_native_runtime::subprocess::ComputeGroup::start(executable,rank_args,capacity,max_frame_bytes)
        .map_err(|e|PyValueError::new_err(e.to_string()))?;
    let group=py.without_gil(|| {
        let group=started.blocking_wait().ok_or_else(||unknown("resident startup runtime stopped"))?
            .map_err(|e|unknown(e.to_string()))?;
        let reply=group.exchange(payloads).map_err(|e|unknown(e.to_string()))?.blocking_wait()
            .ok_or_else(||unknown("resident startup observer stopped"))?.map_err(|e|unknown(e.to_string()))?;
        if reply.len()!=count {return Err(unknown("resident startup rank coverage differs"));}
        for bytes in reply {
            let value:Value=serde_json::from_slice(&bytes).map_err(|e|unknown(e.to_string()))?;
            if value["version"]!=1||value["completed"]!=true||value["success"]!=true {
                return Err(unknown(format!("resident initialization failed: {value}")));
            }
        }
        let args=json!({});
        let payload=serde_json::to_vec(&json!({"version":1,"command":"shutdown","arguments":args}))
            .map_err(|error|unknown(error.to_string()))?;
        group.bind_close_exchange(vec![payload;count],move |replies| {
            super::decode_resident_control("shutdown",&args,replies.to_vec(),count)
                .map(|_|()).map_err(|error|std::io::Error::other(error.to_string()))
        }).map_err(|error|unknown(error.to_string()))?;
        Ok(group)
    }).map_err(Failure::into_python)?;
    Ok(omni_native_runtime::bindings::adapters::subprocess::NativeComputeGroup::from_handle(group))
}
pub(super) fn register(module:&Bound<'_,PyModule>)->PyResult<()> {
    module.add_class::<NativeResidentBinding>()?;
    module.add_function(wrap_pyfunction!(start_resident_group,module)?)?;
    module.add_function(wrap_pyfunction!(bind_resident_worker,module)?)?;
    module.add_function(wrap_pyfunction!(export_resident_service,module)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row(rank:usize,phase:Phase,digest:&str)->Vec<u8> {
        serde_json::to_vec(&Agreement {version:1,sequence:17,phase,operation:"forward".into(),digest:digest.into(),rank,error:None,unknown:false}).unwrap()
    }
    #[test]
    fn original_sequence_explicit_phase_and_complete_rank_order_are_checked() {
        let frame=FrameV1::new(1,17,omni_native_runtime::DEFAULT_MAX_FRAME_BYTES).unwrap();
        let rows=vec![row(0,Phase::Preflight,"actual args"),row(1,Phase::Preflight,"actual args")];
        assert_eq!(decode_agreement(&rows,2,frame,Phase::Preflight,"forward","actual args").unwrap().len(),2);
        assert!(decode_agreement(&rows[..1],2,frame,Phase::Preflight,"forward","actual args").is_err());
        let wrong=vec![rows[1].clone(),rows[0].clone()];
        assert!(decode_agreement(&wrong,2,frame,Phase::Preflight,"forward","actual args").is_err());
        assert!(decode_agreement(&rows,2,frame,Phase::Accepted,"forward","actual args").is_err());
    }
    #[test]
    fn different_arguments_before_invocation_are_settled_but_after_acceptance_unknown() {
        let frame=FrameV1::new(1,17,1024).unwrap();
        let rows=vec![row(0,Phase::Preflight,"different"),row(1,Phase::Preflight,"same")];
        assert!(matches!(decode_agreement(&rows,2,frame,Phase::Preflight,"forward","same"),
            Err(Failure::Native(error)) if matches!(error.as_ref(),DataFlowError::Invalid(_))));
        let rows=vec![row(0,Phase::Accepted,"different"),row(1,Phase::Accepted,"same")];
        assert!(matches!(decode_agreement(&rows,2,frame,Phase::Accepted,"forward","same"),
            Err(Failure::Native(error)) if matches!(error.as_ref(),DataFlowError::Quarantined(_))));
    }
    #[test]
    fn business_results_cannot_forge_physical_envelopes_or_turn_unknown_into_success() {
        let value:Value=serde_json::from_slice(&response(Ok(json!({"completed":true,"success":true})),true)).unwrap();
        assert_eq!(value["completed"],false);assert_eq!(value["success"],false);assert_eq!(value["unconfirmed"],true);
        let settled:Value=serde_json::from_slice(&response(Err(invalid("business rejection")),false)).unwrap();
        assert_eq!(settled["completed"],true);assert_eq!(settled["success"],false);
    }
}
