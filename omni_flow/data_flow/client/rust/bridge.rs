//! Retained access to the original MM client from other native extensions.
//! No new owner, request index, pool, cache or resource authority is created.
use super::RpcClient;
use crate::{protocol::Response, types::{DataFlowError, Result}};
use omni_native_runtime::service_abi::{ExportedService, NativeService, Service, ServiceFuture};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::Arc;

#[path="no_resources.rs"]
mod no_resources;
pub use no_resources::NoPhysicalResources;

#[derive(Serialize, Deserialize)]
#[serde(tag="action",rename_all="snake_case",deny_unknown_fields)]
pub enum ClientCommand {
    Capabilities,
    DisconnectCapabilities,
    WaitDisconnectV1,
    InterruptGenerationCapacityWaits {name:String,session:Option<String>,generation:u64},
    Load {dp_size:i64},
    CheckAdmission {check_history:bool,check_kv:bool,#[serde(default)] tmp_bytes:Option<usize>,recovery_ns:u64},
    Begin {name:String,session:Option<String>},
    Cancel {name:String,session:Option<String>},
    InterruptCapacityWaits {name:String,session:Option<String>},
    End {name:String,session:Option<String>,cancel:bool,#[serde(default)] verify_global_integrity:bool},
    Call {request:Value},
    PreloadSubscribers {name:String,session:String,model:String,revision:String,local_endpoint:String,subscribers:Value,#[serde(default = "default_true")] enable_preload:bool},
    EarlyKvPrefetch {name:String,session:String,dp_rank:u32,page_size:usize,total_tokens:usize,page_ids:Vec<u64>},
}
fn default_true() -> bool { true }
struct ClientService(Arc<RpcClient>);
impl Service for ClientService {
    fn execution_contract(&self)->omni_native_runtime::service_abi::ExecutionContract {omni_native_runtime::service_abi::ExecutionContract::NATIVE}
    fn nonblocking_future(&self)->bool {true}
    fn call(&self,request:Vec<u8>)->ServiceFuture {
        let client=self.0.clone();
        Box::pin(async move {
            let result=async {
                match serde_json::from_slice::<ClientCommand>(&request)? {
                    ClientCommand::DisconnectCapabilities => Ok(serde_json::json!({"protocol":1})),
                    ClientCommand::WaitDisconnectV1 => client.wait_disconnect_async().await.map(Value::Bool),
                    ClientCommand::Capabilities => serde_json::to_value(ClientCapabilities::named_generations()).map_err(Into::into),
                    ClientCommand::InterruptGenerationCapacityWaits {name,session,generation} => {
                        if generation==0 {return Err(DataFlowError::Invalid("native request generation must be nonzero".into()));}
                        client.interrupt_named_request_capacity_waits_async(&name,session.as_deref(),Some(generation)).await
                    },
                    ClientCommand::Load {dp_size} => client.admission_load_by_dp(dp_size).await,
                    ClientCommand::CheckAdmission {check_history,check_kv,tmp_bytes,recovery_ns} => client.check_admission_resources(check_history,check_kv,tmp_bytes,recovery_ns).await.map(|()|Value::Null),
                    ClientCommand::Begin {name,session} => client.begin_named_request_async(&name,session.as_deref()).await.map(Value::from),
                    ClientCommand::Cancel {name,session} => client.cancel_named_request_async(&name,session.as_deref()).await,
                    ClientCommand::InterruptCapacityWaits {name,session} => client.interrupt_named_request_capacity_waits_async(&name,session.as_deref(),None).await,
                    ClientCommand::End {name,session,cancel,verify_global_integrity} => client.end_named_request_with_integrity_async(&name,session.as_deref(),cancel,verify_global_integrity).await,
                    ClientCommand::Call {request} => client.call_async(request).await,
                    ClientCommand::PreloadSubscribers {name,session,model,revision,local_endpoint,subscribers,enable_preload} => client.register_and_preload_named_subscribers(&name,&session,&model,&revision,&local_endpoint,subscribers,enable_preload).await,
                    ClientCommand::EarlyKvPrefetch {name,session,dp_rank,page_size,total_tokens,page_ids} => client.submit_early_kv_prefetch_async(&name,&session,dp_rank,page_size,total_tokens,page_ids).await,
                }
            }.await;
            let reply=match result {Ok(value)=>Response::ok(value),Err(error)=>Response::error(&error)};
            // Response consists only of JSON values and strings.
            serde_json::to_vec(&reply).expect("serializable native client response")
        })
    }
}
pub fn export(client:Arc<RpcClient>)->ExportedService {
    ExportedService::new(Arc::new(ClientService(client)))
}
/// This service's request-control semantics, independent of its C ABI frame
/// version. NoPhysicalResources describes only MM ownership in this service;
/// it never proves that a graph, business callback or transport has drained.
#[derive(Clone,Copy,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(rename_all="snake_case")]
pub enum RequestScopeKind { NamedGenerationV1, NoPhysicalResourcesV1 }
#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClientCapabilities {
    pub command_protocol:u32,
    pub request_scope:RequestScopeKind,
}
impl ClientCapabilities {
    pub fn named_generations()->Self {Self{command_protocol:1,request_scope:RequestScopeKind::NamedGenerationV1}}
    pub fn no_physical_resources()->Self {Self{command_protocol:1,request_scope:RequestScopeKind::NoPhysicalResourcesV1}}
}
#[derive(Clone)]
pub struct RequestBinding {client:ClientBridge,scope:RequestScopeKind}
/// An opaque reference to the original provider and its actual begin receipt.
/// It adds no request index, resource owner or physical-completion authority.
#[derive(Clone)]
pub struct RequestScope {
    client:ClientBridge,
    name:String,
    session:Option<String>,
    generation:Option<u64>,
}
impl RequestBinding {
    pub fn scope_kind(&self)->RequestScopeKind {self.scope}
    pub async fn begin(&self,name:&str,session:Option<&str>)->Result<RequestScope> {
        let receipt=self.client.begin(name,session).await?;
        let generation=match self.scope {
            RequestScopeKind::NamedGenerationV1 if receipt==0=>return Err(DataFlowError::Invalid("native request generation must be nonzero".into())),
            RequestScopeKind::NamedGenerationV1=>Some(receipt),
            RequestScopeKind::NoPhysicalResourcesV1=>None,
        };
        Ok(RequestScope{client:self.client.clone(),name:name.into(),session:session.map(str::to_owned),generation})
    }
}
impl RequestScope {
    pub fn matches(&self,name:&str,session:Option<&str>)->bool {self.name==name && self.session.as_deref()==session}
    pub fn generation(&self)->Option<u64> {self.generation}
    pub fn same_owner(&self,other:&Self)->bool {
        Arc::ptr_eq(&self.client.service,&other.client.service) && self.name==other.name
            && self.session==other.session && self.generation==other.generation
    }
    /// Signal only this original numeric MM generation. A signal receipt is
    /// not physical drain; original request IO and resource cleanup still join.
    pub async fn interrupt_capacity_waits(&self)->Result<Value> {
        let command=match self.generation {
            Some(generation)=>ClientCommand::InterruptGenerationCapacityWaits{name:self.name.clone(),session:self.session.clone(),generation},
            // This provider explicitly owns no physical MM resources. Keep its
            // actual control callback; do not manufacture an MM generation.
            None=>ClientCommand::InterruptCapacityWaits{name:self.name.clone(),session:self.session.clone()},
        };
        self.client.call(command).await
    }
}
#[derive(Clone)]
pub struct ClientBridge {service:Arc<NativeService>}
impl ClientBridge {
    pub fn execution_contract(&self)->omni_native_runtime::service_abi::ExecutionContract {self.service.execution_contract()}
    pub fn require_native_framework(&self,boundary:&str,allow_model_compute:bool)->std::result::Result<(),String> {
        self.service.require_native_framework(boundary,allow_model_compute)
    }
    pub fn new(service:Arc<NativeService>)->Self {Self {service}}
    pub async fn call(&self,command:ClientCommand)->Result<Value> {
        let request=serde_json::to_vec(&command)?;
        let response=self.service.call(&request).await.ok_or(DataFlowError::Stopping)?
            .map_err(DataFlowError::Transfer)?;
        match serde_json::from_slice::<Response>(&response)? {
            Response::Ok {data}=>Ok(data),
            Response::Error {kind,message}=>Err(DataFlowError::from_wire(&kind,message)),
        }
    }
    /// Bind once at startup. Older or mismatched providers fail explicitly;
    /// generation-qualified cancellation never falls back to a by-name call.
    pub async fn request_binding(&self)->Result<RequestBinding> {
        let capabilities:ClientCapabilities=serde_json::from_value(self.call(ClientCommand::Capabilities).await?)?;
        if capabilities.command_protocol!=1 {return Err(DataFlowError::Invalid("unsupported native request-control command protocol".into()));}
        Ok(RequestBinding{client:self.clone(),scope:capabilities.request_scope})
    }
    /// Startup negotiation is separate from the pending observation. Old or
    /// resource-free providers fail explicitly, never report fabricated loss.
    pub async fn require_disconnect_observation(&self)->Result<()> {
        let value=self.call(ClientCommand::DisconnectCapabilities).await?;
        if value!=serde_json::json!({"protocol":1}) {
            return Err(DataFlowError::Invalid("unsupported native disconnect observation protocol".into()));
        }
        Ok(())
    }
    pub async fn wait_disconnect(&self)->Result<bool> {
        self.call(ClientCommand::WaitDisconnectV1).await?.as_bool()
            .ok_or_else(||DataFlowError::Invalid("native disconnect observation must return a boolean".into()))
    }
    pub async fn cancel(&self,name:&str,session:Option<&str>)->Result<Value> {
        self.call(ClientCommand::Cancel {name:name.into(),session:session.map(str::to_owned)}).await
    }
    pub async fn interrupt_capacity_waits(&self,name:&str,session:Option<&str>)->Result<Value> {
        self.call(ClientCommand::InterruptCapacityWaits {name:name.into(),session:session.map(str::to_owned)}).await
    }
    pub async fn begin(&self,name:&str,session:Option<&str>)->Result<u64> {
        self.call(ClientCommand::Begin {name:name.into(),session:session.map(str::to_owned)}).await?
            .as_u64().ok_or_else(||DataFlowError::Invalid("native client request identity".into()))
    }
}

/// Lifecycle commands operate on the original resource/provider owners retained
/// by the exporting extension. Only serialized values cross the versioned ABI.
#[derive(Serialize,Deserialize)]
#[serde(tag="action",rename_all="snake_case",deny_unknown_fields)]
pub enum CleanupCommand {
    Prepare {name:String,session:Option<String>,cancel:bool},
    Release {name:String,session:Option<String>,#[serde(deserialize_with="deserialize_device_streams")] streams:std::collections::HashMap<u32,u64>},
    Finish {name:String,session:Option<String>,cancel:bool,#[serde(deserialize_with="deserialize_device_streams")] streams:std::collections::HashMap<u32,u64>},
}
#[derive(Clone)]
pub struct CleanupBridge {service:Arc<NativeService>}
impl CleanupBridge {
    pub fn execution_contract(&self)->omni_native_runtime::service_abi::ExecutionContract {self.service.execution_contract()}
    pub fn require_native_framework(&self,boundary:&str,allow_model_compute:bool)->std::result::Result<(),String> {
        self.service.require_native_framework(boundary,allow_model_compute)
    }
    pub fn new(service:Arc<NativeService>)->Self {Self {service}}
    pub async fn call(&self,command:CleanupCommand)->Result<Value> {
        let response=self.service.call(&serde_json::to_vec(&command)?).await.ok_or(DataFlowError::Stopping)?.map_err(DataFlowError::Transfer)?;
        match serde_json::from_slice::<Response>(&response)? {
            Response::Ok {data}=>Ok(data),Response::Error {kind,message}=>Err(DataFlowError::from_wire(&kind,message)),
        }
    }
}

// Internally tagged enums buffer JSON fields before decoding their payload.
// Decode JSON object keys explicitly: serde's buffered value deserializer does
// not perform serde_json's numeric-map-key conversion. Preserve stream 0.
fn deserialize_device_streams<'de, D>(deserializer: D) -> std::result::Result<std::collections::HashMap<u32, u64>, D::Error>
where D: serde::Deserializer<'de> {
    struct Streams;
    impl<'de> serde::de::Visitor<'de> for Streams {
        type Value = std::collections::HashMap<u32, u64>;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a map from canonical CUDA device ordinals to stream handles")
        }
        fn visit_map<M: serde::de::MapAccess<'de>>(self, mut map: M) -> std::result::Result<Self::Value, M::Error> {
            let mut streams = std::collections::HashMap::new();
            while let Some((key, stream)) = map.next_entry::<String, u64>()? {
                let device: u32 = key.parse().map_err(serde::de::Error::custom)?;
                if key != device.to_string() {
                    return Err(serde::de::Error::custom("noncanonical CUDA device ordinal"));
                }
                if streams.insert(device, stream).is_some() {
                    return Err(serde::de::Error::custom("duplicate CUDA device ordinal"));
                }
            }
            Ok(streams)
        }
    }
    deserializer.deserialize_map(Streams)
}

#[cfg(test)]
mod cleanup_wire_tests {
    use super::*;
    #[test]
    fn gpu_streams_roundtrip_through_tagged_commands() {
        for streams in [std::collections::HashMap::new(), [(0, 0), (1, u64::MAX)].into()] {
            for command in [
                CleanupCommand::Release { name: "request".into(), session: None, streams: streams.clone() },
                CleanupCommand::Finish { name: "request".into(), session: Some("session".into()), cancel: true, streams: streams.clone() },
            ] {
                let wire = serde_json::to_vec(&command).unwrap();
                let decoded: CleanupCommand = serde_json::from_slice(&wire).unwrap();
                let actual = match decoded {
                    CleanupCommand::Release { streams, .. } | CleanupCommand::Finish { streams, .. } => streams,
                    _ => panic!("wrong lifecycle action"),
                };
                assert_eq!(actual, streams);
            }
        }
    }
    #[test]
    fn invalid_device_streams_are_rejected() {
        for streams in [r#"{"-1":0}"#, r#"{"4294967296":0}"#, r#"{"00":0}"#,
                        r#"{"0":0,"0":1}"#, r#"{"0":-1}"#, r#"{"0":null}"#] {
            let wire = format!(r#"{{"action":"release","name":"request","session":null,"streams":{streams}}}"#);
            assert!(serde_json::from_str::<CleanupCommand>(&wire).is_err(), "{wire}");
        }
    }
}

#[cfg(test)]
mod request_scope_tests {
    use super::*;
    use serde_json::json;
    use std::sync::Mutex;
    struct Provider { capabilities:Value, generation:u64, calls:Arc<Mutex<Vec<Value>>> }
    impl Service for Provider {
        fn call(&self,request:Vec<u8>)->ServiceFuture {
            let request:Value=serde_json::from_slice(&request).unwrap();
            self.calls.lock().unwrap().push(request.clone());
            let data=match request["action"].as_str().unwrap() {
                "capabilities"=>self.capabilities.clone(),"begin"=>json!(self.generation),
                _=>request,
            };
            Box::pin(async move {serde_json::to_vec(&Response::ok(data)).unwrap()})
        }
    }
    fn provider(capabilities:Value,generation:u64)->(ClientBridge,Arc<Mutex<Vec<Value>>>) {
        let calls=Arc::new(Mutex::new(Vec::new()));
        let exported=ExportedService::new(Arc::new(Provider{capabilities,generation,calls:calls.clone()}));
        let service=unsafe {NativeService::import(exported.table(),Arc::new(()))}.unwrap();
        (ClientBridge::new(service),calls)
    }
    #[test]
    fn original_generation_and_provider_are_retained_without_name_resolution() {
        omni_native_runtime::task::block_on(async {
            let caps=serde_json::to_value(ClientCapabilities::named_generations()).unwrap();
            let (client,calls)=provider(caps.clone(),u64::MAX);
            let binding=client.request_binding().await.unwrap();
            let scope=binding.begin("name",Some("session")).await.unwrap();
            assert_eq!(scope.generation(),Some(u64::MAX));
            assert!(scope.matches("name",Some("session")));assert!(!scope.matches("name",None));
            assert!(scope.same_owner(&binding.begin("name",Some("session")).await.unwrap()));
            let (other,_)=provider(caps, u64::MAX);
            assert!(!scope.same_owner(&other.request_binding().await.unwrap().begin("name",Some("session")).await.unwrap()));
            drop(binding);drop(client);
            assert_eq!(scope.interrupt_capacity_waits().await.unwrap(),json!({
                "action":"interrupt_generation_capacity_waits","name":"name","session":"session","generation":u64::MAX}));
            assert_eq!(calls.lock().unwrap().iter().filter(|r|r["action"]=="capabilities").count(),1);
        });
    }
    #[test]
    fn no_physical_resources_does_not_turn_begin_counter_into_mm_identity() {
        omni_native_runtime::task::block_on(async {
            let (client,calls)=provider(serde_json::to_value(ClientCapabilities::no_physical_resources()).unwrap(),u64::MAX);
            let scope=client.request_binding().await.unwrap().begin("name",None).await.unwrap();
            assert_eq!(scope.generation(),None);
            assert_eq!(scope.interrupt_capacity_waits().await.unwrap(),json!({"action":"interrupt_capacity_waits","name":"name","session":null}));
            assert_eq!(calls.lock().unwrap().len(),3,"actual provider callback must run");
        });
    }
    #[test]
    fn disconnect_observation_rejects_non_boolean_and_unadvertised_protocol() {
        omni_native_runtime::task::block_on(async {
            // This request-only provider echoes unknown commands; neither
            // truthiness nor a successful ABI call proves support.
            let (client,calls)=provider(serde_json::to_value(ClientCapabilities::named_generations()).unwrap(),1);
            assert!(client.require_disconnect_observation().await.is_err());
            assert!(client.wait_disconnect().await.is_err());
            let calls=calls.lock().unwrap();
            assert_eq!(calls.len(),2);
            assert_eq!(calls[0]["action"],"disconnect_capabilities");
            assert_eq!(calls[1]["action"],"wait_disconnect_v1");
        });
    }
    #[test]
    fn unsupported_capability_and_invalid_generation_fail_without_legacy_fallback() {
        omni_native_runtime::task::block_on(async {
            for caps in [Value::Null,json!({"command_protocol":2,"request_scope":"named_generation_v1"}),
                json!({"command_protocol":1,"request_scope":"unknown"}),
                json!({"command_protocol":1,"request_scope":"named_generation_v1","extra":true})] {
                let (client,calls)=provider(caps,1);assert!(client.request_binding().await.is_err());
                assert_eq!(calls.lock().unwrap().len(),1,"failed negotiation must not begin or fallback");
            }
            let (client,calls)=provider(serde_json::to_value(ClientCapabilities::named_generations()).unwrap(),0);
            assert!(client.request_binding().await.unwrap().begin("name",None).await.is_err());
            assert_eq!(calls.lock().unwrap().len(),2);
        });
    }
}
