//! Narrow cross-extension control of the original process profiler. The
//! profiler's native worker owns scheduling; Torch profiler calls are explicit
//! numerical instrumentation, never framework resource callbacks.
use super::{ProcessProfiler,collector};
use omni_native_runtime::service_abi::{ExecutionContract,Service,ServiceFuture};
use serde::Deserialize;
use serde_json::{Value,json};

pub(super) struct ProfilerService(pub ProcessProfiler);
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Command {version:u32,operation:String,body:Value,role:String}
fn validate(request:&[u8])->Result<Command,String> {
    let value:Command=serde_json::from_slice(request).map_err(|error|error.to_string())?;
    if value.version!=1 || value.operation!="control" || !value.body.is_object() || value.role.is_empty() {
        return Err("unsupported process profiler service protocol".into());
    }
    Ok(value)
}
impl Service for ProfilerService {
    fn execution_contract(&self)->ExecutionContract {ExecutionContract::MODEL_COMPUTE}
    fn call(&self,request:Vec<u8>)->ServiceFuture {
        let profiler=self.0.clone();
        Box::pin(async move {
            let result=match validate(&request) {
                Err(error)=>json!({"version":1,"success":false,"message":error}),
                Ok(command)=>{
                    let mut result=profiler.control_async(command.body,command.role).await;
                    // This is the original process identity, not a Python
                    // callback or inferred role/rank identity.
                    if let Some(object)=result.as_object_mut() {
                        object.insert("process".into(),collector::process_identity());
                        object.insert("version".into(),Value::from(1));
                    }
                    result
                }
            };
            // serde_json::Value always has a finite representable encoding.
            serde_json::to_vec(&result).expect("profiler response Value")
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn profiler_protocol_rejects_unversioned_and_unknown_fields_before_worker_start() {
        for bytes in [br#"{"version":2,"operation":"control","body":{},"role":"worker"}"#.as_slice(),
            br#"{"version":1,"operation":"control","body":{},"role":"worker","callback":true}"#,
            br#"{"version":1,"operation":"control","body":[],"role":"worker"}"#] {
            assert!(validate(bytes).is_err());
        }
        assert!(validate(br#"{"version":1,"operation":"control","body":{"action":"status"},"role":"worker"}"#).is_ok());
    }
}
