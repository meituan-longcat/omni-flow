//! Session activation uses the original host authority and request DAG.
use super::*;
use crate::{lifecycle::RequestScope,global_param::{request_refs::GlobalRequestRefs,
    transfers::NativeRequestOperation,metadata::redis::SessionSubscriber},
    service::resource_prepare::ResourceSessionActivation};

struct SessionActivation {
    scope:Arc<RequestScope>,metadata:Arc<RedisMetadata>,refs:Arc<GlobalRequestRefs>,
    replicas:Arc<ReplicaStore>,endpoint:String,ipc:String,
    declaration:ResourceSessionActivation,after:Vec<u64>,
}
impl SessionActivation {
    async fn activate(&self,ensure:bool)->Result<SessionSubscriber> {
        let trace=crate::util::ttft_diagnostics_enabled();
        let t0=trace.then(std::time::Instant::now);
        self.scope.check()?;
        let owner=self.scope.owner();let request=self.scope.request();
        let session=&self.declaration.session;
        let subscriber=self.metadata.local_request_subscriber(session,&self.endpoint,owner,request)
            .unwrap_or(SessionSubscriber {endpoint:self.endpoint.clone(),epoch:owner.epoch,owner:owner.id,request,
                role:"runtime".into(),ipc:self.ipc.clone()});
        let t1=trace.then(std::time::Instant::now);
        let snapshot=self.refs.request_page_snapshot(&self.scope)?;
        let t2=trace.then(std::time::Instant::now);
        if ensure {self.metadata.ensure_session_service_with_snapshot(session,&subscriber,&self.scope,&self.replicas,&self.declaration.service_id,Some(snapshot)).await?;}
        else {self.metadata.activate_session_service_with_snapshot(session,&subscriber,&self.scope,&self.replicas,&self.declaration.service_id,Some(snapshot)).await?;}
        if let (Some(t0),Some(t1),Some(t2))=(t0,t1,t2) {
            let now=std::time::Instant::now();
            eprintln!("[ttft.v2.session.activate] request={} subs_ms={:.3} snap_ms={:.3} ensure_ms={:.3} total_ms={:.3}",
                request,
                t1.duration_since(t0).as_secs_f64()*1000.0,
                t2.duration_since(t1).as_secs_f64()*1000.0,
                now.duration_since(t2).as_secs_f64()*1000.0,
                now.duration_since(t0).as_secs_f64()*1000.0);
        }
        self.scope.check()?;
        Ok(subscriber)
    }
}
impl NativeRequestOperation for SessionActivation {
    fn scope(&self)->&Arc<RequestScope> {&self.scope}
    fn priority(&self)->crate::global_param::transfers::NativeOperationPriority {
        crate::global_param::transfers::NativeOperationPriority::ResourceAdmission
    }
    fn identity(&self)->Result<Value> {Ok(json!({"kind":"session_activation","declaration":self.declaration}))}
    fn dependencies(&self)->Vec<u64> {self.after.clone()}
    fn execute(&self)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<Value>>+Send+'_>> {
        Box::pin(async move {self.activate(true).await?;Ok(json!({"activated":true}))})
    }
}
fn activation(runtime:&ServiceRuntime,scope:Arc<RequestScope>,declaration:ResourceSessionActivation,after:Vec<u64>)->Result<SessionActivation> {
    if declaration.session.is_empty() || declaration.session.len()>4096 || declaration.service_id.is_empty() || declaration.service_id.len()>4096 {
        return Err(DataFlowError::Invalid("preparation session/service identity".into()));
    }
    Ok(SessionActivation {scope,metadata:runtime.metadata.clone(),refs:runtime.global_refs.clone(),replicas:runtime.replicas.clone(),
        endpoint:runtime.config.endpoint.clone(),ipc:runtime.config.socket.display().to_string(),declaration,after})
}
pub(super) fn preparation_activation(runtime:&ServiceRuntime,scope:Arc<RequestScope>,declaration:&ResourceSessionActivation,after:Vec<u64>)->Result<Arc<dyn NativeRequestOperation>> {
    Ok(Arc::new(activation(runtime,scope,declaration.clone(),after)?))
}
pub(super) async fn activate_session(runtime:&ServiceRuntime,scope:Arc<RequestScope>,session:String,service_id:String,ensure:bool)->Result<SessionSubscriber> {
    activation(runtime,scope,ResourceSessionActivation {operation:0,session,service_id},vec![])?.activate(ensure).await
}
