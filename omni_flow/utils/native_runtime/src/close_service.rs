//! Deferred physical close over the shared byte-only service ABI.
//! Providers retain their original owner and retry policy; this adds neither.
use crate::service_abi::{ExecutionContract,ExportedService,NativeService,Service,ServiceFuture};
use std::{future::Future,pin::Pin,sync::Arc};
pub type CloseFuture=Pin<Box<dyn Future<Output=Result<(),String>>+Send>>;
pub type Close=Arc<dyn Fn()->CloseFuture+Send+Sync>;
const REQUEST:&[u8]=b"omni.physical-close.v1";
struct Provider(Close);
impl Service for Provider {
    fn execution_contract(&self)->ExecutionContract {ExecutionContract::NATIVE}
    fn call(&self,request:Vec<u8>)->ServiceFuture {
        let close=self.0.clone();
        Box::pin(async move {
            let result=if request==REQUEST {close().await} else {Err("unsupported physical close protocol".into())};
            match result {Ok(())=>vec![0],Err(error)=>{let mut reply=vec![1];reply.extend_from_slice(error.as_bytes());reply}}
        })
    }
}
pub fn export(close:Close)->ExportedService {ExportedService::new(Arc::new(Provider(close)))}
pub fn bind(service:Arc<NativeService>)->Result<Close,String> {
    service.require_native_framework("physical close",false)?;
    Ok(Arc::new(move || {let service=service.clone();Box::pin(async move {
        let bytes=service.call(REQUEST).await.ok_or("physical close owner stopped")??;
        match bytes.as_slice() {
            [0]=>Ok(()),[1,message @ ..]=>Err(std::str::from_utf8(message).map_err(|e|e.to_string())?.to_owned()),
            _=>Err("invalid physical close receipt".into()),
        }
    })}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize,Ordering};
    #[test]
    fn deferred_close_retains_original_provider_and_rejects_unknown_protocol() {
        let calls=Arc::new(AtomicUsize::new(0));let original=calls.clone();
        let provider=export(Arc::new(move || {let calls=original.clone();Box::pin(async move {
            calls.fetch_add(1,Ordering::SeqCst);Ok(())
        })}));
        let service=unsafe {NativeService::import(provider.table(),Arc::new(()))}.unwrap();
        let close=bind(service.clone()).unwrap();drop(provider);
        assert_eq!(calls.load(Ordering::SeqCst),0);
        crate::task::block_on(async {
            let reply=service.call(b"omni.physical-close.v0").await.unwrap().unwrap();
            assert_eq!(reply[0],1);assert_eq!(calls.load(Ordering::SeqCst),0);
            close().await.unwrap();assert_eq!(calls.load(Ordering::SeqCst),1);
        });
    }
    #[test]
    fn failure_receipt_is_not_physical_completion() {
        let provider=export(Arc::new(||Box::pin(async {Err("live view prevents physical close".into())})));
        let close=bind(unsafe {NativeService::import(provider.table(),Arc::new(()))}.unwrap()).unwrap();
        assert_eq!(crate::task::block_on(close()).unwrap_err(),"live view prevents physical close");
    }
}
