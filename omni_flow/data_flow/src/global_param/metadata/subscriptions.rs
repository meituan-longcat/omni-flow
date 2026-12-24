//! Optional schema projections for sequence subscriptions. Ordinary page
//! publication and preload do not require a session document or this registry.
use super::redis::RedisMetadata;
use crate::{global_param::replicas::PageIdentity,types::{DataFlowError,Result}};
use std::{collections::BTreeMap,future::Future,pin::Pin,sync::Arc};

/// Borrowed immutable page sequences: schema adapters do not copy full manifests
/// just to announce a changed tail. They own no transfer or lifetime machinery.
pub(crate) trait PageStream {fn len(&self)->usize;fn page(&self,index:usize)->&PageIdentity;}
pub(crate) trait PageSequence:Send+Sync {
    fn visit(&self,visitor:&mut dyn FnMut(&str,&str,&dyn PageStream));
}
#[derive(Clone)]
pub(crate) struct SequenceNotice {
    pub parameter:String,pub session:String,pub version:u64,pub data:Arc<dyn PageSequence>,
}
pub(crate) type SequenceDiscovery=for<'a> fn(&'a RedisMetadata,&'a str,&'a str,u64)
    ->Pin<Box<dyn Future<Output=Result<Option<SequenceNotice>>>+Send+'a>>;
#[derive(Default)]
pub(super) struct Schemas {entries:BTreeMap<String,SequenceDiscovery>}
impl RedisMetadata {
    pub(crate) fn register_sequence_discovery(&self,parameter:&str,discovery:SequenceDiscovery)->Result<()> {
        let mut schemas=self.sequence_schemas.lock();
        if let Some(previous)=schemas.entries.get(parameter) {
            if !std::ptr::fn_addr_eq(*previous,discovery) {return Err(DataFlowError::Invalid("sequence discovery schema changed".into()));}
        } else {schemas.entries.insert(parameter.into(),discovery);}
        Ok(())
    }
    pub(crate) async fn discover_sequence(&self,parameter:&str,session:&str,version:u64)->Result<Option<SequenceNotice>> {
        let discovery=self.sequence_schemas.lock().entries.get(parameter).copied();
        match discovery {Some(discovery)=>discovery(self,parameter,session,version).await,None=>Ok(None)}
    }
}
