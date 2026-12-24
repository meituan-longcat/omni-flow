//! Startup declarations shared through the original provider catalog.
use std::sync::Arc;
use omni_flow_data_flow_v2::{sdk::RpcClient,service::models::NativeKvConfig,Result,DataFlowError};
#[derive(Clone)]
pub(crate) struct PublicationRoster {pub client:Arc<RpcClient>,pub kv:Vec<NativeKvConfig>}
impl PublicationRoster {
    pub(crate) fn same(&self,other:&Self)->Result<bool> {
        Ok(Arc::ptr_eq(&self.client,&other.client) && serde_json::to_value(&self.kv)?==serde_json::to_value(&other.kv)?)
    }
    pub(crate) fn owner(&self,key:&(String,String),request:u64,client:&Arc<RpcClient>)
        ->Result<Arc<omni_flow_data_flow_v2::sdk::publication_owner::NativePublicationOwner>> {
        if !Arc::ptr_eq(&self.client,client) {return Err(DataFlowError::Invalid("provider roster belongs to another native client".into()));}
let owner=client.publication_owner(&key.0,Some(&key.1),request,self.kv.clone())?;
Ok(owner)
    }
}
