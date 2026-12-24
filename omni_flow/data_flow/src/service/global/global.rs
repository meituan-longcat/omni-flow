//! Request-held ready local pages; wire types have no raw pointers or fences.
use crate::{global_param::{request_refs::{GlobalRequestRefs,PageRef},transfers::PhysicalTransfers},
    lifecycle::OwnerToken,types::{DataFlowError,Result}};
use serde::Deserialize;
use serde_json::{json,Value};
use std::sync::{Arc,atomic::AtomicBool};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PageItem { pub resource: String, pub component: String, pub page_id: u64, pub pool: String }
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrefixComponent {
    pub resource:String,pub component:String,pub pool:String,
    #[serde(default)]
    pub page_stripe:Option<super::models::PageStripe>,
}
#[derive(Deserialize)]
#[serde(tag="operation",rename_all="snake_case",deny_unknown_fields)]
pub enum GlobalRequest {
    AcquireCommonPrefix {owner:OwnerToken,request:u64,components:Vec<PrefixComponent>,page_ids:Vec<u64>},
    Acquire {owner:OwnerToken,request:u64,items:Vec<PageItem>},
    Read {owner:OwnerToken,request:u64,items:Vec<PageItem>},
}
pub(super) async fn dispatch(store:&GlobalRequestRefs, requests:&PhysicalTransfers, request:GlobalRequest,
    max_frame_bytes:usize, resolve:impl Fn(PageItem)->Result<PageRef>) -> Result<Value> {
    let (owner,request,items,read)=match request {
        GlobalRequest::AcquireCommonPrefix {owner,request,components,page_ids}=> {
            if components.is_empty() || components.len()>super::models::MAX_MODEL_COMPONENTS || components.len().checked_mul(page_ids.len()).is_none_or(|n|n>1_048_576) {
                return Err(DataFlowError::Invalid("global prefix batch".into()));
            }
            let groups=components.into_iter().map(|c| {
                let (template,key)=resolve(PageItem {resource:c.resource,component:c.component,pool:c.pool,page_id:0})?;
                Ok(page_ids.iter().map(|id| {let mut page=template.clone();page.page_id=*id;(page,key.clone())}).collect())
            }).collect::<Result<Vec<Vec<_>>>>()?;
            let scope=requests.request_scopes(&[(owner,request)])?.remove(0);
            return Ok(json!({"matched":store.acquire_common_prefix(&scope,&groups)?}));
        },
        GlobalRequest::Acquire {owner,request,items}=>(owner,request,items,false),
        GlobalRequest::Read {owner,request,items}=>(owner,request,items,true),
    };
    if items.is_empty() || items.len()>256 { return Err(DataFlowError::Invalid("global reference batch".into())); }
    let items=items.into_iter().map(resolve).collect::<Result<Vec<_>>>()?;
    let scope=requests.request_scopes(&[(owner,request)])?.remove(0);
    if read {
        let refs=store.borrow_batch(&scope,&items)?;
        let bytes=refs.iter().try_fold(0usize,|n,r|n.checked_add(r.bytes()))
            .ok_or_else(||DataFlowError::Invalid("global read size overflow".into()))?;
        // Worst-case JSON byte arrays: 3 digits + comma per byte, plus arrays
        // and a bounded response envelope. Check before copying any bytes.
        let limit=max_frame_bytes.saturating_sub(128+3*refs.len())/4;
        if bytes>limit { return Err(DataFlowError::Invalid("global read response exceeds frame".into())); }
        let ready=refs.iter().map(|r| {scope.check()?;r.try_read()}).collect::<Result<Vec<_>>>()?;
        let pending=ready.iter().any(Option::is_none);
        let read = move || {
            // This closure owns every borrowed pin until physical return,
            // including when its Future observer is dropped or cancelled.
            let pages=refs.iter().zip(ready).map(|(r,ready)| {scope.check()?;match ready {Some(bytes)=>Ok(bytes),None=>r.read()}}).collect::<Result<Vec<_>>>()?;
            scope.check()?;
            Ok(json!({"pages":pages}))
        };
        if pending {
            omni_native_runtime::io::submit_blocking(read)?.await
                .ok_or_else(||DataFlowError::Transfer("native read completion unavailable".into()))?
        } else {
            // Confirmed inline reads need no executor hop.
            read()
        }
    } else {
        let refs=store.acquire_batch(&scope,&items)?;
        Ok(json!({"bytes":refs.iter().map(|r|r.bytes()).collect::<Vec<_>>()}))
    }
}
struct Scope {store:Arc<GlobalRequestRefs>,owner:OwnerToken}
impl Drop for Scope {fn drop(&mut self) {let _=self.store.close_owner(self.owner);}}
pub(super) fn bind(store:Arc<GlobalRequestRefs>,owner:OwnerToken,closed:Arc<AtomicBool>) -> Result<Box<dyn Send+Sync>> {
    store.bind_owner(owner,closed)?;Ok(Box::new(Scope {store,owner}))
}

#[cfg(test)]
#[path="global_tests.rs"]
mod tests;
