//! Native framework-release handshake over the existing admission owner.
use crate::admission::{Admission,Lease};
use omni_native_runtime::lifecycle_protocol::{Command,Envelope,Response,PROTOCOL};
use omni_flow_data_flow_v2::{DataFlowError,Result};
use omni_native_runtime::service_abi::{Service,ServiceFuture};
use std::{collections::HashMap,sync::{Arc,Mutex}};
#[derive(Default)]
struct Tickets {next:u64,leases:HashMap<u64,Arc<Lease>>}
#[derive(Clone)]
pub struct FrameworkRelease {admission:Admission,tickets:Arc<Mutex<Tickets>>}
impl FrameworkRelease {
    pub fn new(admission:Admission)->Self {Self {admission,tickets:Arc::new(Mutex::new(Tickets::default()))}}
    async fn call_owned(&self,command:Command)->Result<Response> {
        Ok(match command {
            Command::Describe=>Response::Capabilities {protocol:PROTOCOL.into()},
            Command::Begin {session,request}=>{
                let lease=self.admission.begin_framework_release(&session,&request).await?;
                let ticket=if let Some(lease)=lease {
                    if lease.status().poisoned {return Err(DataFlowError::Quarantined("generate physical drain is unconfirmed".into()));}
                    let mut tickets=self.tickets.lock().unwrap();
                    if let Some((&id,_))=tickets.leases.iter().find(|(_,old)|Arc::ptr_eq(old,&lease)){Some(id)}else {
                        let id=tickets.next.checked_add(1).ok_or_else(||DataFlowError::Invalid("framework release ticket exhausted".into()))?;
                        tickets.next=id;tickets.leases.insert(id,lease);Some(id)
                    }
                }else{None};
                Response::Ready {ticket}
            }
            Command::Complete {ticket}=>{
                let mut tickets=self.tickets.lock().unwrap();
                let lease=tickets.leases.get(&ticket).ok_or_else(||DataFlowError::Stale("framework release ticket absent".into()))?;
                if !self.admission.framework_done_owned(lease)? {
                    return Err(DataFlowError::Quarantined("captured generation cannot release admission".into()));
                }
                tickets.leases.remove(&ticket);
                Response::Completed
            }
        })
    }
}
impl Service for FrameworkRelease {
    fn call(&self,bytes:Vec<u8>)->ServiceFuture {
        let owner=self.clone();Box::pin(async move {
            let result=async {
                let envelope:Envelope=serde_json::from_slice(&bytes)?;
                if envelope.protocol!=PROTOCOL {return Err(DataFlowError::Invalid("compute release protocol mismatch".into()));}
                owner.call_owned(envelope.body).await
            }.await;
            serde_json::to_vec(&result.unwrap_or_else(|e|Response::Rejected {error:e.to_string()})).expect("release JSON")
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn acquire(owner:&Admission)->Arc<Lease> {owner.try_acquire("s","g").unwrap().unwrap().adopt()}
    #[test]
    fn retry_uses_original_ticket_and_stale_completion_cannot_release_successor() {
        omni_native_runtime::task::block_on(async {
            let admission=Admission::default();let first=acquire(&admission);
            admission.backend_done(&first,true).unwrap();
            let service=FrameworkRelease::new(admission.clone());
            let begin=||Command::Begin {session:"s".into(),request:"g".into()};
            let Response::Ready {ticket:Some(ticket)}=service.call_owned(begin()).await.unwrap() else {panic!()};
            let Response::Ready {ticket:Some(retry)}=service.call_owned(begin()).await.unwrap() else {panic!()};
            assert_eq!(ticket,retry);assert!(admission.try_acquire("s","g").unwrap().is_none());
            service.call_owned(Command::Complete {ticket}).await.unwrap();
            let second=acquire(&admission);
            assert!(service.call_owned(Command::Complete {ticket}).await.is_err());
            assert!(admission.current(&second).unwrap());assert!(!second.status().released);
            admission.backend_done(&second,true).unwrap();
            let Response::Ready {ticket:Some(next)}=service.call_owned(begin()).await.unwrap() else {panic!()};
            assert_ne!(next,ticket);service.call_owned(Command::Complete {ticket:next}).await.unwrap();
        });
    }
    #[test]
    fn late_poison_does_not_reopen_admission_or_discard_the_release_ticket() {
        omni_native_runtime::task::block_on(async {
            let admission=Admission::default();let lease=acquire(&admission);
            admission.backend_done(&lease,true).unwrap();
            let service=FrameworkRelease::new(admission.clone());
            let Response::Ready {ticket:Some(ticket)}=service.call_owned(Command::Begin {session:"s".into(),request:"g".into()}).await.unwrap() else {panic!()};
            admission.poison(&lease).unwrap();
            assert!(service.call_owned(Command::Complete {ticket}).await.is_err());
            assert!(service.tickets.lock().unwrap().leases.contains_key(&ticket));
            assert!(admission.current(&lease).unwrap());
        });
    }
}
