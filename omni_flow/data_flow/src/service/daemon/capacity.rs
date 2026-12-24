//! Startup capacity quorum. No tensor allocation, worker or blocking wait.
//! Clients poll; their canonical request scopes remove abandoned proposals.
use crate::{lifecycle::RequestScope,types::{DataFlowError,Result}};
use parking_lot::Mutex;
use serde::Deserialize;
use serde_json::{json,Value};
use std::{collections::HashMap,sync::{Arc,Weak},time::{Duration,Instant}};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapacityRequest {
    pub owner:crate::lifecycle::OwnerToken,pub request:u64,pub name:String,pub page_size:usize,
    pub proposed_page_count:usize,pub expected_member_count:usize,pub member_id:String,
}
struct Vote {scope:Weak<RequestScope>,pages:usize}
struct Group {page_size:usize,expected:usize,created_at:Instant,votes:HashMap<String,Vote>,finalized:Option<usize>}
pub(super) struct CapacityQuorums {groups:Mutex<HashMap<String,Group>>,limit:usize,quorum_timeout:Duration}
impl CapacityQuorums {
    /// Called only after explicit final registration retirement has confirmed
    /// all associated physical backing teardown. Scope exit alone never calls it.
    pub fn retire_registration(&self,names:&[String]) {let mut groups=self.groups.lock();for name in names {groups.remove(name);}}
    pub fn new(limit:usize,quorum_timeout:Duration)->Self {
        Self {groups:Mutex::new(HashMap::new()),limit,quorum_timeout:quorum_timeout.max(Duration::from_millis(1))}
    }
    pub fn vote(&self,request:CapacityRequest,scope:Arc<RequestScope>)->Result<Value> {
        scope.check()?;
        if request.name.is_empty() || request.name.len()>512 || request.member_id.is_empty() || request.member_id.len()>512
            || request.page_size==0 || request.page_size>1_048_576 || request.proposed_page_count==0 || request.proposed_page_count>1_048_576
            || request.expected_member_count==0 || request.expected_member_count>1024 {return Err(DataFlowError::Invalid("capacity quorum proposal".into()));}
        let mut groups=self.groups.lock();
        let now=Instant::now();
        // Finalized geometry survives ordinary model/owner exit. Only explicit
        // registration retirement after actual backing teardown may remove it;
        // live shared pools cannot safely grow/shrink.
        for group in groups.values_mut().filter(|g|g.finalized.is_none()) {
            group.votes.retain(|_,v|v.scope.upgrade().is_some_and(|s|s.check().is_ok()));
        }
        let request_expired=groups.get(&request.name).is_some_and(|g|
            g.finalized.is_none()
                && now.duration_since(g.created_at)>=self.quorum_timeout
                && g.votes.contains_key(&request.member_id));
        groups.retain(|_,g| {
            g.finalized.is_some()
                || (!g.votes.is_empty() && now.duration_since(g.created_at)<self.quorum_timeout)
        });
        if request_expired {
            return Err(DataFlowError::Busy(format!(
                "capacity quorum '{}' timed out after {:?} waiting for missing members",
                request.name, self.quorum_timeout
            )));
        }
        if !groups.contains_key(&request.name) && groups.len()>=self.limit {return Err(DataFlowError::Exhausted("capacity quorum groups".into()));}
        let group=groups.entry(request.name).or_insert(Group {page_size:request.page_size,expected:request.expected_member_count,created_at:now,votes:HashMap::new(),finalized:None});
        if group.page_size!=request.page_size || group.expected!=request.expected_member_count {return Err(DataFlowError::Invalid("capacity quorum schema/participants changed".into()));}
        if let Some(pages)=group.finalized {
            if request.proposed_page_count<pages {return Err(DataFlowError::Invalid("proposal below already finalized physical capacity".into()));}
            return Ok(json!({"finalized":true,"page_size":group.page_size,"page_count":pages,"member_count":group.expected,"expected_member_count":group.expected}));
        }
        if let Some(vote)=group.votes.get(&request.member_id) {
            if vote.pages!=request.proposed_page_count || vote.scope.upgrade().is_none_or(|s|!Arc::ptr_eq(&s,&scope)) {return Err(DataFlowError::Invalid("live member changed capacity or owner".into()));}
        }else{group.votes.insert(request.member_id,Vote {scope:Arc::downgrade(&scope),pages:request.proposed_page_count});}
        scope.check()?;
        if group.votes.len()==group.expected {group.finalized=group.votes.values().map(|v|v.pages).min();}
        Ok(json!({"finalized":group.finalized.is_some(),"page_size":group.page_size,"page_count":group.finalized,
            "member_count":group.votes.len(),"expected_member_count":group.expected}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn scope(request: u64) -> Arc<RequestScope> {
        Arc::new(RequestScope::new(
            crate::lifecycle::OwnerToken { epoch: 1, id: 1 },
            request,
            Arc::new(AtomicBool::new(false)),
        ))
    }

    #[test]
    fn incomplete_quorum_expires_cleanly_and_allows_fresh_restart() {
        let quorums = CapacityQuorums::new(4, Duration::from_millis(25));
        let s1 = scope(1);
        let first = quorums
            .vote(
                CapacityRequest {
                    owner: crate::lifecycle::OwnerToken { epoch: 1, id: 1 },
                    request: 1,
                    name: "tp2-group".into(),
                    page_size: 16,
                    proposed_page_count: 100,
                    expected_member_count: 2,
                    member_id: "rank0".into(),
                },
                s1.clone(),
            )
            .unwrap();
        assert_eq!(first["finalized"], false);
        std::thread::sleep(Duration::from_millis(40));
        let err = quorums
            .vote(
                CapacityRequest {
                    owner: crate::lifecycle::OwnerToken { epoch: 1, id: 1 },
                    request: 1,
                    name: "tp2-group".into(),
                    page_size: 16,
                    proposed_page_count: 100,
                    expected_member_count: 2,
                    member_id: "rank0".into(),
                },
                s1,
            )
            .unwrap_err();
        assert!(matches!(err, DataFlowError::Busy(_)));

        let s2 = scope(2);
        let s3 = scope(3);
        let r0 = quorums
            .vote(
                CapacityRequest {
                    owner: crate::lifecycle::OwnerToken { epoch: 1, id: 1 },
                    request: 2,
                    name: "tp2-group".into(),
                    page_size: 16,
                    proposed_page_count: 120,
                    expected_member_count: 2,
                    member_id: "rank0".into(),
                },
                s2.clone(),
            )
            .unwrap();
        assert_eq!(r0["finalized"], false);
        let r1 = quorums
            .vote(
                CapacityRequest {
                    owner: crate::lifecycle::OwnerToken { epoch: 1, id: 1 },
                    request: 3,
                    name: "tp2-group".into(),
                    page_size: 16,
                    proposed_page_count: 96,
                    expected_member_count: 2,
                    member_id: "rank1".into(),
                },
                s3.clone(),
            )
            .unwrap();
        assert_eq!(r1["finalized"], true);
        assert_eq!(r1["page_count"], 96);
        drop((s2, s3));
    }
}
