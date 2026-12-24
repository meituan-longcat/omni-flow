//! Bounded row borrowing on the existing request owner. This index owns no
//! allocation: original tensor grants retain all physical fences and storage.
use super::*;
use serde_json::{json, Value};

#[derive(Clone,Debug,PartialEq,Eq,serde::Serialize,serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointStagingDeclaration {
    pub rows:usize, pub participants:Vec<u32>, pub first_end:u64, pub stride:u64,
    #[serde(default)] pub lookahead:u64,
    /// Immutable admitted identity, retained by the original request only.
    /// Workers receive its length, never this payload, and report suffix rows.
    #[serde(default)] pub identity_prefix:Vec<String>,
}
#[derive(Default)]
struct Row { end:u64, claimed:HashSet<u32>, completed:HashSet<u32>, hashes:Option<Vec<String>>, delivered:bool }
pub(super) struct Staging {
    stream:u64, declaration:CheckpointStagingDeclaration, rows:Vec<Row>, closed:bool, aborted:bool,
}
impl Staging {
    fn check_stream(&self,stream:u64)->Result<()> {
        if self.stream!=stream {return Err(DataFlowError::Stale("checkpoint staging stream changed".into()));}
        Ok(())
    }
    fn row(&self,end:u64)->Result<usize> {
        let d=&self.declaration;
        if end<d.first_end || (end-d.first_end)%d.stride!=0 {
            return Err(DataFlowError::Invalid("checkpoint staging endpoint alignment".into()));
        }
        Ok(((end-d.first_end)/d.stride % d.rows as u64) as usize)
    }
}
impl PhysicalTransfers {
    pub fn register_checkpoint_staging(&self,owner:OwnerToken,request:u64,stream:u64,declaration:CheckpointStagingDeclaration)->Result<Value> {
        if !(1..=1024).contains(&declaration.rows) || declaration.participants.is_empty()
            || declaration.participants.len()>256 || declaration.participants.iter().collect::<HashSet<_>>().len()!=declaration.participants.len()
            || declaration.first_end==0 || declaration.stride==0 || declaration.lookahead>256
            || declaration.identity_prefix.iter().any(|v|v.is_empty() || v.len()>128) {
            return Err(DataFlowError::Invalid("checkpoint staging geometry/participants".into()));
        }
        self.request_scopes(&[(owner,request)])?;
        let mut state=self.shared.state.lock();self.check_submission(&state,owner,request,&[])?;
        let record=state.owners.get_mut(&owner.id).unwrap().requests.get_mut(&request).unwrap();
        if record.cancelled {return Err(DataFlowError::Cancelled);}
        if stream==0 {return Err(DataFlowError::Invalid("checkpoint staging requires a nonzero stream".into()));}
        if let Some(old)=&record.checkpoint_staging {
            if stream<old.stream {return Err(DataFlowError::Stale("checkpoint staging stream retired".into()));}
            if stream==old.stream && old.declaration!=declaration {
                return Err(DataFlowError::Invalid("checkpoint staging declaration changed".into()));
            }
            if stream>old.stream && (!old.closed || old.aborted
                || old.rows.iter().any(|row|!row.claimed.is_empty() || row.delivered)) {
                return Err(DataFlowError::Busy("previous checkpoint staging stream has not drained".into()));
            }
        }
        if record.checkpoint_staging.as_ref().is_none_or(|old|old.stream!=stream) {
            record.checkpoint_staging=Some(Staging {stream,rows:(0..declaration.rows).map(|_|Row::default()).collect(),
                declaration:declaration.clone(),closed:false,aborted:false});
        }
        let mut descriptor=serde_json::to_value(&declaration)
            .map_err(|error|DataFlowError::Invalid(error.to_string()))?;
        descriptor.as_object_mut().unwrap().remove("identity_prefix");
        drop(state);self.shared.events.notify();
        Ok(json!({"owner":owner,"request":request,"stream":stream,"declaration":descriptor,
            "identity_prefix_len":declaration.identity_prefix.len()}))
    }
    pub async fn acquire_checkpoint_staging(&self,owner:OwnerToken,request:u64,stream:u64,participant:u32,end:u64)->Result<Value> {
        loop {
            let observed=self.shared.events.observe();
            {
                let mut state=self.shared.state.lock();self.check_owner(&state,owner)?;
                let record=state.owners.get_mut(&owner.id).and_then(|o|o.requests.get_mut(&request))
                    .ok_or_else(||DataFlowError::Stale("checkpoint staging request absent".into()))?;
                if record.cancelled || record.releasing || record.released {return Err(DataFlowError::Cancelled);}
                let staging=record.checkpoint_staging.as_mut().ok_or_else(||DataFlowError::Invalid("checkpoint staging not registered".into()))?;
                staging.check_stream(stream)?;
                if staging.aborted {return Err(DataFlowError::Cancelled);}
                if staging.closed {return Err(DataFlowError::Stale("checkpoint staging admission closed".into()));}
                if !staging.declaration.participants.contains(&participant) {return Err(DataFlowError::Invalid("checkpoint staging participant".into()));}
                let index=staging.row(end)?;let row=&mut staging.rows[index];
                if row.claimed.is_empty() || row.end==end {
                    if (row.claimed.is_empty() && row.end>=end) || row.completed.contains(&participant) || row.delivered {
                        return Err(DataFlowError::Stale("checkpoint staging endpoint already consumed".into()));
                    }
                    if row.claimed.is_empty() {row.end=end;row.hashes=None;row.completed.clear();row.delivered=false;}
                    row.claimed.insert(participant);
                    return Ok(json!({"end":end,"row":index}));
                }
                if row.end>end {return Err(DataFlowError::Stale("checkpoint staging endpoint moved forward".into()));}
            }
            self.shared.events.wait_changed_async(observed).await;
        }
    }
    /// Complete only after the worker's original output-copy fence joined.
    /// Hashes authorize an accepted endpoint; capture alone never authorizes it.
    pub fn complete_checkpoint_staging(&self,owner:OwnerToken,request:u64,stream:u64,participant:u32,end:u64,hashes:Option<Vec<String>>)->Result<Value> {
        let mut state=self.shared.state.lock();self.check_owner(&state,owner)?;
        let record=state.owners.get_mut(&owner.id).and_then(|o|o.requests.get_mut(&request))
            .ok_or_else(||DataFlowError::Stale("checkpoint staging request absent".into()))?;
        let staging=record.checkpoint_staging.as_mut().ok_or_else(||DataFlowError::Invalid("checkpoint staging not registered".into()))?;
        staging.check_stream(stream)?;
        let index=staging.row(end)?;let row=&mut staging.rows[index];
        if row.end!=end || !row.claimed.contains(&participant) {return Err(DataFlowError::Stale("checkpoint staging completion lacks row ownership".into()));}
        if let Some(hashes)=hashes {
            if end.checked_add(staging.declaration.lookahead)!=Some(hashes.len() as u64) || hashes.iter().any(|v|v.is_empty() || v.len()>128) {
                return Err(DataFlowError::Invalid("checkpoint staging accepted identity coverage".into()));
            }
            let prefix=&staging.declaration.identity_prefix;
            let overlap=prefix.len().min(hashes.len());
            if prefix[..overlap]!=hashes[..overlap] {
                return Err(DataFlowError::Invalid("checkpoint admission identity changed".into()));
            }
            if row.hashes.as_ref().is_some_and(|old|*old!=hashes) {return Err(DataFlowError::Invalid("checkpoint staging accepted identities differ".into()));}
            row.hashes=Some(hashes);
        }
        row.completed.insert(participant);
        drop(state);self.shared.events.notify();Ok(json!({"completed":true}))
    }
    pub fn authorize_checkpoint_staging(&self,owner:OwnerToken,request:u64,stream:u64,accepted_end:u64,hashes:Vec<String>)->Result<Value> {
        self.authorize_checkpoint_staging_range(owner,request,stream,accepted_end,0,hashes)
    }
    /// The range is either the complete identity or the exact suffix following
    /// admission's immutable prefix. This is identity validation, not IO proof.
    pub fn authorize_checkpoint_staging_range(&self,owner:OwnerToken,request:u64,stream:u64,accepted_end:u64,hashes_start:u64,hashes:Vec<String>)->Result<Value> {
        let mut state=self.shared.state.lock();self.check_owner(&state,owner)?;
        let staging=state.owners.get_mut(&owner.id).and_then(|o|o.requests.get_mut(&request)).and_then(|r|r.checkpoint_staging.as_mut())
            .ok_or_else(||DataFlowError::Stale("checkpoint staging absent".into()))?;
        staging.check_stream(stream)?;
        let end=accepted_end.checked_add(staging.declaration.lookahead)
            .ok_or_else(||DataFlowError::Invalid("checkpoint identity endpoint overflow".into()))?;
        let prefix=&staging.declaration.identity_prefix;
        let hashes=if hashes_start==0 {
            let overlap=prefix.len().min(hashes.len());
            if prefix[..overlap]!=hashes[..overlap] {
                return Err(DataFlowError::Invalid("checkpoint admission identity changed".into()));
            }
            hashes
        } else {
            if hashes_start!=prefix.len() as u64 || hashes.len() as u64!=end.saturating_sub(hashes_start) {
                return Err(DataFlowError::Invalid("checkpoint identity suffix coverage".into()));
            }
            let mut joined=prefix[..prefix.len().min(usize::try_from(end)
                .map_err(|_|DataFlowError::Invalid("checkpoint identity endpoint exceeds host".into()))?)].to_vec();
            joined.extend(hashes);
            joined
        };
        if end!=hashes.len() as u64 || hashes.iter().any(|v|v.is_empty() || v.len()>128) {
            return Err(DataFlowError::Invalid("checkpoint accepted frontier identities".into()));
        }
        for row in &staging.rows {
            if row.claimed.is_empty() || row.delivered || row.end>accepted_end {continue;}
            let prefix=&hashes[..(row.end+staging.declaration.lookahead) as usize];
            if row.hashes.as_ref().is_some_and(|old|old.as_slice()!=prefix) {
                return Err(DataFlowError::Invalid("checkpoint accepted identity changed".into()));
            }
        }
        for row in &mut staging.rows {
            if row.claimed.is_empty() || row.delivered || row.end>accepted_end {continue;}
            row.hashes=Some(hashes[..(row.end+staging.declaration.lookahead) as usize].to_vec());
        }
        drop(state);self.shared.events.notify();Ok(json!({"accepted_end":accepted_end}))
    }
    pub async fn next_checkpoint_staging(&self,owner:OwnerToken,request:u64,stream:u64)->Result<Value> {
        loop {
            let observed=self.shared.events.observe();
            {
                let mut state=self.shared.state.lock();self.check_owner(&state,owner)?;
                let record=state.owners.get_mut(&owner.id).and_then(|o|o.requests.get_mut(&request))
                    .ok_or_else(||DataFlowError::Stale("checkpoint staging request absent".into()))?;
                if record.cancelled || record.releasing || record.released {return Err(DataFlowError::Cancelled);}
                let staging=record.checkpoint_staging.as_mut().ok_or_else(||DataFlowError::Invalid("checkpoint staging not registered".into()))?;
                staging.check_stream(stream)?;
                if staging.aborted {return Err(DataFlowError::Cancelled);}
                // Publication order is endpoint order, independent of rank arrival.
                let selected=staging.rows.iter().enumerate().filter(|(_,r)|!r.claimed.is_empty() && !r.delivered).min_by_key(|(_,r)|r.end).map(|(i,_)|i);
                if let Some(index)=selected {
                    let row=&mut staging.rows[index];
                    if row.completed.len()==staging.declaration.participants.len() && row.hashes.is_some() {
                        row.delivered=true;
                        return Ok(json!({"end":row.end,"row":index,"hash_ids":row.hashes}));
                    }
                } else if staging.closed {return Ok(Value::Null);}
            }
            self.shared.events.wait_changed_async(observed).await;
        }
    }
    /// Called by the native publication future only after every TensorCopy drain.
    /// Failed/unknown fences never issue this credit; original cleanup owns them.
    pub fn release_checkpoint_staging(&self,owner:OwnerToken,request:u64,stream:u64,end:u64)->Result<Value> {
        let mut state=self.shared.state.lock();self.check_owner(&state,owner)?;
        let record=state.owners.get_mut(&owner.id).and_then(|o|o.requests.get_mut(&request))
            .ok_or_else(||DataFlowError::Stale("checkpoint staging request absent".into()))?;
        let staging=record.checkpoint_staging.as_mut().ok_or_else(||DataFlowError::Invalid("checkpoint staging not registered".into()))?;
        staging.check_stream(stream)?;
        let index=staging.row(end)?;let row=&mut staging.rows[index];
        if row.end!=end || !row.delivered {return Err(DataFlowError::Stale("checkpoint staging release lacks delivered generation".into()));}
        row.claimed.clear();row.completed.clear();row.hashes=None;row.delivered=false;
        drop(state);self.shared.events.notify();Ok(json!({"released":true}))
    }
    pub fn close_checkpoint_staging(&self,owner:OwnerToken,request:u64,stream:u64,accepted_end:Option<u64>,abort:bool)->Result<Value> {
        let mut state=self.shared.state.lock();self.check_owner(&state,owner)?;
        let staging=state.owners.get_mut(&owner.id).and_then(|o|o.requests.get_mut(&request)).and_then(|r|r.checkpoint_staging.as_mut())
            .ok_or_else(||DataFlowError::Stale("checkpoint staging absent".into()))?;
        staging.check_stream(stream)?;
        if abort {
            staging.aborted=true;staging.closed=true;
            drop(state);self.shared.events.notify();return Ok(json!({"closed":true,"aborted":true}));
        }
        for row in &mut staging.rows {
            if row.claimed.is_empty() || row.delivered {continue;}
            if row.completed.len()!=staging.declaration.participants.len() {
                return Err(DataFlowError::Busy("checkpoint staging close precedes physical capture completion".into()));
            }
            if accepted_end.is_some_and(|end|row.end>end) {
                // No consumer ever borrowed this unaccepted capture. All rank
                // output fences completed, so discard needs no fabricated ACK.
                row.claimed.clear();row.completed.clear();row.hashes=None;
            } else if row.hashes.is_none() {
                return Err(DataFlowError::Invalid("checkpoint staging close lacks accepted identities".into()));
            }
        }
        staging.closed=true;drop(state);self.shared.events.notify();Ok(json!({"closed":true}))
    }
}
