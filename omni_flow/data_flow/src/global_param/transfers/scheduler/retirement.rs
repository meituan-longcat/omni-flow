//! Explicit consumption of successful producer prefixes. Poll stays read-only;
//! no timer, per-operation tombstone, secondary result store or recovery log.
use super::*;

#[derive(Debug,Serialize)]
pub struct PublicationRetirement {
    /// New operation IDs must exceed this floor. Retained results, including an
    /// early finalization, remain exactly replayable even below the floor.
    pub retired_through:Option<u64>,
    pub reclaimed:usize,
}

impl PhysicalTransfers {
    /// Atomically acknowledge consumed successful counts for up to 64 lanes.
    /// Older counts are idempotent. Failed, Unknown and unfinished results must
    /// remain original jobs. Whole-request release does not require this ACK.
    pub fn retire_publication_prefixes(&self,owner:OwnerToken,request:u64,
        prefixes:Vec<(ProducerToken,u64)>)->Result<PublicationRetirement> {
        if prefixes.is_empty() || prefixes.len()>64 {
            return Err(DataFlowError::Invalid("publication retirement batch".into()));
        }
        // Destructors may release physical resources: escrow precedes the lock.
        let mut garbage=Disposals::default();
        let mut state=self.shared.state.lock();
        self.check_submission(&state,owner,request,&[])?;
        let record=state.owners[&owner.id].requests.get(&request)
            .ok_or_else(||DataFlowError::NotFound("publication request".into()))?;
        let mut lanes=HashSet::new();let mut operations=Vec::new();let mut jobs=HashSet::new();
        for &(producer,count) in &prefixes {
            if producer.owner!=owner || producer.request!=request {
                return Err(DataFlowError::Stale("publication retirement request".into()));
            }
            let lane=&registry(record,producer)?.lanes[producer.index()];
            if !lanes.insert(producer.index()) || count>lane.accepted() {
                return Err(DataFlowError::Invalid("publication retirement coverage".into()));
            }
            for operation in lane.operations.iter().take(count.saturating_sub(lane.retired) as usize) {
                let id=record.operations[operation].job;let job=&state.jobs[&id];
                if job.progress()!=Progress::Committed || !job.releasable() {
                    return Err(DataFlowError::Busy("publication prefix is not confirmed successful".into()));
                }
                operations.push(*operation);jobs.insert(id);
            }
        }
        // Discharge already-admitted explicit edges before removing their jobs.
        // Frontiers refer to lanes; their retired prefixes prove success. Never
        // interpret an arbitrary missing ID below the floor as successful.
        let request_jobs:Vec<_>=record.operations.values().map(|entry|entry.job).collect();
        for id in request_jobs {
            if let Some(pending)=state.jobs.get_mut(&id).unwrap().pending.as_mut() {
                pending.after.retain(|id|!jobs.contains(id));
            }
        }
        let record=state.owners.get_mut(&owner.id).unwrap().requests.get_mut(&request).unwrap();
        for (producer,count) in prefixes {
            let lane=&mut record.producers.as_mut().unwrap().lanes[producer.index()];
            if count>lane.retired {
                lane.operations.drain(..(count-lane.retired) as usize);lane.retired=count;
            }
        }
        for operation in operations {
            if let Some(entry)=record.operations.remove(&operation) {garbage.entry(entry);}
            record.retired_operation=Some(record.retired_operation.map_or(operation,|old|old.max(operation)));
        }
        let result=PublicationRetirement {retired_through:record.retired_operation,reclaimed:jobs.len()};
        for id in jobs {let job=state.remove_job(id).unwrap();garbage.job(&mut state,job);}
        drop(state);garbage.dispose(&self.shared);self.shared.events.notify();Ok(result)
    }
}
