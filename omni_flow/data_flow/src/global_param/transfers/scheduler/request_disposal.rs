//! Detached original owners; counters remain in the original Request ledger.
use super::*;
#[must_use = "detached owners must be disposed outside the scheduler lock"]
pub(in crate::global_param::transfers) struct Disposals {values:Vec<Value>,bindings:Vec<(Binding,usize)>,owners:Vec<u64>}
enum Value {Entry(Entry),Job(Job),Pending(Pending),Request(Request),Resources(Arc<dyn OwnerResources>)}
impl Default for Disposals {fn default()->Self {Self {values:vec![],bindings:vec![],owners:vec![]}}}
impl Disposals {
    pub(in crate::global_param::transfers) fn is_empty(&self)->bool {self.values.is_empty() && self.bindings.is_empty() && self.owners.is_empty()}
    pub(in crate::global_param::transfers) fn len(&self)->usize {self.values.iter().filter(|v|matches!(v,Value::Job(_))).count()}
    pub(in crate::global_param::transfers) fn extend(&mut self,other:Self) {self.values.extend(other.values);self.bindings.extend(other.bindings);self.owners.extend(other.owners);}
    pub(in crate::global_param::transfers) fn hold(&mut self,state:&mut State,binding:Option<Binding>) {
        let Some(binding)=binding else{return};
        let record=state.owners.get_mut(&binding.owner).unwrap().requests.get_mut(&binding.request).unwrap();
        record.inflight_disposals=record.inflight_disposals.checked_add(1).expect("request disposal count");
        if let Some((_,count))=self.bindings.iter_mut().find(|(key,_)|key.owner==binding.owner&&key.request==binding.request) {*count+=1;} else {self.bindings.push((binding,1));}
    }
    pub(in crate::global_param::transfers) fn entry(&mut self,entry:Entry) {self.values.push(Value::Entry(entry));}
    pub(in crate::global_param::transfers) fn job(&mut self,state:&mut State,job:Job) {self.hold(state,job.binding);self.values.push(Value::Job(job));}
    pub(in crate::global_param::transfers) fn pending(&mut self,state:&mut State,binding:Option<Binding>,pending:Pending) {self.hold(state,binding);self.values.push(Value::Pending(pending));}
    // Completion acquired its hold before reducing the original job status.
    pub(in crate::global_param::transfers) fn held_pending(&mut self,pending:Pending) {self.values.push(Value::Pending(pending));}
    pub(in crate::global_param::transfers) fn request(&mut self,state:&mut State,binding:Binding,request:Request) {self.hold(state,Some(binding));self.values.push(Value::Request(request));}
    pub(in crate::global_param::transfers) fn resources(&mut self,state:&mut State,owner:u64,resources:Arc<dyn OwnerResources>) {
        let scope=state.owners.get_mut(&owner).unwrap();scope.inflight_disposals+=1;
        // The original owner counter fences all of its requests without
        // walking or duplicating the request roster.
        self.owners.push(owner);self.values.push(Value::Resources(resources));
    }
    pub(in crate::global_param::transfers) fn dispose(mut self,shared:&Shared) {
        if self.is_empty() {return;}
        let mut wake_shutdown=false;
        loop {
            // Explicit match drops each owning payload here, never under State.
            shared.events.batch_notifications(|| {
                for value in std::mem::take(&mut self.values) {match value {Value::Entry(v)=>drop(v),Value::Job(v)=>drop(v),Value::Pending(v)=>drop(v),Value::Request(v)=>drop(v),Value::Resources(v)=>drop(v)}}
            });
            let mut next=Self::default();let mut retired=false;
            {
                let mut state=shared.state.lock();
                let was_ready=shutdown_disposals_ready(&state);
                for (binding,count) in &self.bindings {
                    let record=state.owners.get_mut(&binding.owner).unwrap().requests.get_mut(&binding.request).unwrap();
                    record.inflight_disposals=record.inflight_disposals.checked_sub(*count).expect("original request disposal balance");
                }
                for owner in &self.owners {state.owners.get_mut(owner).unwrap().inflight_disposals-=1;}
                for (binding,_) in self.bindings.drain(..) {
                    let existed=state.owners.get(&binding.owner).is_some_and(|owner|owner.requests.contains_key(&binding.request));
                    next.extend(reap_request(&mut state,binding));
                    retired|=existed && state.owners.get(&binding.owner).is_none_or(|owner|!owner.requests.contains_key(&binding.request));
                }
                for owner in self.owners.drain(..) {
                    if state.owners.get(&owner).is_some_and(|scope|scope.closed()&&!scope.draining&&scope.inflight_disposals==0&&scope.requests.is_empty()&&scope.retired_ranges.is_empty()) {state.owners.remove(&owner);retired=true;}
                }
                wake_shutdown|=!was_ready && shutdown_disposals_ready(&state);
            }
            // A worker may have notified before releasing State. Retirement
            // became observable only above; wake observers after that change,
            // including before destroying a recursively detached parent.
            if retired {shared.events.notify();}
            if next.is_empty() {break;} self=next;
        }
        // Ordinary disposal does not wake the independent owner maintenance lane.
        if wake_shutdown {shared.owner_ready.notify_one();}
    }
}
