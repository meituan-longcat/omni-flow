//! Physical task lifetime for shutdown: stop admission, then join accepted work.
//! A dropped observer does not retire a separately registered native IO body.
use crate::promise::{promise,Promise,Resolver};
use std::sync::{Arc,Mutex};

struct State {accepting:bool,count:usize,waiters:Vec<Resolver<()>>}
pub struct ActivityGroup {pid:u32,state:Mutex<State>}
pub struct Activity {group:Arc<ActivityGroup>}
impl Default for ActivityGroup {
    fn default()->Self {Self {pid:crate::process::current_pid(),state:Mutex::new(State {
        accepting:true,count:0,waiters:vec![],
    })}}
}
impl ActivityGroup {
    fn check(&self)->Result<(),String> {
        if self.pid==crate::process::current_pid() {Ok(())} else {Err("activity group inherited across fork".into())}
    }
    pub fn enter(self:&Arc<Self>)->Result<Activity,String> {
        self.check()?;
        let mut state=self.state.lock().unwrap();
        if !state.accepting {return Err("activity admission is closed".into());}
        state.count=state.count.checked_add(1).ok_or("activity capacity exhausted")?;
        Ok(Activity {group:self.clone()})
    }
    pub fn stop(&self)->Result<(),String> {
        self.check()?;
        self.state.lock().unwrap().accepting=false;
        Ok(())
    }
    pub fn drained(&self)->Result<Promise<()>,String> {
        self.check()?;
        let (ready,result)=promise();
        let ready={let mut state=self.state.lock().unwrap();
            if state.count==0 {Some(ready)} else {state.waiters.push(ready);None}};
        if let Some(ready)=ready {ready.resolve(());}
        Ok(result)
    }
}
impl Drop for Activity {
    fn drop(&mut self) {
        if self.group.pid!=crate::process::current_pid() {std::mem::forget(self.group.clone());return;}
        let waiters={let mut state=self.group.state.lock().unwrap();
            state.count-=1;
            if state.count==0 {std::mem::take(&mut state.waiters)} else {vec![]}};
        for ready in waiters {ready.resolve(());}
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stopped_group_waits_for_physical_work_after_observer_retirement() {
        let group=Arc::new(ActivityGroup::default());
        let observer=group.enter().unwrap();
        let body=group.enter().unwrap();
        group.stop().unwrap();
        let drained=group.drained().unwrap();
        assert!(group.enter().is_err());
        drop(observer);assert!(!drained.is_ready());
        drop(body);assert!(drained.is_ready());
        assert!(drained.blocking_wait().is_some());
    }
}
