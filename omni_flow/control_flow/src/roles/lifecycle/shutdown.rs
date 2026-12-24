//! Loop-independent shutdown claims and the graph-producing admission barrier.
use crate::support::promise::{promise, Promise, Resolver};
use crate::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    Open,
    Running,
    Failed,
    Stopped,
}
pub struct ShutdownGate {
    phase: Phase,
    generation: u64,
    admissions: usize,
    waiters: Vec<Resolver<()>>,
}
impl Default for ShutdownGate {
    fn default() -> Self {
        Self {
            phase: Phase::Open,
            generation: 0,
            admissions: 0,
            waiters: vec![],
        }
    }
}
impl ShutdownGate {
    pub fn begin(&mut self) -> Result<()> {
        if self.phase != Phase::Open {
            return Err(Error::Runtime("role is not accepting graph work".into()));
        }
        self.admissions += 1;
        Ok(())
    }
    // The owner completes returned resolvers after releasing its state lock.
    pub fn end(&mut self) -> Result<Vec<Resolver<()>>> {
        if self.admissions == 0 {
            return Err(Error::Runtime("graph admission count underflow".into()));
        }
        self.admissions -= 1;
        Ok(if self.admissions == 0 {
            std::mem::take(&mut self.waiters)
        } else {
            vec![]
        })
    }
    pub fn claim(&mut self) -> (u64, bool) {
        if matches!(self.phase, Phase::Open | Phase::Failed) {
            self.generation += 1;
            self.phase = Phase::Running;
            (self.generation, true)
        } else {
            (self.generation, false)
        }
    }
    pub fn complete(&mut self, generation: u64, succeeded: bool) -> Result<()> {
        if self.phase != Phase::Running || self.generation != generation {
            return Err(Error::Runtime("stale Role shutdown completion".into()));
        }
        if succeeded && self.admissions != 0 {
            return Err(Error::Runtime(
                "Role shutdown still owns graph admissions".into(),
            ));
        }
        self.phase = if succeeded {
            Phase::Stopped
        } else {
            Phase::Failed
        };
        Ok(())
    }
    pub fn drained(&mut self) -> Promise<()> {
        let (resolver, promise) = promise();
        if self.admissions == 0 {
            resolver.resolve(());
        } else {
            self.waiters.push(resolver);
        }
        promise
    }
    pub fn status(&self) -> &'static str {
        match self.phase {
            Phase::Open => "open",
            Phase::Running => "stopping",
            Phase::Failed => "failed",
            Phase::Stopped => "stopped",
        }
    }
    pub fn admissions(&self) -> usize {
        self.admissions
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    #[test]
    fn admission_barrier_and_retry_keep_one_shutdown_owner() {
        let mut gate = ShutdownGate::default();
        gate.begin().unwrap();
        let first = gate.claim();
        assert_eq!(first, (1, true));
        assert_eq!(gate.claim(), (1, false));
        assert!(gate.begin().is_err());
        let drained = gate.drained();
        assert!(!drained.is_ready());
        assert!(gate.complete(1, true).is_err());
        for waiter in gate.end().unwrap() {
            waiter.resolve(());
        }
        assert!(drained.is_ready());
        assert!(gate.end().is_err());
        gate.complete(1, false).unwrap();
        assert_eq!(gate.status(), "failed");
        assert_eq!(gate.claim(), (2, true));
        assert!(gate.complete(1, true).is_err());
        gate.complete(2, true).unwrap();
        assert_eq!(gate.claim(), (2, false));
    }
    #[test]
    fn concurrent_callers_share_a_single_generation() {
        let gate = Arc::new(Mutex::new(ShutdownGate::default()));
        let workers = (0..32)
            .map(|_| {
                let gate = gate.clone();
                std::thread::spawn(move || gate.lock().unwrap().claim())
            })
            .collect::<Vec<_>>();
        let claims = workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(claims.iter().filter(|(_, owner)| *owner).count(), 1);
        assert!(claims.iter().all(|(generation, _)| *generation == 1));
    }
}

/// Framework ordering over original native owners. Python business callbacks
/// can occupy the explicit backend boundary, never the resource actions.
pub struct ClosePlan {
    pub withdraw: omni_native_runtime::close_service::Close,
    pub engines: omni_native_runtime::close_service::Close,
    pub resources: Vec<omni_native_runtime::close_service::Close>,
    pub backend: omni_native_runtime::close_service::Close,
    pub infrastructure: Vec<omni_native_runtime::close_service::Close>,
}
impl ClosePlan {
    pub async fn drain(&self, dependency_lost:bool)->std::result::Result<(),String> {
        let mut failures=Vec::new();
        if let Err(error)=run_close(&self.withdraw).await {failures.push(format!("discovery withdrawal: {error}"));}
        let result=run_close(&self.engines).await;
        let engines_drained=result.is_ok();
        if let Err(error)=result {failures.push(format!("engine drain: {error}"));}
        // A failed engine fence never authorizes retirement of its resources.
        if engines_drained && !dependency_lost {
            for close in &self.resources {
                if let Err(error)=run_close(close).await {failures.push(format!("resource drain: {error}"));break;}
            }
        }
        // Always attempt business shutdown, including after a withdrawal or
        // engine failure. Its physical join cannot erase an earlier failure.
        if let Err(error)=run_close(&self.backend).await {failures.push(format!("business shutdown: {error}"));}
        if failures.is_empty() && !dependency_lost {
            for close in &self.infrastructure {
                if let Err(error)=run_close(close).await {failures.push(format!("infrastructure shutdown: {error}"));break;}
            }
        }
        if failures.is_empty() {Ok(())} else {Err(failures.join("; "))}
    }
}

#[cfg(test)]
mod close_tests {
    use super::*;
    use std::sync::{Arc,Mutex};
    use omni_native_runtime::close_service::Close;
    fn action(events:&Arc<Mutex<Vec<&'static str>>>,name:&'static str,fail:bool)->Close {
        let events=events.clone();Arc::new(move || {let events=events.clone();Box::pin(async move {
            events.lock().unwrap().push(name);if fail {Err(name.into())} else {Ok(())}
        })})
    }
    #[test]
    fn dependency_loss_preserves_withdrawal_engine_and_business_failures_without_retiring_mm() {
        for failed in ["none","withdraw","engine","backend"] {
            let events=Arc::new(Mutex::new(vec![]));
            let plan=ClosePlan {withdraw:action(&events,"withdraw",failed=="withdraw"),engines:action(&events,"engine",failed=="engine"),
                resources:vec![action(&events,"resource",false)],backend:action(&events,"backend",failed=="backend"),infrastructure:vec![action(&events,"mm",false)]};
            let result=omni_native_runtime::task::block_on(plan.drain(true));
            assert_eq!(result.is_err(),failed!="none");
            assert_eq!(*events.lock().unwrap(),vec!["withdraw","engine","backend"]);
        }
    }
    #[test]
    fn failed_engine_or_resource_fence_still_joins_business_and_never_releases_infrastructure() {
        for failed in ["none","withdraw","engine","resource","backend"] {
            let events=Arc::new(Mutex::new(vec![]));
            let plan=ClosePlan {withdraw:action(&events,"withdraw",failed=="withdraw"),engines:action(&events,"engine",failed=="engine"),
                resources:vec![action(&events,"resource",failed=="resource"),action(&events,"media",false)],
                backend:action(&events,"backend",failed=="backend"),infrastructure:vec![action(&events,"mm",false),action(&events,"http",false)]};
            let result=omni_native_runtime::task::block_on(plan.drain(false));
            assert_eq!(result.is_err(),failed!="none");let events=events.lock().unwrap();
            assert!(events.contains(&"backend"));assert_eq!(events.contains(&"mm"),failed=="none");
            if failed=="engine" {assert!(!events.contains(&"resource"));}
            if failed=="resource" {assert!(!events.contains(&"media"));}
            if failed=="none" {assert_eq!(*events,vec!["withdraw","engine","resource","media","backend","mm","http"]);}
        }
    }
}

/// An unwinding close is a failed fence. Other independently owned closes
/// must still be polled through their actual completion.
pub async fn run_close(close:&omni_native_runtime::close_service::Close)->std::result::Result<(),String> {
    omni_native_runtime::task::catch_unwind(async {close().await}).await
        .unwrap_or_else(|_|Err("physical close unwound".into()))
}

/// Retain successful phase receipts across retries of the same native owner.
/// A later infrastructure failure must not re-enter already closed callbacks.
pub fn checkpoint(close:omni_native_runtime::close_service::Close)->omni_native_runtime::close_service::Close {
    use std::sync::{Arc,atomic::{AtomicBool,Ordering}};
    let done=Arc::new(AtomicBool::new(false));
    Arc::new(move || {let close=close.clone();let done=done.clone();Box::pin(async move {
        if done.load(Ordering::Acquire) {return Ok(());}
        run_close(&close).await?;
        done.store(true,Ordering::Release);Ok(())
    })})
}
