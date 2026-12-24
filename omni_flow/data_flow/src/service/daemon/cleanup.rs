//! Background physical-metadata cleanup. A separate connection/lane prevents
//! Redis scan latency from delaying this MM's heartbeat or RPC worker permits.
use crate::{global_param::metadata::redis::RedisMetadata, types::Result};
use std::{sync::{Arc, atomic::{AtomicBool, AtomicU64, Ordering}}, time::Duration};
use omni_native_runtime::{io, promise::{promise,Promise}, task::Task};

// Diagnostic windows include native await/queue time. They are not CPU spans.
async fn observed<T>(stage:&str,work:impl std::future::Future<Output=T>)->T {
    static ENABLED:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
    let started=(*ENABLED.get_or_init(||std::env::var("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").as_deref()==Ok("1"))).then(std::time::Instant::now);
    let result=work.await;
    if let Some(started)=started {eprintln!("[ttft.v2.cleanup.stage] stage={stage} elapsed_ms={:.3}",started.elapsed().as_secs_f64()*1000.);}
    result
}

struct State { removed: AtomicU64, failures: AtomicU64,
    pages: AtomicU64, cycles: AtomicU64 }
pub(super) struct CleanupStats { pub removed: u64, pub failures: u64, pub pages: u64, pub cycles: u64 }
pub(super) struct CleanupWorker { state: Arc<State>, sync_background:Background, sweep_background:Background }
impl CleanupWorker {
    pub fn start(transfers:Arc<crate::global_param::transfers::PhysicalTransfers>,replicas:Arc<crate::global_param::replicas::ReplicaStore>,metadata: RedisMetadata, interval: Duration, host_interval: Duration, sweep_interval: Duration, grace_ms: u64) -> Result<Self> {
        let state = Arc::new(State { removed: AtomicU64::new(0), failures: AtomicU64::new(0),
            pages: AtomicU64::new(0), cycles: AtomicU64::new(0) });
        let sync_worker = state.clone();
        let sync_metadata = metadata.clone();
        let dirty_notify = sync_metadata.directory_dirty_notify();
        let sync_background = Background::start(move |stop| async move {
            let mut directory_pending=false;
            let mut synchronized=std::time::Instant::now();let mut hosts_refreshed=synchronized;
            while stop.wait_or_notify(if directory_pending {Duration::ZERO} else {interval.min(host_interval)}, &dirty_notify, {let m=sync_metadata.clone(); move || m.has_pending_directory_updates()}).await {
                // Trigger only: directory/session announcements across every DP
                // use this MM's physical scheduler and its admission/drain ledger.
                let refresh=synchronized.elapsed()>=interval;
                let refresh_hosts=hosts_refreshed.elapsed()>=host_interval;
                let has_dirty=directory_pending || sync_metadata.has_pending_directory_updates();
                if has_dirty || refresh || refresh_hosts {
                    match observed("sync",transfers.sync_metadata(sync_metadata.clone(),refresh,refresh_hosts)).await {
                        Ok(pending)=>{directory_pending=pending;},
                        Err(_)=>{sync_worker.failures.fetch_add(1,Ordering::Relaxed);directory_pending=false;},
                    }
                    if refresh_hosts {hosts_refreshed=std::time::Instant::now();}
                }
                if refresh {
                    synchronized=std::time::Instant::now();
                }
            }
        })?;
        let sweep_worker = state.clone();
        let sweep_background = Background::start(move |stop| async move {
            let mut cursor = 0;
            let mut registry_cursor=0;
            let mut page_shard_cursor = 0;
            while stop.wait(sweep_interval).await {
                let (_, next_shard) = replicas.collect_empty_shards(page_shard_cursor, 4);
                page_shard_cursor = next_shard;
                if metadata.is_local() {
                    // Local owners still need request cleanup. Remote registry
                    // sweeps and dead-provider fencing have no authority here.
                    match observed("subscriptions",metadata.cleanup_request_subscriptions_until(&stop.stopped)).await {
                        Ok(removed)=>{sweep_worker.removed.fetch_add(removed as u64,Ordering::Relaxed);},
                        Err(_)=>{sweep_worker.failures.fetch_add(1,Ordering::Relaxed);},
                    }
                    continue;
                }
                match observed("namespace",metadata.sweep_namespace_step(cursor, grace_ms)).await {
                    Ok(progress) => {
                        cursor = progress.cursor;
                        sweep_worker.removed.fetch_add(progress.cleanup.removed, Ordering::Relaxed);
                        sweep_worker.failures.fetch_add(progress.failures, Ordering::Relaxed);
                        sweep_worker.pages.fetch_add(progress.pages, Ordering::Relaxed);
                        if cursor == 0 { sweep_worker.cycles.fetch_add(1, Ordering::Relaxed); }
                    }
                    Err(_) => { sweep_worker.failures.fetch_add(1, Ordering::Relaxed); }
                }
                match observed("registry",metadata.sweep_registry_step(registry_cursor,grace_ms)).await {
                    Ok(progress)=> {registry_cursor=progress.cursor;
                        sweep_worker.removed.fetch_add((progress.retired+progress.subscriptions) as u64,Ordering::Relaxed);
                        sweep_worker.failures.fetch_add(progress.failures as u64,Ordering::Relaxed);},
                    Err(_)=>{sweep_worker.failures.fetch_add(1,Ordering::Relaxed);}
                }
                match observed("subscriptions",metadata.cleanup_request_subscriptions_until(&stop.stopped)).await {
                    Ok(removed)=>{sweep_worker.removed.fetch_add(removed as u64,Ordering::Relaxed);},
                    Err(_)=>{sweep_worker.failures.fetch_add(1,Ordering::Relaxed);},
                }
            }
        })?;
        Ok(Self { state, sync_background, sweep_background })
    }
    pub fn stats(&self) -> CleanupStats {
        CleanupStats { removed: self.state.removed.load(Ordering::Relaxed), failures: self.state.failures.load(Ordering::Relaxed),
            pages: self.state.pages.load(Ordering::Relaxed), cycles: self.state.cycles.load(Ordering::Relaxed) }
    }
}
impl CleanupWorker {
    pub fn stop(&self) {self.sync_background.stop();self.sweep_background.stop();}
    pub async fn shutdown(&self)->Result<()> {
        self.stop();
        let sync_res = self.sync_background.shutdown().await;
        let sweep_res = self.sweep_background.shutdown().await;
        sync_res.and(sweep_res)
    }
}

/// Shared native Future lifecycle for daemon housekeeping. Stop never interrupts
/// an accepted metadata mutation; shutdown awaits its real completion.
pub(super) struct Stop {stopped:AtomicBool, changed:io::Notify}
impl Stop {
    pub fn stopped(&self)->bool {self.stopped.load(Ordering::Acquire)}
    fn stop(&self) {self.stopped.store(true,Ordering::Release);self.changed.notify_waiters();}
    pub async fn wait(self:&Arc<Self>,duration:Duration)->bool {
        let this=self.clone();
        io::observe(async move {
            let notified=this.changed.notified();
            let mut notified=std::pin::pin!(notified);notified.as_mut().enable();
            if this.stopped() {return false;}
            let _=io::timeout(duration,notified).await;
            !this.stopped()
        },None).await.ok().flatten().unwrap_or(false)
    }
    pub async fn wait_or_notify(self:&Arc<Self>,duration:Duration,wake:&Arc<io::Notify>,has_work:impl Fn()->bool+Send+'static)->bool {
        let this=self.clone();
        let wake=wake.clone();
        io::observe(async move {
            let stop_notified=this.changed.notified();
            let mut stop_notified=std::pin::pin!(stop_notified);stop_notified.as_mut().enable();
            let wake_notified=wake.notified();
            let mut wake_notified=std::pin::pin!(wake_notified);wake_notified.as_mut().enable();
            if this.stopped() {return false;}
            if duration.is_zero() || has_work() {return !this.stopped();}
            let race = std::future::poll_fn(|cx| {
                use std::{future::Future, task::Poll};
                if stop_notified.as_mut().poll(cx).is_ready() || wake_notified.as_mut().poll(cx).is_ready() {
                    Poll::Ready(())
                } else {
                    Poll::Pending
                }
            });
            let _=io::timeout(duration,race).await;
            !this.stopped()
        },None).await.ok().flatten().unwrap_or(false)
    }
}
struct BackgroundDrain {pending:Option<Promise<bool>>,outcome:Option<bool>}
pub(super) struct Background {stop:Arc<Stop>,done:io::StateMutex<BackgroundDrain>}
impl Background {
    pub fn start<F,Fut>(run:F)->Result<Self>
    where F:FnOnce(Arc<Stop>)->Fut+Send+'static,Fut:std::future::Future<Output=()>+Send+'static {
        let stop=Arc::new(Stop {stopped:AtomicBool::new(false),changed:io::Notify::new()});
        let work=run(stop.clone());let (complete,done)=promise();
        Task::try_spawn_background(async move {complete.resolve(omni_native_runtime::task::catch_unwind(work).await.is_ok());})
            .map_err(|error|crate::types::DataFlowError::Invalid(error.into()))?;
        Ok(Self {stop,done:io::StateMutex::new(BackgroundDrain {pending:Some(done),outcome:None})})
    }
    pub fn stop(&self) {self.stop.stop();}
    pub async fn shutdown(&self)->Result<()> {
        self.stop();
        let mut state=self.done.lock_async().await;
        if state.outcome.is_none() {
            // Borrow the receipt: cancelling this observer must not consume it.
            let completed=state.pending.as_mut().expect("background receipt").await.unwrap_or(false);
            state.pending.take();state.outcome=Some(completed);
        }
        if state.outcome==Some(true) {Ok(())} else {
            Err(crate::types::DataFlowError::Quarantined("background task lost or failed its completion receipt".into()))
        }
    }
}
impl Drop for Background {fn drop(&mut self) {self.stop();}}

#[cfg(test)] mod tests {
    use super::*;
    use std::{future::Future,task::{Context,Poll,Waker}};
    #[test]
    fn cancelled_shutdown_observer_retains_receipt_and_repeated_result() {
        let (release,accepted)=promise();
        let background=Background::start(move |_|async move {accepted.await;}).unwrap();
        let mut first=Box::pin(background.shutdown());
        assert!(matches!(first.as_mut().poll(&mut Context::from_waker(Waker::noop())),Poll::Pending));
        drop(first);
        let mut second=Box::pin(background.shutdown());
        assert!(matches!(second.as_mut().poll(&mut Context::from_waker(Waker::noop())),Poll::Pending));
        release.resolve(());
        omni_native_runtime::task::block_on(second).unwrap();
        omni_native_runtime::task::block_on(background.shutdown()).unwrap();
    }
    #[test]
    fn panic_cannot_become_successful_shutdown() {
        let background=Background::start(|_|async {panic!("injected housekeeping panic");}).unwrap();
        for _ in 0..2 {
            assert!(matches!(omni_native_runtime::task::block_on(background.shutdown()),Err(crate::types::DataFlowError::Quarantined(_))));
        }
    }
}
