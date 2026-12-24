//! Thread-local context is installed only around a native business callback.
//! Async embeddings receive the invocation explicitly for their own task local.
use crate::protocol::{RequestKey, TokenPath};
use crate::runtime::models::Fields;
use crate::support::promise::{promise, Promise, Resolver};
use crate::{Error, Result};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Mutex, Weak,
};

#[derive(Default)]
struct CancellationState {
    cancelled: AtomicBool,
    waiters: Mutex<Vec<Resolver<()>>>,
    callbacks: Mutex<HashMap<u64, Arc<dyn Fn() + Send + Sync>>>,
    next_callback: AtomicU64,
}
#[derive(Clone, Default)]
pub struct CancellationToken(Arc<CancellationState>);
impl CancellationToken {
    pub fn is_cancelled(&self) -> bool {
        self.0.cancelled.load(Ordering::Acquire)
    }
    pub(crate) fn cancel(&self) {
        if self.0.cancelled.swap(true, Ordering::AcqRel) {
            return;
        }
        let waiters = std::mem::take(&mut *self.0.waiters.lock().unwrap());
        for waiter in waiters {
            waiter.resolve(());
        }
        let callbacks = std::mem::take(&mut *self.0.callbacks.lock().unwrap());
        for callback in callbacks.into_values() {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| callback()));
        }
    }
    /// Adapt this invocation's cancellation signal to a native owned IO task.
    /// Keep the returned subscription alive until accepted work physically
    /// finishes; dropping it only stops notification, never drains resources.
    pub fn native_cancellation(&self) -> (tokio_util::sync::CancellationToken, CancellationSubscription) {
        let token = tokio_util::sync::CancellationToken::new();
        let signal = token.clone();
        let subscription = self.subscribe(Arc::new(move || signal.cancel()));
        (token, subscription)
    }
    pub fn when_cancelled(&self) -> Promise<()> {
        let (ready, future) = promise();
        {
            let mut waiters = self.0.waiters.lock().unwrap();
            if !self.is_cancelled() {
                waiters.push(ready);
                return future;
            }
        }
        ready.resolve(());
        future
    }
    /// Subscribe for the physical callback's lifetime. Both immediate delivery
    /// and cancellation delivery invoke the callback outside native locks.
    pub fn subscribe(&self, callback: Arc<dyn Fn() + Send + Sync>) -> CancellationSubscription {
        let identity = self.0.next_callback.fetch_add(1, Ordering::Relaxed);
        let immediate = {
            let mut callbacks = self.0.callbacks.lock().unwrap();
            if self.is_cancelled() {
                true
            } else {
                callbacks.insert(identity, callback.clone());
                false
            }
        };
        if immediate {
            callback();
        }
        CancellationSubscription {
            state: Arc::downgrade(&self.0),
            identity,
        }
    }
}
pub struct CancellationSubscription {
    state: Weak<CancellationState>,
    identity: u64,
}
impl Drop for CancellationSubscription {
    fn drop(&mut self) {
        if let Some(state) = self.state.upgrade() {
            let callback = state.callbacks.lock().unwrap().remove(&self.identity);
            drop(callback);
        }
    }
}
#[derive(Clone)]
pub struct ForwardInvocation {
    pub request: RequestKey,
    pub node_key: String,
    pub activation_id: String,
    pub group_id: String,
    pub user_meta: Fields,
    pub config: Fields,
    /// Dynamic count inputs already consumed by this compiled activation.
    pub activation_count_fields: Vec<String>,
    /// Inputs whose output ownership is retained by the compiled activation.
    pub passthrough_fields: Vec<String>,
    pub base_path: TokenPath,
    pub cancellation: CancellationToken,
}

pub(crate) fn routed_user_meta(base: &Fields, events: &[crate::protocol::DataEvent]) -> Result<Fields> {
    let mut selected = None;
    let mut bound = 0;
    let mut sys_prompt_hash: Option<&serde_json::Value> = None;
    for event in events {
        if sys_prompt_hash.is_none() {
            sys_prompt_hash = event.framework_meta.get(crate::protocol::events::SYSTEM_PROMPT_HASH);
        }
        if let Some(value) = event.framework_meta.get(crate::protocol::events::ROUTED_DP_INDEX) {
            let index = value.as_i64().filter(|index| *index >= 0)
                .ok_or_else(|| Error::Protocol("activation has an invalid routed DP index".into()))?;
            if selected.is_some_and(|previous| previous != index) {
                return Err(Error::Protocol("activation inputs target different DP replicas".into()));
            }
            selected = Some(index);
            bound += 1;
        }
    }
    if bound != 0 && bound != events.len() {
        return Err(Error::Protocol("activation inputs have incomplete DP route binding".into()));
    }
    let mut metadata = base.clone();
    if let Some(index) = selected {
        metadata.insert("dp_room".into(), index.into());
    }
    if let Some(hash_val) = sys_prompt_hash {
        metadata
            .entry(crate::protocol::events::SYSTEM_PROMPT_HASH)
            .or_insert_with(|| hash_val.clone());
    }
    Ok(metadata)
}
thread_local! {static CURRENT:RefCell<Option<Arc<ForwardInvocation>>>=const {RefCell::new(None)};}
pub fn current_forward_invocation() -> Result<ForwardInvocation> {
    CURRENT
        .with(|value| value.borrow().as_deref().cloned())
        .ok_or_else(|| Error::Runtime("no token-path forward invocation is active".into()))
}
pub(crate) struct InvocationGuard(Option<Arc<ForwardInvocation>>);
#[cfg(test)]
pub(crate) fn enter(invocation: ForwardInvocation) -> InvocationGuard {
    enter_shared(Arc::new(invocation))
}
/// Immutable activation metadata is shared across polls and emissions. Explicit
/// SDK reads still return an owned value, so callers cannot mutate this scope.
pub(crate) fn enter_shared(invocation: Arc<ForwardInvocation>) -> InvocationGuard {
    InvocationGuard(CURRENT.with(|value| value.replace(Some(invocation))))
}
impl Drop for InvocationGuard {
    fn drop(&mut self) {
        CURRENT.with(|value| value.replace(self.0.take()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_invocation() -> ForwardInvocation {
        ForwardInvocation {
            request: RequestKey::new("session", "graph").unwrap(),
            node_key: "worker.interface.generate".into(), activation_id: "activation".into(),
            group_id: "group".into(), user_meta: Fields::new(),
            config: [("options".into(), serde_json::json!({"output":256,"mode":"stream"}))].into_iter().collect(),
            activation_count_fields: vec!["input".into()], passthrough_fields: vec!["state".into()],
            base_path: vec![], cancellation: CancellationToken::default(),
        }
    }

    #[test]
    fn shared_scope_restores_nested_context_after_unwind_and_keeps_reads_owned() {
        assert!(current_forward_invocation().is_err());
        let outer = Arc::new(sample_invocation());
        {
            let _guard = enter_shared(outer.clone());
            let mut read = current_forward_invocation().unwrap();
            read.config.clear();
            assert!(!current_forward_invocation().unwrap().config.is_empty());
            let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut nested = sample_invocation();
                nested.node_key = "nested".into();
                let _guard = enter(nested);
                assert_eq!(current_forward_invocation().unwrap().node_key, "nested");
                panic!("business callback failed");
            }));
            assert!(failure.is_err());
            CURRENT.with(|slot| assert!(Arc::ptr_eq(slot.borrow().as_ref().unwrap(), &outer)));
            let transferred = outer.clone();
            std::thread::spawn(move || {
                assert!(current_forward_invocation().is_err());
                let _guard = enter_shared(transferred);
                assert_eq!(current_forward_invocation().unwrap().node_key, "worker.interface.generate");
            }).join().unwrap();
        }
        assert!(current_forward_invocation().is_err());
    }

    #[test]
    #[ignore = "local release measurement; run without concurrent benchmark load"]
    fn measure_owned_and_shared_invocation_scopes() {
        let invocation = Arc::new(sample_invocation());
        for round in 0..6 {
            for shared in if round % 2 == 0 { [false, true] } else { [true, false] } {
                let start = std::time::Instant::now();
                for _ in 0..200_000 {
                    if shared {
                        let guard = enter_shared(invocation.clone());
                        std::hint::black_box(&guard);
                    } else {
                        // Conservative old cost: deep clone alone, excluding TLS.
                        let owned = (*invocation).clone();
                        std::hint::black_box(&owned);
                    }
                }
                eprintln!("invocation_scope round={round} shared={shared} ns_per_scope={:.2}", start.elapsed().as_nanos() as f64 / 200_000.0);
            }
        }
    }

    #[test]
    fn routed_metadata_validates_join_and_preserves_request_defaults() {
        use serde_json::json;
        let event = |index: Option<serde_json::Value>| {
            let mut value = json!({"request":{"session_id":"s","gc_id":"g"},
                "event_id":"e","delivery_id":"d","activation_id":"a",
                "source_node":"entry","target_node":"worker","route_id":"r",
                "group_id":"g","slot_id":"s","path":[],"payload":{},
                "order_lane_id":"lane","predecessor_delivery_id":null,
                "order_event_id":null,"broadcast_ordinal":0,"lease_id":null,
                "user_meta":{},"framework_meta":{}});
            if let Some(index) = index {
                value["framework_meta"][crate::protocol::events::ROUTED_DP_INDEX] = index;
            }
            serde_json::from_value::<crate::protocol::DataEvent>(value).unwrap()
        };
        let base = json!({"dp_room":0,"trace":"retained"}).as_object().unwrap().clone();
        let selected = routed_user_meta(&base, &[event(Some(json!(1))), event(Some(json!(1)))]).unwrap();
        assert_eq!(selected["dp_room"], json!(1));
        assert_eq!(selected["trace"], json!("retained"));
        assert_eq!(base["dp_room"], json!(0));
        assert_eq!(routed_user_meta(&base, &[event(None)]).unwrap(), base);
        assert!(routed_user_meta(&base, &[event(Some(json!(1))), event(Some(json!(0)))]).is_err());
        assert!(routed_user_meta(&base, &[event(Some(json!(1))), event(None)]).is_err());
        for invalid in [json!(-1), json!(true), json!(1.5), json!("1")] {
            assert!(routed_user_meta(&base, &[event(Some(invalid))]).is_err());
        }
    }

    use std::future::Future;
    use std::sync::atomic::AtomicUsize;
    use std::task::{Context, Poll, Wake, Waker};
    struct ReentrantWake {
        token: CancellationToken,
        count: AtomicUsize,
    }
    impl Wake for ReentrantWake {
        fn wake(self: Arc<Self>) {
            assert!(self.token.is_cancelled());
            assert!(self.token.when_cancelled().is_ready());
            self.count.fetch_add(1, Ordering::Relaxed);
        }
    }
    #[test]
    fn native_bridge_delivers_cancel_before_subscription_and_stops_after_drop() {
        let cancelled = CancellationToken::default();
        cancelled.cancel();
        let (native, subscription) = cancelled.native_cancellation();
        assert!(native.is_cancelled());
        drop(subscription);
        let parent = CancellationToken::default();
        let (native, subscription) = parent.native_cancellation();
        drop(subscription);
        parent.cancel();
        assert!(!native.is_cancelled());
    }
    #[test]
    fn native_bridge_wakes_native_wait_and_cpu_polling_during_work() {
        let parent = CancellationToken::default();
        let (native, subscription) = parent.native_cancellation();
        let waiter = native.clone();
        let (started, ready) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            started.send(()).unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !waiter.is_cancelled() {
                assert!(std::time::Instant::now() < deadline);
                std::thread::yield_now();
            }
        });
        ready.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        parent.cancel();
        worker.join().unwrap();
        assert!(native.is_cancelled());
        drop(subscription);
    }
    #[test]
    fn cancellation_subscriptions_wake_once_without_holding_waiter_mutex() {
        let token = CancellationToken::default();
        let wake = Arc::new(ReentrantWake {
            token: token.clone(),
            count: AtomicUsize::new(0),
        });
        let waker = Waker::from(wake.clone());
        let mut context = Context::from_waker(&waker);
        let mut future = Box::pin(token.when_cancelled());
        assert!(future.as_mut().poll(&mut context).is_pending());
        token.cancel();
        token.cancel();
        assert_eq!(wake.count.load(Ordering::Relaxed), 1);
        assert_eq!(future.as_mut().poll(&mut context), Poll::Ready(Some(())));
        assert!(token.when_cancelled().is_ready());
    }
    #[test]
    fn callback_subscriptions_are_reentrant_removable_and_immediate_after_cancel() {
        let token = CancellationToken::default();
        let called = Arc::new(AtomicUsize::new(0));
        let callback_token = token.clone();
        let count = called.clone();
        let subscription = token.subscribe(Arc::new(move || {
            assert!(callback_token.when_cancelled().is_ready());
            count.fetch_add(1, Ordering::Relaxed);
        }));
        let removed_count = called.clone();
        let removed = token.subscribe(Arc::new(move || {
            removed_count.fetch_add(100, Ordering::Relaxed);
        }));
        drop(removed);
        token.cancel();
        token.cancel();
        assert_eq!(called.load(Ordering::Relaxed), 1);
        drop(subscription);
        let immediate_count = called.clone();
        let _subscription = token.subscribe(Arc::new(move || {
            immediate_count.fetch_add(1, Ordering::Relaxed);
        }));
        assert_eq!(called.load(Ordering::Relaxed), 2);
    }
}
