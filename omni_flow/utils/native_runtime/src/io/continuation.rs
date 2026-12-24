//! Native protocol orchestration on the existing continuation workers. Reactor
//! readiness stays on Tokio; the captured reactor context follows each poll.
use std::{future::Future, io, pin::Pin, task::{Context, Poll}};

struct ReactorContext<F> {
    handle: tokio::runtime::Handle,
    future: Option<Pin<Box<F>>>,
}
impl<F: Future> Future for ReactorContext<F> {
    type Output = F::Output;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        let _entered = this.handle.enter();
        this.future.as_mut().expect("owned continuation present").as_mut().poll(cx)
    }
}
impl<F> Drop for ReactorContext<F> {
    fn drop(&mut self) {
        // Adapters may also require their reactor context during destruction.
        // Never retain the thread-local EnterGuard across an await or migration.
        let _entered = self.handle.enter();
        drop(self.future.take());
    }
}

/// Own native asynchronous orchestration without occupying readiness workers.
/// Uses the existing continuation executor, not a new pool. Timer/socket/spawn
/// adapters retain the caller's Tokio context (or this cdylib's native reactor
/// when called outside Tokio). Each poll and destruction enters that context.
/// Dropping the returned observer does not abort accepted work. Callers still
/// own admission, cancellation, backpressure and physical completion fences.
pub fn submit_continuation<F, T>(future: F) -> io::Result<crate::promise::Promise<T>>
where F: Future<Output=T> + Send + 'static, T: Send + 'static {
    let runtime = super::runtime()?; // Also reject inherited post-fork state.
    let handle = tokio::runtime::Handle::try_current()
        .unwrap_or_else(|_| runtime.runtime.handle().clone());
    crate::task::submit_owned(ReactorContext { handle, future: Some(Box::pin(future)) })
        .map_err(io::Error::other)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::{Arc, atomic::{AtomicBool, Ordering}}, time::Duration};

    #[test]
    fn polls_on_continuations_with_original_reactor_after_each_wake() {
        let reactor = tokio::runtime::Builder::new_multi_thread().worker_threads(1)
            .thread_name("continuation-test-origin").enable_all().build().unwrap();
        let pending = {
            let _entered = reactor.enter();
            submit_continuation(async {
                for _ in 0..3 {
                    assert!(std::thread::current().name().unwrap().starts_with("bridge-future"));
                    let name = tokio::spawn(async {std::thread::current().name().unwrap().to_owned()}).await.unwrap();
                    assert_eq!(name, "continuation-test-origin");
                    tokio::time::sleep(Duration::from_millis(1)).await;
                    assert_eq!(crate::task::submit_cpu(|| 7).unwrap().await, Some(7));
                }
                42
            }).unwrap()
        };
        assert_eq!(crate::task::block_on(pending), Some(42));
    }

    #[test]
    fn dropped_observer_retains_work_and_contextual_destruction() {
        struct Guard(Arc<AtomicBool>);
        impl Drop for Guard {
            fn drop(&mut self) {
                assert!(tokio::runtime::Handle::try_current().is_ok());
                self.0.store(true, Ordering::Release);
            }
        }
        let dropped = Arc::new(AtomicBool::new(false));
        let guard = Guard(dropped.clone());
        let (release, gate) = crate::promise::promise();
        let (started, start) = std::sync::mpsc::channel();
        let (done, finished) = std::sync::mpsc::channel();
        let pending = submit_continuation(async move {
            started.send(()).unwrap();
            gate.await.unwrap();
            drop(guard);
            done.send(()).unwrap();
        }).unwrap();
        start.recv_timeout(Duration::from_secs(5)).unwrap();
        drop(pending);
        assert!(!dropped.load(Ordering::Acquire));
        release.resolve(());
        finished.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(dropped.load(Ordering::Acquire));
    }

    #[test]
    fn completed_future_is_destroyed_inside_captured_context() {
        struct Completed(Arc<AtomicBool>);
        impl Future for Completed {
            type Output = ();
            fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<()> { Poll::Ready(()) }
        }
        impl Drop for Completed {
            fn drop(&mut self) {
                assert!(tokio::runtime::Handle::try_current().is_ok());
                self.0.store(true, Ordering::Release);
            }
        }
        let dropped = Arc::new(AtomicBool::new(false));
        let pending = submit_continuation(Completed(dropped.clone())).unwrap();
        assert_eq!(crate::task::block_on(pending), Some(()));
        assert!(dropped.load(Ordering::Acquire));
    }
}
