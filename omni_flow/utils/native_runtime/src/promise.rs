//! A loop-neutral single-result future. Completion wakes the registered task;
//! there is no polling thread and no dependency on a particular async runtime.
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

struct State<T> {
    value: Option<T>,
    closed: bool,
    waker: Option<Waker>,
}
pub struct Resolver<T> {
    state: Arc<Mutex<State<T>>>,
}
pub struct Promise<T> {
    state: Arc<Mutex<State<T>>>,
}
pub fn promise<T>() -> (Resolver<T>, Promise<T>) {
    let state = Arc::new(Mutex::new(State {
        value: None,
        closed: false,
        waker: None,
    }));
    (
        Resolver {
            state: state.clone(),
        },
        Promise { state },
    )
}
impl<T> Resolver<T> {
    pub fn is_closed(&self) -> bool {
        self.state.lock().unwrap().closed
    }
    pub fn try_resolve(self, value: T) -> Result<(), T> {
        let wake = {
            let mut state = self.state.lock().unwrap();
            if state.closed {
                return Err(value);
            }
            state.value = Some(value);
            state.closed = true;
            state.waker.take()
        };
        if let Some(wake) = wake {
            wake.wake();
        }
        Ok(())
    }
    pub fn resolve(self, value: T) -> bool {
        self.try_resolve(value).is_ok()
    }
}
impl<T> Drop for Resolver<T> {
    fn drop(&mut self) {
        let wake = {
            let mut state = self.state.lock().unwrap();
            if state.closed {
                return;
            }
            state.closed = true;
            state.waker.take()
        };
        if let Some(wake) = wake {
            wake.wake();
        }
    }
}
impl<T> Promise<T> {
    pub fn is_ready(&self) -> bool {
        self.state.lock().unwrap().closed
    }
    pub fn try_take(&mut self) -> Option<Option<T>> {
        let mut state = self.state.lock().unwrap();
        if state.closed {
            Some(state.value.take())
        } else {
            None
        }
    }
    /// Wait on the calling worker without creating a thread or polling timer.
    pub fn blocking_wait(mut self) -> Option<T> {
        if let Some(value) = self.try_take() {
            return value;
        }
        struct ThreadWake(std::thread::Thread);
        impl std::task::Wake for ThreadWake {
            fn wake(self: Arc<Self>) {
                self.0.unpark();
            }
            fn wake_by_ref(self: &Arc<Self>) {
                self.0.unpark();
            }
        }
        let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
        let mut context = Context::from_waker(&waker);
        let mut future = std::pin::pin!(self);
        loop {
            match future.as_mut().poll(&mut context) {
                Poll::Ready(value) => return value,
                Poll::Pending => std::thread::park(),
            }
        }
    }
}
impl<T> Future for Promise<T> {
    type Output = Option<T>;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut state = self.state.lock().unwrap();
        if state.closed {
            return Poll::Ready(state.value.take());
        }
        if state
            .waker
            .as_ref()
            .is_some_and(|old| old.will_wake(cx.waker()))
        {
            return Poll::Pending;
        }
        drop(state);
        // RawWaker's clone callback may itself complete this promise.
        let waker = cx.waker().clone();
        let mut state = self.state.lock().unwrap();
        if state.closed {
            let value = state.value.take();
            drop(state);
            drop(waker);
            return Poll::Ready(value);
        }
        let replaced = state.waker.replace(waker);
        drop(state);
        // A Waker can own the last task reference and run its destructor here.
        drop(replaced);
        Poll::Pending
    }
}
impl<T> Drop for Promise<T> {
    fn drop(&mut self) {
        let (waker, value) = {
            let mut state = self.state.lock().unwrap();
            state.closed = true;
            (state.waker.take(), state.value.take())
        };
        drop(waker);
        drop(value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::Wake;
    struct Counter(AtomicUsize);
    impl Wake for Counter {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }
    #[test]
    fn completion_wakes_registered_waiter_once() {
        let wake = Arc::new(Counter(AtomicUsize::new(0)));
        let waker = Waker::from(wake.clone());
        let mut context = Context::from_waker(&waker);
        let (resolver, promise) = promise();
        let mut promise = Box::pin(promise);
        assert!(promise.as_mut().poll(&mut context).is_pending());
        assert!(resolver.resolve(42));
        assert_eq!(wake.0.load(Ordering::Relaxed), 1);
        assert_eq!(promise.as_mut().poll(&mut context), Poll::Ready(Some(42)));
    }

    struct ReenterOnDrop {
        resolver: Option<Resolver<usize>>,
        unlocked: Arc<std::sync::atomic::AtomicBool>,
    }
    impl Wake for ReenterOnDrop {
        fn wake(self: Arc<Self>) {}
    }
    impl Drop for ReenterOnDrop {
        fn drop(&mut self) {
            let resolver = self.resolver.take().unwrap();
            let unlocked = resolver.state.try_lock().is_ok();
            self.unlocked.store(unlocked, Ordering::SeqCst);
            // Keep this regression bounded even if a lock-held drop returns.
            if unlocked {
                resolver.resolve(43);
            } else {
                std::mem::forget(resolver);
            }
        }
    }
    #[test]
    fn replacing_waker_allows_destructor_to_complete_same_promise() {
        let (resolver, future) = promise();
        let mut future = Box::pin(future);
        let unlocked = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let first = Waker::from(Arc::new(ReenterOnDrop {
            resolver: Some(resolver),
            unlocked: unlocked.clone(),
        }));
        assert!(future
            .as_mut()
            .poll(&mut Context::from_waker(&first))
            .is_pending());
        drop(first);
        let counter = Arc::new(Counter(AtomicUsize::new(0)));
        let replacement = Waker::from(counter.clone());
        assert!(future
            .as_mut()
            .poll(&mut Context::from_waker(&replacement))
            .is_pending());
        assert!(unlocked.load(Ordering::SeqCst));
        assert_eq!(counter.0.load(Ordering::Relaxed), 1);
        assert_eq!(
            future.as_mut().poll(&mut Context::from_waker(&replacement)),
            Poll::Ready(Some(43))
        );
    }
    #[test]
    fn cancelling_promise_drops_registered_waker_outside_state_lock() {
        let (resolver, future) = promise();
        let mut future = Box::pin(future);
        let unlocked = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let first = Waker::from(Arc::new(ReenterOnDrop {
            resolver: Some(resolver),
            unlocked: unlocked.clone(),
        }));
        assert!(future
            .as_mut()
            .poll(&mut Context::from_waker(&first))
            .is_pending());
        drop(first);
        drop(future);
        assert!(unlocked.load(Ordering::SeqCst));
    }
    #[test]
    fn cancelling_completed_promise_drops_value_outside_state_lock() {
        struct ValueDrop {
            state: std::sync::Weak<Mutex<State<ValueDrop>>>,
            unlocked: Arc<std::sync::atomic::AtomicBool>,
        }
        impl Drop for ValueDrop {
            fn drop(&mut self) {
                let state = self.state.upgrade().unwrap();
                self.unlocked
                    .store(state.try_lock().is_ok(), Ordering::SeqCst);
            }
        }
        let (resolver, future) = promise();
        let unlocked = Arc::new(std::sync::atomic::AtomicBool::new(false));
        assert!(resolver.resolve(ValueDrop {
            state: Arc::downgrade(&future.state),
            unlocked: unlocked.clone(),
        }));
        drop(future);
        assert!(unlocked.load(Ordering::SeqCst));
    }
    #[test]
    fn raw_waker_clone_can_complete_the_promise_before_registration() {
        use std::task::{RawWaker, RawWakerVTable};
        struct CloneCompletion {
            resolver: Mutex<Option<Resolver<usize>>>,
            unlocked: std::sync::atomic::AtomicBool,
        }
        unsafe fn clone(data: *const ()) -> RawWaker {
            // Every raw pointer owns one Arc reference. Borrow this reference
            // and create the separate reference returned by the clone callback.
            let owner = std::mem::ManuallyDrop::new(unsafe {
                Arc::from_raw(data.cast::<CloneCompletion>())
            });
            if let Some(resolver) = owner.resolver.lock().unwrap().take() {
                let unlocked = resolver.state.try_lock().is_ok();
                owner.unlocked.store(unlocked, Ordering::SeqCst);
                if unlocked {
                    resolver.resolve(47);
                } else {
                    // A regression reports failure rather than deadlocking
                    // this test while dropping the still-open resolver.
                    std::mem::forget(resolver);
                }
            }
            RawWaker::new(Arc::into_raw(Arc::clone(&owner)).cast(), &VTABLE)
        }
        unsafe fn consume(data: *const ()) {
            // wake/drop each consume exactly the reference carried by data.
            drop(unsafe { Arc::from_raw(data.cast::<CloneCompletion>()) });
        }
        unsafe fn wake_by_ref(_: *const ()) {}
        static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, consume, wake_by_ref, consume);
        let (resolver, future) = promise();
        let owner = Arc::new(CloneCompletion {
            resolver: Mutex::new(Some(resolver)),
            unlocked: std::sync::atomic::AtomicBool::new(false),
        });
        // The vtable maintains Arc ownership, and owner outlives the test poll.
        let waker =
            unsafe { Waker::from_raw(RawWaker::new(Arc::into_raw(owner.clone()).cast(), &VTABLE)) };
        let mut future = Box::pin(future);
        assert_eq!(
            future.as_mut().poll(&mut Context::from_waker(&waker)),
            Poll::Ready(Some(47))
        );
        assert!(owner.unlocked.load(Ordering::SeqCst));
    }
}
