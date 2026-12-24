use super::*;
use crate::transport::network::SdkReaderScope;
use std::sync::mpsc;
use std::task::{Wake, Waker};

struct Noop;
impl Wake for Noop { fn wake(self: Arc<Self>) {} }
fn owner() -> Arc<Py<PyAny>> {
    pyo3::prepare_freethreaded_python();
    omni_native_runtime::bindings::python::with_python(|py| Arc::new(py.None()))
}
fn current_is(owner: &Arc<Py<PyAny>>) -> bool {
    SDK_LOOP.with(|slot| slot.borrow().as_ref().is_some_and(|value| Arc::ptr_eq(value, owner)))
}

#[test]
fn native_scope_and_pending_poll_progress_while_another_thread_holds_gil() {
    let owner = owner();
    let token = CancellationToken::default();
    let retained = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel();
    let worker = omni_native_runtime::bindings::python::with_python(|_| {
        let worker = std::thread::spawn(move || {
            let started = Instant::now();
            let scope = ReaderScope { event_loop: owner.clone() };
            scope.run(Box::new({let owner = owner.clone(); move || {
                assert!(current_is(&owner)); Ok(())
            }})).unwrap();
            let mut polls = 0;
            let expected = owner.clone();
            let mut future = SdkFuture {
                event_loop: owner,
                cancellation: Some(token),
                retained: Some(retained),
                future: Box::pin(std::future::poll_fn(move |_| {
                    assert!(current_is(&expected));
                    assert!(SDK_CANCEL.with(|s| s.borrow().is_some()));
                    assert!(SDK_RETAIN.with(|s| s.borrow().is_some()));
                    polls += 1;
                    if polls == 1 { Poll::Pending } else { Poll::Ready(Ok(())) }
                })),
            };
            let waker = Waker::from(Arc::new(Noop));
            let mut cx = Context::from_waker(&waker);
            assert!(Pin::new(&mut future).poll(&mut cx).is_pending());
            assert!(SDK_LOOP.with(|s| s.borrow().is_none()));
            assert!(SDK_CANCEL.with(|s| s.borrow().is_none()));
            assert!(SDK_RETAIN.with(|s| s.borrow().is_none()));
            assert!(matches!(Pin::new(&mut future).poll(&mut cx), Poll::Ready(Ok(()))));
            let mut scoped = scope.scope_future(Box::pin(async { Ok(()) }));
            assert!(matches!(scoped.as_mut().poll(&mut cx), Poll::Ready(Ok(()))));
            let _ = tx.send(started.elapsed());
        });
        let elapsed = rx.recv_timeout(Duration::from_secs(2));
        // Return the handle before asserting so a regression cannot deadlock join under GIL.
        (worker, elapsed)
    });
    worker.0.join().unwrap();
    eprintln!("native scope/pending/ready poll under held GIL: {:?}", worker.1);
    assert!(worker.1.is_ok(), "native-only progress must not require the GIL");
}

#[test]
fn nested_scope_restores_owner_after_error_and_panic_and_releases_references() {
    let outer = owner();
    let inner = owner();
    let weak = Arc::downgrade(&inner);
    attached(outer.clone(), || {
        let result: Result<()> = attached(inner.clone(), || {
            assert!(current_is(&inner));
            Err(Error::Runtime("expected".into()))
        });
        assert!(result.is_err());
        assert!(current_is(&outer));
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            attached(inner.clone(), || panic!("scope unwind"));
        }));
        assert!(panic.is_err());
        assert!(current_is(&outer));
    });
    assert!(SDK_LOOP.with(|slot| slot.borrow().is_none()));
    assert_eq!(Arc::strong_count(&outer), 1);
    drop(inner);
    assert!(weak.upgrade().is_none());
}
