//! Interpreter-host shutdown ordering, without owning requests or resources.
//! Hooks close their original hosts on the calling thread. In particular, this
//! coordinator must never run on an executor that one of its hooks joins.
use std::sync::{Arc, Mutex};

pub(crate) const SEAL_PHASE: u8 = 2;
pub(crate) const LAST_PHASE: u8 = 5;
pub type Close<E> = Arc<dyn Fn() -> Result<(), E> + Send + Sync>;
struct Hook<E> {
    identity: usize,
    phase: u8,
    barrier: bool,
    close: Close<E>,
    rollback: Option<Close<E>>,
}
struct Entry<E> {
    hook: Arc<Hook<E>>,
    complete: bool,
}
struct State<E> {
    sealed: bool,
    closing: bool,
    complete: bool,
    hooks: Vec<Entry<E>>,
}
pub struct HostGroup<E> {
    pid: u32,
    state: Mutex<State<E>>,
}
pub enum CloseError<E> {
    Unavailable(&'static str),
    Failed(Vec<Failure<E>>),
}
pub enum Failure<E> {
    Hook(E),
    Panicked,
}
impl<E> Default for HostGroup<E> {
    fn default() -> Self {
        Self::new()
    }
}
impl<E> HostGroup<E> {
    pub fn new() -> Self {
        Self {
            pid: std::process::id(),
            state: Mutex::new(State {
                sealed: false,
                closing: false,
                complete: false,
                hooks: Vec::new(),
            }),
        }
    }
    pub fn register(
        &self,
        identity: usize,
        phase: u8,
        barrier: bool,
        close: Close<E>,
    ) -> Result<(), &'static str> {
        self.register_with_rollback(identity, phase, barrier, close, None)
    }
    pub fn register_with_rollback(
        &self,
        identity: usize,
        phase: u8,
        barrier: bool,
        close: Close<E>,
        rollback: Option<Close<E>>,
    ) -> Result<(), &'static str> {
        if self.pid != std::process::id() {
            return Err("host group inherited across fork");
        }
        if phase > LAST_PHASE
            || identity == 0
            || rollback.is_some() && (phase != SEAL_PHASE || !barrier)
        {
            return Err("invalid native host shutdown hook");
        }
        let mut state = self.state.lock().unwrap();
        if state.sealed {
            return Err("native host shutdown registration is closed");
        }
        if let Some(existing) = state
            .hooks
            .iter()
            .find(|entry| entry.hook.identity == identity)
        {
            return if existing.hook.phase == phase
                && existing.hook.barrier == barrier
                && existing.hook.rollback.is_some() == rollback.is_some()
            {
                Ok(())
            } else {
                Err("native host hook binding changed")
            };
        }
        state.hooks.push(Entry {
            hook: Arc::new(Hook {
                identity,
                phase,
                barrier,
                close,
                rollback,
            }),
            complete: false,
        });
        Ok(())
    }
    pub fn close(&self) -> Result<(), CloseError<E>> {
        if self.pid != std::process::id() {
            return Err(CloseError::Unavailable("host group inherited across fork"));
        }
        let hooks = {
            let mut state = self.state.lock().unwrap();
            if state.complete {
                return Ok(());
            }
            if state.closing {
                return Err(CloseError::Unavailable(
                    "native host shutdown is still unconfirmed",
                ));
            }
            state.sealed = true;
            state.closing = true;
            state
                .hooks
                .iter()
                .filter(|entry| !entry.complete || entry.hook.barrier)
                .map(|entry| entry.hook.clone())
                .collect::<Vec<_>>()
        };
        // Resets an unsuccessful attempt, including unwinding, without dropping
        // provider references under the state mutex.
        struct Attempt<'a, E>(&'a HostGroup<E>);
        impl<E> Drop for Attempt<'_, E> {
            fn drop(&mut self) {
                self.0.state.lock().unwrap().closing = false;
            }
        }
        let _attempt = Attempt(self);
        for phase in 0..=LAST_PHASE {
            let mut errors = Vec::new();
            for hook in hooks.iter().filter(|hook| hook.phase == phase) {
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (hook.close)())) {
                    Ok(Ok(())) => {
                        if !hook.barrier {
                            let mut state = self.state.lock().unwrap();
                            let entry = state
                                .hooks
                                .iter_mut()
                                .find(|entry| entry.hook.identity == hook.identity)
                                .unwrap();
                            entry.complete = true;
                        }
                    }
                    Ok(Err(error)) => errors.push(Failure::Hook(error)),
                    Err(_) => errors.push(Failure::Panicked),
                }
            }
            // A live earlier host may still need every later execution domain.
            // Attempt siblings, but do not destroy its dependencies after error.
            if !errors.is_empty() {
                // The seal phase freezes original host admission. Before physical close
                // starts, reopen those same gates on failure so accepted work
                // and its real retained cleanup can finish for an explicit retry.
                if phase == SEAL_PHASE {
                    for hook in hooks.iter().filter(|hook| hook.phase == SEAL_PHASE).rev() {
                        if let Some(rollback) = &hook.rollback {
                            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                rollback()
                            })) {
                                Ok(Ok(())) => {}
                                Ok(Err(error)) => errors.push(Failure::Hook(error)),
                                Err(_) => errors.push(Failure::Panicked),
                            }
                        }
                    }
                }
                return Err(CloseError::Failed(errors));
            }
        }
        let retired = {
            let mut state = self.state.lock().unwrap();
            state.complete = true;
            std::mem::take(&mut state.hooks)
        };
        drop(retired);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    #[test]
    fn failure_preserves_original_hook_retry_and_later_physical_dependencies() {
        let group = HostGroup::new();
        let ready = Arc::new(AtomicBool::new(false));
        let calls = Arc::new(Mutex::new(Vec::new()));
        let physical = ready.clone();
        let observed = calls.clone();
        group
            .register(
                1,
                0,
                false,
                Arc::new(move || {
                    observed.lock().unwrap().push(0);
                    if physical.load(Ordering::Acquire) {
                        Ok(())
                    } else {
                        Err("original physical host still live")
                    }
                }),
            )
            .unwrap();
        for phase in 1..=2 {
            let observed = calls.clone();
            group
                .register(
                    phase as usize + 1,
                    phase,
                    false,
                    Arc::new(move || {
                        observed.lock().unwrap().push(phase);
                        Ok(())
                    }),
                )
                .unwrap();
        }
        assert!(matches!(group.close(), Err(CloseError::Failed(_))));
        assert_eq!(*calls.lock().unwrap(), [0]);
        assert!(group.register(4, 0, false, Arc::new(|| Ok(()))).is_err());
        ready.store(true, Ordering::Release);
        assert!(group.close().is_ok());
        assert!(group.close().is_ok());
        assert_eq!(*calls.lock().unwrap(), [0, 0, 1, 2]);
    }
    #[test]
    fn retry_repeats_barrier_but_not_confirmed_terminal_close_and_preserves_all_errors() {
        let group = HostGroup::new();
        let barrier = Arc::new(AtomicUsize::new(0));
        let terminal = Arc::new(AtomicUsize::new(0));
        let retry = Arc::new(AtomicBool::new(false));
        let observed = barrier.clone();
        group
            .register(
                1,
                0,
                true,
                Arc::new(move || {
                    observed.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                }),
            )
            .unwrap();
        let observed = terminal.clone();
        group
            .register(
                2,
                0,
                false,
                Arc::new(move || {
                    observed.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                }),
            )
            .unwrap();
        for identity in 3..=4 {
            let ready = retry.clone();
            group
                .register(
                    identity,
                    1,
                    false,
                    Arc::new(move || {
                        if ready.load(Ordering::Acquire) {
                            Ok(())
                        } else {
                            Err(identity)
                        }
                    }),
                )
                .unwrap();
        }
        match group.close() {
            Err(CloseError::Failed(errors)) => assert_eq!(errors.len(), 2),
            _ => panic!("missing sibling failures"),
        }
        retry.store(true, Ordering::Release);
        assert!(group.close().is_ok());
        assert_eq!(barrier.load(Ordering::SeqCst), 2);
        assert_eq!(terminal.load(Ordering::SeqCst), 1);
    }
    #[test]
    fn shutdown_runs_on_caller_thread_and_reentry_does_not_wait_for_itself() {
        let group = Arc::new(HostGroup::<()>::new());
        let weak = Arc::downgrade(&group);
        let caller = std::thread::current().id();
        group
            .register(
                1,
                0,
                false,
                Arc::new(move || {
                    assert_eq!(std::thread::current().id(), caller);
                    assert!(matches!(
                        weak.upgrade().unwrap().close(),
                        Err(CloseError::Unavailable(_))
                    ));
                    Ok(())
                }),
            )
            .unwrap();
        assert!(group.close().is_ok());
    }
    #[test]
    fn provider_last_reference_is_released_outside_group_mutex() {
        struct Reenter {
            group: std::sync::Weak<HostGroup<()>>,
            dropped: Arc<AtomicBool>,
        }
        impl Drop for Reenter {
            fn drop(&mut self) {
                let group = self.group.upgrade().unwrap();
                assert!(group.state.try_lock().is_ok());
                assert!(group.close().is_ok());
                self.dropped.store(true, Ordering::Release);
            }
        }
        let group = Arc::new(HostGroup::new());
        let dropped = Arc::new(AtomicBool::new(false));
        let reenter = Reenter {
            group: Arc::downgrade(&group),
            dropped: dropped.clone(),
        };
        group
            .register(
                1,
                0,
                false,
                Arc::new(move || {
                    let _ = &reenter;
                    Ok(())
                }),
            )
            .unwrap();
        assert!(group.close().is_ok());
        assert!(dropped.load(Ordering::Acquire));
    }
    #[test]
    fn failed_seal_barrier_reopens_original_gates_before_any_physical_close() {
        let group = HostGroup::new();
        let sealed = Arc::new(AtomicBool::new(false));
        let busy = Arc::new(AtomicBool::new(true));
        let closed = Arc::new(AtomicBool::new(false));
        let gate = sealed.clone();
        let resume = sealed.clone();
        group
            .register_with_rollback(
                1,
                SEAL_PHASE,
                true,
                Arc::new(move || {
                    gate.store(true, Ordering::Release);
                    Ok(())
                }),
                Some(Arc::new(move || {
                    resume.store(false, Ordering::Release);
                    Ok(())
                })),
            )
            .unwrap();
        let original = busy.clone();
        group
            .register(
                2,
                SEAL_PHASE,
                true,
                Arc::new(move || {
                    if original.load(Ordering::Acquire) {
                        Err("accepted cleanup is still live")
                    } else {
                        Ok(())
                    }
                }),
            )
            .unwrap();
        let gate = sealed.clone();
        let retired = closed.clone();
        group
            .register(
                3,
                SEAL_PHASE + 1,
                false,
                Arc::new(move || {
                    assert!(gate.load(Ordering::Acquire));
                    retired.store(true, Ordering::Release);
                    Ok(())
                }),
            )
            .unwrap();
        assert!(matches!(group.close(), Err(CloseError::Failed(_))));
        assert!(!sealed.load(Ordering::Acquire));
        assert!(!closed.load(Ordering::Acquire));
        // Original cleanup remains authorized; no second resource/activity
        // count is used to pretend that it has completed.
        busy.store(false, Ordering::Release);
        assert!(group.close().is_ok());
        assert!(closed.load(Ordering::Acquire));
    }
}
