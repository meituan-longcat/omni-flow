//! Shared native deadline scheduling backed by `omni_native_runtime::io::timer::AlarmGroup`
//! (no dedicated timer OS thread). Dropping a `Registration` cancels the pending alarm
//! and drops the unexecuted callback. A callback already executing is not interrupted.
use crate::{Error, Result};
use std::{
    sync::{Arc, Mutex, OnceLock},
    time::{Duration, Instant},
};

type Callback = Box<dyn FnOnce() + Send>;

pub(crate) struct Registration {
    cancel: tokio_util::sync::CancellationToken,
    callback: Arc<Mutex<Option<Callback>>>,
}
impl Drop for Registration {
    fn drop(&mut self) {
        self.cancel.cancel();
        let _ = self.callback.lock().unwrap().take();
    }
}

fn alarms() -> Result<&'static omni_native_runtime::io::timer::AlarmGroup> {
    static ALARMS: OnceLock<std::result::Result<omni_native_runtime::io::timer::AlarmGroup, String>> =
        OnceLock::new();
    ALARMS
        .get_or_init(|| {
            omni_native_runtime::io::timer::AlarmGroup::new().map_err(|error| error.to_string())
        })
        .as_ref()
        .map_err(|error| Error::Runtime(error.clone()))
}

/// Preserve valid Python float durations beyond Rust's finite duration range.
/// Callers retain their own positive/zero policy; invalid values never become
/// an accidental infinite wait.
pub(crate) fn duration_from_seconds(seconds: f64) -> Result<Duration> {
    if !seconds.is_finite() || seconds < 0.0 {
        return Err(Error::Protocol(
            "duration must be finite and nonnegative".into(),
        ));
    }
    Ok(Duration::try_from_secs_f64(seconds).unwrap_or(Duration::MAX))
}

/// None is a future deadline outside the platform's Instant range. Waiting
/// remains cancellable and keeps its physical callback until registration Drop.
pub(crate) fn after(delay: Duration) -> Option<Instant> {
    Instant::now().checked_add(delay)
}

/// OS condition variables and channel waits also construct an Instant internally.
/// Bound one physical sleep, while each caller keeps its full logical deadline.
pub(crate) fn wait_slice(remaining: Duration) -> Duration {
    remaining.min(Duration::from_secs(86_400))
}
pub(crate) fn schedule(
    delay: Duration,
    callback: impl FnOnce() + Send + 'static,
) -> Result<Registration> {
    let slot: Arc<Mutex<Option<Callback>>> = Arc::new(Mutex::new(Some(Box::new(callback))));
    let cancel = tokio_util::sync::CancellationToken::new();
    if after(delay).is_some() {
        let alarm = alarms()?
            .schedule(delay)
            .map_err(|error| Error::Runtime(error.to_string()))?;
        let watch_cancel = cancel.clone();
        let fire_slot = slot.clone();
        crate::support::task::Task::try_spawn_background(async move {
            tokio::select! {
                biased;
                _ = watch_cancel.cancelled() => {}
                outcome = alarm => {
                    if outcome.is_some() {
                        let cb = fire_slot.lock().unwrap().take();
                        if let Some(cb) = cb {
                            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(cb));
                        }
                    }
                }
            }
        })
        .map_err(|error| Error::Runtime(error.into()))?;
    }
    Ok(Registration {
        cancel,
        callback: slot,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };

    #[test]
    fn finite_float_beyond_duration_range_is_far_future_and_invalid_values_fail() {
        assert_eq!(duration_from_seconds(1e300).unwrap(), Duration::MAX);
        assert!(after(duration_from_seconds(1e300).unwrap()).is_none());
        assert_eq!(
            duration_from_seconds(1.25).unwrap(),
            Duration::from_millis(1250)
        );
        for invalid in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -1.0] {
            assert!(duration_from_seconds(invalid).is_err());
        }
    }

    #[test]
    fn unrepresentable_instant_keeps_callback_until_registration_is_cancelled() {
        struct Owner(std::sync::mpsc::Sender<()>);
        impl Drop for Owner {
            fn drop(&mut self) {
                self.0.send(()).unwrap();
            }
        }
        // The duration itself is representable; only the platform date overflows.
        let delay = Duration::from_secs(u64::MAX / 2 + 1);
        assert!(after(delay).is_none());
        let (dropped, observed) = std::sync::mpsc::channel();
        let owner = Owner(dropped);
        let invoked = Arc::new(AtomicBool::new(false));
        let called = invoked.clone();
        let registration = schedule(delay, move || {
            let _owner = owner;
            called.store(true, Ordering::Release);
        })
        .unwrap();
        assert!(matches!(
            observed.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));
        drop(registration);
        observed.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(!invoked.load(Ordering::Acquire));
    }
}
