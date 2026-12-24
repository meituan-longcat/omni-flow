//! Submission lifetime, separate from slot reservation and logical publication.
use super::pool::StoragePin;
use super::Completion;

/// Created before accessing a backend. A synchronous adapter may disarm only
/// after IO and durability work has returned. Future async adapters must retain
/// this object through their real fences, not through a client poll deadline.
pub(super) struct IoGuard { pins: Option<Vec<StoragePin>> }
impl IoGuard {
    pub fn new(pins: Vec<StoragePin>) -> Self { Self { pins: Some(pins) } }
    pub fn pins(&self) -> &[StoragePin] { self.pins.as_deref().unwrap() }
    /// Unknown read completion retains the actual read locks and backing
    /// forever, blocking writes/free but not independent immutable readers.
    /// This is not completion and does not release the scheduler byte charge.
    pub fn retain_unknown_read(mut self) {
        if self.pins().iter().all(StoragePin::read_only) {
            std::mem::forget(self.pins.take().unwrap());
        }
        // A mistaken mixed/write caller still takes ordinary quarantine Drop.
    }
    pub fn finish(mut self, outcome: Completion) -> Completion {
        if !matches!(outcome, Completion::Unknown(_)) { self.pins.take(); }
        outcome
    }
}
impl Drop for IoGuard {
    fn drop(&mut self) {
        if let Some(pins) = self.pins.take() {
            // No implicit abort on cancel, unwinding or an abandoned handle.
            // Retain both backing and pins, not only generation metadata.
            for pin in &pins { pin.quarantine(); }
            // Fail-closed retention until process exit. A durable reconciler
            // must replace this before async service recovery is supported.
            std::mem::forget(pins);
        }
    }
}
