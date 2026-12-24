//! Coalesced single-owner command mailbox using the CompletionPort protocol.
//!
//! This is an unbounded command queue, like std::sync::mpsc::channel: admission
//! and physical operation capacity remain the caller's responsibility. It adds
//! no executor, operation lifecycle, cancellation or completion authority.
//! Only an empty-to-nonempty transition writes the Unix notification. Drain,
//! notification reset and enqueue share CompletionPort's mutex: a racing send
//! is either included in the drained batch or observes the empty queue and
//! rearms the fd. Partial drains rearm under that same lock before returning.
//! Owners must process shutdown commands in FIFO order and finish their real
//! physical fences before dropping the receiver. Dropping senders is not stop.
use crate::completion_port::{CompletionPort, SubmitError, Submitter};
use std::io;
use std::os::fd::{AsRawFd, RawFd};

pub struct MailboxSender<T>(Submitter<T>);
pub struct MailboxReceiver<T>(CompletionPort<T>);

pub fn mailbox<T>() -> io::Result<(MailboxSender<T>, MailboxReceiver<T>)> {
    // No policy capacity: an in-memory queue cannot contain usize::MAX values.
    let receiver = CompletionPort::new(usize::MAX)?;
    Ok((MailboxSender(receiver.submitter()), MailboxReceiver(receiver)))
}
impl<T> Clone for MailboxSender<T> {
    fn clone(&self) -> Self { Self(self.0.clone()) }
}
impl<T> MailboxSender<T> {
    pub fn send(&self, value: T) -> Result<(), SubmitError<T>> { self.0.submit(value) }
}
impl<T> MailboxReceiver<T> {
    /// Bound each owner turn so socket IO continues under command producer load.
    /// The fd remains readable if commands remain; no new producer is required.
    pub fn drain_limit(&mut self, limit: usize) -> io::Result<Vec<T>> {
        self.0.drain_limit(limit)
    }
}
impl<T> AsRawFd for MailboxReceiver<T> {
    fn as_raw_fd(&self) -> RawFd { self.0.as_raw_fd() }
}

/// Await readiness on this exact CompletionPort instead of parking a domain
/// worker in recv. FIFO/notification reset remain the original shared protocol.
#[cfg(feature="io")]
pub struct AsyncMailboxReceiver<T> {descriptor:tokio::io::unix::AsyncFd<MailboxReceiver<T>>}
#[cfg(feature="io")]
impl<T> MailboxReceiver<T> {
    pub fn into_async(self)->io::Result<AsyncMailboxReceiver<T>> {
        crate::io::register_fd(self).map(|descriptor|AsyncMailboxReceiver {descriptor})
    }
}
#[cfg(feature="io")]
impl<T> AsyncMailboxReceiver<T> {
    pub async fn next(&mut self)->io::Result<T> {
        loop {
            if let Some(value)=self.descriptor.get_mut().drain_limit(1)?.pop(){return Ok(value);}
            // Empty drain/reset and producer enqueue share CompletionPort's
            // mutex. A racing send either stays ready or rearms the same fd.
            self.descriptor.readable_mut().await?.clear_ready();
        }
    }
}

#[cfg(all(test,feature="io"))]
mod async_tests {
    use super::*;
    #[test]
    fn fifo_survives_ready_before_wait_and_rearm_after_empty_drain() {
        let (sender,receiver)=mailbox().unwrap();
        sender.send(1).unwrap();
        let (entered,first)=std::sync::mpsc::channel();
        let pending=crate::io::submit(async move {
            let mut receiver=receiver.into_async().unwrap();
            let one=receiver.next().await.unwrap();entered.send(()).unwrap();
            let two=receiver.next().await.unwrap();(one,two)
        }).unwrap();
        first.recv_timeout(std::time::Duration::from_secs(1)).unwrap();
        sender.send(2).unwrap();
        assert_eq!(crate::task::block_on(pending),Some((1,2)));
    }
}
