//! Bounded native-to-loop notifications. No Python calls and no worker thread.
//!
//! Reserve a result slot before starting an observation. Completing a ticket
//! queues an owned value and makes `AsRawFd` readable; the owner loop drains it.
//! Tickets own observation capacity only, never the operation's physical lease.
//! Closing/dropping a receiver detaches observations; it does not cancel IO.
//! A full port rejects admission explicitly rather than blocking a producer.
use std::collections::VecDeque;
use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};

struct State<T> {
    queue: VecDeque<T>,
    occupied: usize,
    closed: bool,
    writer: Option<UnixStream>,
}
struct Inner<T> {
    state: Mutex<State<T>>,
    capacity: usize,
    pid: u32,
}
/// Single owner-loop receiver. Keep it alive while its fd is registered.
pub struct CompletionPort<T> {
    reader: Option<UnixStream>,
    inner: Arc<Inner<T>>,
}
/// Cloneable admission handle; cloning does not reserve capacity.
pub struct Submitter<T> {
    inner: Arc<Inner<T>>,
}
impl<T> Clone for Submitter<T> {
    fn clone(&self) -> Self { Self { inner: self.inner.clone() } }
}
/// One non-cloneable, pre-reserved result slot.
pub struct Ticket<T> { inner: Option<Arc<Inner<T>>> }
#[derive(Debug, PartialEq, Eq)]
pub enum ReserveError { Full, Closed }
#[derive(Debug)]
pub enum CompleteError<T> { Closed(T), Notify(io::Error, T) }
/// Immediate submission reserves and completes under one lock.
#[derive(Debug)]
pub enum SubmitError<T> { Full(T), Closed(T), Notify(io::Error, T) }

impl<T> State<T> {
    fn enqueue(&mut self, value: T) -> Result<(), CompleteError<T>> {
        if self.queue.is_empty() {
            let mut writer = self.writer.as_ref().unwrap();
            loop {
                match writer.write(&[1]) {
                    Ok(1) => break,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                    result => {
                        let error = result.err().unwrap_or_else(|| io::Error::new(io::ErrorKind::WriteZero, "completion notification"));
                        return Err(CompleteError::Notify(error, value));
                    }
                }
            }
        }
        self.queue.push_back(value);
        Ok(())
    }
}

impl<T> CompletionPort<T> {
    pub fn new(capacity: usize) -> io::Result<Self> {
        if capacity == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "zero completion capacity"));
        }
        let (reader, writer) = UnixStream::pair()?;
        reader.set_nonblocking(true)?;
        writer.set_nonblocking(true)?;
        Ok(Self { reader: Some(reader), inner: Arc::new(Inner {
            state: Mutex::new(State { queue: VecDeque::new(), occupied: 0, closed: false, writer: Some(writer) }),
            capacity, pid: std::process::id(),
        }) })
    }
    pub fn submitter(&self) -> Submitter<T> { Submitter { inner: self.inner.clone() } }
    /// Drain a coalesced notification and its results atomically against sends.
    /// The caller performs conversion/delivery after this method returns.
    pub fn drain(&mut self) -> io::Result<Vec<T>> {
        self.drain_limit(usize::MAX)
    }
    /// Bound conversion work per loop turn. A partial drain re-arms readiness
    /// under the enqueue lock, so remaining results need no timer or producer.
    pub fn drain_limit(&mut self, limit: usize) -> io::Result<Vec<T>> {
        if self.inner.pid != std::process::id() {
            return Err(io::Error::other("completion port inherited across fork"));
        }
        if limit == 0 { return Err(io::Error::new(io::ErrorKind::InvalidInput, "zero drain budget")); }
        let mut state = self.inner.state.lock().unwrap();
        if state.closed || state.queue.is_empty() { return Ok(Vec::new()); }
        // A nonempty queue emits one byte. Consuming under the same mutex as
        // enqueue prevents the empty/read/reset race that loses notifications.
        let mut bytes = [0u8; 64];
        loop {
            match self.reader.as_mut().unwrap().read(&mut bytes) {
                Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "completion notifier closed")),
                Ok(_) => (),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(e) => return Err(e),
            }
        }
        let count = limit.min(state.queue.len());
        // Rearm before removing values: a notification error must not lose them.
        if count < state.queue.len() {
            let mut writer = state.writer.as_ref().unwrap();
            loop {
                match writer.write(&[1]) {
                    Ok(1) => break,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                    Err(e) => return Err(e),
                    _ => return Err(io::Error::new(io::ErrorKind::WriteZero, "completion rearm")),
                }
            }
        }
        let values = state.queue.drain(..count).collect();
        state.occupied -= count;
        drop(state);
        Ok(values)
    }
    /// Unregister the fd from the loop before calling close or dropping the port.
    pub fn close(&mut self) {
        if self.inner.pid != std::process::id() { drop(self.reader.take()); return; }
        let (values, writer) = {
            let mut state = self.inner.state.lock().unwrap();
            state.closed = true;
            let values = std::mem::take(&mut state.queue);
            state.occupied -= values.len();
            (values, state.writer.take())
        };
        // Outstanding tickets retain capacity accounting, not open fds.
        drop(self.reader.take());
        drop(writer);
        // Owned payload destructors may reenter the submitter.
        drop(values);
    }
}
impl<T> AsRawFd for CompletionPort<T> {
    fn as_raw_fd(&self) -> RawFd { self.reader.as_ref().map_or(-1, AsRawFd::as_raw_fd) }
}
impl<T> Drop for CompletionPort<T> {
    fn drop(&mut self) {
        if self.inner.pid != std::process::id() {
            // Payload destructors can contain parent runtime locks or Python
            // finalizers. Close this child's reader, never destroy that state.
            drop(self.reader.take());
            std::mem::forget(self.inner.clone());
            return;
        }
        self.close();
    }
}
impl<T> Submitter<T> {
    /// Submit an already-owned value without a separate reservation round trip.
    /// Failed admission/notification returns ownership without consuming capacity.
    pub fn submit(&self, value: T) -> Result<(), SubmitError<T>> {
        if self.inner.pid != std::process::id() { return Err(SubmitError::Closed(value)); }
        let mut state = self.inner.state.lock().unwrap();
        if state.closed { return Err(SubmitError::Closed(value)); }
        if state.occupied == self.inner.capacity { return Err(SubmitError::Full(value)); }
        match state.enqueue(value) {
            Ok(()) => { state.occupied += 1; Ok(()) }
            Err(CompleteError::Notify(error, value)) => Err(SubmitError::Notify(error, value)),
            Err(CompleteError::Closed(value)) => Err(SubmitError::Closed(value)),
        }
    }
    pub fn reserve(&self) -> Result<Ticket<T>, ReserveError> {
        if self.inner.pid != std::process::id() { return Err(ReserveError::Closed); }
        let mut state = self.inner.state.lock().unwrap();
        if state.closed { return Err(ReserveError::Closed); }
        if state.occupied == self.inner.capacity { return Err(ReserveError::Full); }
        state.occupied += 1;
        Ok(Ticket { inner: Some(self.inner.clone()) })
    }
}
impl<T> Ticket<T> {
    pub fn complete(mut self, value: T) -> Result<(), CompleteError<T>> {
        let inner = self.inner.take().unwrap();
        if inner.pid != std::process::id() { return Err(CompleteError::Closed(value)); }
        let mut state = inner.state.lock().unwrap();
        if state.closed {
            state.occupied -= 1;
            return Err(CompleteError::Closed(value));
        }
        let result = state.enqueue(value);
        if result.is_err() { state.occupied -= 1; }
        result
    }
}
impl<T> Drop for Ticket<T> {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.take() {
            if inner.pid != std::process::id() {std::mem::forget(inner);return;}
            inner.state.lock().unwrap().occupied -= 1;
        }
    }
}

#[cfg(test)]
mod tests;
