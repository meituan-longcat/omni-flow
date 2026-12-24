use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

#[test]
fn reservation_and_completed_results_share_one_bound() {
    let mut port = CompletionPort::new(2).unwrap();
    let sender = port.submitter();
    let first = sender.reserve().unwrap();
    let second = sender.reserve().unwrap();
    assert!(matches!(sender.reserve(), Err(ReserveError::Full)));
    first.complete(1).unwrap();
    assert!(matches!(sender.reserve(), Err(ReserveError::Full)));
    drop(second);
    sender.reserve().unwrap().complete(2).unwrap();
    assert_eq!(port.drain().unwrap(), vec![1, 2]);
    assert!(port.drain().unwrap().is_empty());
    assert!(sender.reserve().is_ok());
}

#[test]
fn close_detaches_observation_without_taking_operation_ownership() {
    let mut port = CompletionPort::new(2).unwrap();
    let sender = port.submitter();
    let ticket = sender.reserve().unwrap();
    sender.reserve().unwrap().complete(1).unwrap();
    port.close();
    assert_eq!(port.as_raw_fd(), -1);
    assert!(sender.inner.state.lock().unwrap().writer.is_none());
    assert!(matches!(sender.reserve(), Err(ReserveError::Closed)));
    assert!(matches!(ticket.complete(2), Err(CompleteError::Closed(2))));
    assert!(port.drain().unwrap().is_empty());
    assert_eq!(sender.inner.state.lock().unwrap().occupied, 0);
}

#[test]
fn drop_receiver_rejects_late_completion_and_releases_payload_outside_lock() {
    struct Reenter { sender: Submitter<Reenter>, drops: Arc<AtomicUsize> }
    impl Drop for Reenter {
        fn drop(&mut self) {
            assert!(matches!(self.sender.reserve(), Err(ReserveError::Closed)));
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }
    let port = CompletionPort::new(2).unwrap();
    let sender = port.submitter();
    let late = sender.reserve().unwrap();
    let drops = Arc::new(AtomicUsize::new(0));
    assert!(sender.reserve().unwrap().complete(Reenter { sender: sender.clone(), drops: drops.clone() }).is_ok());
    drop(port);
    drop(late.complete(Reenter { sender: sender.clone(), drops: drops.clone() }));
    assert_eq!(drops.load(Ordering::SeqCst), 2);
}

#[test]
fn concurrent_submitters_and_repeated_drains_deliver_exactly_once() {
    let mut port = CompletionPort::new(64).unwrap();
    let sender = port.submitter();
    let mut workers = Vec::new();
    for producer in 0..8 {
        let sender = sender.clone();
        workers.push(std::thread::spawn(move || {
            for index in 0..1000 {
                let ticket = loop {
                    match sender.reserve() {
                        Ok(ticket) => break ticket,
                        Err(ReserveError::Full) => std::thread::yield_now(),
                        Err(ReserveError::Closed) => panic!("receiver closed"),
                    }
                };
                ticket.complete(producer * 1000 + index).unwrap();
            }
        }));
    }
    let start = std::time::Instant::now();
    let mut seen = vec![false; 8000];
    let mut count = 0;
    while count != seen.len() {
        assert!(start.elapsed() < Duration::from_secs(10));
        // Simulate a level-triggered loop: if the fd isn't readable, no drain.
        let mut byte = [0];
        match port.reader.as_mut().unwrap().read(&mut byte) {
            Ok(1) => {
                for value in port.drain().unwrap() {
                    assert!(!seen[value]);
                    seen[value] = true;
                    count += 1;
                }
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => std::thread::yield_now(),
            result => panic!("unexpected notification: {result:?}"),
        }
    }
    for worker in workers { worker.join().unwrap(); }
    assert_eq!(sender.inner.state.lock().unwrap().occupied, 0);
}

#[test]
fn pending_observation_does_not_block_other_ready_results() {
    let mut port = CompletionPort::new(33).unwrap();
    let sender = port.submitter();
    let pending = sender.reserve().unwrap();
    let (done, wait) = std::sync::mpsc::channel();
    for value in 0..32 {
        let ticket = sender.reserve().unwrap();
        let done = done.clone();
        crate::task::Task::spawn_background(async move {
            ticket.complete(value).unwrap();
            done.send(()).unwrap();
        });
    }
    for _ in 0..32 { wait.recv_timeout(Duration::from_secs(2)).unwrap(); }
    let mut values = port.drain().unwrap();
    values.sort_unstable();
    assert_eq!(values, (0..32).collect::<Vec<_>>());
    drop(pending);
    assert_eq!(sender.inner.state.lock().unwrap().occupied, 0);
}


#[test]
fn notification_failure_returns_owned_value_and_releases_reservation() {
    let port = CompletionPort::new(1).unwrap();
    let sender = port.submitter();
    let ticket = sender.reserve().unwrap();
    sender.inner.state.lock().unwrap().writer.as_ref().unwrap().shutdown(std::net::Shutdown::Write).unwrap();
    match ticket.complete(7) {
        Err(CompleteError::Notify(_, value)) => assert_eq!(value, 7),
        _ => panic!("notification failure lost its payload"),
    }
    assert!(sender.reserve().is_ok());
}

#[test]
fn partial_drain_rearms_until_all_results_delivered_without_new_producers() {
    let mut port=CompletionPort::new(150).unwrap();
    for value in 0..150 {port.submitter().reserve().unwrap().complete(value).unwrap();}
    assert!(port.drain_limit(0).is_err());
    let mut seen=Vec::new();
    for expected in [64,64,22] {
        let mut byte=[0];
        assert_eq!(port.reader.as_mut().unwrap().read(&mut byte).unwrap(),1);
        let batch=port.drain_limit(64).unwrap();
        assert_eq!(batch.len(),expected);seen.extend(batch);
    }
    assert_eq!(seen,(0..150).collect::<Vec<_>>());
    assert_eq!(port.inner.state.lock().unwrap().occupied,0);
}

#[test]
fn foreign_process_drop_never_releases_inherited_payloads() {
    struct Payload(Arc<AtomicUsize>);
    impl Drop for Payload {
        fn drop(&mut self) {self.0.fetch_add(1, Ordering::SeqCst);}
    }
    let drops = Arc::new(AtomicUsize::new(0));
    let mut port = CompletionPort::new(2).unwrap();
    // Simulate a foreign process without forking the multithreaded test runner.
    // The inherited allocation is intentionally retained, as in a real child.
    let inner = Arc::get_mut(&mut port.inner).unwrap();
    inner.state.get_mut().unwrap().queue.push_back(Payload(drops.clone()));
    inner.pid = std::process::id().wrapping_add(1);
    let inherited = port.inner.clone();
    let held_at_fork = inherited.state.lock().unwrap();
    drop(port);
    drop(Ticket {inner:Some(inherited.clone())});
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    drop(held_at_fork);
}


#[test]
fn immediate_submission_shares_reserved_capacity_and_returns_rejected_values() {
    let mut port = CompletionPort::new(2).unwrap();
    let sender = port.submitter();
    let held = sender.reserve().unwrap();
    sender.submit(10).unwrap();
    assert!(matches!(sender.submit(11), Err(SubmitError::Full(11))));
    held.complete(12).unwrap();
    assert_eq!(port.drain().unwrap(), vec![10, 12]);
    sender.inner.state.lock().unwrap().writer.as_ref().unwrap()
        .shutdown(std::net::Shutdown::Write).unwrap();
    assert!(matches!(sender.submit(13), Err(SubmitError::Notify(_, 13))));
    assert_eq!(sender.inner.state.lock().unwrap().occupied, 0);
    port.close();
    assert!(matches!(sender.submit(14), Err(SubmitError::Closed(14))));
}

#[test]
fn command_burst_coalesces_1024_notifications_and_rearms_bounded_drains() {
    // Old RPC protocol: one write per command. Drain in groups to avoid the
    // Unix socket's per-write buffer limit; this does not change the byte count.
    let (mut old_reader, mut old_writer) = UnixStream::pair().unwrap();
    old_reader.set_nonblocking(true).unwrap();
    old_writer.set_nonblocking(true).unwrap();
    let mut old_bytes = 0;
    let mut bytes = [0; 2048];
    for _ in 0..8 {
        for _ in 0..128 { assert_eq!(old_writer.write(&[1]).unwrap(), 1); }
        loop {
            match old_reader.read(&mut bytes) {
                Ok(count) if count > 0 => old_bytes += count,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => break,
                result => panic!("unexpected old notification: {result:?}"),
            }
        }
    }
    assert_eq!(old_bytes, 1024);
    let mut port = CompletionPort::new(usize::MAX).unwrap();
    let sender = port.submitter();
    for value in 0..1024 { sender.submit(value).unwrap(); }
    let mut notification_bytes = 0;
    let mut values = Vec::new();
    for _ in 0..4 {
        let count = port.reader.as_mut().unwrap().read(&mut bytes).unwrap();
        assert_eq!(count, 1, "one byte per nonempty owner turn");
        notification_bytes += count;
        assert!(matches!(port.reader.as_mut().unwrap().read(&mut bytes),
            Err(error) if error.kind() == io::ErrorKind::WouldBlock));
        values.extend(port.drain_limit(256).unwrap());
    }
    assert_eq!(values, (0..1024).collect::<Vec<_>>());
    assert!(matches!(port.reader.as_mut().unwrap().read(&mut bytes),
        Err(error) if error.kind() == io::ErrorKind::WouldBlock));
    assert_eq!(notification_bytes, 4); // initial transition + three partial rearms
    println!("RPC_MAILBOX_BURST commands=1024 old_notification_bytes={old_bytes} new_notification_bytes={notification_bytes} owner_budget=256");
}

#[test]
fn immediate_submit_races_fd_driven_partial_drain_without_lost_wakeups() {
    const PRODUCERS: usize = 8;
    const EACH: usize = 1000;
    let mut port = CompletionPort::new(usize::MAX).unwrap();
    let sender = port.submitter();
    let barrier = Arc::new(std::sync::Barrier::new(PRODUCERS + 1));
    let workers = (0..PRODUCERS).map(|producer| {
        let sender = sender.clone();
        let barrier = barrier.clone();
        std::thread::spawn(move || {
            barrier.wait();
            for index in 0..EACH {
                sender.submit((producer, index)).unwrap();
                if index % 7 == 0 { std::thread::yield_now(); }
            }
        })
    }).collect::<Vec<_>>();
    barrier.wait();
    let started = std::time::Instant::now();
    let mut next = [0; PRODUCERS];
    let mut total = 0;
    while total < PRODUCERS * EACH {
        assert!(started.elapsed() < Duration::from_secs(10), "lost mailbox wakeup");
        let mut byte = [0];
        // No blind queue polling: only fd readiness allows another owner turn.
        match port.reader.as_mut().unwrap().read(&mut byte) {
            Ok(1) => {
                for (producer, index) in port.drain_limit(31).unwrap() {
                    assert_eq!(index, next[producer], "sender FIFO / exactly once");
                    next[producer] += 1;
                    total += 1;
                }
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => std::thread::yield_now(),
            result => panic!("unexpected notification: {result:?}"),
        }
    }
    for worker in workers { worker.join().unwrap(); }
    assert_eq!(next, [EACH; PRODUCERS]);
    assert_eq!(sender.inner.state.lock().unwrap().occupied, 0);
}

#[test]
fn immediately_submitted_payloads_drop_outside_queue_lock_on_close() {
    struct Reenter(Submitter<Reenter>, Arc<AtomicUsize>);
    impl Drop for Reenter {
        fn drop(&mut self) {
            assert!(matches!(self.0.reserve(), Err(ReserveError::Closed)));
            self.1.fetch_add(1, Ordering::SeqCst);
        }
    }
    let port = CompletionPort::new(usize::MAX).unwrap();
    let sender = port.submitter();
    let dropped = Arc::new(AtomicUsize::new(0));
    assert!(sender.submit(Reenter(sender.clone(), dropped.clone())).is_ok());
    drop(port);
    drop(sender.submit(Reenter(sender.clone(), dropped.clone())));
    assert_eq!(dropped.load(Ordering::SeqCst), 2);
}
