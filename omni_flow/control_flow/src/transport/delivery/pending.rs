//! Physical DATA readers outlive reply observers. A terminal fence joins every
//! retained reader and only retires work whose resource acquisition drained.
use super::{DeliveryKey, Endpoint};
use crate::protocol::{Event, RequestKey};
use crate::support::promise::{promise, Promise, Resolver};
use crate::{Error, Result};
use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Condvar, Mutex,
};

#[derive(Clone)]
pub struct ReaderDelivery {
    pub event: Event,
    pub graph: String,
    pub node: String,
    pub origin: Endpoint,
    pub work: Option<String>,
}
pub struct Reader {
    pub delivery: ReaderDelivery,
    result: Mutex<Option<(Result<()>, bool)>>,
    ready: Condvar,
    waiters: Mutex<Vec<Resolver<Result<()>>>>,
    outcome_waiters: Mutex<Vec<Resolver<(Result<()>, bool)>>>,
    retained: AtomicBool,
    observer_retained: Arc<AtomicBool>,
    settlement: Mutex<Settlement>,
}
#[derive(Default)]
enum Settlement {
    #[default]
    Idle,
    Running(Vec<Resolver<Result<()>>>),
    Done,
}
impl Reader {
    pub(crate) fn claim_settlement(&self) -> (bool, Promise<Result<()>>) {
        let (ready, future) = promise();
        let mut state = self.settlement.lock().unwrap();
        match &mut *state {
            Settlement::Idle => {
                *state = Settlement::Running(vec![ready]);
                (true, future)
            }
            Settlement::Running(waiters) => {
                waiters.push(ready);
                (false, future)
            }
            Settlement::Done => {
                drop(state);
                ready.resolve(Ok(()));
                (false, future)
            }
        }
    }
    pub(crate) fn finish_settlement(&self, result: Result<()>) {
        let waiters = {
            let mut state = self.settlement.lock().unwrap();
            match std::mem::replace(
                &mut *state,
                if result.is_ok() {
                    Settlement::Done
                } else {
                    Settlement::Idle
                },
            ) {
                Settlement::Running(waiters) => waiters,
                _ => vec![],
            }
        };
        for waiter in waiters {
            waiter.resolve(result.clone());
        }
    }
    pub fn wait(&self) -> (Result<()>, bool) {
        let mut result = self.result.lock().unwrap();
        while result.is_none() {
            result = self.ready.wait(result).unwrap();
        }
        result.as_ref().unwrap().clone()
    }
    pub fn future(&self) -> Promise<Result<()>> {
        let (ready, future) = promise();
        let result = self.result.lock().unwrap();
        if let Some((completed, _)) = result.as_ref() {
            let completed = completed.clone();
            drop(result);
            ready.resolve(completed);
        } else {
            self.waiters.lock().unwrap().push(ready);
            drop(result);
        }
        future
    }
    pub fn outcome_future(&self) -> Promise<(Result<()>, bool)> {
        let (ready, future) = promise();
        let result = self.result.lock().unwrap();
        if let Some(completed) = result.as_ref() {
            let completed = completed.clone();
            drop(result);
            ready.resolve(completed);
        } else {
            self.outcome_waiters.lock().unwrap().push(ready);
        }
        future
    }
    fn complete(&self, result: Result<()>, uncertain: bool) {
        let (waiters, outcomes) = {
            let mut current = self.result.lock().unwrap();
            *current = Some((result.clone(), uncertain));
            (
                std::mem::take(&mut *self.waiters.lock().unwrap()),
                std::mem::take(&mut *self.outcome_waiters.lock().unwrap()),
            )
        };
        self.ready.notify_all();
        for waiter in waiters {
            waiter.resolve(result.clone());
        }
        for waiter in outcomes {
            waiter.resolve((result.clone(), uncertain));
        }
    }
    pub fn done(&self) -> bool {
        self.result.lock().unwrap().is_some()
    }
}
#[derive(Default)]
struct State {
    readers: HashMap<DeliveryKey, Arc<Reader>>,
    external: usize,
}
#[derive(Clone, Default)]
pub struct PendingReaders {
    state: Arc<Mutex<State>>,
}
impl PendingReaders {
    pub fn validate(&self, delivery: &ReaderDelivery) -> Result<()> {
        if self
            .state
            .lock()
            .unwrap()
            .readers
            .get(&DeliveryKey::for_event(&delivery.event))
            .is_some()
        {
            return Err(Error::Protocol(
                "physical DATA reader already active".into(),
            ));
        }
        Ok(())
    }
    pub fn run(
        &self,
        delivery: ReaderDelivery,
            observer_retained: Arc<AtomicBool>,
        operation: impl FnOnce() -> Result<()>,
        uncertain: impl FnOnce(&Error) -> bool,
    ) -> Result<()> {
        crate::support::task::block_on(self.run_async(
            delivery,
            observer_retained,
            async move { operation() },
            uncertain,
        ))
    }
    pub async fn run_async(
        &self,
        delivery: ReaderDelivery,
            observer_retained: Arc<AtomicBool>,
        operation: impl std::future::Future<Output = Result<()>>,
        uncertain: impl FnOnce(&Error) -> bool,
    ) -> Result<()> {
        let key = DeliveryKey::for_event(&delivery.event);
        let reader = {
            let mut state = self.state.lock().unwrap();
            if state.readers.contains_key(&key) {
                return Err(Error::Protocol("physical DATA reader already active".into()));
            } else {
                if state.readers.len() + state.external >= 4096 {
                    return Err(Error::ResourceBusy("receive_capacity_full".into()));
                }
                let reader = Arc::new(Reader {
                    delivery,
                            result: Mutex::new(None),
                    ready: Condvar::new(),
                    waiters: Mutex::new(vec![]),
                    outcome_waiters: Default::default(),
                    retained: AtomicBool::new(false),
                    observer_retained,
                    settlement: Default::default(),
                });
                state.readers.insert(key.clone(), reader.clone());
                reader
            }
        };
        {
            let outcome =
                crate::support::task::catch_result(operation, "DATA reader panicked").await;
            let unknown = outcome.as_ref().err().is_some_and(uncertain);
            reader.complete(outcome.clone(), unknown);
            if !unknown
                && !reader.retained.load(Ordering::Acquire)
                && !reader.observer_retained.load(Ordering::Acquire)
            {
                self.remove(&key, &reader);
            }
            outcome
        }
    }
    pub fn retain(&self, event: &Event) {
        if let Some(reader) = self
            .state
            .lock()
            .unwrap()
            .readers
            .get(&DeliveryKey::for_event(event))
        {
            reader.retained.store(true, Ordering::Release);
        }
    }
    pub fn remove(&self, key: &DeliveryKey, reader: &Arc<Reader>) {
        let removed = {
            let mut state = self.state.lock().unwrap();
            if state
                .readers
                .get(key)
                .is_some_and(|current| Arc::ptr_eq(current, reader))
            {
                state.readers.remove(key)
            } else {
                None
            }
        };
        drop(removed);
    }
    pub fn completed(&self, event: &Event) {
        let key = DeliveryKey::for_event(event);
        let reader = self.state.lock().unwrap().readers.get(&key).cloned();
        if let Some(reader) = reader {
            if reader.done() && !reader.wait().1 {
                self.remove(&key, &reader);
            }
        }
    }
    pub fn rows(&self) -> Vec<(DeliveryKey, Arc<Reader>)> {
        self.state
            .lock()
            .unwrap()
            .readers
            .iter()
            .map(|(key, reader)| (key.clone(), reader.clone()))
            .collect()
    }
    pub fn request(&self, request: &RequestKey) -> Vec<(DeliveryKey, Arc<Reader>)> {
        self.state
            .lock()
            .unwrap()
            .readers
            .iter()
            .filter(|(key, _)| &key.request == request)
            .map(|(key, reader)| (key.clone(), reader.clone()))
            .collect()
    }
    pub fn len(&self) -> usize {
        let state = self.state.lock().unwrap();
        state.readers.len() + state.external
    }
    pub fn set_external_count(&self, count: usize) {
        self.state.lock().unwrap().external = count;
    }
    pub fn clear_completed(&self) {
        let removed = {
            let mut state = self.state.lock().unwrap();
            state.external = 0;
            let keys = state
                .readers
                .iter()
                .filter(|(_, reader)| reader.done())
                .map(|(key, _)| key.clone())
                .collect::<Vec<_>>();
            keys.into_iter()
                .filter_map(|key| state.readers.remove(&key))
                .collect::<Vec<_>>()
        };
        drop(removed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn external_capacity_does_not_create_physical_readers() {
        let readers = PendingReaders::default();
        readers.set_external_count(4096);
        assert_eq!(readers.len(), 4096);
        assert!(readers.rows().is_empty());
        readers.clear_completed();
        assert_eq!(readers.len(), 0);
    }
    #[test]
    fn request_query_keeps_physical_reader_identity_and_row_order() {
        let readers = PendingReaders::default();
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/protocol.json")).unwrap();
        let event = fixture["events"]
            .as_array()
            .unwrap()
            .iter()
            .map(|wire| crate::protocol::codec::event_from_wire(wire).unwrap())
            .find(|event| matches!(event, Event::DataEvent(_)))
            .unwrap();
        let request = event.request().clone();
        for (index, same_request) in [true, false, true].into_iter().enumerate() {
            let mut event = event.clone();
            let Event::DataEvent(data) = &mut event else {
                unreachable!()
            };
            if !same_request {
                data.request = RequestKey::new(request.session_id(), "another-call").unwrap();
            }
            data.broadcast_ordinal = (index as u64).into();
            data.delivery_id = crate::protocol::ids::delivery_id(
                &data.event_id,
                &data.route_id,
                &data.target_node,
                &data.group_id,
                &data.slot_id,
                &data.broadcast_ordinal,
            );
            let reader = Arc::new(Reader {
                delivery: ReaderDelivery {
                    event: event.clone(),
                    graph: "graph".into(),
                    node: "worker".into(),
                    origin: Endpoint {
                        role: "owner".into(),
                        instance_id: "instance".into(),
                        boot_id: "boot".into(),
                        ip: "127.0.0.1".into(),
                        port: 1.into(),
                        ipc_path: "".into(),
                        dp_idx: None,
                    },
                    work: Some(format!("work-{index}")),
                },

                result: Mutex::new(None),
                ready: Condvar::new(),
                waiters: Default::default(),
                outcome_waiters: Default::default(),
                retained: AtomicBool::new(true),
                observer_retained: Arc::new(AtomicBool::new(true)),
                settlement: Default::default(),
            });
            readers
                .state
                .lock()
                .unwrap()
                .readers
                .insert(DeliveryKey::for_event(&event), reader);
        }
        let all = readers.rows();
        let selected = readers.request(&request);
        let expected = all
            .iter()
            .filter(|(key, _)| key.request == request)
            .collect::<Vec<_>>();
        assert_eq!(selected.len(), 2);
        for ((key, reader), (expected_key, expected_reader)) in selected.iter().zip(expected) {
            assert_eq!(key, expected_key);
            assert!(Arc::ptr_eq(reader, expected_reader));
            assert!(!reader.done());
            assert!(reader.retained.load(Ordering::Acquire));
            assert!(reader.observer_retained.load(Ordering::Acquire));
        }
        assert_eq!(readers.len(), 3);
        assert!(readers
            .request(&RequestKey::new("another-session", request.gc_id()).unwrap())
            .is_empty());
    }
}
