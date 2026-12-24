//! Route-install single-flight is loop neutral and cancellation isolated.
use super::{Endpoint, RouteKey};
use crate::protocol::{Index, RequestKey};
use crate::support::promise::{promise, Resolver};
use crate::{nonempty, Error, Result};
use std::collections::HashMap;
use std::future::Future;
use std::sync::{Arc, Mutex};

type FlightKey = (RequestKey, String, Index);
struct Flight {
    id: u64,
    waiters: Vec<Resolver<Result<Endpoint>>>,
}
#[derive(Default)]
struct State {
    routes: HashMap<RequestKey, HashMap<RouteKey, Endpoint>>,
    pending: HashMap<FlightKey, Flight>,
    next_id: u64,
}
#[derive(Clone, Default)]
pub struct CanonicalRouteCache {
    state: Arc<Mutex<State>>,
}
struct OwnerGuard {
    state: Arc<Mutex<State>>,
    key: FlightKey,
    id: u64,
    armed: bool,
}
impl Drop for OwnerGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let waiters = {
            let mut state = self.state.lock().unwrap();
            if state
                .pending
                .get(&self.key)
                .is_some_and(|f| f.id == self.id)
            {
                state.pending.remove(&self.key).unwrap().waiters
            } else {
                vec![]
            }
        };
        for waiter in waiters {
            waiter.resolve(Err(Error::Runtime(
                "route resolution owner was cancelled".into(),
            )));
        }
    }
}
impl CanonicalRouteCache {
    pub fn new() -> Self {
        Self::default()
    }
    /// The callback performs candidate selection and canonical installation;
    /// callers must return the installed endpoint, not the unverified candidate.
    pub async fn resolve<F, Fut>(
        &self,
        request: RequestKey,
        node_key: String,
        ordinal: Index,
        install: F,
    ) -> Result<Endpoint>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Endpoint>>,
    {
        nonempty(&node_key, "node_key")?;
        let route = RouteKey {
            node_key: node_key.clone(),
            ordinal: ordinal.clone(),
        };
        let key = (request.clone(), node_key, ordinal);
        let (id, waiter) = {
            let mut state = self.state.lock().unwrap();
            if let Some(endpoint) = state.routes.get(&request).and_then(|r| r.get(&route)) {
                return Ok(endpoint.clone());
            }
            if let Some(flight) = state.pending.get_mut(&key) {
                let (tx, rx) = promise();
                flight.waiters.push(tx);
                (flight.id, Some(rx))
            } else {
                state.next_id += 1;
                let id = state.next_id;
                state.pending.insert(
                    key.clone(),
                    Flight {
                        id,
                        waiters: vec![],
                    },
                );
                (id, None)
            }
        };
        if let Some(waiter) = waiter {
            return waiter.await.unwrap_or_else(|| {
                Err(Error::Runtime("route resolution owner disappeared".into()))
            });
        }
        let mut guard = OwnerGuard {
            state: self.state.clone(),
            key: key.clone(),
            id,
            armed: true,
        };
        let result = install().await;
        let waiters = {
            let mut state = self.state.lock().unwrap();
            let flight = state
                .pending
                .remove(&key)
                .ok_or_else(|| Error::Runtime("route install flight disappeared".into()))?;
            if let Ok(endpoint) = &result {
                state
                    .routes
                    .entry(request)
                    .or_default()
                    .insert(route, endpoint.clone());
            }
            flight.waiters
        };
        guard.armed = false;
        for waiter in waiters {
            waiter.resolve(result.clone());
        }
        result
    }
    pub fn peek(&self, request: &RequestKey, node: &str, ordinal: &Index) -> Option<Endpoint> {
        self.state
            .lock()
            .unwrap()
            .routes
            .get(request)
            .and_then(|r| {
                r.get(&RouteKey {
                    node_key: node.into(),
                    ordinal: ordinal.clone(),
                })
            })
            .cloned()
    }
    pub fn cleanup_request(&self, request: &RequestKey) -> usize {
        self.state
            .lock()
            .unwrap()
            .routes
            .remove(request)
            .map_or(0, |r| r.len())
    }
    pub fn routes(&self) -> Vec<(RequestKey, Vec<(RouteKey, Endpoint)>)> {
        self.state
            .lock()
            .unwrap()
            .routes
            .iter()
            .map(|(request, routes)| {
                (
                    request.clone(),
                    routes
                        .iter()
                        .map(|(key, endpoint)| (key.clone(), endpoint.clone()))
                        .collect(),
                )
            })
            .collect()
    }
    pub fn pending(&self) -> Vec<(RequestKey, String, Index, u64)> {
        self.state
            .lock()
            .unwrap()
            .pending
            .iter()
            .map(|((request, node, ordinal), flight)| {
                (request.clone(), node.clone(), ordinal.clone(), flight.id)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::support::task::block_on;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn large_adjacent_ordinals_keep_distinct_canonical_route_owners() {
        let cache = CanonicalRouteCache::new();
        let request = RequestKey::new("routes", "large-ordinal").unwrap();
        let calls = AtomicUsize::new(0);
        let mut large: Index = "1208925819614629174706176".parse().unwrap();
        let first = large.clone();
        large.increment();
        for ordinal in [&Index::ZERO, &first, &large] {
            let endpoint = block_on(cache.resolve(
                request.clone(),
                "node".into(),
                ordinal.clone(),
                || async {
                    let id = calls.fetch_add(1, Ordering::SeqCst);
                    Ok(Endpoint {
                        role: "worker".into(),
                        instance_id: format!("instance-{id}"),
                        boot_id: "boot".into(),
                        ip: String::new(),
                        port: 0.into(),
                        ipc_path: String::new(),
                        dp_idx: None,
                    })
                },
            ))
            .unwrap();
            assert_eq!(
                cache.peek(&request, "node", ordinal),
                Some(endpoint.clone())
            );
            let replay = block_on(cache.resolve(
                request.clone(),
                "node".into(),
                ordinal.clone(),
                || async {
                    panic!("exact ordinal replay must retain installed owner");
                },
            ))
            .unwrap();
            assert_eq!(replay, endpoint);
        }
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        assert!(cache.pending().is_empty());
        assert_eq!(cache.cleanup_request(&request), 3);
        assert!(cache.routes().is_empty());
    }
}
