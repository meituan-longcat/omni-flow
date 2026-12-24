//! Native singleflight and validation for the existing injected SDK resolver.
//! Protocol capabilities and physical incarnation identify compatible services.
use crate::observability::config::value_truthy;
use crate::protocol::ids::PROTOCOL_VERSION;
use crate::roles::lease::Flight;
use crate::support::promise::Promise;
use crate::transport::Endpoint;
use crate::{Error, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Mutex,
};
type Key = (String, String, String);
static NEXT: AtomicU64 = AtomicU64::new(1);
pub struct VerificationTicket {
    pub id: u64,
    owner: u64,
    key: Key,
    cached: bool,
    done: AtomicBool,
    flight: Arc<Flight<(String, String)>>,
}
impl VerificationTicket {
    pub fn wait(&self) -> Promise<Result<(String, String)>> {
        self.flight.wait()
    }
}
struct Inner {
    id: u64,
    cache: Mutex<HashMap<Key, Arc<VerificationTicket>>>,
}
#[derive(Clone)]
pub struct VerificationCache(Arc<Inner>);
impl Default for VerificationCache {
    fn default() -> Self {
        Self(Arc::new(Inner {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            cache: Mutex::new(HashMap::new()),
        }))
    }
}
impl VerificationCache {
    pub fn begin(&self, endpoint: &Endpoint) -> (bool, Arc<VerificationTicket>) {
        let key = (
            endpoint.role.clone(),
            endpoint.instance_id.clone(),
            endpoint.boot_id.clone(),
        );
        let cached = !endpoint.boot_id.is_empty();
        let mut cache = self.0.cache.lock().unwrap();
        if cached {
            if let Some(ticket) = cache.get(&key) {
                return (false, ticket.clone());
            }
        }
        let ticket = Arc::new(VerificationTicket {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            owner: self.0.id,
            key: key.clone(),
            cached,
            done: AtomicBool::new(false),
            flight: Flight::new(),
        });
        if cached {
            cache.insert(key, ticket.clone());
        }
        (true, ticket)
    }
    pub fn complete(
        &self,
        ticket: &Arc<VerificationTicket>,
        result: Result<(String, String)>,
    ) -> Result<bool> {
        if ticket.owner != self.0.id {
            return Err(Error::Runtime(
                "verification ticket belongs to another resolver".into(),
            ));
        }
        if ticket.done.swap(true, Ordering::AcqRel) {
            return Ok(false);
        }
        if ticket.cached {
            let mut cache = self.0.cache.lock().unwrap();
            if cache
                .get(&ticket.key)
                .is_some_and(|current| Arc::ptr_eq(current, ticket))
            {
                if result.is_err() {
                    cache.remove(&ticket.key);
                } else {
                    cache.retain(|key, current| {
                        key == &ticket.key
                            || key.0 != ticket.key.0
                            || key.1 != ticket.key.1
                            || !current.done.load(Ordering::Acquire)
                    });
                }
            }
        }
        ticket.flight.complete(result);
        Ok(true)
    }
    pub fn len(&self) -> usize {
        self.0.cache.lock().unwrap().len()
    }
}
pub fn inspect_status(
    candidate: &Endpoint,
    mut raw: Value,
    allow_ipc_retry: bool,
) -> Result<Value> {
    if raw
        .as_object()
        .is_some_and(|raw| raw.keys().all(|key| key == "result" || key == "error"))
    {
        if raw.get("error").is_some_and(value_truthy) {
            return Err(Error::Runtime(
                raw["error"]
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| raw["error"].to_string()),
            ));
        }
        raw = raw
            .get_mut("result")
            .map(Value::take)
            .unwrap_or(Value::Null);
    }
    if !raw.is_object() {
        if allow_ipc_retry && !candidate.ipc_path.is_empty() {
            return Ok(json!({"retry_tcp":true}));
        }
        return Err(Error::Runtime(format!(
            "invalid status response from {}:{}",
            candidate.ip, candidate.port
        )));
    }
    if !raw["capabilities"]
        .as_array()
        .is_some_and(|caps| caps.iter().any(|cap| cap == PROTOCOL_VERSION))
    {
        return Err(Error::Runtime(format!(
            "role {}@{}:{} does not support {PROTOCOL_VERSION}",
            candidate.role, candidate.ip, candidate.port
        )));
    }
    let boot = raw["boot_id"]
        .as_str()
        .filter(|boot| !boot.is_empty())
        .ok_or_else(|| {
            Error::Runtime(format!(
                "role {}@{}:{} did not advertise boot_id",
                candidate.role, candidate.ip, candidate.port
            ))
        })?;
    if !candidate.boot_id.is_empty() && candidate.boot_id != boot {
        return Err(Error::Protocol(format!(
            "registered boot {:?} changed to {:?} for {}@{}:{}",
            candidate.boot_id, boot, candidate.role, candidate.ip, candidate.port
        )));
    }
    Ok(
        json!({"verified":[raw["instance_id"].as_str().filter(|id|!id.is_empty()).unwrap_or(&candidate.instance_id),boot]}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    fn endpoint(boot: &str, dp: Option<i64>) -> Endpoint {
        Endpoint {
            role: "worker".into(),
            instance_id: "process".into(),
            boot_id: boot.into(),
            ip: "127.0.0.1".into(),
            port: 9000.into(),
            ipc_path: "/tmp/worker.ipc".into(),
            dp_idx: dp.map(Into::into),
        }
    }
    #[test]
    fn simultaneous_dp_slots_share_physical_probe_and_failures_retry() {
        let cache = VerificationCache::default();
        let (owner, a) = cache.begin(&endpoint("boot", Some(0)));
        assert!(owner);
        let (owner, b) = cache.begin(&endpoint("boot", Some(1)));
        assert!(!owner);
        assert!(Arc::ptr_eq(&a, &b));
        let waiter = b.wait();
        cache
            .complete(&a, Err(Error::Runtime("not ready".into())))
            .unwrap();
        assert_eq!(
            waiter.blocking_wait().unwrap(),
            Err(Error::Runtime("not ready".into()))
        );
        assert_eq!(cache.len(), 0);
        assert!(cache.begin(&endpoint("boot", Some(0))).0);
    }
    #[test]
    fn success_evicts_only_completed_stale_incarnations() {
        let cache = VerificationCache::default();
        let (_, old) = cache.begin(&endpoint("old", None));
        let (_, new) = cache.begin(&endpoint("new", None));
        cache
            .complete(&new, Ok(("process".into(), "new".into())))
            .unwrap();
        assert_eq!(cache.len(), 2);
        cache
            .complete(&old, Ok(("process".into(), "old".into())))
            .unwrap();
        assert_eq!(cache.len(), 1);
        let (owner, again) = cache.begin(&endpoint("old", None));
        assert!(!owner);
        assert!(Arc::ptr_eq(&old, &again));
    }
    #[test]
    fn status_verifies_capabilities_and_physical_incarnation() {
        let ep = endpoint("boot", None);
        assert_eq!(
            inspect_status(&ep, json!({"result":null,"error":null}), true).unwrap(),
            json!({"retry_tcp":true})
        );
        let status =
            json!({"capabilities":[PROTOCOL_VERSION],"boot_id":"boot","instance_id":"process"});
        assert!(inspect_status(&ep, status, false).is_ok());
        assert!(inspect_status(&ep, json!({"error":"busy"}), true).is_err());
        assert!(inspect_status(&ep, json!({"capabilities":[],"boot_id":"boot"}), false).is_err());
        assert!(inspect_status(
            &ep,
            json!({"capabilities":[PROTOCOL_VERSION],"boot_id":"other"}),
            false
        )
        .is_err());
    }
}
