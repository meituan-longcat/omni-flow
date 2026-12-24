//! Service discovery and physical-incarnation verification for native routing.
use super::registry::RouteRequests;
use super::{LoadBalanceSpec, ServiceRegistry};
use crate::protocol::ids::PROTOCOL_VERSION;
use crate::transport::{
    network::{AsyncResolver,AsyncInputResolver},
    rpc::{self, Encoding},
    Endpoint,
};
use crate::{Error, Result};
use indexmap::IndexMap;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};
use omni_native_runtime::io::StateMutex;
use std::time::Duration;

pub(crate) type FastSingleRoute =
    Arc<dyn Fn(&crate::protocol::Event, &str) -> Option<(Endpoint, String, Option<String>)> + Send + Sync>;

struct Flight {
    value: StateMutex<Option<Result<(String, String)>>>,
}
pub fn make_resolver(
    registry: ServiceRegistry,
    local: Endpoint,
    specs: IndexMap<String, LoadBalanceSpec>,
    timeout: Duration,
 ) -> AsyncResolver {
    let resolve=make_input_resolver(registry,local,specs,timeout);
    Arc::new(move |request,node|resolve(request,node,None))
}
pub fn make_input_resolver(registry:ServiceRegistry,local:Endpoint,specs:IndexMap<String,LoadBalanceSpec>,timeout:Duration)->AsyncInputResolver {
    make_input_resolver_bound(registry,local,specs,timeout,false)
}
pub(crate) fn make_native_input_resolver(registry:ServiceRegistry,local:Endpoint,specs:IndexMap<String,LoadBalanceSpec>,timeout:Duration)->AsyncInputResolver {
    make_input_resolver_bound(registry,local,specs,timeout,true)
}
pub(crate) fn make_input_resolver_with_fast(
    registry: ServiceRegistry,
    local: Endpoint,
    specs: IndexMap<String, LoadBalanceSpec>,
    timeout: Duration,
    native_policy: bool,
) -> (AsyncInputResolver, FastSingleRoute) {
    let verified = Arc::new(RwLock::new(
        HashMap::<(String, String, String), (String, String, Option<(Endpoint, String)>)>::new(),
    ));
    let mut local_resolved = local.clone();
    if local_resolved.dp_idx.is_none() && registry.config().dp_size == 1 {
        local_resolved.dp_idx = Some(0.into());
    }
    let resolver = make_input_resolver_inner(
        registry.clone(),
        local_resolved.clone(),
        specs.clone(),
        timeout,
        native_policy,
        verified.clone(),
    );
    let local_json = serde_json::to_string(&local_resolved).ok();
    let fast: FastSingleRoute = Arc::new(move |event, node| {
        let crate::protocol::Event::DataEvent(data) = event else {
            return None;
        };
        let role = node.split('.').next().filter(|v| !v.is_empty())?;
        let spec = specs.get(node).unwrap_or(&LoadBalanceSpec::RoundRobin);
        if role == local_resolved.role && !spec.is_keyed() {
            return Some((local_resolved.clone(), local_json.clone()?, None));
        }
        let key_name = spec.input_key_name();
        if let Some(key_name) = key_name {
            let key_value = data.payload.get(key_name)?;
            if key_value.is_null() || key_value.as_str().is_some_and(|s| s.is_empty()) {
                return None;
            }
        }
        let candidate = registry.try_select_single_cached_candidate(role, spec)?;
        if candidate.boot_id.is_empty() {
            return None;
        }
        let key = (
            candidate.role.clone(),
            candidate.instance_id.clone(),
            candidate.boot_id.clone(),
        );
        let cache = verified.read().ok()?;
        let (_, _, cached_pair) = cache.get(&key)?;
        let (endpoint, address) = cached_pair.clone()?;
        Some((endpoint, address, key_name.map(str::to_owned)))
    });
    (resolver, fast)
}
fn make_input_resolver_bound(registry:ServiceRegistry,local:Endpoint,specs:IndexMap<String,LoadBalanceSpec>,timeout:Duration,native_policy:bool)->AsyncInputResolver {
    let verified = Arc::new(RwLock::new(
        HashMap::<(String, String, String), (String, String, Option<(Endpoint, String)>)>::new(),
    ));
    let mut local_resolved = local;
    if local_resolved.dp_idx.is_none() && registry.config().dp_size == 1 {
        local_resolved.dp_idx = Some(0.into());
    }
    make_input_resolver_inner(registry, local_resolved, specs, timeout, native_policy, verified)
}
fn make_input_resolver_inner(
    registry: ServiceRegistry,
    local: Endpoint,
    specs: IndexMap<String, LoadBalanceSpec>,
    timeout: Duration,
    native_policy: bool,
    verified: Arc<RwLock<HashMap<(String, String, String), (String, String, Option<(Endpoint, String)>)>>>,
) -> AsyncInputResolver {
    let verification = Arc::new(Mutex::new(
        HashMap::<(String, String, String), Arc<Flight>>::new(),
    ));
    Arc::new(move |request, node, inputs| {
        let registry=registry.clone();let local=local.clone();let specs=specs.clone();let verification=verification.clone();let verified=verified.clone();
        let diagnostic = crate::observability::first_output::FirstOutput::once("discovery_resolver", &request);
        diagnostic.mark("submitted");
        Box::pin(async move {
        diagnostic.mark("polled");
        let resolve = |fresh| {
            let registry=&registry;let local=&local;let specs=&specs;let verification=&verification;let verified=&verified;
            let request=&request;let node=&node;let inputs=&inputs;
            let diagnostic=&diagnostic;
            async move {
        let trace = crate::observability::probes::RouteProbe::new("discovery_resolve");
        let role = node
            .split('.')
            .next()
            .filter(|v| !v.is_empty())
            .ok_or_else(|| Error::Protocol("node_key must not be empty".into()))?;
        if role == local.role && !specs.get(node).is_some_and(|s|s.is_keyed()) {
            diagnostic.mark("local_ready");
            return Ok(local.clone());
        }
        let spec = specs
            .get(node)
            .cloned()
            .unwrap_or(LoadBalanceSpec::RoundRobin);
        // Only control-only messages may choose a target without a field.
        // DATA with a missing key still reaches strict registry validation.
        let spec=if spec.input_key_name().is_some() && inputs.is_none() {LoadBalanceSpec::RoundRobin}else{spec};
        diagnostic.mark("metadata_start");
        let metadata=inputs.as_ref().map(|inputs|json!({"inputs":inputs}));
        let queries: RouteRequests =
            IndexMap::from([(role.into(), IndexMap::from([(node.clone(), (spec, 1))]))]);
        diagnostic.mark("metadata_ready");
        let (_,candidates) = registry
            .select_routes_with_values_bound_async(
                request.session_id(),
                &queries,
                true,
                metadata.as_ref(),
                Some(request),
                fresh,
                None,
                native_policy,
            ).await
            .map_err(|e| Error::Runtime(e.to_string()))?;
        diagnostic.mark("candidates_ready");
        trace.mark("candidates_ready");
        let candidate = candidates
            .get(role)
            .and_then(|v| v.get(node))
            .and_then(|v| v.first())
            .ok_or_else(|| Error::Runtime(format!("no route candidate for {node}#0")))?;
        let mut endpoint = Endpoint {
            role: role.into(),
            instance_id: candidate.instance_id.clone(),
            boot_id: candidate.boot_id.clone(),
            ip: candidate.ip.clone(),
            port: candidate.port.into(),
            ipc_path: candidate.ipc_path.clone().unwrap_or_default(),
            dp_idx: Some(candidate.dp_idx.into()),
        };
        let expected_service_version = registry.service_version();
        let (instance, boot) = if endpoint.boot_id.is_empty() {
            probe(&endpoint, &local, expected_service_version, timeout).await?
        } else {
            let key = (
                endpoint.role.clone(),
                endpoint.instance_id.clone(),
                endpoint.boot_id.clone(),
            );
            let cached_verified = verified.read().unwrap().get(&key).cloned();
            if let Some((instance, boot, _)) = cached_verified {
                (instance, boot)
            } else {
            let flight={let mut cache=verification.lock().unwrap();
                cache.entry(key.clone()).or_insert_with(||Arc::new(Flight {value:StateMutex::new(None)})).clone()};
            let mut value=flight.value.lock_async().await;
            if value.is_none() {
                let result=probe(&endpoint,&local,expected_service_version,timeout).await;
                let failed=result.is_err();*value=Some(result);
                let mut cache=verification.lock().unwrap();
                if failed {
                    if cache.get(&key).is_some_and(|f|Arc::ptr_eq(f,&flight)) {cache.remove(&key);}
                } else {
                    cache.retain(|k,f| k==&key || k.0!=key.0 || k.1!=key.1
                        || f.value.try_lock().is_none_or(|value|value.is_none()));
                    if let Some(Ok((inst, b))) = value.as_ref() {
                        let mut resolved_ep = endpoint.clone();
                        resolved_ep.instance_id = inst.clone();
                        resolved_ep.boot_id = b.clone();
                        let pair = serde_json::to_string(&resolved_ep).ok().map(|addr| (resolved_ep, addr));
                        let mut v = verified.write().unwrap();
                        v.retain(|k, _| k == &key || k.0 != key.0 || k.1 != key.1);
                        v.insert(key.clone(), (inst.clone(), b.clone(), pair));
                    }
                }
            }
            value.as_ref().unwrap().clone()?
            }

        };
        diagnostic.mark("verification_ready");
        trace.mark("verification_ready");
        endpoint.instance_id = instance;
        endpoint.boot_id = boot;
        Ok(endpoint)
            }
        };
        match resolve(false).await {
            Err(_) if registry.config().query_interval > 0.0 => {
                diagnostic.mark("fresh_retry_start");
                resolve(true).await
            },
            result => result,
        }
        })
    })
}
fn unwrap_status(mut value: Value) -> Result<Value> {
    if value
        .as_object()
        .is_some_and(|v| v.keys().all(|key| key == "result" || key == "error"))
    {
        if value
            .get("error")
            .is_some_and(crate::observability::config::value_truthy)
        {
            return Err(Error::Runtime(value["error"].to_string()));
        }
        value = value
            .get_mut("result")
            .map(Value::take)
            .unwrap_or(Value::Null);
    }
    Ok(value)
}
#[cfg(test)]
mod status_envelope_tests {
    use super::*;

    #[test]
    fn false_error_values_do_not_reject_status_envelopes() {
        let status = json!({"boot_id": "boot", "capabilities": [PROTOCOL_VERSION]});
        for error in [
            Value::Null,
            json!(false),
            json!(0),
            json!(0.0),
            json!(-0.0),
            json!(""),
            json!([]),
            json!({}),
        ] {
            assert_eq!(
                unwrap_status(json!({"result": status, "error": error})).unwrap(),
                status
            );
        }
        assert!(unwrap_status(json!({"result": status, "error": "unavailable"})).is_err());
    }
}
async fn probe(
    candidate: &Endpoint,
    local: &Endpoint,
    expected_service_version: Option<u64>,
    timeout: Duration,
) -> Result<(String, String)> {
    let ipc = !candidate.ipc_path.is_empty() && candidate.ip == local.ip;
    let address = if ipc {
        if candidate.ipc_path.starts_with("ipc://") {
            candidate.ipc_path.clone()
        } else {
            format!("ipc://{}", candidate.ipc_path)
        }
    } else {
        format!("tcp://{}:{}", candidate.ip, candidate.port)
    };
    let mut response = unwrap_status(rpc::request_async(
        &address,
        crate::protocol::constants::ROUTE_STATUS,
        json!({}),
        timeout,
        if ipc {
            Encoding::MessagePack
        } else {
            Encoding::Json
        },
    ).await?)?;
    if !response.is_object() && ipc {
        response = unwrap_status(rpc::request_async(
            &format!("tcp://{}:{}", candidate.ip, candidate.port),
            crate::protocol::constants::ROUTE_STATUS,
            json!({}),
            timeout,
            Encoding::Json,
        ).await?)?;
    }
    let Some(status) = response.as_object() else {
        return Err(Error::Runtime(format!(
            "invalid status response from {}:{}",
            candidate.ip, candidate.port
        )));
    };
    if !status
        .get("capabilities")
        .and_then(Value::as_array)
        .is_some_and(|v| v.iter().any(|cap| cap == PROTOCOL_VERSION))
    {
        return Err(Error::Runtime(format!(
            "role {}@{}:{} does not support {PROTOCOL_VERSION}",
            candidate.role, candidate.ip, candidate.port
        )));
    }
    let boot = status
        .get("boot_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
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
    if let Some(expected_ver) = expected_service_version {
        if let Some(peer_ver) = status.get("service_version").and_then(Value::as_u64) {
            if peer_ver != expected_ver {
                return Err(Error::Protocol(format!(
                    "service_version mismatch for {}@{}:{}: expected {}, peer reported {}",
                    candidate.role, candidate.ip, candidate.port, expected_ver, peer_ver
                )));
            }
        }
    }
    let instance = status
        .get("instance_id")
        .and_then(Value::as_str)
        .filter(|v| !v.is_empty())
        .unwrap_or(&candidate.instance_id);
    Ok((instance.into(), boot.into()))
}
