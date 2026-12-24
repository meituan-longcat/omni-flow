//! Native transport composition: immutable request owners, canonical routes,
//! versioned RPC envelopes, ingress admission and explicit work settlement.
use super::{
    codec::TransportWireCodec,
    registry::{AsyncBootstrap, Bootstrap, DispatchResult, HandlerRegistry},
    retention::{RetainedBindings, RetiredBinding},
    rpc::{self, Encoding},
    Endpoint, MessageFamily,
};
use crate::{
    protocol::{Event, RequestKey, WorkBatch},
    Error, Result,
};
use ahash::AHashMap;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    sync::{Arc, Condvar, Mutex},
    time::{Duration, Instant},
};
pub type TransportFuture<'a, T> =
    std::pin::Pin<Box<dyn std::future::Future<Output = Result<T>> + Send + 'a>>;
pub trait PayloadAdapter: Send + Sync {
    fn outbound(&self, event: &Event, remote: bool) -> Result<Event>;
}
pub trait SdkReaderScope: Send + Sync {
    fn run(&self, operation: Box<dyn FnOnce() -> Result<()> + Send>) -> Result<()>;
    fn scope_future(
        &self,
        operation: TransportFuture<'static, ()>,
    ) -> TransportFuture<'static, ()> {
        operation
    }
}
/// Optional SDK object boundary for the public transport contract. Production
/// native sockets and codecs do not cross this boundary.
pub trait SdkBoundary: Send + Sync {
    fn encode(&self, wire: Value) -> Result<Value> {
        Ok(wire)
    }
    fn decode(&self, wire: &Value) -> Result<Value> {
        Ok(wire.clone())
    }
    fn request(
        &self,
        endpoint: &Endpoint,
        path: &str,
        wire: Value,
        timeout: Duration,
    ) -> Result<Value>;
    fn request_async<'a>(
        &'a self,
        endpoint: &'a Endpoint,
        path: &'a str,
        wire: Value,
        timeout: Duration,
    ) -> TransportFuture<'a, Value> {
        Box::pin(async move { self.request(endpoint, path, wire, timeout) })
    }
    fn policy(&self, node: &str) -> Result<super::delivery::AttemptPolicy>;
    fn control_timeout(&self) -> Result<Duration>;
    fn cancelled(&self, _request: &RequestKey) -> bool {
        false
    }
    fn prepare(&self, event: &Event, _remote: bool) -> Result<Event> {
        Ok(event.clone())
    }
    fn clock(&self) -> Result<f64>;
    fn capacity_delay(&self) -> Result<Duration> {
        Ok(Duration::from_millis(5))
    }
    fn wait_capacity(&self, request: &RequestKey, delay: Duration) -> Result<()>;
    fn wait_capacity_async<'a>(
        &'a self,
        request: &'a RequestKey,
        delay: Duration,
    ) -> TransportFuture<'a, ()> {
        Box::pin(async move { self.wait_capacity(request, delay) })
    }
    fn reader_scope(&self) -> Option<Arc<dyn SdkReaderScope>> {
        None
    }
    fn dispatch_read(
        &self,
        _delivery: super::pending::ReaderDelivery,
        operation: Box<dyn FnOnce() -> Result<()> + Send + '_>,
    ) -> Result<()> {
        operation()
    }
    fn dispatch_read_async<'a>(
        &'a self,
        _delivery: super::pending::ReaderDelivery,
        operation: TransportFuture<'a, ()>,
    ) -> TransportFuture<'a, ()> {
        operation
    }
    fn validate_pending(&self, _delivery: &super::pending::ReaderDelivery) -> Result<()> {
        Ok(())
    }
    fn completed_read(&self, _event: &Event) {}
    fn retain_read(&self, _event: &Event) {}
    fn fence_readers(
        &self,
        _request: &RequestKey,
        _settle: &mut dyn FnMut(&super::pending::ReaderDelivery) -> Result<()>,
    ) -> Result<()> {
        Ok(())
    }
    fn fence_readers_async<'a>(
        &'a self,
        _request: &'a RequestKey,
        _settle: Box<
            dyn Fn(super::pending::ReaderDelivery) -> TransportFuture<'a, ()> + Send + Sync + 'a,
        >,
    ) -> TransportFuture<'a, ()> {
        Box::pin(async { Ok(()) })
    }
    fn settle_work(&self, _batch: &Event, _origin: &Endpoint, _graph: &str) -> Result<()> {
        Err(Error::Runtime(
            "SDK work settlement boundary missing".into(),
        ))
    }
    fn settle_work_async<'a>(
        &'a self,
        batch: &'a Event,
        origin: &'a Endpoint,
        graph: &'a str,
    ) -> TransportFuture<'a, ()> {
        Box::pin(async move { self.settle_work(batch, origin, graph) })
    }
}
pub type Resolver = Arc<dyn Fn(&RequestKey, &str) -> Result<Endpoint> + Send + Sync>;
pub type AsyncResolver = Arc<dyn Fn(RequestKey,String)->TransportFuture<'static,Endpoint>+Send+Sync>;
/// None denotes a control-only route; DATA always carries its actual inputs.
pub type AsyncInputResolver = Arc<dyn Fn(RequestKey,String,Option<Value>)->TransportFuture<'static,Endpoint>+Send+Sync>;
type RouteCacheKey = (String, String);
type RequestRoutes = HashMap<RouteCacheKey, Arc<RouteFlight>>;
const ROUTE_SHARDS: usize = crate::hyperparams::transport::ROUTE_SHARDS;
#[inline]
fn route_shard_index(request: &RequestKey) -> usize {
    (request.fast_hash() as usize) & (ROUTE_SHARDS - 1)
}

#[derive(Clone)]
struct Binding {
    graph: Arc<str>,
    graph_call: Option<Arc<str>>,
    origin: Arc<Endpoint>,
    retired: Option<Instant>,
}
#[derive(Clone)]
struct OwnerBinding {
    origin: Arc<Endpoint>,
    retired: Option<Instant>,
}
impl RetiredBinding for Binding {
    fn retired_at(&self) -> Option<Instant> {
        self.retired
    }
    fn set_retired_at(&mut self, time: Option<Instant>) {
        self.retired = time;
    }
}
impl RetiredBinding for OwnerBinding {
    fn retired_at(&self) -> Option<Instant> {
        self.retired
    }
    fn set_retired_at(&mut self, time: Option<Instant>) {
        self.retired = time;
    }
}
type Cleanup = Arc<dyn Fn(RequestKey) -> TransportFuture<'static, ()> + Send + Sync>;
struct RouteFlight {
    value: Mutex<Option<Result<(Endpoint, String)>>>,
    ready: Condvar,
    async_waiters:Mutex<Vec<crate::support::promise::Resolver<Result<Endpoint>>>>,
    waiters: Mutex<Vec<crate::support::worker::WorkerWait>>,
}
struct CapacityWait<'a> {
    network: &'a NativeTransport,
    id: u64,
}
impl Drop for CapacityWait<'_> {
    fn drop(&mut self) {
        self.network
            .capacity_futures
            .lock()
            .unwrap()
            .remove(&self.id);
        self.network
            .capacity_waiters
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}
/// Configuration view only: every ACK, retry and request ledger remains on owner.
pub struct NativeNetworkBindings {
    owner:Arc<NativeTransport>, resolver:AsyncInputResolver,
    fast_single_route: Option<crate::discovery::resolver::FastSingleRoute>,
    pub admission:Arc<super::registry::NativeAdmissionBindings>,
}
impl Drop for NativeNetworkBindings { fn drop(&mut self) {self.owner.sdk_boundary.lock().unwrap().1-=1;} }
pub struct NativeTransport {
    sdk_boundary: Mutex<(Option<Arc<dyn SdkBoundary>>, usize)>,
    has_sdk_boundary: std::sync::atomic::AtomicBool,
    local_attempts: Mutex<Option<Arc<super::local_attempt::LocalAttempts>>>,
    delivery_policies: parking_lot::RwLock<super::delivery::DeliveryPolicies>,
    has_custom_delivery_policies: std::sync::atomic::AtomicBool,
    payload_adapters: Mutex<HashMap<String, Arc<dyn PayloadAdapter>>>,
    has_payload_adapters: std::sync::atomic::AtomicBool,
    pub local_endpoint: Endpoint,
    pub handlers: Arc<HandlerRegistry>,
    codec: TransportWireCodec,
    bindings: [parking_lot::RwLock<RetainedBindings<Binding>>; ROUTE_SHARDS],
    owners: [parking_lot::RwLock<RetainedBindings<OwnerBinding>>; ROUTE_SHARDS],
    routes: [parking_lot::Mutex<AHashMap<RequestKey, RequestRoutes>>; ROUTE_SHARDS],
    work_peers: [parking_lot::Mutex<AHashMap<RequestKey, HashMap<(String, String), Endpoint>>>; ROUTE_SHARDS],
    resolver: Resolver,
    async_resolver:Option<AsyncResolver>,
    input_resolver:Option<AsyncInputResolver>,
    native_resolver:Option<AsyncInputResolver>,
    fast_single_route: Option<crate::discovery::resolver::FastSingleRoute>,
    native_fast_single_route: Option<crate::discovery::resolver::FastSingleRoute>,
    input_nodes:std::collections::HashSet<String>,
    pub(crate) discovery:Option<crate::discovery::ServiceRegistry>,
    pub timeout: Duration,
    bootstraps: Arc<Mutex<HashMap<String, AsyncBootstrap>>>,
    cleanups: Mutex<HashMap<String, Cleanup>>,
    outbound: super::inflight::InflightLedger,
    capacity_poll_interval: Mutex<Duration>,
    retry_epoch: Mutex<u64>,
    retry_epoch_atomic: std::sync::atomic::AtomicU64,
    retry_ready: Condvar,
    capacity_waiters: std::sync::atomic::AtomicUsize,
    capacity_futures: Arc<Mutex<HashMap<u64, crate::support::promise::Resolver<()>>>>,
    capacity_serial: std::sync::atomic::AtomicU64,
    data_frames_sent: std::sync::atomic::AtomicU64,
}
pub fn family_route(family: MessageFamily) -> &'static str {
    match family {
        MessageFamily::Data => crate::protocol::constants::ROUTE_OMNI_FLOW,
        MessageFamily::Settlement => crate::protocol::constants::ROUTE_CONTROL_FLOW_SETTLEMENT,
        MessageFamily::Lease => crate::protocol::constants::ROUTE_CONTROL_FLOW_LEASE,
        MessageFamily::Result => crate::protocol::constants::ROUTE_GRAPH_CALL_CALLBACK,
        MessageFamily::Work => crate::protocol::constants::ROUTE_CONTROL_FLOW_WORK,
    }
}
impl NativeTransport {
    pub fn live_result_owners(&self) -> Vec<(RequestKey, Endpoint)> {
        let mut out = Vec::new();
        for shard in &self.owners {
            let owners = shard.read();
            out.extend(
                owners
                    .iter()
                    .filter(|(_, binding)| binding.retired.is_none())
                    .map(|(request, binding)| (request.clone(), (*binding.origin).clone())),
            );
        }
        out
    }

    pub fn set_sdk_boundary(&self, boundary: Arc<dyn SdkBoundary>) -> Result<()> {
        let previous = { let mut bindings=self.sdk_boundary.lock().unwrap();
            if bindings.1>0 {return Err(Error::Protocol("native transport binding is in use".into()));}
            self.has_sdk_boundary.store(true, std::sync::atomic::Ordering::Release);
            bindings.0.replace(boundary)
        }; drop(previous); Ok(())
    }
    pub fn native_snapshot(self:&Arc<Self>)->Result<Arc<NativeNetworkBindings>> {
        let resolver=self.native_resolver.clone().ok_or_else(||Error::Protocol("transport has no typed native discovery resolver".into()))?;
        let admission=self.handlers.native_admission_snapshot()?;
        let mut binding=self.sdk_boundary.lock().unwrap();
        if binding.0.is_some() {return Err(Error::Protocol("transport uses an SDK boundary".into()));}
        binding.1+=1;
        Ok(Arc::new(NativeNetworkBindings {
            owner: self.clone(),
            resolver,
            fast_single_route: self.native_fast_single_route.clone(),
            admission,
        }))
    }
    pub fn from_registry(local:Endpoint,handlers:Arc<HandlerRegistry>,registry:crate::discovery::ServiceRegistry,
        specs:indexmap::IndexMap<String,crate::discovery::LoadBalanceSpec>,timeout:Duration)->Result<Self> {
        let nodes=specs.iter().filter(|(_,s)|s.input_key_name().is_some()).map(|(n,_)|n.clone()).collect();
        let (resolver, fast) = crate::discovery::resolver::make_input_resolver_with_fast(registry.clone(),local.clone(),specs.clone(),timeout,false);
        let (native, native_fast) = crate::discovery::resolver::make_input_resolver_with_fast(registry.clone(),local.clone(),specs,timeout,true);
        let mut network=Self::new_with_inputs(local,handlers,resolver,nodes,timeout)?.with_discovery(registry);
        network.fast_single_route = Some(fast);
        network.native_resolver=Some(native);
        network.native_fast_single_route = Some(native_fast);
        Ok(network)
    }
    pub fn outbound_count(&self, request: Option<&RequestKey>) -> usize {
        self.outbound.count(request)
    }
    pub fn live_bindings(&self) -> Vec<(RequestKey, String, u64, Option<Endpoint>)> {
        self.handlers
            .bindings()
            .into_iter()
            .map(|(request, graph, generation)| {
                let origin = self.result_owner(&request).ok();
                (request, graph, generation, origin)
            })
            .collect()
    }
    pub fn drop_live_binding(&self, request: &RequestKey) {
        let now = Instant::now();
        let shard = route_shard_index(request);
        self.owners[shard].write().set_retired(request, Some(now));
        self.bindings[shard].write().set_retired(request, Some(now));
        self.routes[shard].lock().remove(request);
        self.work_peers[shard].lock().remove(request);
    }
    pub fn wait_capacity(&self, delay: Duration) {
        struct Guard<'a>(&'a std::sync::atomic::AtomicUsize);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            }
        }
        self.capacity_waiters
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let _guard = Guard(&self.capacity_waiters);
        let started = Instant::now();
        let mut epoch = self.retry_epoch.lock().unwrap();
        loop {
            let remaining = delay.saturating_sub(started.elapsed());
            let slice = crate::support::deadline::wait_slice(remaining);
            let (next, elapsed) = self.retry_ready.wait_timeout(epoch, slice).unwrap();
            if !elapsed.timed_out() || remaining <= slice {
                break;
            }
            epoch = next;
        }
    }
    pub fn capacity_waiter_count(&self) -> usize {
        self.capacity_waiters
            .load(std::sync::atomic::Ordering::Acquire)
    }
    pub async fn wait_capacity_async(&self, delay: Duration) -> Result<()> {
        self.wait_capacity_epoch_async(delay, None).await
    }
    async fn wait_capacity_epoch_async(
        &self,
        delay: Duration,
        observed: Option<u64>,
    ) -> Result<()> {
        let id = self
            .capacity_serial
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (ready, future) = crate::support::promise::promise();
        {
            // Register under the same epoch lock as wakeup, so capacity released
            // between a Busy ACK and subscription cannot be lost.
            let epoch = self.retry_epoch.lock().unwrap();
            if observed.is_some_and(|observed| observed != *epoch) {
                return Ok(());
            }
            self.capacity_waiters
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            self.capacity_futures.lock().unwrap().insert(id, ready);
        }
        let _wait = CapacityWait { network: self, id };
        let weak = Arc::downgrade(&self.capacity_futures);
        let _deadline = crate::support::deadline::schedule(delay, move || {
            if let Some(waiters) = weak.upgrade() {
                let ready = waiters.lock().unwrap().remove(&id);
                if let Some(ready) = ready {
                    ready.resolve(());
                }
            }
        })?;
        future.await;
        Ok(())
    }
    pub fn flush_all(&self) {
        crate::support::task::block_on(self.outbound.wait(None));
    }
    pub fn set_capacity_poll_interval(&self, interval: Duration) {
        *self.capacity_poll_interval.lock().unwrap() = interval;
    }
    pub fn capacity_poll_interval(&self) -> Duration {
        *self.capacity_poll_interval.lock().unwrap()
    }
    pub fn configure_delivery(&self, role: &str, config: &Value, global: &Value) -> Result<()> {
        let policies = super::delivery::DeliveryPolicies::parse(role, config, global)?;
        *self.delivery_policies.write() = policies;
        self.has_custom_delivery_policies
            .store(true, std::sync::atomic::Ordering::Release);
        Ok(())
    }
    pub fn delivery_policy(&self, node: &str) -> super::delivery::AttemptPolicy {
        if !self
            .has_custom_delivery_policies
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return super::delivery::AttemptPolicy::default();
        }
        self.delivery_policies.read().for_node(node)
    }
    pub fn set_payload_adapter(&self, graph: String, adapter: Arc<dyn PayloadAdapter>) {
        let previous = self.payload_adapters.lock().unwrap().insert(graph, adapter);
        self.has_payload_adapters
            .store(true, std::sync::atomic::Ordering::Release);
        drop(previous);
    }
    pub fn is_input_routed(&self,node:&str)->bool {self.input_nodes.contains(node)}
    pub fn snapshot(&self) -> Value {
        let mut snapshot = self.handlers.snapshot();
        snapshot["input_routed_nodes"]=json!(self.input_nodes.iter().collect::<std::collections::BTreeSet<_>>());
        snapshot["local_delivery_flights"] = json!(self
            .local_attempts
            .lock()
            .unwrap()
            .as_ref()
            .map_or(0, |attempts| attempts.active_count()));

        let (mut bindings_active, mut bindings_retained) = (0usize, 0usize);
        for shard in &self.bindings {
            let bindings = shard.read();
            bindings_active += bindings
                .values()
                .filter(|binding| binding.retired.is_none())
                .count();
            bindings_retained += bindings.len();
        }
        snapshot["bindings_active"] = json!(bindings_active);
        snapshot["bindings_retained"] = json!(bindings_retained);
        let (mut route_requests, mut route_count) = (0usize, 0usize);
        for shard in &self.routes {
            let routes = shard.lock();
            route_requests += routes.len();
            route_count += routes.values().map(HashMap::len).sum::<usize>();
        }
        snapshot["route_requests"] = json!(route_requests);
        snapshot["routes"] = json!(route_count);
        let (mut work_peer_requests, mut work_peer_count) = (0usize, 0usize);
        for shard in &self.work_peers {
            let work_peers = shard.lock();
            work_peer_requests += work_peers.len();
            work_peer_count += work_peers.values().map(HashMap::len).sum::<usize>();
        }
        snapshot["work_peer_requests"] = json!(work_peer_requests);
        snapshot["work_peers"] = json!(work_peer_count);
        snapshot["outbound_requests"] = json!(self.outbound.request_count());
        snapshot["outbound_calls"] = json!(self.outbound.count(None));
        snapshot
    }
    pub fn new(
        local_endpoint: Endpoint,
        handlers: Arc<HandlerRegistry>,
        resolver: Resolver,
        timeout: Duration,
    ) -> Result<Self> {
        if timeout.is_zero() {
            return Err(Error::Runtime("transport deadline must be positive".into()));
        }
        Ok(Self {
            sdk_boundary: Mutex::new((None, 0)),
            has_sdk_boundary: std::sync::atomic::AtomicBool::new(false),
            local_attempts: Mutex::new(None),
            delivery_policies: parking_lot::RwLock::new(Default::default()),
            has_custom_delivery_policies: std::sync::atomic::AtomicBool::new(false),
            payload_adapters: Mutex::new(HashMap::new()),
            has_payload_adapters: std::sync::atomic::AtomicBool::new(false),
            local_endpoint,
            handlers,
            codec: TransportWireCodec::default(),
            bindings: std::array::from_fn(|_| parking_lot::RwLock::new(RetainedBindings::default())),
            owners: std::array::from_fn(|_| parking_lot::RwLock::new(RetainedBindings::default())),
            routes: std::array::from_fn(|_| parking_lot::Mutex::new(AHashMap::new())),
            work_peers: std::array::from_fn(|_| parking_lot::Mutex::new(AHashMap::new())),
            resolver,
            async_resolver:None,
            input_resolver:None,
            native_resolver:None,
            fast_single_route: None,
            native_fast_single_route: None,
            input_nodes:Default::default(),
            discovery:None,
            timeout,
            bootstraps: Arc::new(Mutex::new(HashMap::new())),
            cleanups: Mutex::new(HashMap::new()),
            outbound: Default::default(),
            capacity_poll_interval: Mutex::new(Duration::from_millis(5)),
            retry_epoch: Mutex::new(0),
            retry_epoch_atomic: std::sync::atomic::AtomicU64::new(0),
            retry_ready: Condvar::new(),
            capacity_waiters: Default::default(),
            capacity_futures: Default::default(),
            capacity_serial: Default::default(),
            data_frames_sent: std::sync::atomic::AtomicU64::new(0),
        })
    }
    pub fn data_frames_sent(&self) -> u64 {
        self.data_frames_sent.load(std::sync::atomic::Ordering::Relaxed)
    }
    pub fn bind_result_owner(&self, request: &RequestKey, origin: Endpoint) -> Result<()> {
        let shard = route_shard_index(request);
        let mut owners = self.owners[shard].write();
        owners.prune(Instant::now(), Duration::from_secs(300));
        if let Some(old) = owners.get(request) {
            if *old.origin != origin {
                return Err(Error::Protocol("request result_owner changed".into()));
            }
            if !self.handlers.is_terminal(request) && self.handlers.graph_id(request).is_some() {
                owners.set_retired(request, None);
            }
            return Ok(());
        }
        if let Some(binding) = self.bindings[shard].read().get(request) {
            if *binding.origin != origin {
                return Err(Error::Protocol("request result_owner changed".into()));
            }
        }
        owners.insert(
            request.clone(),
            OwnerBinding {
                origin: Arc::new(origin),
                retired: None,
            },
        );
        Ok(())
    }
    pub fn bind_request(&self, request: &RequestKey, graph: &str, origin: Endpoint) -> Result<()> {
        self.bind_request_graph_call(request, graph, origin, None)
    }
    /// The original request binding owns call identity too; no parallel routing
    /// map or inferred identity is introduced. An omitted legacy identity never
    /// changes an existing binding, and still cannot bootstrap a multi-call plan.
    pub fn bind_request_graph_call(&self, request: &RequestKey, graph: &str,
        origin: Endpoint, graph_call: Option<&str>) -> Result<()> {
        self.bind_request_graph_call_ref(request, graph, &origin, graph_call)
    }
    fn bind_request_graph_call_ref(&self, request: &RequestKey, graph: &str,
        origin: &Endpoint, graph_call: Option<&str>) -> Result<()> {
        if let Some(call) = graph_call { crate::nonempty(call, "graph_call")?; }
        let shard = route_shard_index(request);
        let now = Instant::now();
        {
            // Fast path for steady-state deliveries of an already active request:
            // validate under `bindings` alone when the request is already live,
            // avoiding an extra `owners` mutex lock on every streaming frame.
            let bindings = self.bindings[shard].read();
            if let Some(old) = bindings.get(request) {
                if old.retired.is_none() {
                    if graph_call.is_some() && old.graph_call.as_deref() != graph_call {
                        return Err(Error::Protocol("request graph_call identity changed".into()));
                    }
                    if old.graph.as_ref() != graph || old.origin.as_ref() != origin {
                        return Err(Error::Protocol(
                            "request graph or result_owner changed".into(),
                        ));
                    }
                    return Ok(());
                }
            }
        }
        let mut owners = self.owners[shard].write();
        owners.prune(now, Duration::from_secs(300));
        if owners
            .get(request)
            .is_some_and(|owner| owner.origin.as_ref() != origin)
        {
            return Err(Error::Protocol("request result_owner changed".into()));
        }
        let mut bindings = self.bindings[shard].write();
        bindings.prune(now, Duration::from_secs(300));
        if let Some(old) = bindings.get(request) {
            if graph_call.is_some() && old.graph_call.as_deref() != graph_call {
                return Err(Error::Protocol("request graph_call identity changed".into()));
            }
            if old.graph.as_ref() != graph || old.origin.as_ref() != origin {
                return Err(Error::Protocol(
                    "request graph or result_owner changed".into(),
                ));
            }
            if old.retired.is_none() || self.handlers.is_terminal(request) {
                return Ok(());
            }
            self.handlers.bind_graph(request, graph, None)?;
            bindings.set_retired(request, None);
            owners.set_retired(request, None);
            return Ok(());
        }
        if self.handlers.is_terminal(request) {
            if self
                .handlers
                .retained_graph_id(request)
                .is_some_and(|retained| retained != graph)
            {
                return Err(Error::Protocol("request graph identity conflict".into()));
            }
            let retired = Some(now);
            let origin = Arc::new(origin.clone());
            owners.insert(
                request.clone(),
                OwnerBinding {
                    origin: origin.clone(),
                    retired,
                },
            );
            bindings.insert(
                request.clone(),
                Binding {
                    graph: graph.into(),
                    graph_call: graph_call.map(Arc::from),
                    origin,
                    retired,
                },
            );
            return Ok(());
        }
        self.handlers.bind_graph(request, graph, None)?;
        let origin = Arc::new(origin.clone());
        owners.insert(
            request.clone(),
            OwnerBinding {
                origin: origin.clone(),
                retired: None,
            },
        );
        bindings.insert(
            request.clone(),
            Binding {
                graph: graph.into(),
                graph_call: graph_call.map(Arc::from),
                origin,
                retired: None,
            },
        );
        Ok(())
    }
    pub(crate) fn graph_call(&self, request: &RequestKey) -> Result<Option<String>> {
        Ok(self
            .binding(request)?
            .graph_call
            .as_deref()
            .map(str::to_owned))
    }
    pub fn result_owner(&self, request: &RequestKey) -> Result<Endpoint> {
        self.owners[route_shard_index(request)]
            .read()
            .get(request)
            .map(|owner| (*owner.origin).clone())
            .ok_or_else(|| Error::Runtime("request has no result owner binding".into()))
    }
    pub(crate) fn result_owner_shared(&self, request: &RequestKey) -> Result<Arc<Endpoint>> {
        self.owners[route_shard_index(request)]
            .read()
            .get(request)
            .map(|owner| owner.origin.clone())
            .ok_or_else(|| Error::Runtime("request has no result owner binding".into()))
    }
    fn binding(&self, request: &RequestKey) -> Result<Binding> {
        self.bindings[route_shard_index(request)]
            .read()
            .get(request)
            .cloned()
            .ok_or_else(|| Error::Runtime("request has no transport binding".into()))
    }
    pub(crate) fn is_origin_endpoint(&self, request: &RequestKey, endpoint: &Endpoint) -> bool {
        self.bindings[route_shard_index(request)]
            .read()
            .get(request)
            .is_some_and(|binding| binding.origin.same_process(endpoint))
    }
    pub fn resolve(&self, request: &RequestKey, node: &str) -> Result<Endpoint> {
        let probe = crate::observability::probes::RouteProbe::new("network_resolve");
        let key = (node.to_owned(), String::new());
        let (flight, owner) = self.route_flight(request, &key);
        probe.mark("cache_ready");
        if owner {
            let selected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                (self.resolver)(request, node)
            }))
            .unwrap_or_else(|_| Err(Error::Runtime("route resolver panicked".into())));
            self.complete_route(request, &key, &flight, selected);
        }
        if let Some(worker) = crate::support::worker::WorkerWait::current() {
            {
                let value = flight.value.lock().unwrap();
                if value.is_none() {
                    flight.waiters.lock().unwrap().push(worker.clone());
                }
            }
            if !worker.wait_until(Duration::from_secs(86400), || {
                flight.value.lock().unwrap().is_some()
            }) {
                return Err(Error::RpcTimeout(
                    "route physical owner exceeded observer timeout".into(),
                ));
            }
            return flight
                .value
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .as_ref()
                .map(|(endpoint, _)| endpoint.clone())
                .map_err(Clone::clone);
        }
        let mut value = flight.value.lock().unwrap();
        while value.is_none() {
            value = flight.ready.wait(value).unwrap();
        }
        value
            .as_ref()
            .unwrap()
            .as_ref()
            .map(|(endpoint, _)| endpoint.clone())
            .map_err(Clone::clone)
    }
    pub fn new_async(local:Endpoint,handlers:Arc<HandlerRegistry>,resolver:AsyncResolver,timeout:Duration)->Result<Self> {
        let sync=resolver.clone();
        let mut network=Self::new(local,handlers,Arc::new(move |request,node|
            omni_native_runtime::task::block_on(sync(request.clone(),node.into()))),timeout)?;
        network.async_resolver=Some(resolver);Ok(network)
    }
    pub fn new_with_inputs(local:Endpoint,handlers:Arc<HandlerRegistry>,resolver:AsyncInputResolver,
        input_nodes:std::collections::HashSet<String>,timeout:Duration)->Result<Self> {
        let plain=resolver.clone();
        let mut network=Self::new_async(local,handlers,Arc::new(move |request,node|plain(request,node,None)),timeout)?;
        network.input_resolver=Some(resolver);network.input_nodes=input_nodes;Ok(network)
    }
    pub fn with_discovery(mut self,registry:crate::discovery::ServiceRegistry)->Self {
        self.discovery=Some(registry);self
    }
    /// Pin DATA per delivery, not per request/node. Later load changes cannot
    /// redirect its retry. Control must visit every DP touched by the stream.
    pub async fn resolve_event(self:&Arc<Self>,event:&Event,node:&str)->Result<Vec<Endpoint>> { self.resolve_event_bound(event,node,None).await }
    pub async fn resolve_native(self:&Arc<Self>,request:&RequestKey,node:&str,bindings:&NativeNetworkBindings)->Result<Endpoint> {
        let resolver=bindings.resolver.clone();
        self.resolve_scoped(request,node,"native:".into(),Arc::new(move |request,node|resolver(request,node,None))).await
    }
    pub async fn resolve_event_native(self:&Arc<Self>,event:&Event,node:&str,bindings:&NativeNetworkBindings)->Result<Vec<Endpoint>> {
        crate::protocol::native_wire::event(event)?; self.resolve_event_bound(event,node,Some(bindings)).await
    }
    pub(crate) fn try_resolve_event_fast(
        &self,
        event: &Event,
        node: &str,
        native: Option<&NativeNetworkBindings>,
    ) -> Result<Option<(String, Endpoint)>> {
        self.try_resolve_event_fast_inner(event, node, native, None, None)
    }
    pub(crate) fn try_resolve_event_fast_batched(
        &self,
        event: &Event,
        node: &str,
        native: Option<&NativeNetworkBindings>,
        already_recorded: &mut std::collections::HashSet<(String, String)>,
    ) -> Result<Option<(String, Endpoint)>> {
        self.try_resolve_event_fast_inner(event, node, native, Some(already_recorded), None)
    }
    pub(crate) fn try_resolve_event_fast_cached(
        &self,
        event: &Event,
        node: &str,
        native: Option<&NativeNetworkBindings>,
        already_recorded: &mut std::collections::HashSet<(String, String)>,
        single_replica_cache: &mut std::collections::HashMap<
            String,
            Option<(String, Endpoint, Option<String>)>,
        >,
    ) -> Result<Option<(String, Endpoint)>> {
        self.try_resolve_event_fast_inner(
            event,
            node,
            native,
            Some(already_recorded),
            Some(single_replica_cache),
        )
    }
    fn try_resolve_event_fast_inner(
        &self,
        event: &Event,
        node: &str,
        native: Option<&NativeNetworkBindings>,
        already_recorded: Option<&mut std::collections::HashSet<(String, String)>>,
        single_replica_cache: Option<
            &mut std::collections::HashMap<String, Option<(String, Endpoint, Option<String>)>>,
        >,
    ) -> Result<Option<(String, Endpoint)>> {
        if native.is_some() {
            crate::protocol::native_wire::event(event)?;
        }
        if !matches!(event, Event::DataEvent(_) | Event::DataEventBatch(_)) {
            return Ok(None);
        }
        if let Some(cache) = single_replica_cache.as_ref() {
            if let Some(cached) = cache.get(node) {
                let Some((address, endpoint, key_name)) = cached else {
                    return Ok(None);
                };
                if let Some(key_name) = key_name {
                    let Event::DataEvent(data) = event else {
                        return Ok(None);
                    };
                    let Some(key_value) = data.payload.get(key_name) else {
                        return Ok(None);
                    };
                    if key_value.is_null() || key_value.as_str().is_some_and(|s| s.is_empty()) {
                        return Ok(None);
                    }
                }
                return Ok(Some((address.clone(), endpoint.clone())));
            }
        }
        let fast = native
            .and_then(|binding| binding.fast_single_route.as_ref())
            .or(self.fast_single_route.as_ref());
        let Some((endpoint, address, key_name)) = fast.and_then(|resolve| resolve(event, node)) else {
            return Ok(None);
        };
        if let Some(cache) = single_replica_cache {
            cache.insert(
                node.to_owned(),
                Some((address.clone(), endpoint.clone(), key_name)),
            );
        }
        if let Some(recorded) = already_recorded {
            let cache_key = (node.to_owned(), address.clone());
            if !recorded.insert(cache_key) {
                return Ok(Some((address, endpoint)));
            }
        }
        let key = if self.input_nodes.contains(node) {
            (
                node.to_owned(),
                format!(
                    "{}fast:{}",
                    if native.is_some() { "native:" } else { "" },
                    address
                ),
            )
        } else {
            (
                node.to_owned(),
                if native.is_some() {
                    "native:".into()
                } else {
                    String::new()
                },
            )
        };
        let mut requests = self.routes[route_shard_index(event.request())].lock();
        let routes = requests.entry(event.request().clone()).or_default();
        routes.entry(key).or_insert_with(|| {
            Arc::new(RouteFlight {
                value: Mutex::new(Some(Ok((endpoint.clone(), address.clone())))),
                ready: Condvar::new(),
                async_waiters: Default::default(),
                waiters: Default::default(),
            })
        });
        Ok(Some((address, endpoint)))
    }
    fn origin_target_for_node(
        &self,
        request: &RequestKey,
        node: &str,
    ) -> Option<(Endpoint, String)> {
        if self.input_nodes.contains(node) {
            return None;
        }
        let role = node.split('.').next().filter(|v| !v.is_empty())?;
        let mut origin = self.result_owner(request).ok()?;
        if origin.role != role {
            return None;
        }
        if origin.dp_idx.is_none() {
            origin.dp_idx = Some(0.into());
        }
        let address = serde_json::to_string(&origin).ok()?;
        Some((origin, address))
    }

    pub(crate) async fn resolve_event_with_addresses(
        self: &Arc<Self>,
        event: &Event,
        node: &str,
        native: Option<&NativeNetworkBindings>,
    ) -> Result<Vec<(String, Endpoint)>> {
        if native.is_some() {
            crate::protocol::native_wire::event(event)?;
        }
        if let Some((endpoint, address)) = self.origin_target_for_node(event.request(), node) {
            let key = (
                node.to_owned(),
                if native.is_some() { "native:".into() } else { String::new() },
            );
            let mut requests = self.routes[route_shard_index(event.request())].lock();
            let routes = requests.entry(event.request().clone()).or_default();
            routes.entry(key).or_insert_with(|| {
                Arc::new(RouteFlight {
                    value: Mutex::new(Some(Ok((endpoint.clone(), address.clone())))),
                    ready: Condvar::new(),
                    async_waiters: Default::default(),
                    waiters: Default::default(),
                })
            });
            return Ok(vec![(address, endpoint)]);
        }
        if matches!(event, Event::DataEvent(_) | Event::DataEventBatch(_)) {
            let fast = native
                .and_then(|binding| binding.fast_single_route.as_ref())
                .or(self.fast_single_route.as_ref());
            if let Some((endpoint, address, _)) = fast.and_then(|resolve| resolve(event, node)) {
                // Always record the resolved peer in `self.routes` so
                // `peers(&request)` and `start_mark_terminal` notify every
                // participating remote process via `cleanup_peer_async`
                // instead of leaving remote contexts until the 30s idle TTL.
                let key = if self.input_nodes.contains(node) {
                    (
                        node.to_owned(),
                        format!(
                            "{}fast:{}",
                            if native.is_some() { "native:" } else { "" },
                            address
                        ),
                    )
                } else {
                    (
                        node.to_owned(),
                        if native.is_some() { "native:".into() } else { String::new() },
                    )
                };
                let mut requests = self.routes[route_shard_index(event.request())].lock();
                let routes = requests.entry(event.request().clone()).or_default();
                routes.entry(key).or_insert_with(|| {
                    Arc::new(RouteFlight {
                        value: Mutex::new(Some(Ok((endpoint.clone(), address.clone())))),
                        ready: Condvar::new(),
                        async_waiters: Default::default(),
                        waiters: Default::default(),
                    })
                });
                return Ok(vec![(address, endpoint)]);
            }
        }
        if !self.input_nodes.contains(node) {
            let routing_inputs = match event {
                Event::DataEvent(data) => {
                    let mut map = serde_json::Map::new();
                    if let Some(hash) =
                        crate::discovery::prefix_affinity::extract_hash_from_framework_meta(&data.framework_meta)
                    {
                        map.insert(
                            crate::discovery::prefix_affinity::SYSTEM_PROMPT_HASH_KEY.into(),
                            Value::String(hash),
                        );
                    }
                    if let Some(hints) = data
                        .payload
                        .get("cache_affinity_hints")
                        .or_else(|| data.framework_meta.get(crate::protocol::events::ROUTE_DECISION_HINTS))
                    {
                        map.insert("cache_affinity_hints".into(), hints.clone());
                    }
                    if let Some(upstream_host) = data.payload.get("upstream_prefill_host") {
                        map.insert("upstream_prefill_host".into(), upstream_host.clone());
                    } else if data.payload.contains_key("cache_affinity_hints")
                        && !self.local_endpoint.ip.is_empty()
                    {
                        let is_request_origin = self
                            .result_owner(event.request())
                            .ok()
                            .is_some_and(|origin| origin.role == self.local_endpoint.role);
                        if !is_request_origin {
                            map.insert(
                                "upstream_prefill_host".into(),
                                Value::String(self.local_endpoint.ip.clone()),
                            );
                        }
                    }
                    (!map.is_empty()).then_some(Value::Object(map))
                }
                _ => None,
            };
            let (endpoint, address) = match native {
                Some(binding) => {
                    let resolver = binding.resolver.clone();
                    self.resolve_scoped_with_address(
                        event.request(),
                        node,
                        "native:".into(),
                        Arc::new(move |request, node| resolver(request, node, routing_inputs.clone())),
                    )
                    .await?
                }
                None => {
                    if let (Some(inputs), Some(resolver)) = (routing_inputs, self.input_resolver.clone()) {
                        self.resolve_scoped_with_address(
                            event.request(),
                            node,
                            String::new(),
                            Arc::new(move |request, node| resolver(request, node, Some(inputs.clone()))),
                        )
                        .await?
                    } else {
                        self.resolve_async_with_address(event.request(), node).await?
                    }
                }
            };
            return Ok(vec![(address, endpoint)]);
        }
        let endpoints = self.resolve_event_bound(event, node, native).await?;
        endpoints
            .into_iter()
            .map(|endpoint| {
                let address = serde_json::to_string(&endpoint)
                    .map_err(|e| Error::Protocol(e.to_string()))?;
                Ok((address, endpoint))
            })
            .collect()
    }
    async fn resolve_event_bound(self:&Arc<Self>,event:&Event,node:&str,native:Option<&NativeNetworkBindings>)->Result<Vec<Endpoint>> {
        if !self.input_nodes.contains(node) {
            if let Some((endpoint, _)) = self.origin_target_for_node(event.request(), node) {
                return Ok(vec![endpoint]);
            }
            return Ok(vec![match native {Some(binding)=>self.resolve_native(event.request(),node,binding).await?,None=>self.resolve_async(event.request(),node).await?}]);
        }
        if let Event::DataEvent(data)=event {
            let resolver=native.map(|binding|binding.resolver.clone()).or_else(||self.input_resolver.clone()).ok_or_else(||Error::Runtime("input routing resolver missing".into()))?;
            let inputs=Value::Object(data.payload.clone().into_owned());
            let select:AsyncResolver=Arc::new(move |request,node|resolver(request,node,Some(inputs.clone())));
            return Ok(vec![self.resolve_scoped(event.request(),node,format!("{}{}",if native.is_some(){"native:"}else{""},data.delivery_id),select).await?]);
        }
        let flights: Vec<_> = self.routes[route_shard_index(event.request())]
            .lock()
            .get(event.request()).into_iter().flatten()
            .filter(|((target, scope), _)| target == node && scope.starts_with("native:")==native.is_some())
            .map(|(_, flight)| flight.clone()).collect();
        let mut endpoints=std::collections::BTreeMap::new();
        for flight in flights {
            let pending={let value=flight.value.lock().unwrap();
                if let Some(value)=&*value {Some(value.clone())} else {None}};
            let (endpoint, address)=match pending {Some(value)=>value?,None=>{
                let future={let value=flight.value.lock().unwrap();
                    if let Some(value)=&*value {let (endpoint, address)=value.clone()?;
                        endpoints.insert(address,endpoint);continue;}
                    let (ready,future)=crate::support::promise::promise();flight.async_waiters.lock().unwrap().push(ready);future};
                let endpoint = future.await.ok_or_else(||Error::Runtime("route owner stopped".into()))??;
                let address = serde_json::to_string(&endpoint).map_err(|e|Error::Protocol(e.to_string()))?;
                (endpoint, address)
            }};
            endpoints.insert(address,endpoint);
        }
        if endpoints.is_empty() {return Ok(vec![match native {Some(binding)=>self.resolve_native(event.request(),node,binding).await?,None=>self.resolve_async(event.request(),node).await?}]);}
        Ok(endpoints.into_values().collect())
    }
    /// The work identity contains the destination selected during preparation.
    /// Never resolve again after work admission or physical payload preparation.
    pub fn prepared_endpoint(work:&str)->Result<Endpoint> {
        let value:Value=serde_json::from_str(work).map_err(|e|Error::Protocol(e.to_string()))?;
        let address=value.get(1).and_then(Value::as_str).ok_or_else(||Error::Protocol("prepared work has no destination".into()))?;
        serde_json::from_str(address).map_err(|e|Error::Protocol(e.to_string()))
    }
    fn route_flight(&self, request: &RequestKey, key: &RouteCacheKey) -> (Arc<RouteFlight>, bool) {
        let mut requests = self.routes[route_shard_index(request)].lock();
        let routes = requests.entry(request.clone()).or_default();
        if let Some(flight) = routes.get(key) {
            return (flight.clone(), false);
        }
        let flight = Arc::new(RouteFlight {
            value: Mutex::new(None),
            ready: Condvar::new(),
            async_waiters: Default::default(),
            waiters: Default::default(),
        });
        routes.insert(key.clone(), flight.clone());
        (flight, true)
    }
    fn complete_route(&self, request: &RequestKey, key: &RouteCacheKey, flight: &Arc<RouteFlight>, selected: Result<Endpoint>) {
        let stored = selected.and_then(|endpoint| {
            let address = serde_json::to_string(&endpoint)
                .map_err(|error| Error::Protocol(error.to_string()))?;
            Ok((endpoint, address))
        });
        let failed = stored.is_err();
        let reply = stored
            .as_ref()
            .map(|(endpoint, _)| endpoint.clone())
            .map_err(Clone::clone);
        let waiters={let mut value=flight.value.lock().unwrap();
            *value=Some(stored);std::mem::take(&mut *flight.async_waiters.lock().unwrap())};
        for waiter in waiters {waiter.resolve(reply.clone());}
        flight.ready.notify_all();
        for waiter in std::mem::take(&mut *flight.waiters.lock().unwrap()) {waiter.notify();}
        if failed {
            let mut requests = self.routes[route_shard_index(request)].lock();
            if let Some(routes) = requests.get_mut(request) {
                if routes.get(key).is_some_and(|current| Arc::ptr_eq(current, flight)) {
                    routes.remove(key);
                    if routes.is_empty() {
                        requests.remove(request);
                    }
                }
            }
        }
    }
    pub async fn resolve_async(self:&Arc<Self>,request:&RequestKey,node:&str)->Result<Endpoint> {
        self.resolve_async_with_address(request, node)
            .await
            .map(|(endpoint, _)| endpoint)
    }
    async fn resolve_async_with_address(
        self: &Arc<Self>,
        request: &RequestKey,
        node: &str,
    ) -> Result<(Endpoint, String)> {
        let Some(resolver)=self.async_resolver.clone() else {
            // Explicit synchronous injected callbacks retain their native worker contract.
            static WORKERS:std::sync::OnceLock<crate::support::worker::WorkerPool>=std::sync::OnceLock::new();
            let workers=WORKERS.get_or_init(||crate::support::worker::WorkerPool::new(4,"route-callback").expect("route callbacks"));
            let (ready,future)=crate::support::promise::promise();let network=self.clone();let request=request.clone();let node=node.to_owned();
            workers.submit(Box::new(move ||{ready.resolve(network.resolve(&request,&node));}))?;
            let endpoint = future.await.unwrap_or_else(||Err(Error::Runtime("route callback stopped".into())))?;
            let address = serde_json::to_string(&endpoint).map_err(|error| Error::Protocol(error.to_string()))?;
            return Ok((endpoint, address));
        };
        self.resolve_scoped_with_address(request,node,String::new(),resolver).await
    }
    async fn resolve_scoped(self:&Arc<Self>,request:&RequestKey,node:&str,scope:String,resolver:AsyncResolver)->Result<Endpoint> {
        self.resolve_scoped_with_address(request, node, scope, resolver)
            .await
            .map(|(endpoint, _)| endpoint)
    }
    async fn resolve_scoped_with_address(
        self: &Arc<Self>,
        request: &RequestKey,
        node: &str,
        scope: String,
        resolver: AsyncResolver,
    ) -> Result<(Endpoint, String)> {
        if let Some((endpoint, address)) = self.origin_target_for_node(request, node) {
            let key = (node.to_owned(), scope);
            let mut requests = self.routes[route_shard_index(request)].lock();
            let routes = requests.entry(request.clone()).or_default();
            routes.entry(key).or_insert_with(|| {
                Arc::new(RouteFlight {
                    value: Mutex::new(Some(Ok((endpoint.clone(), address.clone())))),
                    ready: Condvar::new(),
                    async_waiters: Default::default(),
                    waiters: Default::default(),
                })
            });
            return Ok((endpoint, address));
        }
        let key = (node.to_owned(), scope);
        let (flight, owner) = self.route_flight(request, &key);
        if owner {
            let network=self.clone();let flight=flight.clone();
            // Capture the caller's execution context when creating the owned
            // operation. Its IO continues independently after the caller yields.
            let request = request.clone();
            let operation = std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
                resolver(request.clone(), key.0.clone())));
            // Poll eagerly once on the caller's executor so cached single-replica
            // resolutions complete inline without an extra ReadyQueue hop, while
            // pending IO still moves onto an owned Task independent of observer drop.
            crate::support::task::Task::spawn(async move {
                let selected = match operation {
                    Ok(operation) => crate::support::task::catch_result(operation, "route resolver panicked").await,
                    Err(_) => Err(Error::Runtime("route resolver panicked".into())),
                };
                network.complete_route(&request, &key, &flight, selected);
            });
        }
        let future={let value=flight.value.lock().unwrap();
            if let Some(value)=value.as_ref() {return value.clone();}
            let (ready,future)=crate::support::promise::promise();flight.async_waiters.lock().unwrap().push(ready);future};
        let endpoint = future
            .await
            .unwrap_or_else(|| Err(Error::Runtime("route owner stopped".into())))?;
        if let Some(Ok(pair)) = flight.value.lock().unwrap().as_ref() {
            return Ok(pair.clone());
        }
        let address = serde_json::to_string(&endpoint)
            .map_err(|error| Error::Protocol(error.to_string()))?;
        Ok((endpoint, address))
    }
    pub fn register_engine(&self, graph: &str, bootstrap: Bootstrap, cleanup: Cleanup) {
        self.register_engine_async(graph, Arc::new(move |registry, request, node, graph, generation| {
            let bootstrap=bootstrap.clone();
            Box::pin(async move {bootstrap(registry,&request,&node,&graph,generation)})
        }), cleanup);
    }
    pub fn register_engine_async(&self, graph: &str, bootstrap: AsyncBootstrap, cleanup: Cleanup) {
        let previous_bootstrap = self
            .bootstraps
            .lock()
            .unwrap()
            .insert(graph.into(), bootstrap);
        let previous_cleanup = self.cleanups.lock().unwrap().insert(graph.into(), cleanup);
        drop(previous_bootstrap);
        drop(previous_cleanup);
        let callbacks = self.bootstraps.clone();
        self.handlers.set_default_bootstrap_async(Arc::new(
            move |registry, request, node, graph, generation| {
                let callback = callbacks.lock().unwrap().get(&graph).cloned();
                Box::pin(async move {
                    let callback=callback.ok_or_else(|| Error::Runtime("unknown graph".into()))?;
                    callback(registry, request, node, graph, generation).await
                })
            },
        ));
    }
    pub async fn flush_async(&self, request: &RequestKey) {
        self.outbound.wait(Some(request)).await;
    }
    pub async fn flush_retirement_async(&self, request: &RequestKey) {
        self.outbound.wait_retirement(request).await;
    }
    pub fn flush(&self, request: &RequestKey) {
        crate::support::task::block_on(self.flush_async(request));
    }
    pub fn register_work_destinations(
        &self,
        request: &RequestKey,
        opened: &[String],
    ) -> Result<()> {
        type WorkDestination = (String, String, Value, Value);
        let mut discovered = vec![];
        let mut previous: Option<(String, String)> = None;
        for work in opened {
            // Routing requires a four-field identity. Retain full Value
            // validation of its tail, including the existing depth limit.
            let Ok((node, address, _, _)) = serde_json::from_str::<WorkDestination>(work) else {
                continue;
            };
            if node.is_empty() {
                continue;
            }
            if previous.as_ref().is_some_and(|(n, a)| n == &node && a == &address) {
                continue;
            }
            let endpoint: Endpoint = serde_json::from_str(&address).map_err(|error| {
                Error::Protocol(format!("invalid announced work destination: {error}"))
            })?;
            crate::nonempty(&endpoint.instance_id, "announced instance_id")?;
            crate::nonempty(&endpoint.boot_id, "announced boot_id")?;
            discovered.push((node.to_owned(), endpoint));
            previous = Some((node.to_owned(), address.to_owned()));
        }
        let mut requests = self.work_peers[route_shard_index(request)].lock();
        if !discovered.is_empty() {
            let peers = requests.entry(request.clone()).or_default();
            for (node, endpoint) in discovered {
                peers.insert((node, endpoint.process_key()), endpoint);
            }
        }
        Ok(())
    }
    pub fn peers(&self, request: &RequestKey) -> Vec<Endpoint> {
        let shard = route_shard_index(request);
        let mut peers: Vec<Endpoint> = self.work_peers[shard]
            .lock()
            .get(request)
            .map(|peers| peers.values().cloned().collect())
            .unwrap_or_default();
        let mut route_peers = HashMap::new();
        let routes = self.routes[shard].lock();
        for flight in routes.get(request).into_iter().flat_map(HashMap::values) {
            if let Some(Ok((endpoint, _))) = &*flight.value.lock().unwrap() {
                route_peers.insert(endpoint.process_key(), endpoint.clone());
            }
        }
        peers.extend(route_peers.into_values());
        peers
    }
    pub fn work_destinations(&self, request: &RequestKey) -> Vec<(String, Endpoint)> {
        let shard = route_shard_index(request);
        let mut destinations = self.work_peers[shard]
            .lock()
            .get(request)
            .cloned()
            .unwrap_or_default();
        for ((node, _), flight) in self.routes[shard]
            .lock()
            .get(request)
            .into_iter()
            .flatten()
        {
            if let Some(Ok((endpoint, _))) = &*flight.value.lock().unwrap() {
                destinations.insert((node.clone(), endpoint.process_key()), endpoint.clone());
            }
        }
        destinations
            .into_iter()
            .map(|((node, _), endpoint)| (node, endpoint))
            .collect()
    }
    pub fn receive(&self, path: &str, wire: &Value) -> Result<Value> {
        crate::support::task::block_on(self.receive_async(path, wire, true))
    }
    pub fn receive_direct(&self, path: &str, wire: &Value) -> Result<Value> {
        crate::support::task::block_on(self.receive_async(path, wire, false))
    }
    pub async fn receive_async(
        &self,
        path: &str,
        wire: &Value,
        route_reply: bool,
    ) -> Result<Value> {
        self.receive_observed_async(path,wire,route_reply,None).await
    }
    pub(crate) async fn receive_observed_async(
        &self,path:&str,wire:&Value,route_reply:bool,ingress:Option<[f64;3]>,
    )->Result<Value> {
        self.receive_wire_async(path,std::borrow::Cow::Borrowed(wire),route_reply,ingress).await
    }
    pub(crate) fn has_sdk_boundary(&self) -> bool {
        self.has_sdk_boundary.load(std::sync::atomic::Ordering::Acquire)
    }
    fn sdk_boundary_snapshot(&self) -> Option<Arc<dyn SdkBoundary>> {
        if !self.has_sdk_boundary() {
            return None;
        }
        self.sdk_boundary.lock().unwrap().0.clone()
    }
    pub(crate) async fn receive_decoded_observed_async(
        &self,
        decoded: super::codec::DecodedEnvelope,
        route_reply: bool,
        ingress: Option<[f64; 3]>,
    ) -> Result<Value> {
        self.receive_decoded_inner_async(decoded, route_reply, ingress, None)
            .await
    }
    pub(crate) async fn receive_owned_observed_async(
        &self,path:&str,wire:Value,route_reply:bool,ingress:Option<[f64;3]>,
    )->Result<Value> {
        self.receive_wire_async(path,std::borrow::Cow::Owned(wire),route_reply,ingress).await
    }
    async fn receive_wire_async(
        &self,path:&str,wire:std::borrow::Cow<'_,Value>,route_reply:bool,ingress:Option<[f64;3]>,
    )->Result<Value> {
        if path == "/_control_flow_cleanup_" {
            if wire["target_boot_id"] != self.local_endpoint.boot_id {
                return Err(Error::Protocol("cleanup boot mismatch".into()));
            }
            let request: RequestKey = serde_json::from_value(wire["request"].clone())
                .map_err(|e| Error::Protocol(e.to_string()))?;
            let graph = wire["graph_id"]
                .as_str()
                .ok_or_else(|| Error::Protocol("cleanup missing graph".into()))?;
            if let Ok(binding) = self.binding(&request) {
                if binding.graph.as_ref() != graph {
                    return Err(Error::Protocol("cleanup graph mismatch".into()));
                }
            }
            let callback = self
                .cleanups
                .lock()
                .unwrap()
                .get(graph)
                .cloned()
                .ok_or_else(|| Error::Runtime("unknown cleanup graph".into()))?;
            callback(request.clone()).await?;
            self.handlers.acknowledge_cleanup(&request, graph);
            self.cleanup_request(&request)?;
            return Ok(json!({}));
        }
        let expected = [
            MessageFamily::Data,
            MessageFamily::Settlement,
            MessageFamily::Lease,
            MessageFamily::Result,
            MessageFamily::Work,
        ]
        .into_iter()
        .find(|family| family_route(*family) == path)
        .ok_or_else(|| Error::Protocol("unknown control-flow route".into()))?;
        let boundary = self.sdk_boundary_snapshot();
        let decoded_wire = boundary.as_ref().map(|boundary| boundary.decode(&wire)).transpose()?;
        let wire = decoded_wire.map(std::borrow::Cow::Owned).unwrap_or(wire);
        let decoded = match wire {
            std::borrow::Cow::Borrowed(wire) => self.codec.decode(wire,&self.local_endpoint.boot_id,Some(expected)),
            std::borrow::Cow::Owned(wire) => self.codec.decode_owned(wire,&self.local_endpoint.boot_id,Some(expected)),
        }?;
        self.receive_decoded_inner_async(decoded, route_reply, ingress, boundary)
            .await
    }
    async fn receive_decoded_inner_async(
        &self,
        decoded: super::codec::DecodedEnvelope,
        route_reply: bool,
        ingress: Option<[f64; 3]>,
        boundary: Option<Arc<dyn SdkBoundary>>,
    ) -> Result<Value> {
        let expected = decoded.family;
        let diagnostic=if matches!(expected,MessageFamily::Data|MessageFamily::Result) {
            let kind=if expected==MessageFamily::Data {"data_ingress"}else{"result_ingress"};
            crate::observability::first_output::FirstOutput::once(kind,decoded.message.request())
        }else{Default::default()};
        diagnostic.mark("decoded");
        if diagnostic.first() {
            if let Some([admitted,dequeued,raw_decoded])=ingress {
                crate::observability::first_output::record_timestamps("rpc_ingress",decoded.message.request(),&[
                    ("router_admitted",admitted),("worker_dequeued",dequeued),("raw_decoded",raw_decoded),
                    ("envelope_decoded",crate::observability::monotonic_now())]);
            }
        }
        let origin = decoded
            .origin
            .ok_or_else(|| Error::Protocol("execution transport requires a result owner".into()))?;
        let boundary = match boundary {
            Some(boundary) => Some(boundary),
            None => self.sdk_boundary_snapshot(),
        };
        if let Some(boundary) = &boundary {
            if self
                .result_owner(decoded.message.request())
                .is_ok_and(|retained| retained != origin)
            {
                return Err(Error::Protocol(
                    "request result_owner changed: identity conflict".into(),
                ));
            }
            if let Ok(binding) = self.binding(decoded.message.request()) {
                if binding.graph.as_ref() != decoded.graph_id || *binding.origin != origin {
                    return Err(Error::Protocol(
                        "request graph conflict or result_owner changed".into(),
                    ));
                }
            }
            if expected == MessageFamily::Data {
                boundary.validate_pending(&super::pending::ReaderDelivery {
                    event: decoded.message.clone(),
                    graph: decoded.graph_id.clone(),
                    node: decoded.target_node.clone(),
                    origin: origin.clone(),
                    work: decoded.work_id.clone(),
                })?;
            }
        }
        self.bind_request_graph_call_ref(decoded.message.request(), &decoded.graph_id, &origin, decoded.graph_call.as_deref())?;
        let request = decoded.message.request().clone();
        let message_id = decoded.message.message_id().to_owned();
        let fence_readers = matches!(&decoded.message,Event::ResultEnvelope(result) if result.terminal_status.is_some())
            || matches!(&decoded.message,Event::WorkBatch(work) if work.terminal_status.is_some());
        let data_delivery_event = (expected == MessageFamily::Data && boundary.is_some()).then(|| decoded.message.clone());
        diagnostic.mark("binding_prepared");
        let operation = async {
            self.dispatch_owned_to_async(
                decoded.message,
                &decoded.target_node,
                &decoded.graph_id,
                decoded.work_id.as_deref(),
                Some(&origin),
                None,
            )
            .await
        };
        let outcome = if expected == MessageFamily::Data {
            if let Some(boundary) = &boundary {
                let delivery = super::pending::ReaderDelivery {
                    event: data_delivery_event.expect("DATA delivery event"),
                    graph: decoded.graph_id.clone(),
                    node: decoded.target_node.clone(),
                    origin: origin.clone(),
                    work: decoded.work_id.clone(),
                };
                boundary
                    .dispatch_read_async(delivery, Box::pin(operation))
                    .await
            } else {
                operation.await
            }
        } else {
            operation.await
        };
        diagnostic.mark("dispatch_completed");
        match outcome {
            Ok(()) => {
                if let Some(boundary) = boundary {
                    if fence_readers {
                        self.fence_readers_async(boundary.as_ref(), &request)
                            .await?;
                    }
                }
                Ok(json!({}))
            }
            Err(Error::ResourceBusy(reason)) if route_reply => Ok(
                json!({"success":false,"error_code":"resource_busy","error":reason,"request":&request,"message_id":message_id.as_str(),"receiver_boot_id":self.local_endpoint.boot_id}),
            ),
            Err(Error::DeliveryRejected(reason)) if route_reply => Ok(
                json!({"success":false,"error_code":"delivery_rejected","error":reason,"request":&request,"message_id":message_id.as_str(),"receiver_boot_id":self.local_endpoint.boot_id}),
            ),
            Err(Error::Runtime(reason))
                if route_reply && reason.contains("late business message") =>
            {
                Ok(json!({"success":false,"error_code":"delivery_rejected","error":reason,"request":&request,"message_id":message_id.as_str(),"receiver_boot_id":self.local_endpoint.boot_id}))
            }
            Err(error) => Err(error),
        }
    }
    async fn dispatch_owned_to_async(
        &self,
        event: Event,
        node: &str,
        graph: &str,
        work: Option<&str>,
        origin: Option<&Endpoint>,
        retirement_observer: Option<super::registry::RetirementObserver>,
    ) -> Result<()> {
        let is_data = matches!(&event, Event::DataEvent(_) | Event::DataEventBatch(_));
        let request = event.request().clone();
        let outcome = match self
            .handlers
            .dispatch_owned_validated_async(event, node, graph, work, retirement_observer)
            .await
        {
            Err(Error::Settled)
                if is_data && self.handlers.retries_aborted(&request) =>
            {
                // The admitted input Future has physically completed. A native
                // materializer can observe the same cancellation as an SDK
                // materializer; neither needs a Python boundary to settle its
                // discarded Work. The settlement below still must be ACKed.
                DispatchResult::DiscardedWork
            }
            result => result?,
        };
        if outcome == DispatchResult::DiscardedWork && work.is_some() {
            let retained;
            let origin = match origin {
                Some(origin) => origin,
                None => {
                    retained = self.result_owner(&request)?;
                    &retained
                }
            };
            self.settle_discarded_request_async(&request, graph, work, origin)
                .await?;
        }
        Ok(())
    }
    async fn dispatch_to_async(
        &self,
        event: &Event,
        node: &str,
        graph: &str,
        work: Option<&str>,
        origin: Option<&Endpoint>,
        retirement_observer: Option<super::registry::RetirementObserver>,
    ) -> Result<()> {
        let outcome = match self
            .handlers
            .dispatch_observed_async(event, node, graph, work, None, 0, retirement_observer)
            .await
        {
            Err(Error::Settled)
                if matches!(event, Event::DataEvent(_) | Event::DataEventBatch(_))
                    && self.handlers.retries_aborted(event.request()) =>
            {
                // The admitted input Future has physically completed. A native
                // materializer can observe the same cancellation as an SDK
                // materializer; neither needs a Python boundary to settle its
                // discarded Work. The settlement below still must be ACKed.
                DispatchResult::DiscardedWork
            }
            result => result?,
        };
        if outcome == DispatchResult::DiscardedWork && work.is_some() {
            let retained;
            let origin = match origin {
                Some(origin) => origin,
                None => {
                    retained = self.result_owner(event.request())?;
                    &retained
                }
            };
            self.settle_discarded_async(event, graph, work, origin)
                .await?;
        }
        Ok(())
    }
    async fn settle_discarded_async(
        &self,
        event: &Event,
        graph: &str,
        work: Option<&str>,
        origin: &Endpoint,
    ) -> Result<()> {
        self.settle_discarded_request_async(event.request(), graph, work, origin).await
    }
    async fn settle_discarded_request_async(
        &self,
        request: &RequestKey,
        graph: &str,
        work: Option<&str>,
        origin: &Endpoint,
    ) -> Result<()> {
        let Some(work) = work else { return Ok(()) };
        let batch = Event::WorkBatch(WorkBatch {
            request: request.clone(),
            message_id: format!("discarded-work:{:x}", Sha256::digest(work.as_bytes())),
            opened: vec![],
            closed: vec![work.into()],
            terminal_status: None,
            reason: String::new(),
        });
        let boundary = self.sdk_boundary_snapshot();
        if let Some(boundary) = boundary {
            boundary.settle_work_async(&batch, origin, graph).await
        } else {
            Box::pin(self.send_async(&batch, "__work_owner__", origin, None)).await
        }
    }
    fn fence_readers_async<'a>(
        &'a self,
        boundary: &'a dyn SdkBoundary,
        request: &'a RequestKey,
    ) -> TransportFuture<'a, ()> {
        Box::pin(async move {
            boundary
                .fence_readers_async(
                    request,
                    Box::new(|delivery| {
                        Box::pin(async move {
                            self.settle_discarded_async(
                                &delivery.event,
                                &delivery.graph,
                                delivery.work.as_deref(),
                                &delivery.origin,
                            )
                            .await
                        })
                    }),
                )
                .await
        })
    }
    pub fn wake_capacity_waiters(&self) {
        {
            let mut epoch = self.retry_epoch.lock().unwrap();
            *epoch += 1;
            self.retry_epoch_atomic
                .store(*epoch, std::sync::atomic::Ordering::Release);
        }
        self.retry_ready.notify_all();
        let waiters = std::mem::take(&mut *self.capacity_futures.lock().unwrap());
        for waiter in waiters.into_values() {
            waiter.resolve(());
        }
    }

    pub(crate) async fn deliver_local_registered_async(
        &self,
        event: Event,
        node: &str,
        context: &Arc<crate::execution::GraphCallContext>,
    ) -> Result<()> {self.deliver_local_bound_async(event,node,context,false).await}
    pub(crate) async fn deliver_local_native_async(&self,event:Event,node:&str,context:&Arc<crate::execution::GraphCallContext>)->Result<()> {
        crate::protocol::native_wire::event(&event)?;self.deliver_local_bound_async(event,node,context,true).await
    }
    async fn deliver_local_bound_async(&self,event:Event,node:&str,context:&Arc<crate::execution::GraphCallContext>,native:bool)->Result<()> {
        let binding = self.binding(event.request())?;
        let identity = Arc::as_ptr(context) as u64;
        let cancellation = context.cancellation_token();
        if !matches!(&event, Event::DataEvent(_) | Event::DataEventBatch(_)) {
            self.handlers
                .dispatch_scoped_async(
                    &event,
                    node,
                    &binding.graph,
                    None,
                    None,
                    identity,
                )
                .await?;
            return Ok(());
        }
        let mut event = event;
        if let Some(dp) = self
            .local_endpoint
            .dp_idx
            .as_ref()
            .and_then(|value| value.as_i64())
            .filter(|value| *value >= 0)
            .or_else(|| {
                self.discovery
                    .as_ref()
                    .filter(|registry| registry.config().dp_size == 1)
                    .map(|_| 0)
            })
        {
            let key = crate::protocol::events::ROUTED_DP_INDEX;
            match &mut event {
                Event::DataEvent(data) => {
                    data.framework_meta
                        .entry(key)
                        .or_insert_with(|| Value::Number(dp.into()));
                }
                Event::DataEventBatch(batch) => {
                    for data in &mut batch.events {
                        data.framework_meta
                            .entry(key)
                            .or_insert_with(|| Value::Number(dp.into()));
                    }
                }
                _ => {}
            }
        }
        let attempts = {
            let mut attempts = self.local_attempts.lock().unwrap();
            if attempts.is_none() {
                *attempts = Some(Arc::new(super::local_attempt::LocalAttempts::new(
                    std::thread::available_parallelism()
                        .map_or(4, |count| count.get().clamp(4, 32)),
                )?));
            }
            attempts.as_ref().unwrap().clone()
        };
        let boundary = if native {None}else{self.sdk_boundary_snapshot()};
        let policy = boundary
            .as_ref()
            .map(|boundary| boundary.policy(node))
            .transpose()?
            .unwrap_or_else(|| self.delivery_policy(node));
        let key = format!(
            "registered-local:{}:{}:{}:{}:{}",
            event.request().session_id(),
            event.request().gc_id(),
            event.delivery_key(),
            node,
            binding.graph
        );
        let downstream_wait = context.downstream_wait_counter();
        let mut _busy_wait_guard: Option<crate::roles::service::DownstreamWaitGuard> = None;
        loop {
            let request = event.request().clone();
            let physical = event.clone();
            let target = node.to_owned();
            let handlers = self.handlers.clone();
            let local = self.local_endpoint.clone();
            let binding = binding.clone();
            let physical_boundary = boundary.clone();
            let scope = boundary
                .as_ref()
                .and_then(|boundary| boundary.reader_scope());
            let timeout = self.timeout;
            let context = context.clone();
            let guard = self.outbound.owner(&request);
            let operation: TransportFuture<'static, ()> = Box::pin(async move {
                let observer = guard.retirement_observer();
                let _guard = guard;
                let _context = context;
                if physical_boundary.is_none() {
                    let is_data = matches!(&physical, Event::DataEvent(_) | Event::DataEventBatch(_));
                    match handlers
                        .dispatch_owned_scoped_validated_async(
                            physical,
                            &target,
                            &binding.graph,
                            None,
                            None,
                            identity,
                            Some(observer),
                        )
                        .await
                    {
                        Err(Error::Settled) if is_data && handlers.retries_aborted(&request) => Ok(()),
                        Ok(_) => Ok(()),
                        Err(error) => Err(error),
                    }
                } else {
                    dispatch_owned_scoped_async(
                        &handlers,
                        &physical,
                        &target,
                        &binding.graph,
                        None,
                        &local,
                        &binding.origin,
                        timeout,
                        physical_boundary,
                        identity,
                        Some(observer),
                        true,
                    )
                    .await
                }
            });
            let operation = match scope {
                Some(scope) => scope.scope_future(operation),
                None => operation,
            };
            let result = if boundary.is_none()
                && (native || self.handlers.has_nonblocking_admission())
                && self.handlers.has_async_data_handler(event.request(), node)
            {
                attempts
                    .run_async_eager(key.clone(), policy.timeout, operation)
                    .await
            } else {
                attempts
                    .run_async(key.clone(), policy.timeout, operation)
                    .await
            };
            match result {
                Err(Error::ResourceBusy(_) | Error::RpcBusy(_)) => {
                    if _busy_wait_guard.is_none() {
                        _busy_wait_guard = downstream_wait.clone().map(crate::roles::service::DownstreamWaitGuard::enter);
                    }
                    if self.handlers.retries_aborted(event.request()) || cancellation.is_cancelled() {
                        return Err(Error::Settled);
                    }
                    if let Some(boundary) = &boundary {
                        boundary.wait_capacity_async(event.request(), boundary.capacity_delay()?).await?;
                    } else {
                        self.handlers.wait_capacity_async(Some(event.request()), self.capacity_poll_interval(), &cancellation).await?;
                    }
                }
                Err(error @ Error::RpcTimeout(_)) => {
                    if let Some(boundary) = &boundary {
                        boundary.retain_read(&event);
                    }
                    return Err(error);
                }
                result => {
                    if result.is_ok() {
                        if let Some(boundary) = &boundary {
                            boundary.completed_read(&event);
                        }
                    }
                    return result;
                }
            }
        }
    }
    pub fn deliver_local(
        &self,
        event: Event,
        node: &str,
        context: &Arc<crate::execution::GraphCallContext>,
    ) -> Result<()> {
        if !matches!(&event, Event::DataEvent(_) | Event::DataEventBatch(_)) {
            return context.receive(event, node);
        }
        let attempts = {
            let mut attempts = self.local_attempts.lock().unwrap();
            if attempts.is_none() {
                *attempts = Some(Arc::new(super::local_attempt::LocalAttempts::new(
                    std::thread::available_parallelism()
                        .map_or(4, |count| count.get().clamp(4, 32)),
                )?));
            }
            attempts.as_ref().unwrap().clone()
        };
        let policy = self.delivery_policy(node);
        let key = json!(["owned-local", event.request(), event.delivery_key(), node]).to_string();
            let request = event.request().clone();
            let physical = event.clone();
            let target = node.to_owned();
            let context = context.clone();
            let guard = self.outbound.owner(&request);
            return attempts.run(key.clone(), policy.timeout, move || {
                let _guard = guard;
                context.receive(physical, &target)
            });
    }

    pub fn send(
        &self,
        event: &Event,
        node: &str,
        endpoint: &Endpoint,
        work: Option<&str>,
    ) -> Result<()> {
        crate::support::task::block_on(self.send_async(event, node, endpoint, work))
    }
    pub async fn send_async(
        &self,
        event: &Event,
        node: &str,
        endpoint: &Endpoint,
        work: Option<&str>,
    ) -> Result<()> {self.send_bound_async(event,node,endpoint,work,false,true,None).await}
    pub async fn send_native_async(&self,event:&Event,node:&str,endpoint:&Endpoint,work:Option<&str>)->Result<()> {
        crate::protocol::native_wire::event(event)?; self.send_bound_async(event,node,endpoint,work,true,false,None).await
    }
    /// Engine-constructed canonical events have already computed canonical IDs
    /// and paths; skip redundant outbound Blake2b re-hashing while retaining
    /// wire-capability checks and full receiver-side validation.
    pub(crate) async fn send_engine_async(
        &self,
        event: &Event,
        node: &str,
        endpoint: &Endpoint,
        work: Option<&str>,
        native: bool,
    ) -> Result<()> {
        self.send_engine_with_wait_async(event, node, endpoint, work, native, None)
            .await
    }
    pub(crate) async fn send_engine_with_wait_async(
        &self,
        event: &Event,
        node: &str,
        endpoint: &Endpoint,
        work: Option<&str>,
        native: bool,
        downstream_wait: Option<Arc<std::sync::atomic::AtomicUsize>>,
    ) -> Result<()> {
        if native {
            crate::protocol::native_wire::event(event)?;
        }
        self.send_bound_async(event, node, endpoint, work, native, false, downstream_wait)
            .await
    }
    /// Zero-clone local native delivery for engine-constructed control events
    /// (`ResultEnvelope` / `WorkBatch`) targeted at the same process. Retains
    /// wire-capability validation, outbound inflight ownership, and full
    /// `HandlerRegistry` lifecycle/fence/dispatch invariants without cloning
    /// the owned `Event` or re-hashing its canonical ID.
    pub(crate) async fn send_local_control_owned_async(
        &self,
        event: Event,
        node: &str,
    ) -> Result<()> {
        crate::protocol::native_wire::event(&event)?;
        let binding = self.binding(event.request())?;
        let guard = self.outbound.owner(event.request());
        let observer = guard.retirement_observer();
        self.handlers
            .dispatch_owned_scoped_validated_async(
                event,
                node,
                &binding.graph,
                None,
                None,
                0,
                Some(observer),
            )
            .await?;
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    async fn send_bound_async(
        &self,
        event: &Event,
        node: &str,
        endpoint: &Endpoint,
        work: Option<&str>,
        native: bool,
        validate_message: bool,
        downstream_wait: Option<Arc<std::sync::atomic::AtomicUsize>>,
    ) -> Result<()> {
        let boundary = if native {None}else{self.sdk_boundary_snapshot()};
        let control_timeout = boundary
            .as_ref()
            .map(|boundary| boundary.control_timeout())
            .transpose()?
            .unwrap_or(self.timeout);
        let data = matches!(event, Event::DataEvent(_) | Event::DataEventBatch(_));
        let diagnostic=if data {crate::observability::first_output::FirstOutput::once("data_send",event.request())}else{Default::default()};
        let policy = boundary
            .as_ref()
            .map(|boundary| boundary.policy(node))
            .transpose()?
            .unwrap_or_else(|| self.delivery_policy(node));
        diagnostic.mark("policy_ready");
        let mut _busy_wait_guard: Option<crate::roles::service::DownstreamWaitGuard> = None;
        loop {
            if data
                && (boundary
                    .as_ref()
                    .is_some_and(|boundary| boundary.cancelled(event.request()))
)
            {
                return Err(Error::Settled);
            }
            let observed = self
                .retry_epoch_atomic
                .load(std::sync::atomic::Ordering::Acquire);
            let timeout = if data { policy.timeout } else { control_timeout };
            let delay = match self
                .send_once_async(event, node, endpoint, work, timeout, &diagnostic, native, validate_message)
                .await
            {
                Err(error @ (Error::RpcTimeout(_) | Error::RpcConnection(_))) if data => {
                    if let Some(boundary) = &boundary {
                        boundary.retain_read(event);
                    }
                    return Err(error);
                }
                Ok(()) => {
                    if data || matches!(event, Event::ResultEnvelope(_)) {
                        self.data_frames_sent.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    return Ok(());
                }
                Err(Error::ResourceBusy(_) | Error::RpcBusy(_)) => {
                    diagnostic.mark("capacity_busy");
                    if data && _busy_wait_guard.is_none() {
                        _busy_wait_guard = downstream_wait.clone().map(crate::roles::service::DownstreamWaitGuard::enter);
                    }
                    boundary
                        .as_ref()
                        .map_or(Ok(self.capacity_poll_interval()), |boundary| {
                            boundary.capacity_delay()
                        })?
                }
                Err(error) => return Err(error),
            };
            if data
                && (self.handlers.retries_aborted(event.request())
                    || boundary
                        .as_ref()
                        .is_some_and(|boundary| boundary.cancelled(event.request())))
            {
                return Err(Error::Settled);
            }
            diagnostic.mark("capacity_wait_started");
            if let Some(boundary) = &boundary {
                boundary.wait_capacity_async(event.request(), delay).await?;
            } else {
                self.wait_capacity_epoch_async(delay, Some(observed))
                    .await?;
            }
            diagnostic.mark("capacity_wait_completed");
        }
    }
    #[allow(clippy::too_many_arguments)]
    async fn send_once_async(
        &self,
        event: &Event,
        node: &str,
        endpoint: &Endpoint,
        work: Option<&str>,
        timeout: Duration,
        diagnostic:&crate::observability::first_output::FirstOutput,
        native:bool,
        validate_message: bool,
    ) -> Result<()> {
        diagnostic.mark("send_attempt_started");
        let binding = self.binding(event.request())?;
        let remote = !endpoint.same_process(&self.local_endpoint);
        let boundary = if native {None}else{self.sdk_boundary_snapshot()};
        let sdk_outbound =
            if remote || work.is_some() {
                boundary
                    .as_ref()
                    .map(|boundary| {
                        boundary.prepare(
                            event,
                            remote,
                        )
                    })
                    .transpose()?
            } else {
                None
            };
        let event = sdk_outbound.as_ref().unwrap_or(event);
        let adapter = if native
            || !self
                .has_payload_adapters
                .load(std::sync::atomic::Ordering::Acquire)
        {
            None
        } else {
            self.payload_adapters
                .lock()
                .unwrap()
                .get(binding.graph.as_ref())
                .cloned()
        };
        let outbound =
            if remote || work.is_some() {
                adapter
                    .map(|adapter| {
                        adapter.outbound(
                            event,
                            remote,
                        )
                    })
                    .transpose()
                    .map_err(|error| {
                        Error::DeliveryRejected(format!("payload serialization failed: {error}"))
                    })?
            } else {
                None
            };
        let event = outbound.as_ref().unwrap_or(event);
        let dp_override: Option<Option<i64>> = if matches!(event, Event::DataEvent(_) | Event::DataEventBatch(_)) {
            if let Some(index) = &endpoint.dp_idx {
                let Some(dp) = index.as_i64().filter(|value| *value >= 0) else {
                    return Err(Error::Protocol(
                        "selected DP index must be a nonnegative integer".into(),
                    ));
                };
                Some(Some(dp))
            } else {
                Some(None)
            }
        } else {
            None
        };
        // On remote native sends (`boundary.is_none()`), inject `dp_override`
        // directly during wire serialization without deep-cloning DataEvent/DataEventBatch!
        let needs_materialized_routed = !remote || boundary.is_some();
        let routed = if needs_materialized_routed {
            match event {
            Event::DataEvent(data) if endpoint.dp_idx.is_some()
                || data.framework_meta.contains_key(crate::protocol::events::ROUTED_DP_INDEX) => {
                let mut data = data.clone();
                let key = crate::protocol::events::ROUTED_DP_INDEX;
                if let Some(Some(dp)) = dp_override {
                    data.framework_meta.insert(key.into(), Value::Number(dp.into()));
                } else {
                    data.framework_meta.remove(key);
                }
                Some(Event::DataEvent(data))
            }
            Event::DataEventBatch(batch)
                if endpoint.dp_idx.is_some()
                    || batch
                        .events
                        .iter()
                        .any(|d| d.framework_meta.contains_key(crate::protocol::events::ROUTED_DP_INDEX)) =>
            {
                let mut batch = batch.clone();
                let key = crate::protocol::events::ROUTED_DP_INDEX;
                let dp_val = dp_override.flatten().map(|dp| Value::Number(dp.into()));
                for data in &mut batch.events {
                    if let Some(val) = &dp_val {
                        data.framework_meta.insert(key.into(), val.clone());
                    } else {
                        data.framework_meta.remove(key);
                    }
                }
                Some(Event::DataEventBatch(batch))
            }
            _ => None,
            }
        } else {
            None
        };
        let event = routed.as_ref().unwrap_or(event);
        if !remote {
            let guard = self.outbound.owner(event.request());
            if !matches!(event, Event::DataEvent(_) | Event::DataEventBatch(_)) {
                self.dispatch_to_async(
                    event,
                    node,
                    &binding.graph,
                    work,
                    None,
                    Some(guard.retirement_observer()),
                )
                .await?;
                if let Some(boundary) = &boundary {
                    if matches!(event,Event::ResultEnvelope(result) if result.terminal_status.is_some())
                        || matches!(event,Event::WorkBatch(work) if work.terminal_status.is_some())
                    {
                        self.fence_readers_async(boundary.as_ref(), event.request())
                            .await?;
                    }
                }
                return Ok(());
            }
            let attempts = {
                let mut attempts = self.local_attempts.lock().unwrap();
                if attempts.is_none() {
                    *attempts = Some(Arc::new(super::local_attempt::LocalAttempts::new(
                        std::thread::available_parallelism()
                            .map_or(4, |count| count.get().clamp(4, 32)),
                    )?));
                }
                attempts.as_ref().unwrap().clone()
            };
            let key = format!(
                "local:{}:{}:{}:{}:{}:{}",
                event.request().session_id(),
                event.request().gc_id(),
                event.delivery_key(),
                node,
                binding.graph,
                work.unwrap_or("")
            );
            let can_eager = boundary.is_none()
                && (native || self.handlers.has_nonblocking_admission())
                && self.handlers.has_async_data_handler(event.request(), node);
            let event = event.clone();
            let node = node.to_owned();
            let work = work.map(str::to_owned);
            let handlers = self.handlers.clone();
            let local = self.local_endpoint.clone();
            let control_timeout = self.timeout;
            let scope = boundary
                .as_ref()
                .and_then(|boundary| boundary.reader_scope());
            let completed = boundary.clone();
            let original = completed.is_some().then(|| event.clone());
            let operation: TransportFuture<'static, ()> = Box::pin(async move {
                let observer = guard.retirement_observer();
                let _guard = guard;
                dispatch_owned_scoped_async(
                    &handlers,
                    &event,
                    &node,
                    &binding.graph,
                    work.as_deref(),
                    &local,
                    &binding.origin,
                    control_timeout,
                    boundary,
                    0,
                    Some(observer),
                    !validate_message,
                )
                .await
            });
            let operation = match scope {
                Some(scope) => scope.scope_future(operation),
                None => operation,
            };
            let result = if can_eager {
                attempts.run_async_eager(key, timeout, operation).await
            } else {
                attempts.run_async(key, timeout, operation).await
            };
            if result.is_ok() {
                if let (Some(boundary), Some(original)) = (completed, original) {
                    boundary.completed_read(&original);
                }
            }
            return result;
        }
        let _guard = self.outbound.scoped(event.request());
        let family = MessageFamily::for_event(event);
        let (address, encoding) =
            if !endpoint.ipc_path.is_empty() && endpoint.ip == self.local_endpoint.ip {
                (
                    if endpoint.ipc_path.starts_with("ipc://") {
                        endpoint.ipc_path.clone()
                    } else {
                        format!("ipc://{}", endpoint.ipc_path)
                    },
                    Encoding::MessagePack,
                )
            } else {
                (
                    format!("tcp://{}:{}", endpoint.ip, endpoint.port),
                    Encoding::Json,
                )
            };
        let mut response = match boundary {
            Some(boundary) => {
                let wire = self.codec.encode_graph_call(
                    event,
                    family,
                    &binding.graph,
                    node,
                    &self.local_endpoint.boot_id,
                    &endpoint.boot_id,
                    Some((*binding.origin).clone()),
                    work.map(str::to_owned),
                    binding.graph_call.as_deref(),
                )?;
                diagnostic.mark("wire_ready");
                let wire = boundary.encode(wire)?;
                boundary
                    .request_async(endpoint, family_route(family), wire, timeout)
                    .await?
            }
            None => {
                let envelope = self.codec.borrow_with_validation(
                    event,
                    family,
                    &binding.graph,
                    node,
                    &self.local_endpoint.boot_id,
                    &endpoint.boot_id,
                    Some(&binding.origin),
                    work,
                    binding.graph_call.as_deref(),
                    validate_message,
                    dp_override,
                )?;
                diagnostic.mark("wire_ready");
                rpc::request_traced_serializable_async(
                    &address,
                    family_route(family),
                    &envelope,
                    timeout,
                    encoding,
                    family == MessageFamily::Data,
                    diagnostic.clone(),
                )
                .await?
            }
        };
        diagnostic.mark("response_resumed");
        if response.get("result").is_some()
            && response
                .as_object()
                .is_some_and(|value| value.keys().all(|key| key == "result" || key == "error"))
        {
            if response
                .get("error")
                .is_some_and(|error| !error.is_null() && error != false)
            {
                return Err(Error::Runtime(response["error"].to_string()));
            }
            response = response["result"].take();
        }
        match response.get("error_code").and_then(Value::as_str) {
            Some("resource_busy") => {
                let req_ok = response.get("request").and_then(Value::as_object).is_some_and(|req| {
                    req.len() == 2
                        && req.get("session_id").and_then(Value::as_str) == Some(event.request().session_id())
                        && req.get("gc_id").and_then(Value::as_str) == Some(event.request().gc_id())
                });
                if response["receiver_boot_id"] != endpoint.boot_id
                    || response["message_id"] != event.message_id()
                    || !req_ok
                {
                    return Err(Error::Protocol("resource retry identity mismatch".into()));
                }
                return Err(Error::ResourceBusy(
                    response["error"].as_str().unwrap_or("role busy").into(),
                ));
            }
            Some("delivery_rejected") => {
                let req_ok = response.get("request").and_then(Value::as_object).is_some_and(|req| {
                    req.len() == 2
                        && req.get("session_id").and_then(Value::as_str) == Some(event.request().session_id())
                        && req.get("gc_id").and_then(Value::as_str) == Some(event.request().gc_id())
                });
                if response["receiver_boot_id"] != endpoint.boot_id
                    || response["message_id"] != event.message_id()
                    || !req_ok
                {
                    return Err(Error::Protocol(
                        "delivery rejection identity mismatch".into(),
                    ));
                }
                return Err(Error::DeliveryRejected(
                    response["error"]
                        .as_str()
                        .unwrap_or("delivery rejected")
                        .into(),
                ));
            }
            _ => {}
        }
        let ok = match &mut response {
            Value::Object(object) => {
                object.remove("__queue_ms__");
                object.is_empty()
                    || (object.len() == 1 && object.get("success") == Some(&Value::Bool(true)))
            }
            _ => false,
        };
        if !ok {
            return Err(Error::Runtime(format!(
                "malformed delivery response: {response}"
            )));
        }
        Ok(())
    }
    pub fn cleanup_peer(&self, request: &RequestKey, endpoint: &Endpoint) -> Result<()> {
        crate::support::task::block_on(self.cleanup_peer_async(request, endpoint))
    }
    pub async fn cleanup_peer_async(&self, request: &RequestKey, endpoint: &Endpoint) -> Result<()> {
        let binding = self.binding(request)?;
        let wire =
            json!({"request":request,"graph_id":binding.graph,"target_boot_id":endpoint.boot_id});
        let (address, encoding) =
            if !endpoint.ipc_path.is_empty() && endpoint.ip == self.local_endpoint.ip {
                (
                    if endpoint.ipc_path.starts_with("ipc://") {
                        endpoint.ipc_path.clone()
                    } else {
                        format!("ipc://{}", endpoint.ipc_path)
                    },
                    Encoding::MessagePack,
                )
            } else {
                (format!("tcp://{}:{}", endpoint.ip, endpoint.port), Encoding::Json)
            };
        let boundary = self.sdk_boundary_snapshot();
        let response = if let Some(boundary) = boundary {
            boundary.request_async(endpoint, "/_control_flow_cleanup_", wire, self.timeout).await?
        } else {
            rpc::request_async(&address, "/_control_flow_cleanup_", wire, self.timeout, encoding).await?
        };
        if response != json!({}) {
            return Err(Error::Runtime(format!("remote cleanup failed: {response}")));
        }
        Ok(())
    }
    pub fn cleanup_request(&self, request: &RequestKey) -> Result<()> {
        self.handlers.cleanup_request(request)?;
        let now = Instant::now();
        let shard = route_shard_index(request);
        self.owners[shard].write().set_retired(request, Some(now));
        self.bindings[shard].write().set_retired(request, Some(now));
        self.routes[shard].lock().remove(request);
        self.work_peers[shard].lock().remove(request);
        Ok(())
    }
}

// The local DATA worker retains this ownership even when its deadline observer
// has returned. Discarded work must settle from that physical worker as well.
#[allow(clippy::too_many_arguments)]
async fn dispatch_owned_scoped_async(
    handlers: &HandlerRegistry,
    event: &Event,
    node: &str,
    graph: &str,
    work: Option<&str>,
    local: &Endpoint,
    origin: &Endpoint,
    timeout: Duration,
    boundary: Option<Arc<dyn SdkBoundary>>,
    local_owner: u64,
    retirement_observer: Option<super::registry::RetirementObserver>,
    already_validated: bool,
) -> Result<()> {
    if let Some(boundary) = &boundary {
        boundary.validate_pending(&super::pending::ReaderDelivery {
            event: event.clone(),
            graph: graph.into(),
            node: node.into(),
            origin: origin.clone(),
            work: work.map(str::to_owned),
        })?;

    }
    let operation = async {
        let result = match if already_validated {
            handlers
                .dispatch_observed_validated_async(
                    event,
                    node,
                    graph,
                    work,
                    None,
                    local_owner,
                    retirement_observer,
                )
                .await
        } else {
            handlers
                .dispatch_observed_async(
                    event,
                    node,
                    graph,
                    work,
                    None,
                    local_owner,
                    retirement_observer,
                )
                .await
        } {
            Err(Error::Settled)
                if matches!(event, Event::DataEvent(_) | Event::DataEventBatch(_))
                    && handlers.retries_aborted(event.request()) =>
            {
                // Same physical completion and cancellation contract as the
                // remote receive path. Control failures must still propagate.
                DispatchResult::DiscardedWork
            }
            result => result?,
        };
        if result != DispatchResult::DiscardedWork || work.is_none() {
            return Ok(());
        }
        settle_owned_async(
            handlers,
            event,
            graph,
            work,
            local,
            origin,
            timeout,
            boundary.clone(),
        )
        .await
    };
    if let Some(boundary) = &boundary {
        boundary
            .dispatch_read_async(
                super::pending::ReaderDelivery {
                    event: event.clone(),
                    graph: graph.into(),
                    node: node.into(),
                    origin: origin.clone(),
                    work: work.map(str::to_owned),
                },
                Box::pin(operation),
            )
            .await
    } else {
        operation.await
    }
}
async fn settle_owned_async(
    handlers: &HandlerRegistry,
    event: &Event,
    graph: &str,
    work: Option<&str>,
    local: &Endpoint,
    origin: &Endpoint,
    timeout: Duration,
    boundary: Option<Arc<dyn SdkBoundary>>,
) -> Result<()> {
    let work = work.ok_or_else(|| Error::Runtime("discarded work has no identity".into()))?;
    let batch = Event::WorkBatch(WorkBatch {
        request: event.request().clone(),
        message_id: format!("discarded-work:{:x}", Sha256::digest(work.as_bytes())),
        opened: vec![],
        closed: vec![work.into()],
        terminal_status: None,
        reason: String::new(),
    });
    if let Some(boundary) = &boundary {
        return boundary.settle_work_async(&batch, origin, graph).await;
    }
    if origin.process_key() == local.process_key() {
        handlers
            .dispatch_scoped_async(&batch, "__work_owner__", graph, None, None, 0)
            .await?;
        return Ok(());
    }
    let codec = TransportWireCodec::default();
    let wire = codec.encode(
        &batch,
        MessageFamily::Work,
        graph,
        "__work_owner__",
        &local.boot_id,
        &origin.boot_id,
        Some(origin.clone()),
        None,
    )?;
    let (address, encoding) = if !origin.ipc_path.is_empty() && origin.ip == local.ip {
        (
            if origin.ipc_path.starts_with("ipc://") {
                origin.ipc_path.clone()
            } else {
                format!("ipc://{}", origin.ipc_path)
            },
            Encoding::MessagePack,
        )
    } else {
        (
            format!("tcp://{}:{}", origin.ip, origin.port),
            Encoding::Json,
        )
    };
    let mut response = match boundary {
        Some(boundary) => {
            let wire = boundary.encode(wire)?;
            boundary
                .request_async(origin, family_route(MessageFamily::Work), wire, timeout)
                .await?
        }
        None => {
            rpc::request_async(
                &address,
                family_route(MessageFamily::Work),
                wire,
                timeout,
                encoding,
            )
            .await?
        }
    };
    if response.get("result").is_some()
        && response
            .as_object()
            .is_some_and(|object| object.keys().all(|key| key == "result" || key == "error"))
    {
        if response
            .get("error")
            .is_some_and(|error| !error.is_null() && error != false)
        {
            return Err(Error::Runtime(response["error"].to_string()));
        }
        response = response["result"].take();
    }
    if let Some(object) = response.as_object_mut() {
        object.remove("__queue_ms__");
    }
    if response != json!({}) && response != json!({"success":true}) {
        return Err(Error::Runtime(format!(
            "discarded work settlement rejected: {response}"
        )));
    }
    Ok(())
}

#[cfg(test)]
#[path="cancelled_data_tests.rs"]
mod cancelled_data_tests;

#[cfg(test)]
mod native_capacity_tests {

    use super::*;
    use crate::support::task::Task;
    fn network() -> Arc<NativeTransport> {
        Arc::new(
            NativeTransport::new(
                Endpoint {
                    role: "owner".into(),
                    instance_id: "owner".into(),
                    boot_id: "boot".into(),
                    ip: "127.0.0.1".into(),
                    port: 1.into(),
                    ipc_path: String::new(),
                    dp_idx: None,
                },
                Arc::new(
                    HandlerRegistry::new(Duration::from_secs(60)).unwrap(),
                ),
                Arc::new(|_, _| Err(Error::Runtime("unused resolver".into()))),
                Duration::from_secs(1),
            )
            .unwrap(),
        )
    }
    #[test]
    fn graph_call_binding_is_immutable_and_survives_legacy_control_frames() {
        let network = network();
        let request = RequestKey::new("session", "multi-call").unwrap();
        let origin = network.local_endpoint.clone();
        network.bind_request_graph_call(&request, "graph", origin.clone(), Some("entry.graph_call.a")).unwrap();
        network.bind_request(&request, "graph", origin.clone()).unwrap();
        assert_eq!(network.graph_call(&request).unwrap().as_deref(), Some("entry.graph_call.a"));
        assert!(network.bind_request_graph_call(&request, "graph", origin.clone(), Some("entry.graph_call.b")).is_err());
        assert!(network.bind_request_graph_call(&request, "graph", origin.clone(), Some("")).is_err());
        let legacy = RequestKey::new("session", "legacy").unwrap();
        network.bind_request(&legacy, "graph", origin.clone()).unwrap();
        assert!(network.bind_request_graph_call(&legacy, "graph", origin, Some("entry.graph_call.a")).is_err());
    }
    #[test]
    fn input_routes_pin_retries_and_control_visits_all_selected_dps() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let calls = Arc::new(AtomicUsize::new(0));
        let local = network().local_endpoint.clone();
        let resolver: AsyncInputResolver = {
            let calls = calls.clone();
            let local = local.clone();
            Arc::new(move |_, _, inputs| {
                calls.fetch_add(1, Ordering::SeqCst);
                let mut endpoint = local.clone();
                Box::pin(async move {
                    endpoint.dp_idx = Some(inputs.expect("control must reuse data destinations")["hash_id"].as_i64().unwrap().into());
                    Ok(endpoint)
                })
            })
        };
        let transport = Arc::new(NativeTransport::new_with_inputs(local,
            Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap()), resolver,
            ["encoder".to_owned()].into_iter().collect(), Duration::from_secs(1)).unwrap());
        let data = |id: &str, hash: i64| -> Event {
            serde_json::from_value(serde_json::json!({"message_type":"data_event",
                "request":{"session_id":"s","gc_id":"g"},"event_id":id,"delivery_id":id,
                "activation_id":"source","source_node":"entry","target_node":"encoder",
                "route_id":"r","group_id":"input_0","slot_id":"slot","path":[],
                "payload":{"hash_id":hash},"order_lane_id":"lane","predecessor_delivery_id":null,
                "order_event_id":null,"broadcast_ordinal":0,"lease_id":null,"user_meta":{},"framework_meta":{}})).unwrap()
        };
        crate::support::task::block_on(async {
            let first = transport.resolve_event(&data("a", 0), "encoder").await.unwrap();
            let second = transport.resolve_event(&data("b", 1), "encoder").await.unwrap();
            assert_eq!(first[0].dp_idx, Some(0.into()));
            assert_eq!(second[0].dp_idx, Some(1.into()));
            assert_eq!(transport.resolve_event(&data("a", 0), "encoder").await.unwrap(), first);
            let control = Event::WorkBatch(WorkBatch {
                request: RequestKey::new("s", "g").unwrap(), message_id: "control".into(),
                opened: vec![], closed: vec![], terminal_status: None, reason: String::new(),
            });
            let endpoints = transport.resolve_event(&control, "encoder").await.unwrap();
            assert_eq!(endpoints.len(), 2);
            assert!(endpoints.contains(&first[0]) && endpoints.contains(&second[0]));
            let address = serde_json::to_string(&second[0]).unwrap();
            let work = serde_json::json!(["encoder", address, "instance", "b"]).to_string();
            assert_eq!(NativeTransport::prepared_endpoint(&work).unwrap(), second[0]);
        });
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert!(NativeTransport::prepared_endpoint("[]").is_err());
    }

    #[test]
    fn async_route_captures_caller_context_and_caches_physical_completion() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        thread_local! { static OWNER: std::cell::Cell<u64> = const { std::cell::Cell::new(0) }; }
        let calls = Arc::new(AtomicUsize::new(0));
        let expected = network().local_endpoint.clone();
        let resolver = {
            let calls = calls.clone();
            let expected = expected.clone();
            Arc::new(move |_: RequestKey, _: String| -> TransportFuture<'static, Endpoint> {
                let owner = OWNER.with(|owner| owner.get());
                calls.fetch_add(1, Ordering::SeqCst);
                let expected = expected.clone();
                Box::pin(async move {
                    assert_eq!(owner, 42, "resolver construction lost caller context");
                    Ok(expected)
                })
            })
        };
        let transport = Arc::new(NativeTransport::new_async(expected.clone(),
            Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap()),
            resolver, Duration::from_secs(1)).unwrap());
        let request = RequestKey::new("route", "context").unwrap();
        OWNER.with(|owner| owner.set(42));
        let first = crate::support::task::block_on(transport.resolve_async(&request, "target"));
        OWNER.with(|owner| owner.set(0));
        assert_eq!(first.unwrap(), expected);
        assert_eq!(crate::support::task::block_on(transport.resolve_async(&request, "target")).unwrap(), expected);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn abandoned_route_observer_keeps_one_physical_resolver_and_factory_failure_retries() {
        use std::{future::Future, sync::atomic::{AtomicUsize, Ordering}, task::{Context, Wake, Waker}};
        struct Noop;
        impl Wake for Noop {fn wake(self: Arc<Self>) {}}
        let calls = Arc::new(AtomicUsize::new(0));
        let expected = network().local_endpoint.clone();
        let (release, gate) = crate::support::promise::promise();
        let gate = Arc::new(Mutex::new(Some(gate)));
        let resolver = {
            let calls = calls.clone();
            let expected = expected.clone();
            Arc::new(move |_: RequestKey, _: String| -> TransportFuture<'static, Endpoint> {
                if calls.fetch_add(1, Ordering::SeqCst) == 0 {panic!("factory failure");}
                let gate = gate.lock().unwrap().take().expect("duplicate physical resolver");
                let expected = expected.clone();
                Box::pin(async move {gate.await.unwrap(); Ok(expected)})
            })
        };
        let transport = Arc::new(NativeTransport::new_async(expected.clone(),
            Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap()),
            resolver, Duration::from_secs(1)).unwrap());
        let request = RequestKey::new("route", "abandoned").unwrap();
        assert!(crate::support::task::block_on(transport.resolve_async(&request, "target")).is_err());
        let mut observer = Box::pin(transport.resolve_async(&request, "target"));
        let waker = Waker::from(Arc::new(Noop));
        assert!(observer.as_mut().poll(&mut Context::from_waker(&waker)).is_pending());
        drop(observer);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        release.resolve(());
        assert_eq!(crate::support::task::block_on(transport.resolve_async(&request, "target")).unwrap(), expected);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn replaced_engine_callbacks_can_reenter_without_registry_mutexes() {
        struct OnDrop(Option<Box<dyn FnOnce() + Send + Sync>>);
        impl Drop for OnDrop {
            fn drop(&mut self) {
                (self.0.take().unwrap())();
            }
        }
        let network = network();
        let done = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let probe = || {
            let weak = Arc::downgrade(&network);
            let done = done.clone();
            OnDrop(Some(Box::new(move || {
                let network = weak.upgrade().unwrap();
                assert!(network.bootstraps.try_lock().is_ok());
                assert!(network.cleanups.try_lock().is_ok());
                network.register_engine(
                    "nested",
                    Arc::new(|_, _, _, _, _| Ok(())),
                    Arc::new(|_| Box::pin(async { Ok(()) })),
                );
                done.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            })))
        };
        let bootstrap_owner = probe();
        let cleanup_owner = probe();
        network.register_engine(
            "graph",
            Arc::new(move |_, _, _, _, _| {
                let _ = &bootstrap_owner;
                Ok(())
            }),
            Arc::new(move |_| {
                let _ = &cleanup_owner;
                Box::pin(async { Ok(()) })
            }),
        );
        network.register_engine(
            "graph",
            Arc::new(|_, _, _, _, _| Ok(())),
            Arc::new(|_| Box::pin(async { Ok(()) })),
        );
        assert_eq!(done.load(std::sync::atomic::Ordering::SeqCst), 2);
    }

    #[test]
    fn binding_new_request_does_not_scan_retained_request_history() {
        let network = network();
        let retired = Instant::now();
        for id in 0..10_000 {
            let request = RequestKey::new("history", id.to_string()).unwrap();
            let shard = route_shard_index(&request);
            network.owners[shard].write().insert(
                request.clone(),
                OwnerBinding {
                    origin: Arc::new(network.local_endpoint.clone()),
                    retired: Some(retired),
                },
            );
            network.bindings[shard].write().insert(
                request,
                Binding {
                    graph: "graph".into(),
                    graph_call: None,
                    origin: Arc::new(network.local_endpoint.clone()),
                    retired: Some(retired),
                },
            );
        }
        let request = RequestKey::new("new", "request").unwrap();
        let shard = route_shard_index(&request);
        network
            .bind_result_owner(&request, network.local_endpoint.clone())
            .unwrap();
        assert_eq!(network.owners[shard].read().prune_visits(), 1);
        network
            .bind_request(&request, "graph", network.local_endpoint.clone())
            .unwrap();
        assert_eq!(network.owners[shard].read().prune_visits(), 1);
        assert_eq!(network.bindings[shard].read().prune_visits(), 1);
        let total_owners: usize = network.owners.iter().map(|s| s.read().len()).sum();
        let total_bindings: usize = network.bindings.iter().map(|s| s.read().len()).sum();
        assert_eq!(total_owners, 10_001);
        assert_eq!(total_bindings, 10_001);
        let mut changed = network.local_endpoint.clone();
        changed.boot_id = "other-boot".into();
        assert!(network.bind_result_owner(&request, changed).is_err());
        assert!(network
            .bind_request(&request, "different-graph", network.local_endpoint.clone())
            .is_err());
    }
    #[test]
    fn capacity_changed_after_busy_before_subscription_never_loses_wakeup() {
        let network = network();
        let observed = *network.retry_epoch.lock().unwrap();
        network.wake_capacity_waiters();
        let (send, receive) = std::sync::mpsc::channel();
        let waiting = network.clone();
        Task::spawn_background(async move {
            send.send(
                waiting
                    .wait_capacity_epoch_async(Duration::from_secs(60), Some(observed))
                    .await,
            )
            .unwrap();
        });
        receive
            .recv_timeout(Duration::from_secs(1))
            .unwrap()
            .unwrap();
        assert_eq!(network.capacity_waiter_count(), 0);
    }
    #[test]
    fn many_native_capacity_waiters_leave_workers_free_to_deliver_their_wakeup() {
        let network = network();
        let (send, receive) = std::sync::mpsc::channel();
        for _ in 0..16 {
            let waiting = network.clone();
            let send = send.clone();
            Task::spawn_background(async move {
                send.send(
                    waiting
                        .wait_capacity_epoch_async(Duration::from_secs(60), Some(0))
                        .await,
                )
                .unwrap();
            });
        }
        let until = Instant::now() + Duration::from_secs(1);
        while network.capacity_waiter_count() != 16 {
            assert!(
                Instant::now() < until,
                "native future workers blocked while waiting for capacity"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        let waking = network.clone();
        Task::spawn_background(async move {
            waking.wake_capacity_waiters();
        });
        for _ in 0..16 {
            receive
                .recv_timeout(Duration::from_secs(1))
                .unwrap()
                .unwrap();
        }
        assert_eq!(network.capacity_waiter_count(), 0);
        assert!(network.capacity_futures.lock().unwrap().is_empty());
    }
    #[test]
    fn fast_single_route_records_non_input_peer_for_terminal_cleanup() {
        let mut net = Arc::try_unwrap(network()).ok().unwrap();
        let mut remote = net.local_endpoint.clone();
        remote.role = "worker".into();
        remote.instance_id = "worker-1".into();
        remote.boot_id = "boot-worker".into();
        let remote_addr = serde_json::to_string(&remote).unwrap();
        let expected_remote = remote.clone();
        let expected_addr = remote_addr.clone();
        net.fast_single_route = Some(Arc::new(move |_event, node| {
            (node == "worker.interface.generate")
                .then(|| (expected_remote.clone(), expected_addr.clone(), None))
        }));
        let network = Arc::new(net);
        let request = RequestKey::new("gc-fast-peer", "sess-fast-peer").unwrap();
        let event = Event::DataEvent(
            serde_json::from_value(serde_json::json!({
                "request": request,
                "event_id": "ev-1",
                "delivery_id": "del-1",
                "activation_id": "act-1",
                "source_node": "entry.interface.run",
                "target_node": "worker.interface.generate",
                "route_id": "route-1",
                "group_id": "grp-1",
                "slot_id": "slot-1",
                "path": [],
                "payload": {},
                "order_lane_id": "lane-1",
                "predecessor_delivery_id": null,
                "order_event_id": null,
                "broadcast_ordinal": 0,
                "lease_id": null,
                "user_meta": {},
                "framework_meta": {}
            }))
            .unwrap(),
        );
        let resolved = crate::support::task::block_on(
            network.resolve_event_with_addresses(&event, "worker.interface.generate", None),
        )
        .unwrap();
        assert_eq!(resolved, vec![(remote_addr, remote.clone())]);
        assert_eq!(network.peers(&request), vec![remote]);
    }
}
