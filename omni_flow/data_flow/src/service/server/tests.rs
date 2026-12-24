//! Reactor + real Host replica/scheduler integration. The transport gate delays
//! actual copying deterministically; it is not a synthetic DMA completion fence.
use super::*;
use crate::{Transport, types::TransferKind,
    global_param::{local_transport::LocalTransport, replicas::*, transfers::*},
    service::{protocol::ServiceRequest, transfers::TransferRequest}};
use crossbeam_channel::{Sender, Receiver};
use serde_json::{json, Value};
use std::{fs, path::{Path, PathBuf}, os::unix::fs::PermissionsExt,
    io::{BufRead, BufReader, Write}, sync::atomic::{AtomicBool, Ordering}, thread::{self, JoinHandle}};

fn page(id: u64) -> PageIdentity {
    PageIdentity { parameter: "kv".into(), revision: "r".into(), schema: "s".into(), component: "kv".into(), page_id: id }
}
fn key(pool: &str) -> ReplicaKey {
    ReplicaKey { layout: "full".into(), location: Location { endpoint: "local".into(), epoch: 1,
        pool: pool.into(), storage: StorageMedium::Host { numa: None, pinned: false } } }
}
fn plan(id: u64) -> TransferPlan {
    TransferPlan { page: page(id), source: key("a"), target: key("b"), kind: TransferKind::Demand,
        retire_source: false, queue_timeout: None }
}
struct GatedBackend { cpu: Arc<LocalTransport>, first: AtomicBool, entered: Sender<()>, release: Receiver<()>, unknown: Arc<AtomicBool> }
impl Transport for GatedBackend {
    fn capacity_events(&self) -> Option<Arc<crate::memory::CapacityEvents>> { self.cpu.capacity_events() }
    fn allocate_replica(&self, l: &Location, b: usize) -> Result<Allocation> { self.cpu.allocate_replica(l,b) }
    fn allocate_replicas(&self, l: &Location, b: usize, n: usize) -> Result<Vec<Allocation>> { self.cpu.allocate_replicas(l,b,n) }
    fn allocate_requests(&self, l: &Location, b: usize, n: &[usize]) -> Result<Vec<Result<Vec<Allocation>>>> { self.cpu.allocate_requests(l,b,n) }
    fn free_group(&self,allocations:&[Allocation])->Result<()> {self.cpu.free_group(allocations)}
    fn free_replica(&self, a: &Allocation) -> Result<()> { self.cpu.free_replica(a) }
    fn free_replicas(&self, a: &[Allocation]) -> Result<()> { self.cpu.free_replicas(a) }
    fn write_replica(&self, a: &Allocation, b: &[u8]) -> Completion { self.cpu.write_replica(a,b) }
    fn read_replica(&self, a: &Allocation) -> Result<Vec<u8>> { self.cpu.read_replica(a) }
    fn copy_replicas_async(self:std::sync::Arc<Self>,copies:Vec<(Allocation,Allocation)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
        Box::pin(async move {
            if self.first.swap(false,Ordering::AcqRel) {
                let owner=self.clone();let ready=omni_native_runtime::io::submit_blocking(move || {
                    owner.entered.send(()).unwrap();owner.release.recv_timeout(Duration::from_secs(10)).is_ok()
                }).unwrap().await.unwrap();
                if !ready {return Completion::FailedSafe("test gate watchdog".into());}
            }
            if self.unknown.load(Ordering::Acquire) {Completion::Unknown("test uncertain IO".into())}
            else {self.cpu.clone().copy_replicas_async(copies).await}
        })
    }
}
struct TestHandler { store: Arc<ReplicaStore>, transfers: PhysicalTransfers, stop: AtomicBool, copying: Sender<()>, maintained:Sender<()> }
impl Handler for TestHandler {
    fn endpoint(&self)->&str {"test-mm"}
    fn observe_request_release(self:Arc<Self>,owner:OwnerToken,request:u64,wait_ms:u64)
        ->std::pin::Pin<Box<dyn std::future::Future<Output=Result<Value>>+Send>> {
        Box::pin(async move {
            let released=if wait_ms==0 {self.transfers.wait_request_released(owner,request).await?;true} else {match omni_native_runtime::io::timeout_future(Duration::from_millis(wait_ms),
                self.transfers.wait_request_released(owner,request))?.await {
                Ok(result)=>{result?;true},
                Err(_)=>self.transfers.request_release_status(owner,request)?}};
            Ok(json!({"released":released}))
        })
    }
    fn observe_operations(self:Arc<Self>,owner:OwnerToken,request:u64,operations:Vec<u64>,wait_ms:Option<u64>,native_completion:bool)
        ->executor::ObservationDispatch {
        Box::pin(async move {
            if wait_ms.is_some_and(|ms|ms>1000) {return Err(DataFlowError::Invalid("observation duration bound".into()));}
            let reports=match wait_ms {
                None=>self.transfers.poll_request_projection(owner,request,Some(&operations),native_completion)?,
                Some(0)=>self.transfers.wait_request_projection(owner,request,&operations,native_completion).await?,
                Some(ms)=>match omni_native_runtime::io::timeout_future(Duration::from_millis(ms),
                    self.transfers.wait_request_projection(owner,request,&operations,native_completion))?.await {
                    Ok(result)=>result?,Err(_)=>self.transfers.poll_request_projection(owner,request,Some(&operations),native_completion)?}};
            Ok(super::super::protocol::ObservationReply::Operations {operations:reports})
        })
    }
    fn maintenance_events(&self)->Option<Arc<crate::memory::CapacityEvents>> {self.store.capacity_events()}
    fn maintenance(self:Arc<Self>)->std::pin::Pin<Box<dyn std::future::Future<Output=()>+Send>> {Box::pin(async move {let _=self.maintained.send(());})}
    fn open_owner(&self) -> Result<OwnerToken> { self.transfers.open_owner() }
    fn close_owner(&self, owner: OwnerToken) -> Result<()> { self.transfers.close_owner(owner) }
    fn stopping(&self) -> bool { self.stop.load(Ordering::Acquire) }
    fn dispatch(self:Arc<Self>, request: ServiceRequest) -> executor::Dispatch {
        Box::pin(async move { match request {
            ServiceRequest::Copy { page_id, .. } => {
                self.copying.send(()).unwrap();
                Ok(serde_json::to_value(self.transfers.copy(plan(page_id)).await?)?)
            }
            ServiceRequest::Health => Ok(json!({"ready":true})),
            ServiceRequest::Transfer { request: TransferRequest::CancelBatch { tokens } } =>
                Ok(json!({"statuses":self.transfers.cancel_batch(&tokens)?})),
            ServiceRequest::Transfer { request: TransferRequest::Status { token } } =>
                Ok(serde_json::to_value(self.transfers.status(token)?)?),
            ServiceRequest::Shutdown => {
                if self.transfers.active() { return Err(DataFlowError::Busy("test transfers active".into())); }
                self.stop.store(true, Ordering::Release); Ok(json!({"stopping":true}))
            }
            _ => Err(DataFlowError::Invalid("unsupported test operation".into()))} })
    }
}
struct Fixture {
    _dir: tempfile::TempDir, data: PathBuf, control: PathBuf, handler: Arc<TestHandler>,
    release: Sender<()>, entered: Receiver<()>, copying: Receiver<()>, worker: Option<JoinHandle<Result<()>>>,
    unknown: Arc<AtomicBool>,
    maintained:Receiver<()>}
impl Fixture {
    fn new() -> Self {
        // Capacity/EOF tests must not also assert a 200ms wall-clock greeting
        // deadline under parallel thread/fork load. Absolute framing deadlines
        // and non-expiring execution/owner scopes use deterministic time tests.
        Self::with_framing_timeout(2000)
    }
    fn with_framing_timeout(io_timeout_ms: u64) -> Self {
        Self::with_tier_interval(io_timeout_ms,None)
    }
    fn with_tier_interval(io_timeout_ms:u64,interval:Option<u64>)->Self {
        let dir = tempfile::tempdir().unwrap(); fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
        let mut config: ServiceConfig = serde_json::from_str(include_str!("../../../config/service.example.json")).unwrap();
        config.socket = dir.path().join("service.sock"); config.workers = 1; config.max_connections = 1;
        config.control_workers = 1; config.max_control_connections = 4; config.io_timeout_ms = io_timeout_ms;
        config.max_owner_connections = 4;
        if let Some(interval_ms)=interval {config.tiering=Some(crate::service::tiering::TieringConfig {interval_ms,routes:vec![],offload_timeout_ms:None});}
        let data = config.socket.clone(); let control = control_socket(&data);
        let (data_listener, data_guard) = bind(&data).unwrap(); let (control_listener, control_guard) = bind(&control).unwrap();
        let (owner_listener, owner_guard) = bind(&owner_socket(&data)).unwrap();
        let (producer_listener, producer_guard) = bind(&producer_socket(&data)).unwrap();
        let (observation_listener, observation_guard) = bind(&observation_socket(&data)).unwrap();
        let cpu = Arc::new(LocalTransport::default());
        for pool in ["a","b"] { cpu.register_location(key(pool).location, 8, 8).unwrap(); }
        let (entered_tx, entered) = crossbeam_channel::bounded(1); let (release, release_rx) = crossbeam_channel::bounded(1);
        let unknown = Arc::new(AtomicBool::new(false));
        let backend = Arc::new(GatedBackend { cpu, first: AtomicBool::new(true), entered: entered_tx, release: release_rx, unknown: unknown.clone() });
        let store = Arc::new(ReplicaStore::with_metadata(backend, None));for id in [1,2,3] { drop(omni_native_runtime::task::block_on(store.initialize(&page(id), &key("a"), &[id as u8;8])).unwrap()); }
        let transfers = PhysicalTransfers::new(1, store.clone(), TransferLimits { workers: 1, capacity: 4,
            reserved_demand: 1, max_records: 8, max_active_bytes: 32, aging_ms: 1000 }).unwrap();
        let (copying_tx, copying) = crossbeam_channel::bounded(1);
        let (maintained_tx,maintained)=crossbeam_channel::unbounded();
        let handler = Arc::new(TestHandler { store, transfers, stop: AtomicBool::new(false), copying: copying_tx,maintained:maintained_tx });
        let instance = handler.clone();
        let worker = thread::spawn(move || {
            let _guards = (data_guard, control_guard, owner_guard, producer_guard, observation_guard);
            serve([control_listener, data_listener, producer_listener, observation_listener], owner_listener, instance, &config)
        });
        Self { _dir: dir, data, control, handler, release, entered, copying, worker: Some(worker), unknown,maintained }
    }
    fn wait_copying(&self) { self.copying.recv_timeout(Duration::from_secs(2)).unwrap(); }
    fn unblock(&self) { self.release.try_send(()).unwrap(); }
    fn finish(&mut self) {
        assert_eq!(rpc(&self.control, json!({"method":"shutdown"}))["status"], "ok");
        self.worker.take().unwrap().join().unwrap().unwrap();
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = self.release.try_send(());
        self.handler.stop.store(true, Ordering::Release);
        let _ = UnixStream::connect(&self.control); // wake a sleeping reactor
        if let Some(worker) = self.worker.take() { let _ = worker.join(); }
    }
}
fn send(path: &Path, value: Value) -> BufReader<crate::service::client::ClientConnection> {
    let mut stream = crate::service::client::ClientConnection::connect(path).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let mut bytes = serde_json::to_vec(&value).unwrap(); bytes.push(b'\n'); stream.write_all(&bytes).unwrap();
    BufReader::new(stream)
}
fn receive(reader: &mut impl BufRead) -> Value {
    let mut line = String::new(); reader.read_line(&mut line).unwrap(); serde_json::from_str(&line).unwrap()
}
fn rpc(path: &Path, value: Value) -> Value { receive(&mut send(path, value)) }
fn copy(id: u64) -> Value { json!({"method":"copy","resource":"kv","component":"kv","page_id":id,"source":"a","target":"b"}) }

#[test]
fn actual_allocation_and_free_wake_maintenance_before_long_periodic_deadline() {
    let mut fixture=Fixture::with_tier_interval(2000,Some(60000));
    fixture.maintained.recv_timeout(Duration::from_secs(2)).unwrap();
    drop(omni_native_runtime::task::block_on(fixture.handler.store.initialize(&page(4),&key("a"),&[4;8])).unwrap());
    fixture.maintained.recv_timeout(Duration::from_secs(2)).expect("allocation failed to wake maintenance");
    omni_native_runtime::task::block_on(fixture.handler.store.evict(&page(4),&key("a"))).unwrap();
    fixture.maintained.recv_timeout(Duration::from_secs(2)).expect("free failed to wake maintenance");
    fixture.finish();
}
#[test]
fn owner_eof_cancels_real_io_even_with_data_executor_busy_and_keeps_other_owners() {
    use crate::service::owner::OwnerHandle;
    let mut fixture = Fixture::new();
    let owner = OwnerHandle::connect(&fixture.data, Duration::from_secs(2)).unwrap(); let token = owner.token();
    let other = OwnerHandle::connect(&fixture.data, Duration::from_secs(2)).unwrap();
    fixture.handler.transfers.submit_request(token, 1, vec![(1,plan(1))]).unwrap();
    fixture.entered.recv_timeout(Duration::from_secs(2)).unwrap();
    fixture.handler.transfers.submit_request(other.token(), 1, vec![(2,plan(2))]).unwrap();
    let mut data = send(&fixture.data, copy(3)); fixture.wait_copying();
    // The transport gate proves IO is still in flight. Deadline behavior is
    // tested by advancing explicit time, not racing admission against 200ms.
    assert!(matches!(fixture.handler.transfers.poll_request(token,1).unwrap()[0].status,TransferStatus::Running));
    assert_eq!(rpc(&fixture.control,json!({"method":"health"}))["status"],"ok");
    drop(owner);
    let deadline = Instant::now() + Duration::from_secs(2);
    while !matches!(fixture.handler.transfers.poll_request(token,1).unwrap()[0].status,TransferStatus::CancelRequested) {
        assert!(Instant::now()<deadline); thread::yield_now();
    }
    assert!(omni_native_runtime::task::block_on(fixture.handler.store.evict(&page(1),&key("a"))).is_err());
    assert!(matches!(fixture.handler.transfers.poll_request(other.token(),1).unwrap()[0].status,TransferStatus::Queued));
    fixture.unblock(); assert_eq!(receive(&mut data)["status"],"ok");
    while fixture.handler.transfers.poll_request(token,1).is_ok() { assert!(Instant::now()<deadline); thread::yield_now(); }
    assert!(fixture.handler.store.acquire(&page(1),&key("b")).is_err());
    for id in [2,3] { assert_eq!(fixture.handler.store.acquire(&page(id),&key("b")).unwrap().read().unwrap(),vec![id as u8;8]); }
    drop(other); drop(data); fixture.finish();
}

#[test]
fn owner_eof_never_reclaims_unknown_io_or_its_source() {
    let fixture = Fixture::new();
    let owner = crate::service::owner::OwnerHandle::connect(&fixture.data,Duration::from_secs(2)).unwrap();
    let token = owner.token(); fixture.unknown.store(true,Ordering::Release);
    fixture.handler.transfers.submit_request(token,1,vec![(1,plan(1))]).unwrap();
    fixture.entered.recv_timeout(Duration::from_secs(2)).unwrap(); drop(owner);
    let deadline = Instant::now()+Duration::from_secs(2);
    while !matches!(fixture.handler.transfers.poll_request(token,1).unwrap()[0].status,TransferStatus::CancelRequested) {
        assert!(Instant::now()<deadline); thread::yield_now();
    }
    fixture.unblock();
    while !matches!(fixture.handler.transfers.poll_request(token,1).unwrap()[0].status,TransferStatus::Failed {quarantined:true,..}) {
        assert!(Instant::now()<deadline); thread::yield_now();
    }
    assert_eq!(fixture.handler.transfers.quarantined_bytes(),8);
    assert!(omni_native_runtime::task::block_on(fixture.handler.store.evict(&page(1),&key("a"))).is_err());
    assert_eq!(rpc(&fixture.control,json!({"method":"shutdown"}))["kind"],"busy");
    fixture.unknown.store(false,Ordering::Release);
    assert_eq!(rpc(&fixture.data,copy(2))["status"],"ok");
}

#[test]
fn lost_owner_greetings_do_not_leak_owner_records_or_connection_slots() {
    let mut fixture = Fixture::new(); let mut previous = 0;
    // More than both max_records and the independent owner connection budget.
    for _ in 0..32 {
        let abandoned = UnixStream::connect(owner_socket(&fixture.data)).unwrap();
        // Explicit client abandonment, matching the SDK error guard. A raw
        // close is not EOF while unrelated parallel forks inherit this FD.
        abandoned.shutdown(std::net::Shutdown::Both).unwrap(); drop(abandoned);
        let owner = crate::service::owner::OwnerHandle::connect(&fixture.data,Duration::from_secs(2)).unwrap();
        assert!(owner.token().id > previous); previous = owner.token().id;
        drop(owner);
    }
    fixture.finish();
}

#[test]
fn greeting_deadline_is_absolute_but_delivered_owners_have_no_idle_deadline() {
    let mut fixture = Fixture::new();
    let path = fixture._dir.path().join("isolated.owner");
    let (listener,_guard) = bind(&path).unwrap();
    let mut config: ServiceConfig = serde_json::from_str(include_str!("../../../config/service.example.json")).unwrap();
    config.io_timeout_ms = 200; config.max_owner_connections = 1;
    let mut owners = owners::Owners::new(listener,fixture.handler.clone(),&config);
    let step = |owners: &mut owners::Owners<TestHandler>| {
        let mut fds = owners.pollfds(false);
        assert!(unsafe {libc::poll(fds.as_mut_ptr(),fds.len() as libc::nfds_t,1000)} > 0);
        owners.ready(&fds,false);
    };
    let mut abandoned = crate::service::client::ClientConnection::connect(&path).unwrap();
    abandoned.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    step(&mut owners); // accept, but deliberately do not deliver POLLOUT
    let deadline = owners.deadline().unwrap();
    owners.maintain(deadline+Duration::from_millis(1),false);
    assert_eq!(abandoned.read(&mut [0;1]).unwrap(),0);
    assert!(owners.deadline().is_none());

    let mut live = crate::service::client::ClientConnection::connect(&path).unwrap();
    live.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    step(&mut owners); step(&mut owners); // accept, then send the greeting
    let greeting = receive(&mut BufReader::new(&mut live));
    let token: OwnerToken = serde_json::from_value(greeting["data"]["owner"].clone()).unwrap();
    assert!(owners.deadline().is_none());
    owners.maintain(Instant::now()+Duration::from_secs(60),false);
    fixture.handler.transfers.cancel_request(token,1).unwrap();
    drop(live); step(&mut owners);
    assert!(fixture.handler.transfers.cancel_request(token,2).is_err());
    drop(owners); fixture.finish();
}

#[test]
fn owner_capacity_is_reusable_after_sdk_drop() {
    let mut fixture = Fixture::new();
    let owners: Vec<_> = (0..4).map(|_| crate::service::owner::OwnerHandle::connect(
        &fixture.data, Duration::from_secs(2)).unwrap()).collect();
    // Fill the independent owner quota, then close all scopes. No sleeps or
    // quota increase to help admission. Retained-FD behavior is tested separately.
    drop(owners);
    let replacement = crate::service::owner::OwnerHandle::connect(&fixture.data, Duration::from_secs(2)).unwrap();
    drop(replacement); fixture.finish();
}

#[test]
fn owner_socket_rejects_rpc_bytes_and_peer_write_shutdown_without_executing_work() {
    let mut fixture = Fixture::new();
    for malformed in [true,false] {
        let mut stream = UnixStream::connect(owner_socket(&fixture.data)).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let value = receive(&mut BufReader::new(stream.try_clone().unwrap()));
        let owner: OwnerToken = serde_json::from_value(value["data"]["owner"].clone()).unwrap();
        fixture.handler.transfers.cancel_request(owner,1).unwrap();
        if malformed { stream.write_all(serde_json::to_string(&copy(1)).unwrap().as_bytes()).unwrap(); }
        else { stream.shutdown(std::net::Shutdown::Write).unwrap(); }
        let deadline = Instant::now()+Duration::from_secs(2);
        while fixture.handler.transfers.poll_request(owner,1).is_ok() {
            assert!(Instant::now()<deadline); thread::yield_now();
        }
        assert!(fixture.entered.try_recv().is_err());
    }
    fixture.finish();
}

#[test]
fn late_eof_reclaims_capacity_before_new_connection_admission_in_both_lanes() {
    let dir = tempfile::tempdir().unwrap();
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let paths = [dir.path().join("control"), dir.path().join("data"), dir.path().join("producer"), dir.path().join("observe")];
    let (control, _control_guard) = bind(&paths[0]).unwrap();
    let (data, _data_guard) = bind(&paths[1]).unwrap();
    let (producer, _producer_guard) = bind(&paths[2]).unwrap();
    let (observation, _observation_guard) = bind(&paths[3]).unwrap();
    let listeners = [control, data, producer, observation];
    let mut config: ServiceConfig = serde_json::from_str(include_str!("../../../config/service.example.json")).unwrap();
    config.max_connections = 1; config.max_control_connections = 1;
    let timeout = Duration::from_secs(5);
    for index in 0..3 {
        let lane = [Lane::Control,Lane::Data,Lane::Producer][index];
        let (old, peer) = UnixStream::pair().unwrap(); old.set_nonblocking(true).unwrap();
        let mut connections = BTreeMap::from([(1, Connection::new(old, lane, 4096, timeout))]);
        // An inherited duplicate can keep drop(peer) from producing EOF.
        // The test needs actual peer shutdown, even while duplicates exist.
        let _inherited=peer.try_clone().unwrap();peer.shutdown(std::net::Shutdown::Both).unwrap();
        drop(peer);
        let _replacement = UnixStream::connect(&paths[index]).unwrap();
        let mut fds: Vec<_> = listeners.iter().map(|listener| libc::pollfd {
            fd: listener.as_raw_fd(), events: libc::POLLIN, revents: 0}).collect();
        fds.push(libc::pollfd { fd: -1, events: 0, revents: 0 });
        fds.push(connections[&1].pollfd());
        assert_eq!(unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, 1000) }, 2);
        // Deterministically model EOF becoming observable after poll captured
        // only listener readiness. Recheck cannot rely on this old revents.
        fds[5].revents = 0;
        let mut sequence = 1;
        service_ready(&listeners, &fds, &[1], &mut connections, &mut sequence, &config);
        assert_eq!(sequence, 2, "replacement was admitted without retry or excess capacity");
        assert_eq!(connections.len(), 1); assert!(connections.contains_key(&2));
    }
}

#[test]
fn control_cancels_real_inflight_copy_while_data_executor_and_connections_are_full() {
    let mut fixture = Fixture::new();
    let token = fixture.handler.transfers.submit(plan(1)).unwrap();
    fixture.entered.recv_timeout(Duration::from_secs(2)).unwrap();
    let mut data = send(&fixture.data, copy(2)); fixture.wait_copying();
    // A deterministic transport gate, not a short wall-clock framing budget,
    // keeps the data lane occupied while checking reserved control capacity.
    assert_eq!(rpc(&fixture.control, json!({"method":"health"}))["data"]["ready"], true);
    let status = || rpc(&fixture.control, json!({"method":"transfer","request":{"operation":"status","token":token}}));
    assert_eq!(status()["data"]["state"], "running");
    let cancelled = rpc(&fixture.control, json!({"method":"transfer","request":{"operation":"cancel_batch","tokens":[token]}}));
    assert_eq!(cancelled["data"]["statuses"][0]["state"], "cancel_requested");
    assert!(omni_native_runtime::task::block_on(fixture.handler.store.evict(&page(1), &key("a"))).is_err(), "cancel does not free active IO");
    assert_eq!(rpc(&fixture.control, json!({"method":"shutdown"}))["kind"], "busy");
    assert_eq!(status()["data"]["state"], "cancel_requested");
    fixture.unblock(); assert_eq!(receive(&mut data)["status"], "ok");
    assert_eq!(status()["data"]["state"], "cancelled");
    assert!(fixture.handler.store.acquire(&page(1), &key("b")).is_err());
    assert_eq!(fixture.handler.store.acquire(&page(2), &key("b")).unwrap().read().unwrap(), vec![2;8]);
    drop(data); fixture.finish();
}

#[test]
fn disconnected_data_socket_neither_replays_copy_nor_releases_its_source() {
    let mut fixture = Fixture::new();
    let data = send(&fixture.data, copy(1)); fixture.wait_copying();
    fixture.entered.recv_timeout(Duration::from_secs(2)).unwrap(); drop(data);
    assert_eq!(rpc(&fixture.control, json!({"method":"health"}))["data"]["ready"], true);
    assert!(omni_native_runtime::task::block_on(fixture.handler.store.evict(&page(1), &key("a"))).is_err());
    fixture.unblock();
    let deadline = Instant::now() + Duration::from_secs(2);
    while fixture.handler.transfers.active() {
        assert!(Instant::now() < deadline); thread::yield_now();
    }
    assert_eq!(fixture.handler.store.acquire(&page(1), &key("b")).unwrap().read().unwrap(), vec![1;8]);
    // Reactor continues to own the disconnected request until its response is
    // produced; retry graceful shutdown while the final handler returns.
    loop {
        let reply = rpc(&fixture.control, json!({"method":"shutdown"}));
        if reply["status"] == "ok" { break; }
        assert!(Instant::now() < deadline);
    }
    fixture.worker.take().unwrap().join().unwrap().unwrap();
}

#[test]
fn observation_socket_waits_for_actual_completion_without_occupying_control_or_data() {
    let fixture=Fixture::new();
    let client=Arc::new(crate::sdk::RpcClient::connect(&fixture.data,crate::sdk::RpcLimits::default()).unwrap());
    let owner=client.owner().unwrap();
    fixture.handler.transfers.submit_request(owner,1,vec![(1,plan(1))]).unwrap();
    fixture.entered.recv_timeout(Duration::from_secs(2)).unwrap();
    // Snapshot a still-running physical copy through the multiplex observation
    // lane. It must return without completion, cancellation, or a timer expiry.
    let snapshot=client.call(json!({"method":"observe_operations","owner":owner,
        "request":1,"operations":[1],"wait_ms":null})).unwrap();
    assert_eq!(snapshot["operations"][0]["status"]["state"],"running");
    assert!(omni_native_runtime::task::block_on(fixture.handler.store.evict(&page(1),&key("a"))).is_err());
    let observer={let client=client.clone();thread::spawn(move || {
        omni_native_runtime::task::block_on(client.observe_operations_async(owner,1,&[1]))
    })};
    // A waiting observation has no claim on either ordinary RPC lane.
    assert_eq!(client.call(json!({"method":"health"})).unwrap()["ready"],true);
    fixture.handler.transfers.cancel_request(owner,1).unwrap();
    fixture.release.send(()).unwrap();
    let mut reports=observer.join().unwrap().unwrap();
    while reports["operations"][0]["status"]["state"]=="cancel_requested" {
        reports=omni_native_runtime::task::block_on(client.observe_operations_async(owner,1,&[1])).unwrap();
    }
    assert!(matches!(reports["operations"][0]["status"]["state"].as_str(),Some("cancelled"|"complete")));
    // Abandoning an observation connection is not owner/request cancellation.
    let missing=omni_native_runtime::task::block_on(client.observe_operations_async(owner,1,&[99]));
    assert!(matches!(missing,Err(DataFlowError::Stale(_))));
}

#[test]
fn observation_expiry_and_disconnection_keep_original_operation_owned() {
    let fixture=Fixture::new();
    let client=crate::sdk::RpcClient::connect(&fixture.data,crate::sdk::RpcLimits::default()).unwrap();
    let owner=client.owner().unwrap();
    fixture.handler.transfers.submit_request(owner,1,vec![(1,plan(1))]).unwrap();
    fixture.entered.recv_timeout(Duration::from_secs(2)).unwrap();
    let request=json!({"method":"observe_operations","owner":owner,"request":1,"operations":[1],"wait_ms":1});
    let abandoned=omni_native_runtime::task::block_on(omni_native_runtime::io::multiplex::Client::connect(
        observation_socket(&fixture.data),omni_native_runtime::io::multiplex::Limits {
            max_in_flight:8,max_frame_bytes:65536,framing_timeout:Duration::from_secs(2)})).unwrap();
    let pending=abandoned.exchange(serde_json::to_vec(&request).unwrap()).unwrap();
    let bytes=omni_native_runtime::task::block_on(pending).unwrap().unwrap();
    let snapshot:Value=serde_json::from_slice(&bytes).unwrap();
    assert_eq!(snapshot["data"]["operations"][0]["status"]["state"],"running");
    let _pending=abandoned.exchange(serde_json::to_vec(&request).unwrap()).unwrap();
    abandoned.close();drop(abandoned);
    assert!(matches!(fixture.handler.transfers.poll_request_operation(owner,1,Some(1)).unwrap()[0].status,TransferStatus::Running));
    fixture.handler.transfers.cancel_request(owner,1).unwrap();
    fixture.release.send(()).unwrap();
}

#[test]
fn persistent_data_connections_do_not_starve_bounded_producer_handshakes() {
    let directory=tempfile::tempdir().unwrap();
    let mut config:ServiceConfig=serde_json::from_str(include_str!("../../../config/service.example.json")).unwrap();
    config.max_connections=1;
    let paths=["control","data","producer","observe"].map(|name|directory.path().join(name));
    let listeners=paths.each_ref().map(|path| {let listener=UnixListener::bind(path).unwrap();listener.set_nonblocking(true).unwrap();listener});
    let (accepted,_live)=UnixStream::pair().unwrap();accepted.set_nonblocking(true).unwrap();
    let mut connections=BTreeMap::from([(1,Connection::new(accepted,Lane::Data,1024,Duration::from_secs(2)))]);
    let mut pending=UnixStream::connect(&paths[2]).unwrap();pending.set_nonblocking(true).unwrap();
    let mut fds:Vec<_>=listeners.iter().map(|listener|libc::pollfd {fd:listener.as_raw_fd(),events:libc::POLLIN,revents:0}).collect();
    fds.push(libc::pollfd {fd:-1,events:0,revents:0});
    fds[2].revents=libc::POLLIN;
    let mut sequence=1;
    service_ready(&listeners,&fds,&[],&mut connections,&mut sequence,&config);
    assert_eq!(sequence,2);assert_eq!(connections.len(),2);
    assert!(matches!(connections[&1].lane,Lane::Data));
    assert!(matches!(connections[&2].lane,Lane::Producer));
    assert_eq!(pending.read(&mut [0;1]).unwrap_err().kind(),std::io::ErrorKind::WouldBlock);
    let mut next=UnixStream::connect(&paths[2]).unwrap();next.set_nonblocking(true).unwrap();
    // Producer admission remains bounded even with a separate Data budget.
    service_ready(&listeners,&fds,&[],&mut connections,&mut sequence,&config);
    assert_eq!(sequence,2);assert_eq!(connections.len(),2);
    assert_eq!(next.read(&mut [0;1]).unwrap_err().kind(),std::io::ErrorKind::WouldBlock);
    connections.remove(&2);
    service_ready(&listeners,&fds,&[],&mut connections,&mut sequence,&config);
    assert_eq!(sequence,3);assert!(matches!(connections[&3].lane,Lane::Producer));
    assert!(matches!(connections[&1].lane,Lane::Data));
}

#[test]
fn request_release_observers_wait_for_physical_drain_without_replaying_release() {
    let fixture=Fixture::new();
    let client=Arc::new(crate::sdk::RpcClient::connect(&fixture.data,crate::sdk::RpcLimits {data_connections:1,..Default::default()}).unwrap());
    let owner=client.owner().unwrap();
    fixture.handler.transfers.submit_request(owner,1,vec![(1,plan(1))]).unwrap();
    fixture.entered.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(!fixture.handler.transfers.release_request(owner,1).unwrap());
    let receipt=client.call(json!({"method":"observe_request_release","owner":owner,"request":1,"wait_ms":1})).unwrap();
    assert_eq!(receipt["released"],false,"a cancelled but running copy is not retired");
    let observers=(0..32).map(|_|{let client=client.clone();thread::spawn(move ||{
        loop {
            let receipt=omni_native_runtime::task::block_on(client.observe_request_release_async(owner,1)).unwrap();
            if receipt["released"]==true {break;}
        }
    })}).collect::<Vec<_>>();
    assert_eq!(client.call(json!({"method":"health"})).unwrap()["ready"],true);
    assert!(!fixture.handler.transfers.request_retired(owner,1));
    fixture.release.send(()).unwrap();
    for observer in observers {observer.join().unwrap();}
    assert!(fixture.handler.transfers.request_retired(owner,1));
    assert!(client.call(json!({"method":"observe_request_release","owner":owner,"request":2,"wait_ms":1})).is_err());
}

struct MultiplexHandler {entered:std::sync::atomic::AtomicUsize}
impl Handler for MultiplexHandler {
    fn endpoint(&self)->&str {"mux-test"}
    fn stopping(&self)->bool {false}
    fn dispatch(self:Arc<Self>,_:ServiceRequest)->executor::Dispatch {Box::pin(async {unreachable!()})}
    fn open_owner(&self)->Result<OwnerToken> {unreachable!()}
    fn close_owner(&self,_:OwnerToken)->Result<()> {unreachable!()}
    fn observe_operations(self:Arc<Self>,_:OwnerToken,request:u64,_:Vec<u64>,_:Option<u64>,_:bool)->executor::ObservationDispatch {
        Box::pin(async move {
            assert!(std::thread::current().name().unwrap_or("").starts_with("bridge-future-"));
            self.entered.fetch_add(1,Ordering::AcqRel);
            if request<128 {std::future::pending::<()>().await;}
            Ok(super::super::protocol::ObservationReply::Fields(json!({"payload":"x".repeat(128*1024)})))
        })
    }
}

#[test]
fn multiplex_observations_complete_out_of_order_preserve_large_replies_and_close_subscribers() {
    use omni_native_runtime::{io::multiplex,task::block_on};
    let directory=tempfile::tempdir().unwrap();let path=directory.path().join("mux");
    let listener=UnixListener::bind(&path).unwrap();
    let limits=multiplex::Limits {max_in_flight:256,max_frame_bytes:1024*1024,framing_timeout:Duration::from_secs(2)};
    let client=block_on(multiplex::Client::connect(path,limits)).unwrap();
    let (stream,_)=listener.accept().unwrap();
    let handler=Arc::new(MultiplexHandler {entered:std::sync::atomic::AtomicUsize::new(0)});
    let server=multiplex::serve(stream,limits,observation_dispatch(handler.clone(),Arc::new(omni_native_runtime::io::Semaphore::new(256)),65536)).unwrap();
    let request=|id|serde_json::to_vec(&json!({"method":"observe_operations","owner":{"epoch":1,"id":1},"request":id,"operations":[1],"wait_ms":0})).unwrap();
    let pending=(0..128).map(|id|client.exchange(request(id)).unwrap()).collect::<Vec<_>>();
    let started=Instant::now();
    let reply=block_on(client.exchange(request(128)).unwrap()).unwrap().unwrap();
    assert!(started.elapsed()<Duration::from_secs(2));
    let reply:Value=serde_json::from_slice(&reply).unwrap();assert_eq!(reply["data"]["payload"].as_str().unwrap().len(),128*1024);
    while handler.entered.load(Ordering::Acquire)<129 {assert!(started.elapsed()<Duration::from_secs(2));std::thread::yield_now();}
    assert_eq!(handler.entered.load(Ordering::Acquire),129,"all pending subscriptions share one connection");
    let mut oversized=request(129);oversized.resize(65537,b' ');
    let reply=block_on(client.exchange(oversized).unwrap()).unwrap().unwrap();
    let reply:Value=serde_json::from_slice(&reply).unwrap();assert_eq!(reply["status"],"error");
    assert_eq!(handler.entered.load(Ordering::Acquire),129);
    server.close();block_on(server.join()).unwrap();
    assert!(server.is_finished());drop(pending);client.close();
}

#[test]
fn multiplex_disconnect_before_admission_never_enters_owned_handler() {
    use omni_native_runtime::{io::multiplex,task::block_on};
    let directory=tempfile::tempdir().unwrap();let path=directory.path().join("mux-unadmitted");
    let listener=UnixListener::bind(&path).unwrap();
    let limits=multiplex::Limits {max_in_flight:2,max_frame_bytes:65536,framing_timeout:Duration::from_secs(2)};
    let client=block_on(multiplex::Client::connect(path,limits)).unwrap();
    let (stream,_)=listener.accept().unwrap();
    let handler=Arc::new(MultiplexHandler {entered:std::sync::atomic::AtomicUsize::new(0)});
    let admission=Arc::new(omni_native_runtime::io::Semaphore::new(1));
    let permit=block_on(admission.clone().acquire_owned()).unwrap();
    let server=multiplex::serve(stream,limits,observation_dispatch(handler.clone(),admission,65536)).unwrap();
    let bytes=serde_json::to_vec(&json!({"method":"observe_operations","owner":{"epoch":1,"id":1},"request":128,"operations":[1],"wait_ms":0})).unwrap();
    let pending=client.exchange(bytes).unwrap();
    // With capacity withheld, no request can reach the handler, regardless of
    // whether socket receipt or continuation scheduling wins this race.
    server.close();block_on(server.join()).unwrap();drop(permit);
    assert!(server.is_finished());assert_eq!(handler.entered.load(Ordering::Acquire),0);
    drop(pending);client.close();
}

#[test]
fn multiplex_cpu_dispatch_keeps_readiness_progress_with_notification_handshake() {
    use std::sync::atomic::{AtomicBool,AtomicUsize};
    use omni_native_runtime::{io::multiplex,task::block_on};
    struct CpuHandler {entered:std::sync::mpsc::Sender<()>,release:Arc<AtomicBool>,polls:AtomicUsize}
    impl Handler for CpuHandler {
        fn endpoint(&self)->&str {"cpu-test"}
        fn stopping(&self)->bool {false}
        fn dispatch(self:Arc<Self>,_:ServiceRequest)->executor::Dispatch {unreachable!()}
        fn open_owner(&self)->Result<OwnerToken>{unreachable!()}
        fn close_owner(&self,_:OwnerToken)->Result<()> {unreachable!()}
        fn observe_operations(self:Arc<Self>,_:OwnerToken,_:u64,_:Vec<u64>,_:Option<u64>,_:bool)->executor::ObservationDispatch {
            Box::pin(async move {
                self.entered.send(()).unwrap();
                // Deliberately synchronous CPU phase, with deterministic entry
                // and release notifications. This is a responsiveness contract
                // test, never a benchmark or an imitation of actual IO time.
                while !self.release.load(Ordering::Acquire) {self.polls.fetch_add(1,Ordering::Relaxed);std::hint::spin_loop();}
                Ok(super::super::protocol::ObservationReply::Fields(json!({"done":true})))
            })
        }
    }
    let directory=tempfile::tempdir().unwrap();let path=directory.path().join("mux-cpu");let listener=UnixListener::bind(&path).unwrap();
    let limits=multiplex::Limits {max_in_flight:4,max_frame_bytes:65536,framing_timeout:Duration::from_secs(2)};
    let client=block_on(multiplex::Client::connect(path,limits)).unwrap();let (stream,_)=listener.accept().unwrap();
    let (entered,enter)=std::sync::mpsc::channel();let release=Arc::new(AtomicBool::new(false));
    let handler=Arc::new(CpuHandler {entered,release:release.clone(),polls:AtomicUsize::new(0)});
    let server=multiplex::serve(stream,limits,observation_dispatch(handler,Arc::new(omni_native_runtime::io::Semaphore::new(4)),65536)).unwrap();
    let bytes=serde_json::to_vec(&json!({"method":"observe_operations","owner":{"epoch":1,"id":1},"request":128,"operations":[1],"wait_ms":0})).unwrap();
    let pending=vec![client.exchange(bytes.clone()).unwrap(),client.exchange(bytes).unwrap()];
    let first=enter.recv_timeout(Duration::from_secs(2));let second=enter.recv_timeout(Duration::from_secs(2));
    let (ready,readiness)=std::sync::mpsc::channel();
    let heartbeat=omni_native_runtime::io::submit(async move {ready.send(()).unwrap();}).unwrap();
    let progressed=readiness.recv_timeout(Duration::from_secs(2));
    // Release before assertions, including on failure: never leave a CPU poll
    // stuck or drop an unresolved physical operation for timeout convenience.
    release.store(true,Ordering::Release);
    block_on(heartbeat).unwrap();for reply in pending {block_on(reply).unwrap().unwrap();}
    server.close();block_on(server.join()).unwrap();client.close();
    assert!(first.is_ok()&&second.is_ok(),"both original dispatches must enter");
    assert!(progressed.is_ok(),"readiness must progress while both CPU phases remain active");
}

#[test]
fn observation_owned_decode_disconnect_boundary_and_panic_dispositions() {
    use omni_native_runtime::{io::multiplex,task::{block_on,submit_owned}};
    use std::sync::mpsc;
    let dir=tempfile::tempdir().unwrap();let path=dir.path().join("decode-close");let listener=UnixListener::bind(&path).unwrap();
    let limits=multiplex::Limits {max_in_flight:1,max_frame_bytes:65536,framing_timeout:Duration::from_secs(2)};
    let client=block_on(multiplex::Client::connect(path,limits)).unwrap();let(stream,_)=listener.accept().unwrap();
    let (parsed_tx,parsed_rx)=mpsc::channel();let (release_tx,release_rx)=mpsc::channel();
    let release=Arc::new(std::sync::Mutex::new(Some(release_rx)));
    let (result_tx,result_rx)=mpsc::channel();
    let entered=Arc::new(std::sync::atomic::AtomicUsize::new(0));let observed=entered.clone();
    let dispatch:multiplex::Dispatch=Arc::new(move |frame,disconnect| {
        let parsed=parsed_tx.clone();let release=release.clone();let entered=entered.clone();let result=result_tx.clone();
        Box::pin(async move {submit_owned(async move {
            let decoded=decode_observation_owned(|| {
                let parsed_value=serde_json::from_slice::<Value>(&frame);drop(frame);
                parsed.send(()).unwrap();
                release.lock().unwrap().take().unwrap().recv_timeout(Duration::from_secs(5)).unwrap();parsed_value
            },||disconnect.is_closed());
            let stopped=matches!(decoded,Err(crate::types::DataFlowError::Stopping));
            if decoded.is_ok(){entered.fetch_add(1,Ordering::SeqCst);}
            result.send(stopped).unwrap();
            Ok(Vec::new())
        }).unwrap().await.unwrap()})
    });
    let server=multiplex::serve(stream,limits,dispatch).unwrap();let pending=client.exchange(b"{}".to_vec()).unwrap();
    let parsed=parsed_rx.recv_timeout(Duration::from_secs(5));
    server.close();let _=release_tx.send(());
    block_on(server.join()).unwrap();client.close();drop(pending);
    parsed.expect("decode reached its post-parse boundary before close");
    assert!(result_rx.recv_timeout(Duration::from_secs(5)).expect("owned decoder must report its disposition"),"closed decoder entered handler admission");
    assert_eq!(observed.load(Ordering::SeqCst),0);
    assert!(matches!(decode_observation_owned::<Value>(||panic!("decode injected panic"),||false),Err(crate::types::DataFlowError::Stopping)));
    assert!(matches!(decode_observation_owned(||serde_json::from_slice::<Value>(b"{"),||false),Err(crate::types::DataFlowError::Protocol(_))));
    // Disconnect has priority even over a completed malformed decode result.
    assert!(matches!(decode_observation_owned(||serde_json::from_slice::<Value>(b"{"),||true),Err(crate::types::DataFlowError::Stopping)));
    let panic=encode_observation_owned(||panic!("encode injected panic")).unwrap_err();assert_eq!(panic.to_string(),"native response encoding stopped");
    assert_eq!(encode_observation_owned(||serde_json::to_vec(&json!({"status":"ok"}))).unwrap(),serde_json::to_vec(&json!({"status":"ok"})).unwrap());
}

#[test]
fn multiplex_preparation_observation_closes_success_error_panic_and_disconnect() {
    use omni_native_runtime::{io::multiplex,task::block_on};
    use super::super::observability::{Observer,Query,DispatchSpan};
    struct Observed {observer:Arc<Observer>,entered:std::sync::mpsc::Sender<()>}
    impl Handler for Observed {
        fn endpoint(&self)->&str {"observed-mux"}
        fn stopping(&self)->bool {false}
        fn open_owner(&self)->Result<OwnerToken> {unreachable!()}
        fn close_owner(&self,_:OwnerToken)->Result<()> {unreachable!()}
        fn observe_rpc(&self,frame:&[u8])->Option<DispatchSpan> {self.observer.dispatch(frame)}
        fn dispatch(self:Arc<Self>,request:ServiceRequest)->executor::Dispatch {
            Box::pin(async move {
                let ServiceRequest::Transfer {request:TransferRequest::PrepareResources {prepare,..}}=request else {panic!("unexpected route")};
                match prepare.receipt_operation {
                    1=>Ok(json!({"ready":true})),
                    2=>Err(crate::types::DataFlowError::Invalid("injected failure".into())),
                    3=>panic!("injected handler panic"),
                    4=>{self.entered.send(()).unwrap();std::future::pending().await},
                    _=>unreachable!()}
            })
        }
    }
    let query=|action:&str|Query {action:action.into(),session:Some("capture".into()),trace_id:None,include_spans:true};
    let observer=Observer::new("observed-mux".into(),1);
    observer.query(query("start"),0,0).unwrap();
    let begin=serde_json::to_vec(&json!({"method":"transfer","request":{"operation":"begin_request",
        "owner":{"epoch":1,"id":1},"request":1,"trace":{"session_id":"s","gc_id":"g"}}})).unwrap();
    let mut link=observer.dispatch(&begin).unwrap();link.success(true);drop(link);
    let directory=tempfile::tempdir().unwrap();let path=directory.path().join("observe-preparation");
    let listener=UnixListener::bind(&path).unwrap();
    let limits=multiplex::Limits {max_in_flight:4,max_frame_bytes:65536,framing_timeout:Duration::from_secs(2)};
    let client=block_on(multiplex::Client::connect(path,limits)).unwrap();let (stream,_)=listener.accept().unwrap();
    let (entered,enter)=std::sync::mpsc::channel();
    let handler=Arc::new(Observed {observer:observer.clone(),entered});
    let server=multiplex::serve(stream,limits,observation_dispatch(handler,Arc::new(omni_native_runtime::io::Semaphore::new(4)),65536)).unwrap();
    let frame=|receipt|serde_json::to_vec(&json!({"method":"transfer","request":{"operation":"prepare_resources",
        "owner":{"epoch":1,"id":1},"request":1,"prepare":{"source_operation":10,"receipt_operation":receipt,
        "source":{"kind":"new_input","page_ids":[],"total_len":1,"kv_end":0},"page_size":1,
        "allocation_budget":0,"prefix":{"kind":"exact","rows":0}}}})).unwrap();
    for receipt in 1..=3 {
        let reply=block_on(client.exchange(frame(receipt)).unwrap()).unwrap().unwrap();
        let reply:Value=serde_json::from_slice(&reply).unwrap();
        assert_eq!(reply["status"],if receipt==1 {"ok"}else{"error"});
    }
    let pending=client.exchange(frame(4)).unwrap();enter.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(observer.query(query("status"),0,0).unwrap()["diagnostics"]["active_spans"],1);
    server.close();block_on(server.join()).unwrap();drop(pending);client.close();
    let end=Instant::now()+Duration::from_secs(2);
    while observer.query(query("status"),0,0).unwrap()["diagnostics"]["active_spans"]!=0 {
        assert!(Instant::now()<end,"disconnected observation did not close");std::thread::yield_now();
    }
    let trace=observer.query(query("traces"),0,0).unwrap();
    let spans=trace["traces"][0]["spans"].as_array().unwrap().iter()
        .filter(|span|span["span_key"]["node"]=="native_rpc.transfer.prepare_resources").collect::<Vec<_>>();
    assert_eq!(spans.len(),4);
    assert_eq!(spans.iter().filter(|span|span["events"][1]["attrs"]["success"]==true).count(),1);
    observer.query(query("stop"),0,0).unwrap();
    assert!(observer.dispatch(&frame(1)).is_none(),"stopped capture must stay disabled");
}
