//! Bounded socket reactor. Connections do not own execution workers; business
//! and control requests have separate connection, queue and worker budgets.
mod connection;
mod executor;
mod socket;
mod owners;
#[cfg(test)] mod tests;

use super::{config::ServiceConfig, protocol::{control_socket, owner_socket, producer_socket, observation_socket}, runtime::ServiceRuntime};
use crate::types::Result;
use connection::{Connection, Phase};
use executor::{Executor, Handler, Lane};
use socket::EndpointLock;
#[cfg(test)] use socket::bind;
#[cfg(test)] use crate::types::DataFlowError;
use std::{collections::BTreeMap, io::Read, os::{fd::AsRawFd,
    unix::net::{UnixListener, UnixStream}}, sync::Arc, time::{Duration, Instant}};

fn connection_budget(lane:Lane)->usize {
    // Producer handshakes complete work submitted over persistent Data sockets.
    // They must have an independent bounded budget or a full idle Data pool
    // can prevent its own physical work from ever starting.
    match lane {Lane::Control=>0,Lane::Data=>1,Lane::Producer=>2,Lane::Observation=>3}
}
const LISTENER_LANES:[Lane;4]=[Lane::Control,Lane::Data,Lane::Producer,Lane::Observation];
const OBSERVATION_SOCKET_MULTIPLIER:usize=4;

pub fn run(config: ServiceConfig) -> Result<()> {
    config.validate()?;
    omni_native_runtime::io::descriptors::prepare_capacity()?;
    // Retain one endpoint lock through socket cleanup and runtime teardown.
    let endpoint = EndpointLock::acquire(&config.socket)?;
    let (data, _data_guard) = endpoint.bind(&config.socket)?;
    let (control, _control_guard) = endpoint.bind(&control_socket(&config.socket))?;
    let (owner, _owner_guard) = endpoint.bind(&owner_socket(&config.socket))?;
    let (producer, _producer_guard) = endpoint.bind(&producer_socket(&config.socket))?;
    let (observation, _observation_guard) = endpoint.bind(&observation_socket(&config.socket))?;
    let runtime = Arc::new(ServiceRuntime::start(config.clone())?);
    runtime.bind_self_runtime();
    let remote=runtime.start_remote()?;
    let result=serve([control, data, producer, observation], owner, runtime.clone(), &config);
    let remote_result=if let Some(remote)=&remote {omni_native_runtime::task::block_on(remote.shutdown())}else{Ok(())};
    drop(remote);
    let drained=omni_native_runtime::task::block_on(runtime.shutdown_background());
    result.and(remote_result).and(drained)
}

fn serve<H: Handler>(listeners: [UnixListener; 4], owner_listener: UnixListener, handler: Arc<H>, config: &ServiceConfig) -> Result<()> {
    let timeout = Duration::from_millis(config.io_timeout_ms);
    let (mut wake, notify) = UnixStream::pair()?;
    wake.set_nonblocking(true)?; notify.set_nonblocking(true)?;
    let notify=Arc::new(notify);
    let capacity=handler.maintenance_events();
    if let Some(events)=&capacity {events.attach_reactor(&notify);}
    let mut capacity_revision=capacity.as_ref().map_or(0,|e|e.pool_observe());
    let executor = Executor::new(handler.clone(), notify, config)?;
    let mut owners = owners::Owners::new(owner_listener, handler.clone(), config);
    let mut connections = BTreeMap::<u64, Connection>::new();
    let mut sequence = 0u64;
    let mut observations:Vec<Arc<omni_native_runtime::io::multiplex::Server>>=Vec::new();
    let observation_admission=Arc::new(omni_native_runtime::io::Semaphore::new(config.max_observations));
    let observation_limits=omni_native_runtime::io::multiplex::Limits {
        max_in_flight:config.max_observations,max_frame_bytes:config.max_frame_bytes,framing_timeout:timeout};
    let observation_dispatch=observation_dispatch(handler.clone(),observation_admission,config.max_frame_bytes);
    // Dynamic model pools register routes after initialization. Keep the one
    // bounded maintenance tick available even when startup routes are empty.
    let mut maintenance=Some(Instant::now());
    let mut last_maintenance_run: Option<Instant> = None;
    let maintenance_min_gap = Duration::from_millis(5);
    loop {
        let mut scratch = [0; 1024];
        while wake.read(&mut scratch).is_ok_and(|n| n != 0) {}
        while let Ok(done) = executor.completed.try_recv() {
            if let Some(connection) = connections.get_mut(&done.id) {
                connection.complete_native(done.bytes, timeout, done.handoff, done.fds);
            }
        }
        let stopping = handler.stopping();
        if stopping {for session in &observations {session.close();}}
        observations.retain(|session|!session.is_finished());
        let now = Instant::now();
        let observed=capacity.as_ref().map_or(0,|e|e.pool_observe());
        let periodic_due = maintenance.is_some_and(|deadline| now >= deadline);
        let event_due = observed != capacity_revision
            && last_maintenance_run.is_none_or(|last| now.duration_since(last) >= maintenance_min_gap);
        if periodic_due || event_due {
            capacity_revision=observed;
            last_maintenance_run = Some(now);
            if !stopping {executor.maintain(handler.clone());}
            maintenance=Some(Instant::now()+Duration::from_millis(config.tiering.as_ref().map_or(100,|c|c.interval_ms)));
        } else if observed != capacity_revision {
            // Coalesce high-frequency pool allocate/free bursts into the next
            // bounded tick instead of spawning 100+ tier ticks/sec on the shared
            // scheduler lock while foreground workers are active.
            if let Some(last) = last_maintenance_run {
                let coalesced = last + maintenance_min_gap;
                if maintenance.is_none_or(|deadline| coalesced < deadline) {
                    maintenance = Some(coalesced);
                }
            }
        }
        owners.maintain(now, stopping);
        connections.retain(|_, c| {
            if stopping && c.reading() { return false; }
            if !c.expired(now) { return true; }
            if c.has_pending_input() { return c.read(timeout); }
            false
        });
        // Deliver shutdown and already-executing responses before exiting.
        if stopping && connections.is_empty() && observations.is_empty() && !executor.pending() { return Ok(()); }
        // Pipelined frames need no new readiness event. Only one request per
        // connection may execute, preserving response order and memory bounds.
        for (id, c) in &mut connections {
            if let Some(frame) = c.frame(timeout) {
                let submitted=c.producer_channel().map_err(crate::types::DataFlowError::from)
                    .and_then(|channel|executor.submit(*id,c.lane,frame,channel));
                if let Err(error) = submitted {
                    let mut bytes = serde_json::to_vec(&crate::protocol::Response::error(&error))?;
                    bytes.push(b'\n'); c.complete(bytes, timeout, false);
                }
            }
        }
        let mut occupied=[0usize;4];
        for connection in connections.values() {occupied[connection_budget(connection.lane)]+=1;}
        occupied[3]=observations.len();
        let max_observation_connections=config.max_connections.saturating_mul(OBSERVATION_SOCKET_MULTIPLIER);
        let capacities=[config.max_control_connections,config.max_connections,config.max_connections,max_observation_connections];
        let mut fds: Vec<_> = listeners.iter().enumerate().map(|(index,listener)| {
            let budget=connection_budget(LISTENER_LANES[index]);
            // Leave excess connections in the bounded kernel backlog. Polling
            // a full listener would spin; accepting then closing loses a frame
            // that the client may already have submitted exactly once.
            libc::pollfd {fd:if stopping || occupied[budget]>=capacities[budget] {-1} else {listener.as_raw_fd()},
                events:libc::POLLIN,revents:0}
        }).collect();
        fds.push(libc::pollfd { fd: wake.as_raw_fd(), events: libc::POLLIN, revents: 0 });
        let mut ids: Vec<_> = connections.keys().copied().collect();
        ids.sort_unstable_by_key(|id| (connections[id].lane, *id));
        fds.extend(ids.iter().map(|id| connections[id].pollfd()));
        let owner_start = fds.len(); fds.extend(owners.pollfds(stopping));
        let deadline = connections.values().filter_map(|c| c.deadline()).chain(owners.deadline()).chain(maintenance).min();
        let millis = deadline.map(|d| d.saturating_duration_since(Instant::now()).as_millis()
            .saturating_add(1).min(i32::MAX as u128) as i32).unwrap_or(-1);
        let count = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, millis) };
        if count < 0 {
            // Resource pressure is not permission to destroy authoritative data.
            if std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
                std::thread::park_timeout(Duration::from_millis(10));
            }
            continue;
        }
        owners.ready(&fds[owner_start..], handler.stopping());
        if !handler.stopping() && fds[3].revents & libc::POLLIN != 0 {
            for _ in 0..32 {
                if observations.len()>=max_observation_connections {break;}
                let Ok((stream,_))=listeners[3].accept() else {break;};
                if let Ok(session)=omni_native_runtime::io::multiplex::serve(stream,observation_limits,observation_dispatch.clone()) {
                    observations.push(session);
                }
            }
        }
        service_ready(&listeners, &fds, &ids, &mut connections, &mut sequence, config);
    }
}

fn service_ready(listeners: &[UnixListener; 4], fds: &[libc::pollfd], ids: &[u64],
    connections: &mut BTreeMap<u64, Connection>, sequence: &mut u64, config: &ServiceConfig) {
    let timeout = Duration::from_millis(config.io_timeout_ms);
    // Reap ready EOF/errors before counting admission capacity. Short-lived
    // clients can close a response socket and reconnect in the same poll turn;
    // accepting first spuriously rejects them against stale connection slots.
    // Executing connections remain owned until completion, even after peer EOF.
    for (id, fd) in ids.iter().zip(&fds[listeners.len()+1..]) {
        let c = connections.get_mut(id).unwrap();
        if fd.revents & (libc::POLLERR | libc::POLLNVAL) != 0 {
            connections.remove(id); continue;
        }
        let live = match c.phase {
            Phase::Reading if fd.revents & (libc::POLLIN | libc::POLLHUP) != 0 => c.read(timeout),
            Phase::Writing { .. } if fd.revents & (libc::POLLOUT | libc::POLLHUP) != 0 => c.write(timeout),
            _ => true,
        };
        if !live { connections.remove(id); }
    }
    let capacities = [config.max_control_connections, config.max_connections, config.max_connections, config.max_connections];
    for (index, listener) in listeners.iter().enumerate() {
        if index==3 || fds[index].revents & libc::POLLIN == 0 { continue; }
        let lane = LISTENER_LANES[index];
        let same_budget=|candidate:Lane| connection_budget(candidate)==connection_budget(lane);
        let mut count = connections.values().filter(|c|same_budget(c.lane)).count();
        for _ in 0..32 {
            if count >= capacities[index] {
                connections.retain(|_, c| !same_budget(c.lane) || !c.idle_eof());
                count = connections.values().filter(|c|same_budget(c.lane)).count();
            }
            if count >= capacities[index] { break; }
            let Ok((stream, _)) = listener.accept() else { break; };
            if stream.set_nonblocking(true).is_err() { continue; }
            let Some(next) = sequence.checked_add(1) else { continue; };
            *sequence = next; count += 1;
            let frame_limit = if matches!(lane,Lane::Control|Lane::Observation) { config.max_frame_bytes.min(65536) } else { config.max_frame_bytes };
            connections.insert(*sequence, Connection::new(stream, lane, frame_limit, timeout));
        }
    }
}

// Keep these boundaries small: the caller is already an owned continuation.
// Generic closures permit deterministic tests of the exact production boundary.
fn decode_observation_owned<T>(decode:impl FnOnce()->serde_json::Result<T>,closed:impl FnOnce()->bool)->Result<T> {
    let decoded=std::panic::catch_unwind(std::panic::AssertUnwindSafe(decode))
        .map_err(|_|crate::types::DataFlowError::Stopping)?;
    // The former decode await repolled disconnect before consuming its result.
    if closed() {return Err(crate::types::DataFlowError::Stopping);}
    Ok(decoded?)
}
fn encode_observation_owned(encode:impl FnOnce()->serde_json::Result<Vec<u8>>)->std::io::Result<Vec<u8>> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(encode))
        .map_err(|_|std::io::Error::other("native response encoding stopped"))?
        .map_err(std::io::Error::other)
}

/// Read-only subscribers may end on transport loss; the authoritative transfer
/// ledger and its physical jobs are independent of these waiting futures.
fn observation_dispatch<H:Handler>(handler:Arc<H>,admission:Arc<omni_native_runtime::io::Semaphore>,request_limit:usize)
    ->omni_native_runtime::io::multiplex::Dispatch {
    Arc::new(move |frame,disconnect| {
        let handler=handler.clone();let admission=admission.clone();
        Box::pin(async move {
            // Keep the disconnect race inside the owned continuation: moving
            // only handler.dispatch would let a queued, unadmitted request run
            // after its observer disconnected. The original permit/race remain
            // one unit, with no second request or physical-completion authority.
            omni_native_runtime::task::submit_owned(async move {
            let dispatch_disconnect=disconnect.clone();
            let pending=omni_native_runtime::task::catch_unwind(async move {
                if frame.len()>request_limit {return Err(crate::types::DataFlowError::Invalid("observation request frame bound".into()));}
                let _permit=admission.acquire_owned().await.map_err(|_|crate::types::DataFlowError::Stopping)?;
                if handler.stopping() {return Err(crate::types::DataFlowError::Stopping);}
                // Reuse the same bounded observer as ordinary RPC dispatch.
                // This starts after admission and ends at handler completion;
                // it does not include socket/permit waiting or encode time.
                // On decode failure, panic or disconnect, Drop closes it as
                // unsuccessful without owning or changing resource cleanup.
                let mut observation=handler.observe_rpc(&frame);
                let frame_len=frame.len();
                // Already polling on the shared owned continuation, not IO readiness.
                // Match the former decode-task panic/drop disposition (Stopping).
                let request=decode_observation_owned(|| {
                    let request=serde_json::from_slice::<super::protocol::ServiceRequest>(&frame);
                    drop(frame);request
                },||dispatch_disconnect.is_closed())?;
                let preparation=matches!(&request,
                    super::protocol::ServiceRequest::Transfer {
                        request: super::transfers::TransferRequest::PrepareResources {..}
                            | super::transfers::TransferRequest::PrepareCheckpointResources {..}
                            | super::transfers::TransferRequest::AcquireCheckpointStaging {..}
                            | super::transfers::TransferRequest::NextCheckpointStaging {..}
                            | super::transfers::TransferRequest::WaitServingDrained {..}
                    }
                    | super::protocol::ServiceRequest::AcquireRequestResources {..}
                );
                if !preparation && frame_len>65536 {return Err(crate::types::DataFlowError::Invalid("observation request frame bound".into()));}
                use super::protocol::ObservationReply;
                let result=match request {
                    request @ (super::protocol::ServiceRequest::Transfer {
                        request: super::transfers::TransferRequest::PrepareResources {..}
                            | super::transfers::TransferRequest::PrepareCheckpointResources {..}
                            | super::transfers::TransferRequest::AcquireCheckpointStaging {..}
                            | super::transfers::TransferRequest::NextCheckpointStaging {..}
                            | super::transfers::TransferRequest::WaitServingDrained {..}
                    }
                        | super::protocol::ServiceRequest::AcquireRequestResources {..})=>handler.dispatch_observation(request).await,
                    super::protocol::ServiceRequest::ObserveTensorProducer {owner,request,operation,wait_ms}=>handler.observe_tensor_producer(owner,request,operation,wait_ms).await.map(ObservationReply::Fields),
                    super::protocol::ServiceRequest::ObserveOperations {owner,request,operations,wait_ms,native_completion}=>handler.observe_operations(owner,request,operations,wait_ms,native_completion).await,
                    super::protocol::ServiceRequest::ObserveRequestRelease {owner,request,wait_ms}=>handler.observe_request_release(owner,request,wait_ms).await.map(ObservationReply::Fields),
                    _=>return Err(crate::types::DataFlowError::Invalid("only observations and resource preparation are allowed on multiplex socket".into())),
                };
                if let Some(span)=&mut observation {span.success(result.is_ok());}
                result
            });
            let mut pending=std::pin::pin!(pending);
            let mut disconnected=std::pin::pin!(disconnect.cancelled());
            let result=std::future::poll_fn(|cx| {
                use std::future::Future;
                if disconnected.as_mut().poll(cx).is_ready() {return std::task::Poll::Ready(Ok(Err(crate::types::DataFlowError::Stopping)));}
                pending.as_mut().poll(cx)
            }).await.unwrap_or_else(|_|Err(crate::types::DataFlowError::Quarantined("RPC observation panicked".into())));
            // Encoding and reply destruction remain on this owned CPU task.
            // Preserve the former encoding task's panic-to-IO-error contract.
            encode_observation_owned(move ||match result {
                Ok(data)=>serde_json::to_vec(&crate::protocol::Response::Ok {data}),
                Err(error)=>serde_json::to_vec(&crate::protocol::Response::error(&error)),
            })
            }).map_err(std::io::Error::other)?
                .await.ok_or_else(||std::io::Error::other("native observation dispatch stopped"))?
        })
    })
}
