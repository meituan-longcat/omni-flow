//! Native document replicas. The small Redis head orders visibility and owner
//! handoff; immutable object bytes remain locally owned until replica ACK.
//! This is metadata only: page pins and physical fences belong to ReplicaStore.
use super::*;
use super::state::State;
use crate::service::remote::{PeerAllowlist,RemoteConfig,SessionRead,SessionRequest};
use super::super::MAX_ATOMIC_COMMAND_BYTES as LIMIT;
#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Route {pub provider:String,pub epoch:u64,pub revision:u64,pub nonce:String}
#[derive(Clone)]
pub(crate) struct Host {pub config:RemoteConfig,pub allowlist:Arc<PeerAllowlist>,pub provider:String,pub epoch:u64}
struct Pending {announced:std::sync::atomic::AtomicBool,sync_active:std::sync::atomic::AtomicUsize,key:String,route:String,image:Arc<State>,base_revision:u64,changes:Arc<[SessionChange]>,bytes:usize}
#[derive(Default)]
pub(crate) struct Local {
    host:Option<Host>,pending:BTreeMap<String,Arc<Pending>>,bytes:usize,changed:Arc<omni_native_runtime::io::Notify>,
    peak_bytes:usize,budget_retries:u64,budget_recoveries:u64,budget_recovery_ns:u64,max_budget_recovery_ns:u64,
    sync_attempts:u64,overlapping_sync_attempts:u64,
}
// An exact pending revision has one replication owner. The claim lives in
// the native owned IO task, not in its cancellable caller's observing Future.
struct SyncClaim {
    pending: Arc<Pending>,
    changed: Arc<omni_native_runtime::io::Notify>,
}
impl Drop for SyncClaim {
    fn drop(&mut self) {
        self.pending.sync_active.store(0, std::sync::atomic::Ordering::Release);
        self.changed.notify_waiters();
    }
}
/// Serialized session metadata: a full snapshot or revision delta, not media.
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SessionWireDocument {pub header:Option<String>,pub revision:u64,pub base:Option<u64>,pub objects:BTreeMap<String,Option<Arc<str>>>}
fn document_from_state(image:&State,base:Option<&State>)->SessionWireDocument {
    let mut objects=BTreeMap::new();
    for (key,value) in &image.objects {if base.is_none_or(|base|base.objects.get(key)!=Some(value)) {objects.insert(key.clone(),Some(value.clone()));}}
    if let Some(base)=base {for key in base.objects.keys() {if !image.objects.contains_key(key) {objects.insert(key.clone(),None);}}}
    SessionWireDocument {header:image.header.clone(),revision:image.revision,base:base.map(|base|base.revision),objects}
}
impl Pending {
    fn document(&self,known_revision:Option<u64>)->SessionWireDocument {
        let objects=if known_revision==Some(self.image.revision) {BTreeMap::new()}
            else if known_revision==Some(self.base_revision) {
                self.changes.iter().map(|change|(change.key.clone(),change.new.clone())).collect()
            } else {return document_from_state(&self.image,None);};
        SessionWireDocument {header:self.image.header.clone(),revision:self.image.revision,base:known_revision,objects}
    }
}
fn check_peer_document_budget(image:&State,prior:&State)->Result<()> {
    // The escape bound is sufficient, not necessary. Large normal UTF-8
    // documents must not fail merely because every byte could be a control
    // character. Count the actual wire without allocating a second payload.
    let upper=image.bytes().saturating_add(prior.bytes()).saturating_mul(6)
        .saturating_add(image.objects.len().saturating_add(prior.objects.len()).saturating_mul(8)).saturating_add(128);
    if upper<=LIMIT {return Ok(());}
    struct Counter(usize);
    impl std::io::Write for Counter {
        fn write(&mut self,bytes:&[u8])->std::io::Result<usize> {
            self.0=self.0.saturating_add(bytes.len());
            if self.0>LIMIT {return Err(std::io::Error::other("session peer encoding budget"));}
            Ok(bytes.len())
        }
        fn flush(&mut self)->std::io::Result<()> {Ok(())}
    }
    for base in [None,Some(prior),Some(image)] {
        let mut counter=Counter(0);
        let result=serde_json::to_writer(&mut counter,&document_from_state(image,base));
        if counter.0>LIMIT {return Err(DataFlowError::Capacity("session peer encoding budget".into()));}
        result?;
    }
    Ok(())
}
impl RedisMetadata {
    pub fn session_metadata_publication_diagnostics(&self)->serde_json::Value {
        let local=self.local_sessions.lock();
        json!({"pending":local.pending.len(),"bytes":local.bytes,"peak_bytes":local.peak_bytes,"capacity_bytes":LIMIT,
            "budget_retries":local.budget_retries,"completed_budget_recoveries":local.budget_recoveries,
            "budget_recovery_ms":local.budget_recovery_ns as f64/1e6,"max_budget_recovery_ms":local.max_budget_recovery_ns as f64/1e6,
            "sync_attempts":local.sync_attempts,"overlapping_sync_attempts":local.overlapping_sync_attempts})
    }
    pub(crate) fn configure_session_host(&self,config:RemoteConfig,provider:String,epoch:u64)->Result<()> {
        let allowlist=PeerAllowlist::from_static(&config.allowed_peers);
        self.configure_session_host_with_allowlist(config,allowlist,provider,epoch)
    }
    pub(crate) fn configure_session_host_with_allowlist(&self,config:RemoteConfig,allowlist:Arc<PeerAllowlist>,provider:String,epoch:u64)->Result<()> {
        config.validate()?;
        if epoch==0 || provider.parse::<std::net::SocketAddr>().is_err() {return Err(DataFlowError::Invalid("session host identity".into()));}
        let mut local=self.local_sessions.lock();
        if local.host.is_some() {return Err(DataFlowError::Invalid("session host already configured".into()));}
        local.host=Some(Host {config,allowlist,provider,epoch});Ok(())
    }
    pub(crate) fn share_session_replicas(&mut self,source:&Self) {self.local_sessions=source.local_sessions.clone();self.session_replicas=source.session_replicas.clone();}
    pub(crate) fn local_session_publication(&self)->bool {!self.is_local() && self.local_sessions.lock().host.is_some()}
    fn session_pending(&self,request:&SessionRead)->Result<Arc<Pending>> {
        // Retain the exact publication owner, then release the registry lock
        // before constructing wire data. Concurrent ACK cannot invalidate it.
        let pending=self.local_sessions.lock().pending.get(&request.nonce).cloned()
            .ok_or_else(||DataFlowError::Stale("session replica already synchronized or superseded".into()))?;
        if pending.key!=request.key || pending.image.revision!=request.revision {return Err(DataFlowError::Stale("session replica version identity".into()));}
        Ok(pending)
    }
    pub(crate) fn session_document(&self,request:&SessionRead)->Result<SessionWireDocument> {
        Ok(self.session_pending(request)?.document(request.known_revision))
    }

    pub(super) async fn fetch_session_document(&self,key:&str,route:&str,previous:Option<&Arc<State>>)->Result<Arc<State>> {
        let route:Route=serde_json::from_str(route)?;
        let request=SessionRead {key:key.into(),nonce:route.nonce,revision:route.revision,known_revision:previous.map(|base|base.revision)};
        let host=self.local_sessions.lock().host.clone().ok_or_else(||DataFlowError::Metadata("native session peer transport unavailable".into()))?;
        if route.provider==host.provider && route.epoch==host.epoch {
            // The exact publication already owns a complete typed image. The
            // caller still validates its header/revision against Redis; sharing
            // metadata never grants physical page access or extends a lease.
            return Ok(self.session_pending(&request)?.image.clone());
        }
        let image={
            let address=route.provider.parse::<std::net::SocketAddr>().map_err(|_|DataFlowError::Metadata("session provider address".into()))?;
            if !host.allowlist.contains(&address.ip()) {return Err(DataFlowError::Invalid("session provider outside trusted peers".into()));}
            let token=std::env::var(&host.config.token_env).map_err(|_|DataFlowError::Invalid("session peer secret absent".into()))?;
            crate::service::remote::connect_session(address,&SessionRequest {namespace:host.config.namespace,token,
                provider:route.provider,epoch:route.epoch,session_state:request},Duration::from_millis(host.config.handshake_ms)).await?
        };
        if image.revision!=route.revision {return Err(DataFlowError::Stale("session peer revision".into()));}
        let mut objects=match image.base {
            Some(revision)=>previous.filter(|base|base.revision==revision).ok_or_else(||DataFlowError::Stale("session delta base".into()))?.objects.clone(),
            None=>BTreeMap::new(),
        };
        for (key,value) in image.objects {if let Some(value)=value {objects.insert(key,value);} else {objects.remove(&key);}}
        Ok(Arc::new(State {header:image.header,revision:image.revision,objects}))
    }
    pub(super) async fn publish_session_local(&self,key:&str,old:Option<&str>,new:&str,changes:&[SessionChange])->Result<String> {
        let metadata=self.clone();let key=key.to_owned();let old=old.map(str::to_owned);let new=new.to_owned();let changes=changes.to_vec();
        omni_native_runtime::io::submit(async move {metadata.publish_session_owned(&key,old.as_deref(),&new,&changes).await})?.await
            .ok_or_else(||DataFlowError::Quarantined("session publication IO owner stopped".into()))?
    }
    async fn publish_session_owned(&self,key:&str,old:Option<&str>,new:&str,changes:&[SessionChange])->Result<String> {
        let prior=self.read_session_state(key).await?;
        if prior.header.as_deref()!=old {return Err(DataFlowError::Stale("session head changed before preparation".into()));}
        let revision=prior.revision.checked_add(1).filter(|n|*n<=999_999_999_999_999).ok_or_else(||DataFlowError::Exhausted("session revision".into()))?;
        let mut objects=prior.objects.clone();let mut seen=HashSet::new();
        for change in changes {
            let name=Some(change.key.as_str()).filter(|s|!s.is_empty()).ok_or_else(||DataFlowError::Invalid("session object key".into()))?;
            if !seen.insert(name) || objects.get(name).map(|s|s.as_ref())!=change.old.as_deref() {return Err(DataFlowError::Stale("session object base".into()));}
            if let Some(value)=&change.new {objects.insert(name.into(),value.clone());} else {objects.remove(name);}
        }
        let image=Arc::new(State {header:Some(new.into()),revision,objects});
        check_peer_document_budget(&image,&prior)?;
        // The validated mutation is already the delta. Keep its shared byte
        // owners through ACK rather than rediscovering it from full images.
        let changes:Arc<[SessionChange]>=changes.iter().filter(|change|change.old!=change.new).cloned().collect::<Vec<_>>().into();
        let delta_bytes=changes.iter().map(|change|change.key.len()+std::mem::size_of::<SessionChange>()+change.old.as_ref().map_or(0,|value|value.len())).sum::<usize>();
        // Only the prior revision and exact changed old bytes are needed for
        // replica CAS/deltas. Unchanged bytes already belong to the new image.
        let base_revision=prior.revision;drop(prior);
        static NEXT:std::sync::atomic::AtomicU64=std::sync::atomic::AtomicU64::new(1);
        let number=NEXT.try_update(std::sync::atomic::Ordering::Relaxed,std::sync::atomic::Ordering::Relaxed,|n|n.checked_add(1)).map_err(|_|DataFlowError::Exhausted("session replica identity".into()))?;
        let nonce={let local=self.local_sessions.lock();let host=local.host.as_ref().ok_or_else(||DataFlowError::Invalid("session host absent".into()))?;format!("{}:{}:{number}",host.provider,host.epoch)};
        let changed=self.local_sessions.lock().changed.clone();
        let admission_started=std::time::Instant::now();let mut recovered_budget=false;
        let pending=loop {
            // Subscribe before checking the existing budget. Announcements and
            // replication releases wake this owned Future, never a new thread.
            let ready=changed.notified();tokio::pin!(ready);ready.as_mut().enable();
            let announced={let mut local=self.local_sessions.lock();
                let host=local.host.as_ref().ok_or_else(||DataFlowError::Invalid("session transport absent".into()))?;
                let route=serde_json::to_string(&Route {provider:host.provider.clone(),epoch:host.epoch,revision,nonce:nonce.clone()})?;
                let bytes=image.bytes()+key.len()+route.len()+delta_bytes;
                if bytes>LIMIT {
                    return Err(DataFlowError::Capacity("session peer encoding budget".into()));
                }
                if local.bytes.checked_add(bytes).is_some_and(|n|n<=LIMIT) && local.pending.len()<256 {
                    let pending=Arc::new(Pending {announced:std::sync::atomic::AtomicBool::new(false),sync_active:Default::default(),key:key.into(),route,image:image.clone(),base_revision,changes:changes.clone(),bytes});
                    local.bytes+=bytes;local.peak_bytes=local.peak_bytes.max(local.bytes);local.pending.insert(nonce.clone(),pending.clone());break pending;
                }
                local.budget_retries=local.budget_retries.saturating_add(1);recovered_budget=true;
                local.pending.values().any(|p|p.announced.load(std::sync::atomic::Ordering::Acquire))
            };
            // Reuse the same exact-revision replication/ACK path as maintenance.
            // Only confirmed replication can release its metadata budget.
            if announced {self.sync_session_updates().await?;} else {ready.await;}
        };
        if recovered_budget {
            let nanos=admission_started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            let mut local=self.local_sessions.lock();local.budget_recoveries=local.budget_recoveries.saturating_add(1);
            local.budget_recovery_ns=local.budget_recovery_ns.saturating_add(nanos);local.max_budget_recovery_ns=local.max_budget_recovery_ns.max(nanos);
            drop(local);
            if crate::util::ttft_diagnostics_enabled() {
                eprintln!("[ttft.v2.session.budget] key={key} revision={revision} wait_ms={:.3}",nanos as f64/1_000_000.);
            }
        }
        let mut command=redis::cmd("EVALSHA");command.arg(super::super::pool::session_announce_script().get_hash()).arg(3).arg(key).arg(format!("revision:{key}")).arg(format!("route:{key}"))
            .arg(if old.is_some() {"1"} else {"0"}).arg(old.unwrap_or("")).arg(base_revision).arg(new).arg(revision).arg(&pending.route);
        let result=self.run_commands(vec![command]).await;
        // An ambiguous reply must retain the local image: another process may
        // already have observed its head. Background replication reconciles it.
        pending.announced.store(true,std::sync::atomic::Ordering::Release);
        changed.notify_waiters();
        match result {
            Ok(mut replies)=>{
                let value=replies.remove(0).extract_error().map_err(|e|DataFlowError::Metadata(e.to_string()))?;
                let reply:String=redis::from_redis_value(&value).map_err(|e|DataFlowError::Metadata(e.to_string()))?;
                if reply!="ok" {self.remove_session_pending(&nonce);return Err(DataFlowError::Stale("session head CAS changed".into()));}
                // Once the new head is visible, older local routes can only
                // produce a retry. Their bytes are included in the new image.
                let mut local=self.local_sessions.lock();
                let old=local.pending.iter().filter(|(id,p)|*id!=&nonce && p.key==key && p.image.revision<revision).map(|(id,_)|id.clone()).collect::<Vec<_>>();
                for id in old {if let Some(p)=local.pending.remove(&id) {local.bytes-=p.bytes;}}
                drop(local);changed.notify_waiters();
                Ok(reply)
            },Err(error)=>Err(error),
        }
    }
    fn remove_session_pending(&self,nonce:&str) {
        let changed={let mut local=self.local_sessions.lock();
            if let Some(pending)=local.pending.remove(nonce) {local.bytes-=pending.bytes;}
            local.changed.clone()};
        changed.notify_waiters();
    }
    /// One bounded wave on the existing native maintenance lane. Failed IO keeps
    /// the exact local image and is retried; no successful publication is lost.
    pub(crate) async fn sync_session_updates(&self)->Result<bool> {
        if self.is_local() {return Ok(false);}
        let changed = self.local_sessions.lock().changed.clone();
        loop {
            // Subscribe before inspecting claims: completion may race this scan.
            let ready = changed.notified();
            tokio::pin!(ready);
            ready.as_mut().enable();
            let next = {
                let mut local = self.local_sessions.lock();
                let next = local.pending.iter().find(|(_, pending)| {
                    pending.announced.load(std::sync::atomic::Ordering::Acquire)
                        && pending.sync_active.load(std::sync::atomic::Ordering::Acquire) == 0
                }).map(|(nonce, pending)| (nonce.clone(), pending.clone()));
                if let Some((_, pending)) = &next {
                    // All claim acquisitions use this shared registry lock.
                    pending.sync_active.store(1, std::sync::atomic::Ordering::Release);
                    local.sync_attempts = local.sync_attempts.saturating_add(1);
                } else if !local.pending.values().any(|p| p.announced.load(std::sync::atomic::Ordering::Acquire)) {
                    return Ok(false);
                }
                next
            };
            if let Some((nonce, pending)) = next {
                let claim = SyncClaim { pending: pending.clone(), changed: changed.clone() };
                let metadata = self.clone();
                // A dropped observer must not release the claim while Redis IO
                // still owns a connection or can apply a mutation. Error retains
                // the pending image; claim drop wakes another attempt to retry.
                omni_native_runtime::io::submit(async move {
                    let _claim = claim;
                    metadata.replicate_session(&pending.key, &pending.route,
                        &pending.image, Some((pending.base_revision, &pending.changes))).await?;
                    metadata.remove_session_pending(&nonce);
                    Ok::<(), DataFlowError>(())
                })?.await.ok_or_else(|| DataFlowError::Quarantined("session replication IO owner stopped".into()))??;
                return Ok(self.local_sessions.lock().pending.values()
                    .any(|p| p.announced.load(std::sync::atomic::Ordering::Acquire)));
            }
            // Every announced record is already in flight. Do not spin or
            // perform a duplicate IO merely to recover the admission budget.
            ready.await;
        }
    }
    pub(super) async fn ensure_session_replica(&self,key:&str)->Result<()> {
        let mut cmd=redis::cmd("GET");cmd.arg(format!("route:{key}"));
        let value=self.run_commands(vec![cmd]).await?.remove(0).extract_error().map_err(|e|DataFlowError::Metadata(e.to_string()))?;
        let route:Option<String>=redis::from_redis_value(&value).map_err(|e|DataFlowError::Metadata(e.to_string()))?;
        if let Some(route)=route {let image=self.read_session_state(key).await?;self.replicate_session(key,&route,&image,None).await?;}Ok(())
    }
    async fn replicate_session(&self,key:&str,route:&str,image:&State,base:Option<(u64,&[SessionChange])>)->Result<()> {
        for _ in 0..8 {
            // Read only the stored replica, never mistake a newer logical head
            // for a version whose object table has already arrived.
            let mut read=redis::cmd("EVALSHA");read.arg(pool::session_replica_read_script().get_hash()).arg(2)
                .arg(format!("stored-revision:{key}")).arg(format!("state:{key}")).arg(base.map(|(revision,_)|revision.to_string()).unwrap_or_default());
            let value=self.run_commands(vec![read]).await?.remove(0).extract_error().map_err(|e|DataFlowError::Metadata(e.to_string()))?;
            let (revision,rows):(u64,Option<BTreeMap<String,String>>)=redis::from_redis_value(&value).map_err(|e|DataFlowError::Metadata(e.to_string()))?;
            if revision>=image.revision {return Ok(());}
            let recovered;
            let changes=if let Some(rows)=rows {
                let rows:BTreeMap<String,Arc<str>>=rows.into_iter().map(|(k,v)|(k,Arc::from(v))).collect();
                let mut changes=Vec::new();
                for (name,value) in &image.objects {if rows.get(name).map(|s|s.as_ref())!=Some(value.as_ref()) {changes.push(SessionChange {key:name.clone(),old:rows.get(name).cloned(),new:Some(value.clone())});}}
                for (name,value) in &rows {if !image.objects.contains_key(name) {changes.push(SessionChange {key:name.clone(),old:Some(value.clone()),new:None});}}
                recovered=changes;recovered.as_slice()
            } else {
                base.filter(|(base,_)|*base==revision).ok_or_else(||DataFlowError::Metadata("replica base absent".into()))?.1
            };
            // Replication owns only the object delta; the announcement CAS
            // already published the authoritative header. Send the existing
            // journal bytes directly, preserving exact old-value validation.
            let payload=wire::encode_replica(revision,image.revision,changes)?;
            let mut cmd=redis::cmd("EVALSHA");cmd.arg(pool::session_replicate_script().get_hash()).arg(6).arg(format!("state:{key}")).arg(format!("events:{key}"))
                .arg(format!("event-bytes:{key}")).arg(format!("stored-revision:{key}")).arg(format!("route:{key}")).arg(format!("revision:{key}"))
                .arg(payload).arg(revision).arg(image.revision).arg(route);
            let value=self.run_commands_bounded(vec![cmd],MAX_ATOMIC_COMMAND_BYTES).await?.remove(0).extract_error().map_err(|e|DataFlowError::Metadata(e.to_string()))?;
            let reply:String=redis::from_redis_value(&value).map_err(|e|DataFlowError::Metadata(e.to_string()))?;
            if reply=="ok" || reply=="superseded" {return Ok(());}
            if reply=="pending" {return Err(DataFlowError::Busy("session announcement completion is uncertain".into()));}
        }Err(DataFlowError::Busy("session replica kept advancing".into()))
    }
}

#[cfg(test)]
#[path="local_tests.rs"]
mod tests;
