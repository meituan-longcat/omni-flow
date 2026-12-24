//! Shared session publication transport. Schema adapters supply immutable
//! metadata and exact page capabilities; this layer owns Redis command framing.
use super::*;
use std::collections::BTreeMap;
pub(super) use super::leases::LeaseGroup;
/// Content ownership is independent of a physical replica and survives tier
/// relocation. Tokens belong to the same durable session CAS as its manifest.
#[derive(Clone,Debug,Serialize)]
pub(super) struct ContentLeaseGroup {pub keys:Vec<String>,pub pages:Vec<String>}

/// Typed in-process immutable-object update. Encoded bytes are shared across
/// the IO owner and local replica; conversion to wire happens only at transport.
#[derive(Clone,Serialize)]
pub(super) struct SessionChange {pub key:String,pub old:Option<Arc<str>>,pub new:Option<Arc<str>>}
impl SessionChange {
    pub(super) fn new(key:&str,old:Option<&str>,new:Option<&str>)->Self {
        Self {key:key.into(),old:old.map(Arc::from),new:new.map(Arc::from)}
    }
}
/// Effects belonging to one session version. Page preparation happens before
/// visibility; ordinary reader ownership changes only at the final CAS.
#[derive(Default)]
pub(super) struct SessionEffects<'a> {
    pub(super) acquire: &'a [LeaseGroup],
    pub(super) release: &'a [LeaseGroup],
    pub(super) retain: &'a [ContentLeaseGroup],
    pub(super) release_content: &'a [ContentLeaseGroup],
    pub(super) changes: &'a [SessionChange],
    pub(super) dead: Option<serde_json::Value>,
}
pub(super) fn scoped_session_document_key(
    namespace: &str,
    domain: &str,
    kind: &str,
    identity: &(impl Serialize + ?Sized),
) -> Result<String> {
    Ok(format!(
        "{}:{}:{}",
        domain_prefix(namespace, domain),
        kind,
        key_fragment(&serde_json::to_vec(identity)?)
    ))
}

impl RedisMetadata {
    /// Verify that a versioned session/checkpoint handle belongs to this
    /// metadata instance's lease authority, optionally checking its request scope.
    pub(super) fn check_session_authority(
        &self,
        authority: &Arc<()>,
        scope: Option<&crate::lifecycle::RequestScope>,
        stale_message: &str,
    ) -> Result<()> {
        if let Some(scope) = scope {
            scope.check()?;
        }
        if !Arc::ptr_eq(&self.lease_authority, authority) {
            return Err(DataFlowError::Stale(stale_message.into()));
        }
        Ok(())
    }

    /// Derive a domain-scoped Redis key for a versioned session/checkpoint
    /// manifest document while preserving the domain's hash tag.
    pub(super) fn scoped_session_document_key(
        &self,
        domain: &str,
        kind: &str,
        identity: &(impl Serialize + ?Sized),
    ) -> Result<String> {
        if kind == "checkpoint" {
            if let Some(scope) = self.session_scope.as_deref() {
                let scoped_kind = format!("{kind}:v:{scope}");
                return scoped_session_document_key(&self.namespace, domain, &scoped_kind, identity);
            }
        }
        scoped_session_document_key(&self.namespace, domain, kind, identity)
    }

    /// Read a versioned session/checkpoint document and enforce `max_bytes`.
    pub(super) async fn read_bounded_session_document(
        &self,
        key: &str,
        max_bytes: usize,
        oversize_error: impl FnOnce() -> DataFlowError,
    ) -> Result<Option<String>> {
        let Some(raw) = self.read_session_document(key).await? else {
            return Ok(None);
        };
        if raw.len() > max_bytes {
            return Err(oversize_error());
        }
        Ok(Some(raw))
    }

    pub(super) fn content_groups(&self,pages:&[PageIdentity],token:&str)->Result<Vec<ContentLeaseGroup>> {
        if token.len()!=32 || !token.bytes().all(|v|v.is_ascii_hexdigit()) || pages.len()>crate::global_param::limits::MAX_SEQUENCE_PAGES {
            return Err(DataFlowError::Invalid("content lease token/page bound".into()));
        }
        let mut groups=BTreeMap::<Vec<String>,std::collections::BTreeSet<Vec<String>>>::new();
        for page in pages {let keys=self.page_keys(page)?;groups.entry(keys[..2].to_vec()).or_default().insert(keys[2..].to_vec());}
        let mut result=Vec::new();
        for (base,pages) in groups {
            let pages=pages.into_iter().collect::<Vec<_>>();
            for chunk in pages.chunks(crate::global_param::limits::DEFAULT_WIRE_BATCH_ROWS) {
                let mut keys=base.clone();for page in chunk {keys.extend(page.iter().cloned());}
                result.push(ContentLeaseGroup {keys,pages:vec![token.to_owned();chunk.len()]});
            }
        }
        Ok(result)
    }
    pub(super) async fn session_command(&self,key:&str,op:&str,old:Option<&str>,new:Option<&str>,effects:SessionEffects<'_>)->Result<String> {
        if let Some(local)=self.local_state() {return local.lock().session_transaction(key,op,old,new,effects);}
        let SessionEffects {acquire,release,retain,release_content,changes,dead}=effects;
        // Commit and writer retirement both replace the exact header and apply
        // object deltas. Without lease or liveness effects they share the same
        // owned publication/CAS/replication protocol. Retirement's caller has
        // already proved writer drain; no physical resource fence is removed.
        if matches!(op,"commit"|"retire") && acquire.is_empty() && release.is_empty() && retain.is_empty() && release_content.is_empty() && dead.is_none() && self.local_session_publication() {
            return self.publish_session_local(key,old,new.ok_or_else(||DataFlowError::Invalid("session candidate absent".into()))?,changes).await;
        }
        // Read/lease-only operations validate the authoritative head and exact
        // page capabilities; they do not need the replicated object table.
        let needs_objects= !matches!(op,"snapshot"|"release"|"cleanup") || !changes.is_empty();
        if needs_objects && self.local_session_publication() {self.ensure_session_replica(key).await?;}
        self.session_atomic(key,op,old,new,acquire,release,retain,release_content,dead,changes).await
    }
    async fn session_atomic(&self,key:&str,op:&str,old:Option<&str>,new:Option<&str>,acquire:&[LeaseGroup],release:&[LeaseGroup],retain:&[ContentLeaseGroup],release_content:&[ContentLeaseGroup],dead:Option<serde_json::Value>,changes:&[SessionChange])->Result<String> {
        let trace=std::env::var_os("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").as_deref()==Some(std::ffi::OsStr::new("1"));
        let started=Instant::now();
        let mut keys=state::keys(key).to_vec();
        let mut seen=keys.iter().cloned().collect::<HashSet<_>>();
        for group in acquire.iter().chain(release) {
            for item in &group.keys {if seen.insert(item.clone()) {keys.push(item.clone());}}
        }
        for group in retain.iter().chain(release_content) {
            for item in &group.keys {if seen.insert(item.clone()) {keys.push(item.clone());}}
        }
        if let Some(dead)=&dead {
            for item in dead["live_keys"].as_array().unwrap() {
                let item=item.as_str().unwrap();
                if seen.insert(item.to_owned()) {keys.push(item.to_owned());}
            }
        }
        // Keys already travel in EVAL's KEYS. Encode their one-based indices
        // once; reader proofs are reused in both passes of the atomic validator.
        let positions=keys.iter().enumerate().map(|(i,key)|(key.as_str(),i+1)).collect::<std::collections::HashMap<_,_>>();
        let wire=|groups:&[LeaseGroup]| groups.iter().map(|group|json!({
            "keys":group.keys.iter().map(|key|positions[key.as_str()]).collect::<Vec<_>>(),"pages":group.pages
        })).collect::<Vec<_>>();
        let content_wire=|groups:&[ContentLeaseGroup]| groups.iter().map(|group|json!({
            "keys":group.keys.iter().map(|key|positions[key.as_str()]).collect::<Vec<_>>(),"pages":group.pages
        })).collect::<Vec<_>>();
        let mut wire_sizes=wire::WireSizes::default();
        let payload=wire::encode(json!({"op":op,"old":old,"new":new,"acquire":wire(acquire),"release":wire(release),"retain":content_wire(retain),"release_content":content_wire(release_content),"dead":dead,"blocks":changes}),trace.then_some(&mut wire_sizes))?;
        let wired=Instant::now();
        let payload_bytes=payload.len();let key_count=keys.len();
        if payload.len()>super::MAX_ATOMIC_COMMAND_BYTES {return Err(DataFlowError::Invalid("joint manifest payload bound".into()));}
        let cmd=if payload.len()<=256*1024 {
            let mut command=redis::cmd("EVALSHA");command.arg(super::pool::joint_session_script().get_hash()).arg(keys.len()).arg(keys).arg(format!("joint_{op}")).arg(payload);command
        } else {
            self.chunked_joint_command_sha(key,op,super::pool::joint_session_chunked_script().get_hash(),keys,&payload).await?
        };
        let uploaded=Instant::now();
        // The full visibility CAS must remain one EVAL even when its key set
        // exceeds the ordinary pipeline budget. Ingress payload fragments are
        // already bounded separately; send this one atomic command alone.
        let value=self.run_commands_bounded(vec![cmd],MAX_ATOMIC_COMMAND_BYTES).await?.remove(0).extract_error()
            .map_err(|e| {
                // Snapshot acquisition validates every group before writing any
                // reader token. This exact server rejection proves a clean
                // read miss, unlike a lost reply or a release failure.
                if op=="snapshot" && e.kind()==redis::ErrorKind::ResponseError
                    && e.to_string().contains("strict metadata: required descriptor absent") {
                    // NotFound denotes an absent session to create-on-miss
                    // callers. An existing session with missing pages must
                    // never be replaced by a fresh empty session.
                    DataFlowError::MissingReplica
                } else if e.kind()==redis::ErrorKind::ResponseError
                    && e.to_string().contains("joint manifest CAS changed") {
                    DataFlowError::Stale("session manifest CAS changed".into())
                } else {DataFlowError::Metadata(e.to_string())}
            })?;
        if trace {eprintln!("[ttft.v2.joint.redis] op={} keys={} payload_bytes={} wire_ms={:.3} ingress_ms={:.3} eval_ms={:.3} total_ms={:.3}",
            op,key_count,payload_bytes,wired.duration_since(started).as_secs_f64()*1000.0,
            uploaded.duration_since(wired).as_secs_f64()*1000.0,uploaded.elapsed().as_secs_f64()*1000.0,
            started.elapsed().as_secs_f64()*1000.0);}
        if trace {
            let rows=|groups:&[LeaseGroup]| groups.iter().flat_map(|g|&g.pages).map(Vec::len).sum::<usize>();
            eprintln!("[ttft.v2.joint.work] op={} header_bytes={} manifest_bytes={} block_bytes={} framing_bytes={} acquire_rows={} release_rows={} changed_blocks={}",
                op,wire_sizes.header_bytes,wire_sizes.manifest_bytes,wire_sizes.block_bytes,wire_sizes.framing_bytes,
                rows(acquire),rows(release),changes.len());
        }
        redis::from_redis_value(&value).map_err(|e|DataFlowError::Metadata(e.to_string()))
    }
}
#[path="session_publication/chunks.rs"]
mod chunks;
#[path="session_publication/wire.rs"]
pub(super) mod wire;
#[cfg(test)]
#[path="session_publication/promotion_tests.rs"]
mod promotion_tests;

#[path="session_publication/state.rs"]
pub(super) mod state;

#[path="session_publication/index.rs"]
pub(super) mod index;

#[cfg(test)]
#[path="session_publication/projection.rs"]
pub(super) mod projection;

#[path="session_publication/local.rs"]
pub(super) mod local;
