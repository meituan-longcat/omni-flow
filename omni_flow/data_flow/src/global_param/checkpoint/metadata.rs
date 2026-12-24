//! Checkpoint schema adapter over global_param's session CAS and page leases.
//! No allocator or independent page lifetime lives in this module.
use super::*;
use super::session_publication::{LeaseGroup, SessionEffects};
use crate::{global_param::checkpoint::manifest::{CheckpointManifest, CheckpointManifestCandidate},
    global_param::checkpoint::restore::{RestoreContract, RestoreEvidence}, lifecycle::RequestScope};
use std::sync::atomic::{AtomicU8,Ordering};

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CheckpointReceipt {
    format: u32,
    version: u64,
    operation: u64,
    writer: String,
    retired: bool,
    chain: String,
    digest: String,
    request_digest:String,
    data: CheckpointManifest,
}
pub(crate) struct CheckpointSession {
    key:String, domain:String, parameter:String, chain:String, writer:String, authority:Arc<()>, scope:Arc<RequestScope>,
}
/// Exactly one reader token set, retained through restore IO and explicit cleanup.
pub(crate) struct CheckpointSnapshot {
    pub receipt:CheckpointReceipt,
    pub end:u64,
    pub session_version:u64,
    descriptors:Vec<Arc<JointDescriptor>>,
    groups:Vec<LeaseGroup>, authority:Arc<()>, key:String, session_key:String, raw:String, phase:AtomicU8, lane:omni_native_runtime::io::AsyncMutex<()>,
}
fn derive_macro_boundary_ids(
    hash_ids: &[String],
    page_size: usize,
    target_ends: &[usize],
) -> std::collections::BTreeMap<usize, u64> {
    let mut resolved = std::collections::BTreeMap::new();
    if page_size == 0 || target_ends.is_empty() || hash_ids.is_empty() {
        return resolved;
    }
    let mut ends: Vec<usize> = target_ends
        .iter()
        .copied()
        .filter(|&e| e > 0 && e % page_size == 0 && e <= hash_ids.len())
        .collect();
    if ends.is_empty() {
        return resolved;
    }
    ends.sort_unstable();
    ends.dedup();
    let max_end = *ends.last().unwrap();
    let mut chunk_buf = Vec::with_capacity(page_size);
    let mut prev_page_id: Option<u64> = None;
    let mut cursor = 0usize;
    for (page_idx, raw_chunk) in hash_ids[..max_end].chunks_exact(page_size).enumerate() {
        chunk_buf.clear();
        if raw_chunk
            .iter()
            .any(|raw| raw.parse::<i128>().map(|v| chunk_buf.push(v)).is_err())
        {
            break;
        }
        let Ok(mut page_vec) = crate::global_param::sequence::content::derive_page_ids(
            &chunk_buf,
            page_size,
            prev_page_id,
        ) else {
            break;
        };
        let Some(current_id) = page_vec.pop() else {
            break;
        };
        prev_page_id = Some(current_id);
        let covered = (page_idx + 1) * page_size;
        while cursor < ends.len() && ends[cursor] < covered {
            cursor += 1;
        }
        if cursor < ends.len() && ends[cursor] == covered {
            resolved.insert(covered, current_id);
            cursor += 1;
        }
    }
    resolved
}

impl RedisMetadata {
    fn touch_content_manifest_cache(
        &self,
        key: &str,
        manifest: Arc<CheckpointManifest>,
    ) {
        let mut cache = self.content_manifest_cache.lock();
        if let Some(pos) = cache.iter().position(|(k, _)| k == key) {
            cache.remove(pos);
        }
        cache.push_back((key.to_owned(), manifest));
        while cache.len() > crate::global_param::limits::CONTENT_CHECKPOINT_LOCAL_CACHE {
            cache.pop_front();
        }
    }
    fn lookup_content_manifest_cache(&self, key: &str) -> Option<Arc<CheckpointManifest>> {
        let mut cache = self.content_manifest_cache.lock();
        let pos = cache.iter().position(|(k, _)| k == key)?;
        let (k, manifest) = cache.remove(pos)?;
        let out = manifest.clone();
        cache.push_back((k, manifest));
        Some(out)
    }
    fn touch_content_checkpoint_lru(&self, key: &str) {
        let mut ring = self.content_checkpoints.lock();
        if let Some(pos) = ring.iter().position(|existing| existing == key) {
            if pos + 1 < ring.len() {
                if let Some(item) = ring.remove(pos) {
                    ring.push_back(item);
                }
            }
        } else {
            ring.push_back(key.to_owned());
        }
    }
    async fn prune_retired_checkpoint_keys(&self, to_prune: Vec<String>) {
        if to_prune.is_empty() {
            return;
        }
        if let Some(local) = self.local_state() {
            let mut guard = local.lock();
            for old_key in &to_prune {
                let retired = guard
                    .read_session(old_key)
                    .header
                    .as_deref()
                    .and_then(|raw| serde_json::from_str::<CheckpointReceipt>(raw).ok())
                    .is_some_and(|doc| doc.retired);
                if retired {
                    guard.remove_session_key(old_key);
                }
            }
            return;
        }
        let sha = super::pool::checkpoint_prune_retired_script().get_hash();
        let mut cmds = Vec::with_capacity(to_prune.len());
        for old_key in &to_prune {
            let base = super::session_publication::state::keys(old_key);
            let mut cmd = redis::cmd("EVALSHA");
            cmd.arg(sha)
                .arg(7)
                .arg(&base)
                .arg(format!("route:{old_key}"))
                .arg(format!("stored-revision:{old_key}"));
            cmds.push(cmd);
        }
        let _ = self.run_commands(cmds).await;
    }
    async fn track_and_prune_retired_checkpoint(&self, key: &str) {
        let mut to_prune = Vec::new();
        {
            let mut ring = self.retired_checkpoints.lock();
            if !ring.iter().any(|existing| existing == key) {
                ring.push_back(key.to_owned());
            }
            while ring.len() > crate::global_param::limits::SESSION_PUBLICATION_CACHE_SESSIONS {
                if let Some(old_key) = ring.pop_front() {
                    to_prune.push(old_key);
                }
            }
        }
        self.prune_retired_checkpoint_keys(to_prune).await;
    }
    async fn track_and_prune_content_checkpoint(&self, key: &str) {
        let mut to_prune = Vec::new();
        {
            let mut ring = self.content_checkpoints.lock();
            if let Some(pos) = ring.iter().position(|existing| existing == key) {
                if pos + 1 < ring.len() {
                    if let Some(item) = ring.remove(pos) {
                        ring.push_back(item);
                    }
                }
            } else {
                ring.push_back(key.to_owned());
            }
            while ring.len() > crate::global_param::limits::CONTENT_CHECKPOINT_CACHE_KEYS {
                if let Some(old_key) = ring.pop_front() {
                    to_prune.push(old_key);
                }
            }
        }
        self.prune_retired_checkpoint_keys(to_prune).await;
    }
    pub(crate) fn checkpoint_session(&self, parameter:&str, name:&str, chain:&str,
        scope:Arc<RequestScope>) -> Result<CheckpointSession> {
        scope.check()?;
        let domain=self.domain.as_ref().ok_or_else(||DataFlowError::Invalid("checkpoint requires consistency domain".into()))?;
        if parameter.is_empty() || parameter.len()>1024 || name.is_empty() || name.len()>256
            || chain.len()!=64 || !chain.bytes().all(|b|b.is_ascii_hexdigit()) {
            return Err(DataFlowError::Invalid("checkpoint session/content identity".into()));
        }
        // Caller supplies the native content-chain fingerprint, not a mutable
        // request identifier. Namespace separation prevents history header aliasing.
        let key=self.scoped_session_document_key(domain,"checkpoint",&(parameter,name,chain))?;
        let writer=serde_json::to_string(&(scope.owner().epoch,scope.owner().id,scope.request()))?;
        Ok(CheckpointSession {key,domain:domain.clone(),parameter:parameter.into(),chain:chain.into(),writer,authority:self.lease_authority.clone(),scope})
    }
    fn check_checkpoint_session(&self, session:&CheckpointSession)->Result<()> {
        self.check_session_authority(&session.authority,Some(&session.scope),"checkpoint metadata authority")
    }
    fn content_checkpoint_key(&self, session:&CheckpointSession, prefix_identity:&str) -> Result<String> {
        self.scoped_session_document_key(&session.domain,"checkpoint_content",&(&session.parameter,&session.chain,prefix_identity))
    }
    fn dedup_descriptor_pages(descriptors: &[Arc<JointDescriptor>]) -> (Vec<PageIdentity>, Vec<usize>) {
        let mut unique_pages: Vec<PageIdentity> = Vec::new();
        let mut page_index: std::collections::HashMap<PageIdentity, usize> = std::collections::HashMap::new();
        let mut mapping = Vec::with_capacity(descriptors.len());
        for d in descriptors {
            let idx = *page_index.entry(d.page.clone()).or_insert_with(|| {
                let idx = unique_pages.len();
                unique_pages.push(d.page.clone());
                idx
            });
            mapping.push(idx);
        }
        (unique_pages, mapping)
    }
    fn dedup_descriptors_for_groups(descriptors: &[Arc<JointDescriptor>]) -> Vec<Arc<JointDescriptor>> {
        let mut seen: std::collections::HashSet<(PageIdentity, Arc<str>)> = std::collections::HashSet::with_capacity(descriptors.len());
        let mut out = Vec::with_capacity(descriptors.len());
        for d in descriptors {
            if seen.insert((d.page.clone(), d.row.id.clone())) {
                out.push(d.clone());
            }
        }
        out
    }
    async fn publish_content_checkpoint_records(
        &self,
        session:&CheckpointSession,
        receipt:&CheckpointReceipt,
        captured_ends:&std::collections::HashSet<u64>,
    ) {
        if receipt.data.contract.lookahead != 0 {
            return;
        }
        let captured_records: Vec<_> = receipt
            .data
            .records
            .iter()
            .filter(|r| captured_ends.contains(&r.end))
            .collect();
        if captured_records.is_empty() {
            return;
        }
        let max_records = crate::global_param::limits::MACRO_STATE_CONTENT_MAX_RECORDS_PER_PUBLISH;
        let selected: Vec<_> = if captured_records.len() <= max_records {
            captured_records
        } else {
            let first_end = captured_records.first().map(|r| r.end);
            let last_end = captured_records.last().map(|r| r.end);
            let stride = match receipt.data.contract.policy {
                crate::global_param::checkpoint::retention::RetentionPolicy::IntervalCheckpoints { stride, .. } => stride.get(),
                _ => 1,
            };
            let grid: Vec<_> = captured_records
                .into_iter()
                .filter(|r| Some(r.end) == first_end || Some(r.end) == last_end || r.end % stride == 0)
                .collect();
            if grid.len() <= max_records {
                grid
            } else {
                let step = (grid.len() + max_records - 1) / max_records;
                let mut picked: Vec<_> = grid
                    .into_iter()
                    .enumerate()
                    .filter(|(idx, r)| Some(r.end) == first_end || Some(r.end) == last_end || idx % step == 0)
                    .map(|(_, r)| r)
                    .collect();
                while picked.len() > max_records {
                    // Preserve both `first_end` (shared prefix head) and `last_end` (latest terminal).
                    picked.remove(picked.len() - 2);
                }
                picked
            }
        };
        let mut prepared: Vec<(String, String, Arc<CheckpointManifest>)> = Vec::with_capacity(selected.len());
        for record in selected {
            let Ok(content_key) = self.content_checkpoint_key(session, &record.prefix_identity) else {
                continue;
            };
            let prefix_records: Vec<_> = receipt
                .data
                .records
                .iter()
                .filter(|r| r.end <= record.end)
                .cloned()
                .collect();
            let single_manifest = CheckpointManifest {
                contract: receipt.data.contract.clone(),
                accepted_end: record.end,
                records: prefix_records,
            };
            if single_manifest.validate().is_err() {
                continue;
            }
            let Ok(digest_bytes) = serde_json::to_vec(&(0u64, 1u64, &session.writer, &session.chain, &single_manifest)) else {
                continue;
            };
            let cached_manifest = Arc::new(single_manifest.clone());
            let digest = blake3::hash(&digest_bytes).to_hex().to_string();
            let content_receipt = CheckpointReceipt {
                format: 1,
                version: 1,
                operation: 1,
                writer: session.writer.clone(),
                retired: true,
                chain: session.chain.clone(),
                digest: digest.clone(),
                request_digest: digest,
                data: single_manifest,
            };
            let Ok(content_raw) = serde_json::to_string(&content_receipt) else {
                continue;
            };
            if content_raw.len() > MAX_PIPELINE_BYTES {
                continue;
            }
            prepared.push((content_key, content_raw, cached_manifest));
        }
        if prepared.is_empty() {
            return;
        }
        let keys: Vec<String> = prepared.iter().map(|(key, _, _)| key.clone()).collect();
        let existing_docs = self
            .read_session_documents_batch(&keys)
            .await
            .unwrap_or_else(|_| vec![None; keys.len()]);
        for ((content_key, content_raw, cached_manifest), existing) in prepared.into_iter().zip(existing_docs) {
            self.touch_content_manifest_cache(&content_key, cached_manifest);
            if existing.as_deref() == Some(content_raw.as_str()) {
                self.touch_content_checkpoint_lru(&content_key);
                continue;
            }
            let _ = self.session_command(
                &content_key,
                "commit",
                existing.as_deref(),
                Some(&content_raw),
                SessionEffects::default(),
            ).await;
            self.track_and_prune_content_checkpoint(&content_key).await;
        }
    }
    async fn load_verified_content_manifest(
        &self,
        session: &CheckpointSession,
        end: u64,
        hash_ids: &[String],
    ) -> Option<CheckpointManifest> {
        let identities = crate::global_param::checkpoint::identity::checkpoint_prefixes_with_lookahead(
            hash_ids,
            &[end],
            0,
        ).ok()?;
        let expected_id = identities.get(&end)?;
        let content_key = self.content_checkpoint_key(session, expected_id).ok()?;
        if let Some(cached) = self.lookup_content_manifest_cache(&content_key) {
            self.touch_content_checkpoint_lru(&content_key);
            return Some((*cached).clone());
        }
        let content_raw = self.read_session_document(&content_key).await.ok()??;
        if content_raw.len() > MAX_PIPELINE_BYTES {
            return None;
        }
        let content_receipt: CheckpointReceipt = serde_json::from_str(&content_raw).ok()?;
        if content_receipt.format != 1
            || content_receipt.version == 0
            || content_receipt.operation == 0
            || content_receipt.chain != session.chain
            || content_receipt.data.contract.lookahead != 0
        {
            return None;
        }
        content_receipt.data.validate().ok()?;
        let digest_bytes = serde_json::to_vec(&(
            content_receipt.version - 1,
            content_receipt.operation,
            &content_receipt.writer,
            &content_receipt.chain,
            &content_receipt.data,
        )).ok()?;
        if blake3::hash(&digest_bytes).to_hex().as_str() != content_receipt.digest.as_str() {
            return None;
        }
        self.touch_content_manifest_cache(&content_key, Arc::new(content_receipt.data.clone()));
        self.touch_content_checkpoint_lru(&content_key);
        Some(content_receipt.data)
    }
    async fn checkpoint_head(&self,session:&CheckpointSession)->Result<Option<(String,CheckpointReceipt)>> {
        self.check_checkpoint_session(session)?;
        let Some(raw)=self.read_bounded_session_document(&session.key,MAX_PIPELINE_BYTES,||DataFlowError::Invalid("checkpoint manifest byte bound".into())).await? else {return Ok(None)};
        let receipt:CheckpointReceipt=serde_json::from_str(&raw)?;
        if receipt.format!=1 || receipt.version==0 || receipt.operation==0 || receipt.chain!=session.chain {
            return Err(DataFlowError::Stale("checkpoint manifest identity".into()));
        }
        receipt.data.validate()?;
        let digest=blake3::hash(&serde_json::to_vec(&(receipt.version-1,receipt.operation,
            &receipt.writer,&receipt.chain,&receipt.data))?).to_hex().to_string();
        if digest!=receipt.digest {return Err(DataFlowError::Metadata("checkpoint manifest digest".into()));}
        Ok(Some((raw,receipt)))
    }
    /// Candidate owns its actual immutable native resources until the shared
    /// CAS returns. A lost reply is reconciled only against this exact digest.
    pub(crate) async fn publish_checkpoint(&self,session:&CheckpointSession,operation:u64,expected:u64,
        captured:&[u64],candidate:&CheckpointManifestCandidate,hash_ids:&[String])->Result<CheckpointReceipt> {
        self.check_checkpoint_session(session)?;
        if operation==0 || !Arc::ptr_eq(candidate.scope(),&session.scope) {
            return Err(DataFlowError::Stale("checkpoint publication scope/operation".into()));
        }
        candidate.check()?;
        candidate.data.validate_delta()?;
        let request_digest=blake3::hash(&serde_json::to_vec(&(expected,operation,&session.writer,&session.chain,captured,&candidate.data,hash_ids))?).to_hex().to_string();
        let mut data=candidate.data.clone();
        let prior=self.checkpoint_head(session).await?;
        if let Some((_,prior))=&prior {
            if prior.operation==operation && prior.writer==session.writer && prior.request_digest==request_digest {
                return Ok(prior.clone());
            }
            if prior.version!=expected || (!prior.retired && prior.writer!=session.writer)
                || (prior.writer==session.writer && operation<=prior.operation) {
                return Err(DataFlowError::Stale("checkpoint writer/version changed".into()));
            }
            // Retirement releases metadata writer exclusivity, not admission
            // of the graph request. A later activation in that still-live scope
            // may publish fresh physical proofs at a strictly newer operation.
            // Closed scopes and an active successor writer still reject it.
            data = match candidate.data.merge_lineage(&prior.data, captured, hash_ids) {
                Ok(merged) => merged,
                Err(merge_err) => {
                    let mut seeded = None;
                    if candidate.data.contract.lookahead == 0 {
                        if let crate::global_param::checkpoint::retention::RetentionPolicy::IntervalCheckpoints { stride, .. } = candidate.data.contract.policy {
                            let min_cap = captured.iter().copied().min().unwrap_or(candidate.data.accepted_end);
                            let max_missing = min_cap.saturating_sub(1) / stride.get() * stride.get();
                            if max_missing > 0 {
                                if let Some(content_manifest) = self.load_verified_content_manifest(session, max_missing, hash_ids).await {
                                    if candidate.data.same_contract(&content_manifest) {
                                        let mut combined_records = std::collections::BTreeMap::new();
                                        for r in &content_manifest.records {
                                            combined_records.insert(r.end, r.clone());
                                        }
                                        for r in &prior.data.records {
                                            combined_records.insert(r.end, r.clone());
                                        }
                                        let combined_prior = CheckpointManifest {
                                            contract: prior.data.contract.clone(),
                                            accepted_end: prior.data.accepted_end.max(content_manifest.accepted_end),
                                            records: combined_records.into_values().collect(),
                                        };
                                        if let Ok(merged) = candidate.data.merge_lineage(&combined_prior, captured, hash_ids) {
                                            seeded = Some(merged);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    match seeded {
                        Some(merged) => merged,
                        None => return Err(merge_err),
                    }
                }
            };
        } else {
            if expected!=0 {return Err(DataFlowError::Stale("checkpoint predecessor absent".into()));}
            if let Err(init_err) = candidate.data.validate_initial(captured) {
                let mut seeded = None;
                if candidate.data.contract.lookahead == 0 {
                    if let crate::global_param::checkpoint::retention::RetentionPolicy::IntervalCheckpoints { stride, .. } = candidate.data.contract.policy {
                        let min_cap = captured.iter().copied().min().unwrap_or(candidate.data.accepted_end);
                        let max_missing = min_cap.saturating_sub(1) / stride.get() * stride.get();
                        if max_missing > 0 {
                            if let Some(content_manifest) = self.load_verified_content_manifest(session, max_missing, hash_ids).await {
                                if candidate.data.same_contract(&content_manifest) {
                                    if let Ok(merged) = candidate.data.merge_lineage(&content_manifest, captured, hash_ids) {
                                        seeded = Some(merged);
                                    }
                                }
                            }
                        }
                    }
                }
                match seeded {
                    Some(merged) => data = merged,
                    None => return Err(init_err),
                }
            }
        }
        let digest=blake3::hash(&serde_json::to_vec(&(expected,operation,&session.writer,&session.chain,&data))?).to_hex().to_string();
        let receipt=CheckpointReceipt {format:1,version:expected.checked_add(1)
            .ok_or_else(||DataFlowError::Invalid("checkpoint revision overflow".into()))?,
            operation,writer:session.writer.clone(),retired:false,chain:session.chain.clone(),digest,request_digest,data};
        let raw=serde_json::to_string(&receipt)?;
        if raw.len()>MAX_PIPELINE_BYTES {return Err(DataFlowError::Invalid("checkpoint manifest byte bound".into()));}
        // Old immutable index entries may legally outlive cache residency.
        // Validate only newly captured records that survive retention; restore
        // acquires exact current replicas separately and treats eviction as a miss.
        let captured_ends=candidate.data.records.iter().map(|record|record.end).collect::<std::collections::HashSet<_>>();
        let mut descriptors=receipt.data.records.iter().filter(|record|captured_ends.contains(&record.end))
            .flat_map(|record|record.fields.iter().flatten()).cloned().collect::<Vec<_>>();
        let (unique_pages, page_map) = Self::dedup_descriptor_pages(&descriptors);
        // Ensure newly published checkpoint descriptors are flushed to Redis
        // before the atomic session CAS verifies them in `strict.lua`.
        while self.sync_directory_updates().await? {}
        let current=self.query_ready_batch_authoritative(&unique_pages).await?;
        for (descriptor, unique_idx) in descriptors.iter_mut().zip(page_map) {
            let rows = &current[unique_idx];
            let row=descriptor.ready_replica(rows)
                .ok_or_else(||DataFlowError::Stale(format!(
                    "checkpoint publication has no ready replica: page={:?}, endpoint={:?}, newly_captured={}, expected_layout={}, expected_bytes={}, discovered={:?}",
                    descriptor.page,
                    receipt.data.records.iter().find(|record|record.fields.iter().flatten().any(|item|item.page==descriptor.page)).map(|record|record.end),
                    candidate.data.records.iter().flat_map(|record|record.fields.iter().flatten()).any(|item|item.page==descriptor.page),
                    descriptor.row.layout,descriptor.row.bytes,rows)))?;
            Arc::make_mut(descriptor).row=row.clone();
        }
        let entropy=crate::util::next_entropy16();
        let unique_descriptors = Self::dedup_descriptors_for_groups(&descriptors);
        let groups=if unique_descriptors.is_empty() {vec![]} else {self.groups(&unique_descriptors,&hex(&entropy))?};
        // The ordinary shared transaction validates/acquires every exact ready
        // replica, commits the header and releases these transient tokens in
        // the same atomic command. Native candidate resources still own bytes.
        if let Err(failure)=self.session_command(&session.key,"commit",prior.as_ref().map(|(raw,_)|raw.as_str()),Some(&raw),
            SessionEffects {acquire:&groups,release:&groups,..Default::default()}).await {
            // A lost reply can follow a successful atomic CAS. Only the exact
            // candidate bytes prove success; a different head is not a replay.
            if self.read_session_document(&session.key).await?.as_deref()!=Some(raw.as_str()) {
                return Err(failure);
            }
        }
        self.publish_content_checkpoint_records(session,&receipt,&captured_ends).await;
        Ok(receipt)
    }
    /// Seal this producer after its published bytes and native operation have
    /// physically completed, without releasing the graph's other resources.
    /// A successor may then publish while the original request scope stays alive.
    pub(crate) async fn finish_checkpoint_writer(&self,
        transfers:&crate::global_param::transfers::PhysicalTransfers,
        owner:crate::lifecycle::OwnerToken,request:u64,parameter:&str,name:&str,chain:&str)->Result<()> {
        let scope=transfers.existing_request_scope(owner,request)?;
        let session=self.checkpoint_session(parameter,name,chain,scope)?;
        let Some((raw,mut receipt))=self.checkpoint_head(&session).await? else {return Ok(())};
        if receipt.writer!=session.writer || receipt.retired {return Ok(())}
        let reports=transfers.wait_request_selected(owner,request,&[receipt.operation]).await?;
        match &reports[0].status {
            crate::global_param::transfers::TransferStatus::NativeOperation {receipt:proof,..}
                if proof["kind"]=="checkpoint_published" && proof["digest"]==receipt.digest => {},
            _=>return Err(DataFlowError::Stale("checkpoint writer lacks completed publication proof".into())),
        }
        receipt.retired=true;
        let new=serde_json::to_string(&receipt)?;
        if self.session_command(&session.key,"retire",Some(&raw),Some(&new),SessionEffects::default()).await.is_err() {
            if self.read_session_document(&session.key).await?.as_deref()!=Some(new.as_str()) {
                self.retire_checkpoint_writer(&session,receipt.version,async {Ok(true)}).await?;
                return Ok(());
            }
        }
        self.track_and_prune_retired_checkpoint(&session.key).await;
        Ok(())
    }
    /// Permit a successor only after the canonical writer's physical operation
    /// reports drain. Timeouts/cancellation alone never authorize takeover.
    pub(crate) async fn retire_checkpoint_writer<F>(&self,session:&CheckpointSession,
        expected:u64,physical_drain:F)->Result<()>
        where F:std::future::Future<Output=Result<bool>> {
        if !Arc::ptr_eq(&self.lease_authority,&session.authority) {
            return Err(DataFlowError::Stale("checkpoint retirement authority".into()));
        }
        if !physical_drain.await? {return Err(DataFlowError::Busy("checkpoint writer still owns physical work".into()));}
        // Retirement must also work after scope cancellation. Read the exact
        // immutable head without attempting a new request-scoped operation.
        let raw=self.read_session_document(&session.key).await?
            .ok_or_else(||DataFlowError::NotFound("checkpoint writer".into()))?;
        if raw.len()>MAX_PIPELINE_BYTES {return Err(DataFlowError::Invalid("checkpoint manifest byte bound".into()));}
        let mut receipt:CheckpointReceipt=serde_json::from_str(&raw)?;
        receipt.data.validate()?;
        if receipt.format!=1 || receipt.version==0 || receipt.operation==0 {
            return Err(DataFlowError::Metadata("checkpoint retirement header".into()));
        }
        let digest=blake3::hash(&serde_json::to_vec(&(receipt.version-1,receipt.operation,
            &receipt.writer,&receipt.chain,&receipt.data))?).to_hex().to_string();
        if digest!=receipt.digest {return Err(DataFlowError::Metadata("checkpoint retirement digest".into()));}
        if receipt.chain!=session.chain {
            return Err(DataFlowError::Stale("checkpoint retirement chain".into()));
        }
        // A successor can acquire this head only after a prior cleanup retired
        // our writer. Independent publication cleanups may observe that handoff.
        if receipt.writer!=session.writer {return Ok(());}
        if receipt.version!=expected {return Err(DataFlowError::Stale("checkpoint retirement version".into()));}
        if receipt.retired {return Ok(());}
        receipt.retired=true;
        let new=serde_json::to_string(&receipt)?;
        if let Err(error)=self.session_command(&session.key,"retire",Some(&raw),Some(&new),SessionEffects::default()).await {
            // Concurrent idempotent retirement and a lost successful reply use
            // the same exact-byte reconciliation as checkpoint publication.
            if self.read_session_document(&session.key).await?.as_deref()!=Some(new.as_str()) {return Err(error);}
        }
        self.track_and_prune_retired_checkpoint(&session.key).await;
        Ok(())
    }
    /// Observe metadata, select a common endpoint, then atomically acquire all
    /// its exact field/rank descriptors against the same session version.
    pub(crate) async fn prepare_checkpoint_snapshot(&self,session:&CheckpointSession,max_end:u64,
        contract:&RestoreContract,other:&[RestoreEvidence],hash_ids:&[String],endpoint:Option<&CheckpointEndpointConstraints>,
        kv_macro_ctx:Option<(&PageIdentity, usize, usize)>)->Result<Option<CheckpointSnapshot>> {
        self.check_checkpoint_session(session)?;
        let mut session_version: u64 = 0;
        let mut chosen: Option<(String, String, CheckpointReceipt, u64, Vec<Arc<JointDescriptor>>)> = None;
        if let Some((raw,receipt))=self.checkpoint_head(session).await? {
            session_version = receipt.version;
            let ends=receipt.data.records.iter().filter(|record|record.end<=max_end && record.end.checked_add(receipt.data.contract.lookahead).is_some_and(|end|end<=hash_ids.len() as u64)).map(|record|record.end).collect::<Vec<_>>();
            let identities=crate::global_param::checkpoint::identity::checkpoint_prefixes_with_lookahead(hash_ids,&ends,receipt.data.contract.lookahead)?;
            // The manifest is a soft content index, not proof of residency. Select
            // the latest complete endpoint under the same immutable generation;
            // losing one field must not hide an earlier recoverable checkpoint.
            // Validate and intersect logical evidence once. Physical discovery stays
            // lazy, so the hot hit queries only the latest endpoint's descriptors.
            let evidence=receipt.data.restore_evidence(other,&identities)?;
            let candidates=contract.candidates(max_end.min(receipt.data.accepted_end),&evidence)?;
            let mut accepted_indices=Vec::new();
            for end in candidates {
                if let Some(rule)=endpoint { if !rule.accepts(end)? {continue;} }
                let index=receipt.data.records.binary_search_by_key(&end,|record|record.end)
                    .map_err(|_|DataFlowError::Invalid("restore endpoint absent from checkpoint evidence".into()))?;
                accepted_indices.push(index);
            }
            let mut selected=None;
            // Query the latest candidate first for the hot hit path; if it misses
            // under eviction pressure, batch subsequent fallback candidates to cut
            // serial Redis RTTs.
            let mut cursor=0usize;
            while cursor<accepted_indices.len() && selected.is_none() {
                self.check_checkpoint_session(session)?;
                let wave_len=if cursor==0 {1} else {4.min(accepted_indices.len()-cursor)};
                let wave=&accepted_indices[cursor..cursor+wave_len];
                cursor+=wave_len;
                let mut wave_descriptors=Vec::with_capacity(wave.len());
                let mut unique_pages: Vec<PageIdentity> = Vec::new();
                let mut page_index: std::collections::HashMap<PageIdentity, usize> = std::collections::HashMap::new();
                for &index in wave {
                    let record=&receipt.data.records[index];
                    let descriptors=record.fields.iter().flatten().cloned().collect::<Vec<_>>();
                    let mut indices = Vec::with_capacity(descriptors.len());
                    for d in &descriptors {
                        let idx = *page_index.entry(d.page.clone()).or_insert_with(|| {
                            let idx = unique_pages.len();
                            unique_pages.push(d.page.clone());
                            idx
                        });
                        indices.push(idx);
                    }
                    wave_descriptors.push((record.end,descriptors,indices));
                }
                let current=self.query_ready_batch_authoritative(&unique_pages).await?;
                for (end,mut descriptors,indices) in wave_descriptors {
                    let mut complete=true;
                    for (descriptor,unique_idx) in descriptors.iter_mut().zip(indices) {
                        let rows = &current[unique_idx];
                        let Some(row)=descriptor.ready_replica(rows) else {complete=false;break};
                        Arc::make_mut(descriptor).row=row.clone();
                    }
                    if complete {selected=Some((end,descriptors));break;}
                }
            }
            if let Some((end,descriptors))=selected {
                chosen=Some((session.key.clone(),raw,receipt,end,descriptors));
            }
        }
        // Cross-session content-addressed fallback: if the caller's own session
        // head did not reach `max_end`, probe immutable content-indexed checkpoints
        // for shared prefix endpoints in `(session_best_end..=max_end]` in one
        // pipelined Redis batch. Exact schema/chain, prefix digest and physical
        // replica residency are all verified before atomic lease acquisition.
        let session_best_end=chosen.as_ref().map_or(0,|(_,_,_,end,_)|*end);
        if session_best_end < max_end && max_end > 0 && max_end <= hash_ids.len() as u64 {
            let mut probe_ends=Vec::new();
            if max_end > session_best_end && endpoint.map_or(true,|rule|rule.accepts(max_end).unwrap_or(false)) {
                probe_ends.push(max_end);
            }
            // Optional Meta Server `:mbckpt:` lookup: retrieve exact attached SWA/Linear
            // state token positions per macro block in ONE pipelined HMGET RTT.
            let mut attached_by_macro: Vec<(u64, bool)> = Vec::new();
            if let Some((kv_sample, page_size, macro_pages)) = kv_macro_ctx {
                let macro_tokens = page_size.saturating_mul(macro_pages);
                if macro_pages > 1 && macro_tokens > 0 && (max_end as usize) >= macro_tokens {
                    let first_block = ((session_best_end as usize / macro_tokens) + 1) * macro_tokens;
                    let mut boundaries = Vec::new();
                    let mut cur = ((max_end as usize) / macro_tokens) * macro_tokens;
                    while cur >= first_block && boundaries.len() < crate::global_param::limits::MACRO_STATE_QUERY_MAX_BLOCKS {
                        boundaries.push(cur);
                        if cur < macro_tokens { break; }
                        cur -= macro_tokens;
                    }
                    let resolved = derive_macro_boundary_ids(hash_ids, page_size, &boundaries);
                    let macro_ids: Vec<u64> = resolved.values().copied().collect();
                    if let Ok(batches) = self.query_macro_state_ends_batch(kv_sample, &macro_ids).await {
                        for (mid, ends) in macro_ids.into_iter().zip(batches) {
                            let total_ends = ends.len();
                            let usable: Vec<u64> = ends
                                .into_iter()
                                .filter(|&e| e > session_best_end && e <= max_end && endpoint.map_or(true, |r| r.accepts(e).unwrap_or(false)))
                                .collect();
                            if !usable.is_empty() {
                                let all_probed = usable.len() == total_ends;
                                probe_ends.extend_from_slice(&usable);
                                attached_by_macro.push((mid, all_probed));
                            }
                        }
                    }
                }
            }
            if attached_by_macro.is_empty() {
                let step: u64 = if max_end <= 4096 { 64 } else if max_end <= 32768 { 512 } else { 2048 };
                let mut point = (max_end / step) * step;
                while point > session_best_end && probe_ends.len() < 96 {
                    if point <= max_end && endpoint.map_or(true,|rule|rule.accepts(point).unwrap_or(false)) {
                        probe_ends.push(point);
                    }
                    point = point.saturating_sub(step);
                }
            }
            probe_ends.sort_unstable();
            probe_ends.dedup();
            if !probe_ends.is_empty() {
                if let Ok(identities)=crate::global_param::checkpoint::identity::checkpoint_prefixes_with_lookahead(hash_ids,&probe_ends,0) {
                    let mut keys=Vec::with_capacity(probe_ends.len());
                    let mut end_by_idx=Vec::with_capacity(probe_ends.len());
                    for &end in probe_ends.iter().rev() {
                        if let Some(id)=identities.get(&end) {
                            if let Ok(key)=self.content_checkpoint_key(session,id) {
                                keys.push(key);
                                end_by_idx.push((end,id.clone()));
                            }
                        }
                    }
                    if let Ok(docs)=self.read_session_documents_batch(&keys).await {
                        let all_docs_observed = keys.len() == probe_ends.len() && docs.len() == keys.len();
                        for ((doc_key,(end,expected_id)),raw_opt) in keys.into_iter().zip(end_by_idx).zip(docs) {
                            let Some(content_raw)=raw_opt else {continue};
                            if content_raw.len()>MAX_PIPELINE_BYTES {continue;}
                            let Ok(content_receipt)=serde_json::from_str::<CheckpointReceipt>(&content_raw) else {continue};
                            if content_receipt.format!=1 || content_receipt.version==0 || content_receipt.operation==0
                                || content_receipt.chain!=session.chain || content_receipt.data.contract.lookahead!=0 {
                                continue;
                            }
                            if content_receipt.data.validate().is_err() {continue;}
                            let Ok(digest_bytes)=serde_json::to_vec(&(content_receipt.version-1,content_receipt.operation,
                                &content_receipt.writer,&content_receipt.chain,&content_receipt.data)) else {continue};
                            if blake3::hash(&digest_bytes).to_hex().as_str()!=content_receipt.digest.as_str() {continue;}
                            let mut id_map=std::collections::BTreeMap::new();
                            id_map.insert(end,expected_id);
                            let Ok(evidence)=content_receipt.data.restore_evidence(other,&id_map) else {continue};
                            let Ok(mut candidates)=contract.candidates(max_end.min(content_receipt.data.accepted_end),&evidence) else {continue};
                            if !candidates.any(|candidate| candidate == end) {continue;}
                            let Ok(idx)=content_receipt.data.records.binary_search_by_key(&end,|r|r.end) else {continue};
                            let mut descriptors=content_receipt.data.records[idx].fields.iter().flatten().cloned().collect::<Vec<_>>();
                            let (unique_pages, page_map) = Self::dedup_descriptor_pages(&descriptors);
                            let current=self.query_ready_batch_authoritative(&unique_pages).await?;
                            let mut complete=true;
                            for (descriptor,unique_idx) in descriptors.iter_mut().zip(page_map) {
                                let rows = &current[unique_idx];
                                let Some(row)=descriptor.ready_replica(rows) else {complete=false;break};
                                Arc::make_mut(descriptor).row=row.clone();
                            }
                            if complete {
                                self.touch_content_manifest_cache(&doc_key, Arc::new(content_receipt.data.clone()));
                                self.touch_content_checkpoint_lru(&doc_key);
                                chosen=Some((doc_key,content_raw,content_receipt,end,descriptors));
                                break;
                            }
                        }
                        if chosen.is_none() && all_docs_observed && other.is_empty() && !attached_by_macro.is_empty() {
                            if let Some((kv_sample, _, _)) = kv_macro_ctx {
                                let dead: Vec<u64> = attached_by_macro
                                    .into_iter()
                                    .filter_map(|(mid, all_probed)| all_probed.then_some(mid))
                                    .collect();
                                if !dead.is_empty() {
                                    let _ = self.prune_macro_state_ends(kv_sample, &dead).await;
                                }
                            }
                        }
                    }
                }
            }
        }
        let Some((doc_key,raw,receipt,end,descriptors))=chosen else {return Ok(None)};
        let mut entropy=[0u8;16];
        getrandom::fill(&mut entropy).map_err(|error|DataFlowError::Metadata(format!("checkpoint lease entropy failed: {error}")))?;
        let unique_descriptors = Self::dedup_descriptors_for_groups(&descriptors);
        let groups=self.groups(&unique_descriptors,&hex(&entropy))?;
        // The caller must register cleanup BEFORE submitting acquisition.
        // A lost acquire reply still leaves this exact token set available for
        // request-owned reconciliation after physical IO drains.
        Ok(Some(CheckpointSnapshot {receipt,end,session_version,descriptors,groups,raw,phase:AtomicU8::new(0),lane:omni_native_runtime::io::AsyncMutex::new(()),
            authority:self.lease_authority.clone(),key:doc_key,session_key:session.key.clone()}))
    }
    pub(crate) async fn acquire_checkpoint_snapshot(&self,session:&CheckpointSession,
        snapshot:&CheckpointSnapshot)->Result<bool> {
        self.check_checkpoint_session(session)?;
        if session.key!=snapshot.session_key || !Arc::ptr_eq(&snapshot.authority,&self.lease_authority) {
            return Err(DataFlowError::Stale("checkpoint acquisition authority".into()));
        }
        let _lane=snapshot.lane.lock().await;
        snapshot.phase.compare_exchange(0,1,Ordering::AcqRel,Ordering::Acquire)
            .map_err(|_|DataFlowError::Invalid("checkpoint reader acquisition already attempted".into()))?;
        match self.session_command(&snapshot.key,"snapshot",Some(&snapshot.raw),None,
            SessionEffects {acquire:&snapshot.groups,..Default::default()}).await {
            Ok(_)=>{snapshot.phase.store(2,Ordering::Release);Ok(true)},
            Err(DataFlowError::MissingReplica)=>Ok(false),
            Err(error)=>Err(error),
        }
    }
    pub(crate) async fn release_checkpoint_snapshot(&self,snapshot:&CheckpointSnapshot)->Result<()> {
        if !Arc::ptr_eq(&snapshot.authority,&self.lease_authority) {
            return Err(DataFlowError::Stale("checkpoint reader authority".into()));
        }
        let _lane=snapshot.lane.lock().await;
        if snapshot.phase.load(Ordering::Acquire)==3 {return Ok(());}
        // Release remains allowed after request cancellation and after the head
        // advances; reconcile_release touches only this snapshot's reader tokens.
        self.session_command(&snapshot.key,"release",None,None,
            SessionEffects {release:&snapshot.groups,..Default::default()}).await?;
        snapshot.phase.store(3,Ordering::Release);
        Ok(())
    }
}
pub(crate) struct CheckpointSnapshotCleanup {
    metadata:Arc<RedisMetadata>,scope:Arc<RequestScope>,snapshot:Arc<CheckpointSnapshot>,
}
impl crate::global_param::transfers::RequestCleanup for CheckpointSnapshotCleanup {
    fn scope(&self)->&Arc<RequestScope> {&self.scope}
    fn identity(&self)->Result<serde_json::Value> {
        Ok(json!({"kind":"checkpoint_snapshot","key":self.snapshot.key,
            "version":self.snapshot.receipt.version,"groups":self.snapshot.groups}))
    }
    fn close(&self)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<()>>+Send+'_>> {
        Box::pin(self.metadata.release_checkpoint_snapshot(&self.snapshot))
    }
}
impl RedisMetadata {
    pub(crate) fn checkpoint_snapshot_cleanup(self:&Arc<Self>,session:&CheckpointSession,
        snapshot:Arc<CheckpointSnapshot>)->Result<Arc<CheckpointSnapshotCleanup>> {
        self.check_checkpoint_session(session)?;
        if session.key!=snapshot.session_key || !Arc::ptr_eq(&snapshot.authority,&self.lease_authority) {
            return Err(DataFlowError::Stale("checkpoint snapshot cleanup identity".into()));
        }
        Ok(Arc::new(CheckpointSnapshotCleanup {metadata:self.clone(),scope:session.scope.clone(),snapshot}))
    }
}

impl CheckpointSnapshot {
    pub(crate) fn selected_fields(&self)->Result<Vec<(crate::global_param::checkpoint::restore::ComponentKey,
        Vec<Arc<JointDescriptor>>)>> {
        self.held_descriptors()?;
        let record=self.receipt.data.records.iter().find(|record|record.end==self.end)
            .ok_or_else(||DataFlowError::Stale("checkpoint selected endpoint disappeared".into()))?;
        // Preserve the complete field/rank identities for payload loading;
        // flattening pages alone loses the schema needed for joint restore.
        let mut offset=0;
        let mut fields=Vec::new();
        for (member,pages) in self.receipt.data.members().zip(&record.fields) {
            let end=offset+pages.len();
            fields.push((member.clone(),self.descriptors[offset..end].to_vec()));
            offset=end;
        }
        if offset!=self.descriptors.len() {return Err(DataFlowError::Stale("checkpoint acquired field coverage".into()));}
        Ok(fields)
    }
    pub(crate) fn held_descriptors(&self)->Result<&[Arc<JointDescriptor>]> {
        if self.phase.load(Ordering::Acquire)!=2 {
            return Err(DataFlowError::Stale("checkpoint payloads have no acquired reader".into()));
        }
        Ok(&self.descriptors)
    }
}

/// The disposer is admitted in the same scheduler transaction as acquisition.
/// Its cell is populated before the first mutating metadata command, so a lost
/// reply cannot orphan the exact reader token set.
use crate::global_param::resource_prepare::CheckpointEndpointConstraints;
struct CheckpointReadOperation {
    metadata:Arc<RedisMetadata>,store:Arc<crate::global_param::replicas::ReplicaStore>,session:Arc<CheckpointSession>,max_end:u64,
    members:Vec<crate::global_param::checkpoint::restore::RestoreMember>,
    other:Vec<RestoreEvidence>,hash_ids:Vec<String>,endpoint:Option<CheckpointEndpointConstraints>,
    prefix_source:Option<crate::global_param::transfers::NativePrefixSource>,
    kv_macro_sample:Option<(PageIdentity, usize)>,
    snapshot:parking_lot::Mutex<Option<Arc<CheckpointSnapshot>>>,
    local_guards:parking_lot::Mutex<Vec<crate::global_param::replicas::SessionPageProtection>>,
    executed:std::sync::atomic::AtomicBool,
}
impl crate::global_param::transfers::NativeRequestOperation for CheckpointReadOperation {
    fn scope(&self)->&Arc<RequestScope> {&self.session.scope}
    fn identity(&self)->Result<serde_json::Value> {
        Ok(json!({"kind":"checkpoint_read","key":self.session.key,"max_end":self.max_end,
            "members":self.members,"other":self.other,"hash_ids":self.hash_ids,"endpoint":self.endpoint,"prefix_source":self.prefix_source.as_ref().map(|source|source.identity())}))
    }
    fn dependencies(&self)->Vec<u64> {self.prefix_source.iter().map(|source|source.operation()).collect()}
    fn execute(&self)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<serde_json::Value>>+Send+'_>> {
        Box::pin(async move {
            if self.executed.swap(true,Ordering::AcqRel) {
                return Err(DataFlowError::Stale("checkpoint read attempted twice".into()));
            }
            let contract=RestoreContract::new(self.members.clone())?;
            let max_end=match &self.prefix_source {
                Some(source)=>self.max_end.min(u64::try_from(source.matched_rows()?).map_err(|_|DataFlowError::Invalid("checkpoint source row overflow".into()))?),
                None=>self.max_end,
            };
            // If a discovered replica is evicted or relocated between discovery
            // and atomic snapshot lease acquisition (returning MissingReplica),
            // reconcile the failed token set and retry discovery once against
            // fresh authoritative Redis metadata before reporting a miss.
            let mut selected_snapshot = None;
            let macro_ctx = self.kv_macro_sample.as_ref().and_then(|(sample, ps)| {
                let mp = self.store.macro_page_policy().effective_pages(Some(*ps));
                (mp > 1 && *ps > 0).then_some((sample, *ps, mp))
            });
            for attempt in 0..2usize {
                let observed=self.metadata.prepare_checkpoint_snapshot(&self.session,max_end,&contract,&self.other,&self.hash_ids,self.endpoint.as_ref(),macro_ctx).await
                    .map_err(|error|DataFlowError::Stale(format!("checkpoint discovery failed before lease acquisition: {error}")))?;
                let Some(observed)=observed else {
                    return Ok(json!({"kind":"checkpoint_read","end":0,"fields":[]}));
                };
                let snapshot=Arc::new(observed);
                *self.snapshot.lock()=Some(snapshot.clone());
                let acquired=match self.metadata.acquire_checkpoint_snapshot(&self.session,&snapshot).await {
                    Ok(acquired)=>acquired,
                    Err(failure)=>{
                        self.metadata.release_checkpoint_snapshot(&snapshot).await?;
                        return Err(DataFlowError::Stale(format!("checkpoint acquisition failed; reader tokens reconciled: {failure}")));
                    },
                };
                if acquired {
                    selected_snapshot = Some(snapshot);
                    break;
                }
                // An evicted immutable descriptor is a miss, never permission
                // to combine the remaining fields with another generation.
                // Reconcile tokens and invalidate cached pages before retrying.
                self.metadata.release_checkpoint_snapshot(&snapshot).await?;
                let pages: Vec<crate::global_param::replicas::PageIdentity> = snapshot.descriptors.iter().map(|d| d.page.clone()).collect();
                self.metadata.invalidate_directory_pages(&pages);
                *self.snapshot.lock()=None;
                if attempt == 1 {
                    return Ok(json!({"kind":"checkpoint_read","end":0,"fields":[]}));
                }
            }
            let Some(snapshot)=selected_snapshot else {
                return Ok(json!({"kind":"checkpoint_read","end":0,"fields":[]}));
            };
            // Retain local page-protection guards for any locally resident
            // snapshot pages so local eviction cannot drop them before this
            // checkpoint read's cleanup runs (under relaxed directory mode).
            let mut protected_pages: Vec<crate::global_param::replicas::PageIdentity> =
                snapshot.descriptors.iter().map(|d| d.page.clone()).collect();
            protected_pages.sort_unstable();
            protected_pages.dedup();
            if !protected_pages.is_empty() {
                if let Ok(guards) = self.store.protect_existing_pages("checkpoint_snapshot", protected_pages.iter()) {
                    if !guards.is_empty() {
                        self.local_guards.lock().extend(guards);
                        // Local cross-role Decode (distinct OwnerToken) now owns
                        // explicit `local_guards`; release Prefill's bounded
                        // handoff pin immediately while leaving pins armed if
                        // another same-role Prefill request reads concurrently.
                        self.store.note_handoff_pages_consumed_by_owner(
                            &protected_pages,
                            self.session.scope.owner(),
                        );
                    }
                }
            }
            let fields=snapshot.selected_fields()?.into_iter().map(|(key,pages)|json!({"key":key,"pages":pages})).collect::<Vec<_>>();
            let end=usize::try_from(snapshot.end).map_err(|_|DataFlowError::Invalid("checkpoint endpoint overflow".into()))?;
            let hashes=self.hash_ids.get(..end).ok_or_else(||DataFlowError::Invalid("checkpoint identity prefix absent".into()))?;
            let prefix_identity=blake3::hash(&serde_json::to_vec(hashes)?).to_hex().to_string();
            Ok(json!({"kind":"checkpoint_read","end":snapshot.end,"prefix_identity":prefix_identity,
                "version":snapshot.session_version,"chain":snapshot.receipt.chain,"fields":fields}))
        })
    }
}
impl crate::global_param::transfers::RequestCleanup for CheckpointReadOperation {
    fn scope(&self)->&Arc<RequestScope> {&self.session.scope}
    fn identity(&self)->Result<serde_json::Value> {
        Ok(json!({"kind":"checkpoint_read_cleanup","key":self.session.key,"max_end":self.max_end,
            "members":self.members,"other":self.other,"hash_ids":self.hash_ids,"endpoint":self.endpoint,"prefix_source":self.prefix_source.as_ref().map(|source|source.identity())}))
    }
    fn close(&self)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<()>>+Send+'_>> {
        Box::pin(async move {
            let guards=std::mem::take(&mut *self.local_guards.lock());
            crate::global_param::replicas::SessionPageProtection::release_vec(guards);
            let snapshot=self.snapshot.lock().clone();
            if let Some(snapshot)=snapshot {
                self.metadata.release_checkpoint_snapshot(&snapshot).await?;
            }
            Ok(())
        })
    }
}
impl RedisMetadata {
    pub(crate) fn submit_checkpoint_read(self:&Arc<Self>,transfers:&crate::global_param::transfers::PhysicalTransfers,
        owner:crate::lifecycle::OwnerToken,request:u64,operation:u64,cleanup_operation:u64,
        parameter:&str,name:&str,chain:&str,max_end:u64,
        members:Vec<crate::global_param::checkpoint::restore::RestoreMember>,other:Vec<RestoreEvidence>,hash_ids:Vec<String>)
        ->Result<Vec<crate::global_param::transfers::OperationReport>> {
    self.submit_checkpoint_read_constrained(transfers,owner,request,operation,cleanup_operation,
        parameter,name,chain,max_end,members,other,hash_ids,None)
}
pub(crate) fn submit_checkpoint_read_constrained(self:&Arc<Self>,transfers:&crate::global_param::transfers::PhysicalTransfers,
    owner:crate::lifecycle::OwnerToken,request:u64,operation:u64,cleanup_operation:u64,
    parameter:&str,name:&str,chain:&str,max_end:u64,
    members:Vec<crate::global_param::checkpoint::restore::RestoreMember>,other:Vec<RestoreEvidence>,hash_ids:Vec<String>,
    endpoint:Option<CheckpointEndpointConstraints>)->Result<Vec<crate::global_param::transfers::OperationReport>> {
        let (work,cleanup)=self.prepare_checkpoint_read_work(transfers,owner,request,parameter,name,chain,max_end,
            members,other,hash_ids,endpoint,None,None)?;
        transfers.submit_native_request_operation(owner,request,operation,cleanup_operation,work,cleanup)
    }
    /// Build the original read and disposer for atomic PrepareResources
    /// admission. This does not submit, acquire, or query checkpoint metadata.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_checkpoint_read_work(self:&Arc<Self>,transfers:&crate::global_param::transfers::PhysicalTransfers,
        owner:crate::lifecycle::OwnerToken,request:u64,parameter:&str,name:&str,chain:&str,max_end:u64,
        members:Vec<crate::global_param::checkpoint::restore::RestoreMember>,other:Vec<RestoreEvidence>,hash_ids:Vec<String>,
        endpoint:Option<CheckpointEndpointConstraints>,prefix_source:Option<crate::global_param::transfers::NativePrefixSource>,
        kv_macro_sample:Option<(PageIdentity, usize)>)
        ->Result<(Arc<dyn crate::global_param::transfers::NativeRequestOperation>,Arc<dyn crate::global_param::transfers::RequestCleanup>)> {

    if let Some(rule)=&endpoint { rule.accepts(0)?; if max_end>rule.total_rows as u64 {return Err(DataFlowError::Invalid("checkpoint constraint bound".into()));} }
        RestoreContract::new(members.clone())?;
        if other.len()>4096 || hash_ids.len()>1_048_576 || max_end>hash_ids.len() as u64 {return Err(DataFlowError::Invalid("checkpoint restore evidence bound".into()));}
        let scope=transfers.request_scopes(&[(owner,request)])?.remove(0);
        if prefix_source.as_ref().is_some_and(|source|!Arc::ptr_eq(source.scope(),&scope)) {
            return Err(DataFlowError::Stale("checkpoint prefix source changed original scope".into()));
        }
        let session=Arc::new(self.checkpoint_session(parameter,name,chain,scope)?);
        let store=transfers.native_replica_store();
        let work=Arc::new(CheckpointReadOperation {metadata:self.clone(),store,session,max_end,members,other,hash_ids,endpoint,prefix_source,kv_macro_sample,
            snapshot:parking_lot::Mutex::new(None),local_guards:parking_lot::Mutex::new(Vec::new()),executed:std::sync::atomic::AtomicBool::new(false)});
        Ok((work.clone(),work))
    }
}

struct CheckpointPublishOperation {
    metadata:Arc<RedisMetadata>,session:Arc<CheckpointSession>,operation:u64,expected:Option<u64>,
    captured:Vec<u64>,data:CheckpointManifest,hash_ids:Vec<String>,after:Vec<u64>,
    boundary_macro_page_ids:std::collections::BTreeMap<u64,u64>,
    producers:Vec<u64>,
    store:Arc<crate::global_param::replicas::ReplicaStore>,
    obsolete:parking_lot::Mutex<Vec<crate::global_param::replicas::PageIdentity>>,
    sources:parking_lot::Mutex<Option<Vec<Arc<std::sync::OnceLock<Arc<crate::global_param::request_refs::StagedRankPages>>>>>>,
}
impl CheckpointPublishOperation {
    async fn attach_boundary_checkpoints(
        &self,
        records: &[crate::global_param::checkpoint::manifest::CheckpointManifestRecord],
        policy: crate::global_param::checkpoint::retention::RetentionPolicy,
        local_keys: &std::collections::HashMap<
            crate::global_param::replicas::PageIdentity,
            Vec<crate::global_param::replicas::ReplicaKey>,
            ahash::RandomState,
        >,
    ) {
        if !self.store.macro_page_policy().enabled() || local_keys.is_empty() {
            return;
        }
        let Some(sample_page) = records
            .iter()
            .flat_map(|rec| rec.fields.iter().flatten())
            .find(|item| local_keys.contains_key(&item.page))
            .map(|item| &item.page)
        else {
            return;
        };
        let Some((kv_ns, page_size)) = self
            .store
            .macro_directory()
            .resolve_kv_namespace_for_checkpoint(sample_page.parameter.as_ref(), sample_page.revision.as_ref())
        else {
            return;
        };
        let macro_pages = self.store.macro_page_policy().effective_pages(Some(page_size));
        let macro_tokens = macro_pages.saturating_mul(page_size);
        if macro_pages <= 1 || macro_tokens == 0 {
            return;
        }
        let stride = match policy {
            crate::global_param::checkpoint::retention::RetentionPolicy::IntervalCheckpoints { stride, .. } => stride.get() as usize,
            _ => macro_tokens,
        };
        let mut fallback_ends: Vec<usize> = Vec::new();
        let mut resolved_ids: std::collections::BTreeMap<usize, u64> = std::collections::BTreeMap::new();
        for record in records {
            let end = record.end as usize;
            if end == 0 || (end % macro_tokens != 0 && (stride == 0 || end % stride != 0)) {
                continue;
            }
            let block_end = if end % macro_tokens == 0 { end } else { ((end - 1) / macro_tokens + 1) * macro_tokens };
            if let Some(&explicit_id) = self.boundary_macro_page_ids.get(&(block_end as u64)) {
                resolved_ids.insert(block_end, explicit_id);
            } else if block_end <= self.hash_ids.len() {
                fallback_ends.push(block_end);
            }
        }
        if !fallback_ends.is_empty() {
            resolved_ids.extend(derive_macro_boundary_ids(&self.hash_ids, page_size, &fallback_ends));
        }
        let mut by_macro: std::collections::BTreeMap<u64, Vec<u64>> = std::collections::BTreeMap::new();
        for record in records {
            let end = record.end as usize;
            if end == 0 || (end % macro_tokens != 0 && (stride == 0 || end % stride != 0)) {
                continue;
            }
            let block_end = if end % macro_tokens == 0 { end } else { ((end - 1) / macro_tokens + 1) * macro_tokens };
            let Some(&macro_page_id) = resolved_ids.get(&block_end) else {
                continue;
            };
            by_macro.entry(macro_page_id).or_default().push(record.end);
            if end % macro_tokens == 0 {
                let mut ckpt_pairs = Vec::new();
                for group in &record.fields {
                    for item in group {
                        if let Some(keys) = local_keys.get(&item.page) {
                            for rk in keys {
                                let pair = (item.page.clone(), rk.clone());
                                if !ckpt_pairs.contains(&pair) {
                                    ckpt_pairs.push(pair);
                                }
                            }
                        }
                    }
                }
                if !ckpt_pairs.is_empty() {
                    self.store
                        .macro_directory()
                        .attach_boundary_checkpoint(&kv_ns, macro_page_id, ckpt_pairs.clone());
                    self.store.mark_checkpoint_slots_dirty(&ckpt_pairs, false);
                }
            }
        }
        if !by_macro.is_empty() {
            let kv_sample = PageIdentity {
                parameter: kv_ns.parameter,
                revision: kv_ns.revision,
                schema: kv_ns.schema,
                component: "k".into(),
                page_id: 0,
            };
            let items: Vec<(u64, Vec<u64>)> = by_macro.into_iter().collect();
            let _ = self.metadata.publish_macro_state_ends(&kv_sample, &items).await;
        }
    }
}
impl crate::global_param::transfers::NativeRequestOperation for CheckpointPublishOperation {
    fn scope(&self)->&Arc<RequestScope> {&self.session.scope}
    fn identity(&self)->Result<serde_json::Value> {
        Ok(json!({"kind":"checkpoint_publish","key":self.session.key,"operation":self.operation,
            "expected":self.expected,"captured":self.captured,"data":self.data,"hash_ids":self.hash_ids,"after":self.after}))
    }
    fn dependencies(&self)->Vec<u64> {self.after.clone()}
    fn execute(&self)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<serde_json::Value>>+Send+'_>> {
        Box::pin(async move {
            let sources=self.sources.lock().take().ok_or_else(||DataFlowError::Stale("checkpoint publication executed twice".into()))?;
            let proofs=sources.iter().map(|source|source.get().cloned()
                .ok_or_else(||DataFlowError::Stale("checkpoint producer has no completed proof".into())))
                .collect::<Result<Vec<_>>>()?;
            let data=self.data.clone();
            let prior=self.metadata.checkpoint_head(&self.session).await?;
            let version=prior.as_ref().map_or(0,|(_,receipt)|receipt.version);
            let expected=self.expected.unwrap_or(version);
            if expected!=version {return Err(DataFlowError::Stale("checkpoint publication predecessor changed".into()));}
            if let Some((_,prior))=&prior {
                if !data.same_contract(&prior.data) {return Err(DataFlowError::Stale("checkpoint publication schema changed".into()));}
                let same_content=data.records.iter().all(|record|prior.data.records.iter().any(|previous|
                    previous.end==record.end && previous.prefix_identity==record.prefix_identity));
                // Content equality alone cannot discard a fresh capture: the old
                // soft index may have lost every physical replica under pressure.
                let reusable=if same_content {
                    let old=data.records.iter().flat_map(|record|prior.data.records.iter()
                        .filter(move |previous|previous.end==record.end)
                        .flat_map(|previous|previous.fields.iter().flatten())).collect::<Vec<_>>();
                    let owned_old: Vec<Arc<JointDescriptor>> = old.iter().map(|d| (*d).clone()).collect();
                    let (unique_pages, page_map) = RedisMetadata::dedup_descriptor_pages(&owned_old);
                    let current = self.metadata.query_ready_batch_authoritative(&unique_pages).await?;
                    owned_old.iter().zip(page_map).all(|(descriptor, unique_idx)|
                        descriptor.ready_replica(&current[unique_idx]).is_some())
                } else {false};
                if reusable {
                    // An exact immutable content hit needs no new session
                    // version. Still verify every supplied physical proof.
                    CheckpointManifestCandidate::from_producers(self.data.clone(),self.session.scope.clone(),proofs)?;
                    if self.store.macro_page_policy().enabled() {
                        let mut reused_local_keys: std::collections::HashMap<
                            crate::global_param::replicas::PageIdentity,
                            Vec<crate::global_param::replicas::ReplicaKey>,
                            ahash::RandomState,
                        > = std::collections::HashMap::with_hasher(ahash::RandomState::new());
                        for record in &prior.data.records {
                            if !self.data.records.iter().any(|cur| cur.end == record.end) {
                                continue;
                            }
                            for item in record.fields.iter().flatten() {
                                if let Ok(replicas) = self.store.snapshot(&item.page) {
                                    let list = reused_local_keys.entry(item.page.clone()).or_default();
                                    for replica in replicas {
                                        if !list.contains(&replica.key) {
                                            list.push(replica.key);
                                        }
                                    }
                                }
                            }
                        }
                        self.attach_boundary_checkpoints(&prior.data.records, prior.data.contract.policy, &reused_local_keys).await;
                    }
                    let latest_end = self.data.records.iter().map(|record| record.end).max();
                    let mut reused_latest_pages: Vec<crate::global_param::replicas::PageIdentity> = prior
                        .data
                        .records
                        .iter()
                        .filter(|previous| Some(previous.end) == latest_end)
                        .flat_map(|previous| previous.fields.iter().flatten())
                        .map(|item| item.page.clone())
                        .collect();
                    reused_latest_pages.sort_unstable();
                    reused_latest_pages.dedup();
                    if !reused_latest_pages.is_empty()
                        && (self.store.has_shared_metadata() || self.store.has_any_peer_device_pool())
                    {
                        let _ = self.store.protect_handoff_pages(
                            Some((self.session.scope.owner(), self.session.scope.request())),
                            &reused_latest_pages,
                            1,
                        );
                    }
                    let discarded_pages: Vec<crate::global_param::replicas::PageIdentity> = self
                        .data
                        .records
                        .iter()
                        .flat_map(|record| record.fields.iter().flatten())
                        .map(|item| item.page.clone())
                        .filter(|page| reused_latest_pages.binary_search(page).is_err())
                        .collect();
                    self.obsolete.lock().extend(discarded_pages.iter().cloned());
                    self.metadata.release_published_cache_protection(&self.session.scope,
                        self.data.records.iter().flat_map(|record|record.fields.iter().flatten()).map(|item|&item.page))?;
                    self.store.release_request_published_pages(
                        &self.session.scope,
                        self.data.records.iter().flat_map(|record|record.fields.iter().flatten()).map(|item|&item.page),
                    );
                    self.store.clear_handoff_protections_for_pages(
                        self.session.scope.owner(),
                        self.session.scope.request(),
                        discarded_pages.iter(),
                    );
                    return Ok(json!({"kind":"checkpoint_published","version":prior.version,
                        "accepted_end":prior.data.accepted_end,"digest":prior.digest,
                        "producer_operations":self.producers,"reused":true}));
                }
            }
            let captured=data.records.iter().map(|record|record.end).collect::<Vec<_>>();
            let mut local_proof_keys: std::collections::HashMap<
                crate::global_param::replicas::PageIdentity,
                Vec<crate::global_param::replicas::ReplicaKey>,
                ahash::RandomState,
            > = std::collections::HashMap::with_hasher(ahash::RandomState::new());
            if self.store.macro_page_policy().enabled() {
                for proof in &proofs {
                    for (page, key, _) in &proof.rows {
                        let list = local_proof_keys.entry(page.clone()).or_default();
                        if !list.contains(key) {
                            list.push(key.clone());
                        }
                    }
                }
            }
            let candidate=CheckpointManifestCandidate::from_producers(data,self.session.scope.clone(),proofs)?;
            let receipt=self.metadata.publish_checkpoint(&self.session,self.operation,expected,&captured,&candidate,&self.hash_ids).await?;
            // Mount each macro-boundary Linear/SWA checkpoint (1 combined small-page
            // per macro page at `end % macro_page_tokens == 0`) onto its corresponding
            // `MacroBlockEntry` for joint protection & co-eviction. Non-boundary PD
            // handoff / terminal checkpoints remain unmounted so PD transfer and
            // session-tail replacement stay unaffected.
            self.attach_boundary_checkpoints(&receipt.data.records, receipt.data.contract.policy, &local_proof_keys).await;
            if let Some((_,prior))=&prior {
                let retained=receipt.data.records.iter().flat_map(|record|record.fields.iter().flatten())
                    .map(|item|item.page.clone()).collect::<std::collections::HashSet<_>>();
                self.obsolete.lock().extend(prior.data.records.iter().chain(&self.data.records).flat_map(|record|record.fields.iter().flatten())
                    .filter(|item|!retained.contains(&item.page)).map(|item|item.page.clone()));
            }
            let latest_end = receipt.data.records.iter().map(|record| record.end).max();
            let superseded_pages: Vec<crate::global_param::replicas::PageIdentity> = prior
                .iter()
                .flat_map(|(_, previous)| previous.data.records.iter())
                .chain(&receipt.data.records)
                .filter(|record| Some(record.end) != latest_end)
                .flat_map(|record| record.fields.iter().flatten())
                .map(|item| item.page.clone())
                .collect();
            if !superseded_pages.is_empty() {
                self.store.clear_handoff_protections_for_pages(
                    self.session.scope.owner(),
                    self.session.scope.request(),
                    superseded_pages.iter(),
                );
            }
            let latest_pages: Vec<crate::global_param::replicas::PageIdentity> = receipt
                .data
                .records
                .iter()
                .filter(|record| Some(record.end) == latest_end)
                .flat_map(|record| record.fields.iter().flatten())
                .map(|item| item.page.clone())
                .collect();
            if !latest_pages.is_empty() {
                self.store.refresh_handoff_protections_for_pages(&latest_pages);
            }
            // The live engine state is separately owned. Immutable snapshots
            // need content retention, not optional session-wide L1 residency.
            // Real producer pins remain until the caller joins this receipt.
            self.metadata.release_published_cache_protection(&self.session.scope,
                self.data.records.iter().flat_map(|record|record.fields.iter().flatten()).map(|item|&item.page))?;
            self.store.release_request_published_pages(
                &self.session.scope,
                self.data.records.iter().flat_map(|record|record.fields.iter().flatten()).map(|item|&item.page),
            );
            Ok(json!({"kind":"checkpoint_published","version":receipt.version,
                "accepted_end":receipt.data.accepted_end,"digest":receipt.digest,"producer_operations":self.producers}))
        })
    }
}
impl crate::global_param::transfers::RequestCleanup for CheckpointPublishOperation {
    fn scope(&self)->&Arc<RequestScope> {&self.session.scope}
    fn identity(&self)->Result<serde_json::Value> {
        Ok(json!({"kind":"checkpoint_writer_cleanup","key":self.session.key,"writer":self.session.writer,
            "operation":self.operation}))
    }
    fn close(&self)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<()>>+Send+'_>> {
        Box::pin(async move {
            // The canonical scheduler calls this only after all request-family
            // physical jobs have drained, including publications admitted later.
            // Re-read the exact head: a lost publish reply may still have committed.
            // These identities disappeared from the committed manifest, or
            // belonged to a redundant capture. The ordinary replica store
            // still validates every reader/staging lease and exact generation.
            let obsolete=self.obsolete.lock().clone();
            for page in obsolete {
                let replicas=match self.store.snapshot(&page) {
                    Ok(replicas)=>replicas,Err(DataFlowError::NotFound(_))=>continue,Err(error)=>return Err(error),
                };
                for replica in replicas {
                    match self.store.evict(&page,&replica.key).await {
                        Ok(())|Err(DataFlowError::NotFound(_))|Err(DataFlowError::Busy(_))=>{},
                        Err(error)=>return Err(error),
                    }
                }
            }
            let Some(raw)=self.metadata.read_session_document(&self.session.key).await? else {return Ok(())};
            if raw.len()>MAX_PIPELINE_BYTES {return Err(DataFlowError::Invalid("checkpoint cleanup byte bound".into()));}
            let receipt:CheckpointReceipt=serde_json::from_str(&raw)?;
            if receipt.writer!=self.session.writer {return Ok(())};
            self.metadata.retire_checkpoint_writer(&self.session,receipt.version,async {Ok(true)}).await
        })
    }
}
impl RedisMetadata {
    pub(crate) fn submit_checkpoint_publication(self:&Arc<Self>,transfers:&crate::global_param::transfers::PhysicalTransfers,
        owner:crate::lifecycle::OwnerToken,request:u64,operation:u64,cleanup_operation:u64,
        parameter:&str,name:&str,chain:&str,expected:Option<u64>,captured:Vec<u64>,data:CheckpointManifest,
        producer_operations:Vec<u64>,predecessor:Option<u64>,hash_ids:Vec<String>,
        boundary_macro_page_ids:std::collections::BTreeMap<u64,u64>)
        ->Result<Vec<crate::global_param::transfers::OperationReport>> {
        data.validate_delta()?;
        let identities=crate::global_param::checkpoint::identity::checkpoint_prefixes_with_lookahead(&hash_ids,&captured,data.contract.lookahead)?;
        if data.accepted_end.checked_add(data.contract.lookahead).is_none_or(|end|end>hash_ids.len() as u64) || data.records.iter().any(|r|identities.get(&r.end)!=Some(&r.prefix_identity)) {
            return Err(DataFlowError::Invalid("checkpoint publication content identity".into()));
        }
        if captured.len()>crate::global_param::limits::MAX_SEQUENCE_PAGES || captured!=data.records.iter().map(|record|record.end).collect::<Vec<_>>()
            || !data.uses_parameter(parameter)
            || producer_operations.is_empty() || producer_operations.len()>255 {
            return Err(DataFlowError::Invalid("checkpoint publication bounds".into()));
        }
        let scope=transfers.request_scopes(&[(owner,request)])?.remove(0);
        let session=Arc::new(self.checkpoint_session(parameter,name,chain,scope)?);
        let sources=producer_operations.iter().map(|operation|
            transfers.native_producer_dependency(owner,request,*operation)).collect::<Result<Vec<_>>>()?;
        let producers=producer_operations.clone();
        let mut after=producer_operations;after.extend(predecessor);after.sort_unstable();after.dedup();
        let work=Arc::new(CheckpointPublishOperation {metadata:self.clone(),session,operation,expected,captured,data,hash_ids,after,boundary_macro_page_ids,producers,store:transfers.native_replica_store(),
            obsolete:parking_lot::Mutex::new(Vec::new()),sources:parking_lot::Mutex::new(Some(sources))});
        transfers.submit_native_request_operation(owner,request,operation,cleanup_operation,work.clone(),work)
    }
}

#[cfg(test)]
mod checkpoint_endpoint_constraints_tests {
    use super::*;
    #[test]
    fn immutable_candidates_are_filtered_without_rewriting_selected_state() {
        let rule=CheckpointEndpointConstraints {total_rows:12,atomic_ranges:vec![[4,8]],chunk_rows:4};
        let candidates=[7,6,4,0];
        assert_eq!(candidates.into_iter().find(|end|rule.accepts(*end).unwrap()),Some(4));
        assert!(rule.accepts(8).unwrap());
        assert!(!rule.accepts(5).unwrap());
    }
    #[test]
    fn invalid_declarations_fail_even_with_no_checkpoint_candidates() {
        let rule=CheckpointEndpointConstraints {total_rows:12,atomic_ranges:vec![[4,8]],chunk_rows:3};
        assert!(rule.accepts(0).is_err());
        assert!(CheckpointEndpointConstraints {total_rows:3,atomic_ranges:vec![[1,4]],chunk_rows:0}.accepts(0).is_err());
    }
    #[test]
    fn retired_checkpoint_pruning_caps_redis_keys_and_preserves_unretired_docs() {
        omni_native_runtime::task::block_on(async {
            let server = super::matching::fixture::Server::new();
            let meta = RedisMetadata::new(&server.url, "ckpt-prune", 2, Duration::from_secs(2)).unwrap();
            let limit = crate::global_param::limits::SESSION_PUBLICATION_CACHE_SESSIONS;
            let total = limit + 5;
            let mut conn = server.raw();
            // Seed `limit + 5` checkpoint documents: key 0 is unretired (active),
            // keys 1..total are retired.
            for i in 0..total {
                let key = format!("dfv2:{{ckpt-prune}}:checkpoint:k{i}");
                let doc = json!({"retired": i != 0, "v": i}).to_string();
                redis::cmd("SET").arg(&key).arg(&doc).query::<()>(&mut conn).unwrap();
                redis::cmd("SET").arg(format!("revision:{key}")).arg("1").query::<()>(&mut conn).unwrap();
                meta.track_and_prune_retired_checkpoint(&key).await;
            }
            // Active unretired key 0 must NEVER be pruned even after overflowing FIFO.
            let active_key = "dfv2:{ckpt-prune}:checkpoint:k0";
            assert!(redis::cmd("EXISTS").arg(active_key).query::<usize>(&mut conn).unwrap() == 1);
            // Retired keys 1..=4 (overflowed past `limit`) must be deleted cleanly.
            for i in 1..5 {
                let key = format!("dfv2:{{ckpt-prune}}:checkpoint:k{i}");
                assert_eq!(redis::cmd("EXISTS").arg(&key).query::<usize>(&mut conn).unwrap(), 0, "retired key {i} should be pruned");
                assert_eq!(redis::cmd("EXISTS").arg(format!("revision:{key}")).query::<usize>(&mut conn).unwrap(), 0);
            }
            // Most recent `limit` keys remain present.
            let newest = format!("dfv2:{{ckpt-prune}}:checkpoint:k{}", total - 1);
            assert_eq!(redis::cmd("EXISTS").arg(&newest).query::<usize>(&mut conn).unwrap(), 1);
        });
    }

    #[test]
    fn fixed_grid_retention_never_loses_anchors_on_single_token_increments() {
        use crate::global_param::checkpoint::retention::RetentionPolicy;
        let policy = RetentionPolicy::interval(8, true).unwrap();
        let mut committed: Vec<u64> = Vec::new();
        for end in 1u64..=25 {
            committed = policy.plan_through(&committed, &[end], end).unwrap().retained;
        }
        assert_eq!(committed, vec![8, 16, 24, 25]);
    }

    #[test]
    fn optional_macro_state_ends_publish_query_and_prune_on_redis_and_local() {
        omni_native_runtime::task::block_on(async {
            let kv_sample = PageIdentity {
                parameter: "kv_cache".into(),
                revision: "rev1".into(),
                schema: "s1".into(),
                component: "k".into(),
                page_id: 0,
            };
            let server = super::matching::fixture::Server::new();
            let redis_meta = RedisMetadata::new(&server.url, "mbckpt-lean", 2, Duration::from_secs(2)).unwrap();
            let local_meta = RedisMetadata::new_local("mbckpt-lean-local").unwrap();
            for meta in [&local_meta, &redis_meta] {
                meta.publish_macro_state_ends(&kv_sample, &[(9001, vec![8192, 4096, 8192])])
                    .await
                    .unwrap();
                let got = meta
                    .query_macro_state_ends_batch(&kv_sample, &[9001, 9002])
                    .await
                    .unwrap();
                assert_eq!(got, vec![vec![4096, 8192], Vec::<u64>::new()]);
                meta.prune_macro_state_ends(&kv_sample, &[9001]).await.unwrap();
                let after = meta
                    .query_macro_state_ends_batch(&kv_sample, &[9001])
                    .await
                    .unwrap();
                assert!(after[0].is_empty());
            }
        });
    }
}
