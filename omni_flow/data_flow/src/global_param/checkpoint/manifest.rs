//! Typed checkpoint schemas over shared global_param resources. Local session
//! capabilities and distributed manifest candidates retain the same physical
//! producer/reader ownership; distributed CAS lives in the metadata adapter.
use crate::{
    global_param::checkpoint::retention::RetentionPolicy,
    global_param::sessions::{
        Attachment, CommitVersion, PageRef, SessionResources, SessionStore, SessionToken,
        StreamUpdate,
    },
    lifecycle::RequestScope,
    types::{DataFlowError, Result},
};
use std::sync::Arc;
fn invalid(s: &str) -> DataFlowError {
    DataFlowError::Invalid(s.into())
}
use crate::global_param::limits::MAX_SEQUENCE_PAGES as MAX_PAGES;
pub use crate::global_param::checkpoint::restore::ComponentKey;
#[derive(Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointBinding {
    pub key: ComponentKey,
    pub parameter: String,
    pub revision: String,
    pub schema: String,
    pub component: String,
    pub layout: String,
}
#[derive(Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointContract {
    members: Vec<CheckpointBinding>,
    pub(crate) policy: RetentionPolicy,
    #[serde(default,skip_serializing_if="checkpoint_lookahead_is_zero")]
    pub lookahead: u64,
}
#[derive(Clone)]
pub struct CheckpointField {
    pub key: ComponentKey,
    pub pages: Vec<PageRef>,
}
#[derive(Clone)]
pub struct CheckpointRecord {
    pub end: u64,
    pub fields: Vec<CheckpointField>,
}
/// Owns only the selected endpoint's original physical leases. The internal
/// stream offsets are rebased; do not expose this as a complete checkpoint index.
pub struct CheckpointReader {
    resources: Arc<SessionResources>,
    end: u64,
    fields: Vec<(ComponentKey, usize)>,
}
impl CheckpointReader {
    pub fn identity(&self) -> Result<&crate::global_param::sessions::SessionIdentity> {
        self.resources.identity()
    }
    pub fn checkpoint(&self) -> Result<CheckpointRecord> {
        self.resources.identity()?;
        let fields = self
            .fields
            .iter()
            .enumerate()
            .map(|(i, (key, count))| {
                Ok(CheckpointField {
                    key: key.clone(),
                    pages: (0..*count)
                        .map(|offset| self.resources.reference(&stream(i), offset))
                        .collect::<Result<Vec<_>>>()?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(CheckpointRecord {
            end: self.end,
            fields,
        })
    }
}
struct Entry {
    end: u64,
    counts: Vec<usize>,
}
struct Index {
    contract: CheckpointContract,
    accepted_end: u64,
    entries: Vec<Entry>,
}
fn stream(i: usize) -> String {
    format!("checkpoint:{i}")
}
impl CheckpointContract {
    pub fn new(members: Vec<CheckpointBinding>, policy: RetentionPolicy) -> Result<Self> {
        Self::new_with_lookahead(members,policy,0)
    }
    pub fn new_with_lookahead(mut members: Vec<CheckpointBinding>, policy: RetentionPolicy, lookahead:u64) -> Result<Self> {
        if lookahead>1_048_576 {return Err(invalid("checkpoint lookahead bound"));}
        if members.is_empty() || members.len() > 4096 {
            return Err(invalid("checkpoint member bound"));
        }
        members.sort_by(|a, b| a.key.cmp(&b.key));
        if members.windows(2).any(|p| p[0].key == p[1].key)
            || members.iter().any(|m| {
                m.key.field.is_empty()
                    || m.key.field.len() > 128
                    || [
                        &m.parameter,
                        &m.revision,
                        &m.schema,
                        &m.component,
                        &m.layout,
                    ]
                    .iter()
                    .any(|s| s.is_empty() || s.len() > 1024)
            })
        {
            return Err(invalid("checkpoint content/layout binding"));
        }
        Ok(Self { members, policy, lookahead })
    }
    /// Ready pages only. The existing request's transfer job owns loading and
    /// physical fences. A failed CAS drops candidates, never predecessor leases.
    pub async fn publish(
        &self,
        store: &SessionStore,
        token: SessionToken,
        expected: u64,
        scope: &RequestScope,
        accepted_end: u64,
        captured: &[u64],
        mut candidate: Vec<CheckpointRecord>,
    ) -> Result<u64> {
        scope.check()?;
        store.require_local_publication(token)?;
        if candidate.len() > MAX_PAGES || captured.len() > MAX_PAGES {
            return Err(invalid("checkpoint publication bound"));
        }
        let mut updates: Vec<_> = (0..self.members.len())
            .map(|i| StreamUpdate {
                stream: stream(i),
                start: 0,
                pages: vec![],
            })
            .collect();
        let mut entries = Vec::<Entry>::with_capacity(candidate.len());
        let mut pages = 0usize;
        for record in &mut candidate {
            if record.end == 0 || entries.last().is_some_and(|e| e.end >= record.end) {
                return Err(invalid("checkpoint endpoint order"));
            }
            if record.fields.len() != self.members.len() {
                return Err(invalid("incomplete checkpoint group"));
            }
            record.fields.sort_by(|a, b| a.key.cmp(&b.key));
            let mut counts = Vec::with_capacity(self.members.len());
            for (i, field) in record.fields.iter().enumerate() {
                let binding = &self.members[i];
                if field.key != binding.key || field.pages.is_empty() {
                    return Err(invalid("incomplete checkpoint field/rank"));
                }
                if field.pages.iter().any(|r| {
                    r.page.parameter.as_ref() != binding.parameter.as_str()
                        || r.page.revision.as_ref() != binding.revision.as_str()
                        || r.page.schema.as_ref() != binding.schema.as_str()
                        || r.page.component.as_ref() != binding.component.as_str()
                        || r.replica.layout != binding.layout
                }) {
                    return Err(invalid(
                        "checkpoint page differs from content/layout binding",
                    ));
                }
                pages = pages
                    .checked_add(field.pages.len())
                    .filter(|n| *n <= MAX_PAGES)
                    .ok_or_else(|| invalid("checkpoint page bound"))?;
                counts.push(field.pages.len());
                updates[i].pages.extend(field.pages.iter().cloned());
            }
            entries.push(Entry {
                end: record.end,
                counts,
            });
        }
        let index = Index {
            contract: self.clone(),
            accepted_end,
            entries,
        };
        let bytes = std::mem::size_of::<Index>()
            + index.entries.capacity() * std::mem::size_of::<Entry>()
            + index
                .entries
                .iter()
                .map(|e| e.counts.capacity() * std::mem::size_of::<usize>())
                .sum::<usize>()
            + index.contract.members.capacity() * std::mem::size_of::<CheckpointBinding>()
            + index
                .contract
                .members
                .iter()
                .map(|m| {
                    m.key.field.capacity()
                        + m.parameter.capacity()
                        + m.revision.capacity()
                        + m.schema.capacity()
                        + m.component.capacity()
                        + m.layout.capacity()
                })
                .sum::<usize>();
        store.commit_versioned(
            token,
            CommitVersion::Exact(expected),
            updates,
            Some(scope),
            bytes,
            |old, streams, charge| {
                let previous = match &old.attachment {
                    Some(a) => {
                        let p = a.get::<Index>()?;
                        if p.contract != *self || accepted_end < p.accepted_end {
                            return Err(invalid(
                                "checkpoint contract changed or accepted cursor rewound",
                            ));
                        }
                        Some(p)
                    }
                    None if old.number == 0 && old.streams.is_empty() => None,
                    None => {
                        return Err(invalid(
                            "checkpoint publication requires empty or typed session",
                        ))
                    }
                };
                let old_ends = previous
                    .map(|p| p.entries.iter().map(|e| e.end).collect::<Vec<_>>())
                    .unwrap_or_default();
                let plan = self
                    .policy
                    .plan_through(&old_ends, captured, accepted_end)?;
                if plan.retained != index.entries.iter().map(|e| e.end).collect::<Vec<_>>() {
                    return Err(invalid("candidate differs from retention plan"));
                }
                if let Some(previous) = previous {
                    let mut running = vec![0; self.members.len()];
                    let starts: Vec<_> = index
                        .entries
                        .iter()
                        .map(|e| {
                            let start = running.clone();
                            for (offset, count) in running.iter_mut().zip(&e.counts) {
                                *offset += count;
                            }
                            start
                        })
                        .collect();
                    let mut offsets = vec![0; self.members.len()];
                    for entry in &previous.entries {
                        if let Ok(position) = plan.retained.binary_search(&entry.end) {
                            if entry.counts != index.entries[position].counts {
                                return Err(invalid("retained checkpoint shape changed"));
                            }
                            for (i, offset) in offsets.iter().enumerate() {
                                let start = starts[position][i];
                                let before =
                                    &old.streams[&stream(i)][*offset..*offset + entry.counts[i]];
                                let after = &streams[&stream(i)][start..start + entry.counts[i]];
                                if before
                                    .iter()
                                    .zip(after)
                                    .any(|(a, b)| a.page() != b.page() || a.replica() != b.replica())
                                {
                                    return Err(invalid("retained checkpoint content changed"));
                                }
                            }
                        }
                        for (offset, count) in offsets.iter_mut().zip(&entry.counts) {
                            *offset += count;
                        }
                    }
                }
                Ok(Some(Attachment::new(index, charge)))
            },
            || Ok(()),
        )
    }
    pub async fn borrow(
        &self,
        store: &SessionStore,
        token: SessionToken,
        scope: Arc<RequestScope>,
    ) -> Result<Arc<SessionResources>> {
        let resources = store.borrow_current(scope, token)?;
        self.index(&resources)?;
        Ok(resources)
    }
    /// Request entrypoint: choose and narrow one immutable generation, then
    /// release the temporary whole-table reader before returning to the caller.
    pub async fn borrow_selected(
        &self,
        store: &SessionStore,
        token: SessionToken,
        scope: Arc<RequestScope>,
        max_end: u64,
        contract: &crate::global_param::checkpoint::restore::RestoreContract,
        other: &[crate::global_param::checkpoint::restore::RestoreEvidence],
    ) -> Result<Option<CheckpointReader>> {
        let all = self.borrow(store, token, scope).await?;
        self.select_reader(&all, max_end, contract, other)
    }
    fn index<'a>(&self, resources: &'a SessionResources) -> Result<&'a Index> {
        let index = resources.attachment::<Index>()?;
        if index.contract != *self {
            return Err(invalid("checkpoint reader contract changed"));
        }
        Ok(index)
    }
    pub fn endpoints(&self, resources: &SessionResources) -> Result<Vec<u64>> {
        Ok(self
            .index(resources)?
            .entries
            .iter()
            .map(|e| e.end)
            .collect())
    }
    /// Project this immutable, physically held checkpoint generation into the
    /// shared restore solver. Every field/rank participates, including fields
    /// with no available endpoint. The borrower owns the original page leases.
    pub fn restore_evidence(
        &self,
        resources: &SessionResources,
    ) -> Result<Vec<crate::global_param::checkpoint::restore::RestoreEvidence>> {
        use crate::global_param::checkpoint::restore::{
            RestoreCoverage, RestoreEvidence,
        };
        let ends = self.endpoints(resources)?;
        Ok(self
            .members
            .iter()
            .map(|member| RestoreEvidence {
                key: member.key.clone(),
                coverage: RestoreCoverage::Checkpoints { ends: ends.clone() },
            })
            .collect())
    }
    pub fn select_restore(
        &self,
        resources: &SessionResources,
        max_end: u64,
        contract: &crate::global_param::checkpoint::restore::RestoreContract,
        other: &[crate::global_param::checkpoint::restore::RestoreEvidence],
    ) -> Result<Option<CheckpointRecord>> {
        let index = self.index(resources)?;
        let mut evidence = self.restore_evidence(resources)?;
        evidence.extend_from_slice(other);
        contract
            .select(max_end.min(index.accepted_end), &evidence)?
            .map(|end| self.checkpoint(resources, end))
            .transpose()
    }
    /// Select from the held generation, then retain only the chosen state.
    /// Drop the original whole-table reader after this succeeds to release its
    /// unrelated pages. Selection never refreshes a mutable session version.
    pub fn select_reader(
        &self,
        resources: &SessionResources,
        max_end: u64,
        contract: &crate::global_param::checkpoint::restore::RestoreContract,
        other: &[crate::global_param::checkpoint::restore::RestoreEvidence],
    ) -> Result<Option<CheckpointReader>> {
        let Some(record) = self.select_restore(resources, max_end, contract, other)? else {
            return Ok(None);
        };
        self.reader_at(resources, record.end).map(Some)
    }
    pub fn reader_at(&self, resources: &SessionResources, end: u64) -> Result<CheckpointReader> {
        let index = self.index(resources)?;
        let position = index
            .entries
            .binary_search_by_key(&end, |e| e.end)
            .map_err(|_| DataFlowError::NotFound("checkpoint endpoint".into()))?;
        let ranges = self
            .members
            .iter()
            .enumerate()
            .map(|(i, _)| {
                let start: usize = index.entries[..position].iter().map(|e| e.counts[i]).sum();
                (stream(i), start..start + index.entries[position].counts[i])
            })
            .collect();
        let fields = self
            .members
            .iter()
            .zip(&index.entries[position].counts)
            .map(|(member, count)| (member.key.clone(), *count))
            .collect();
        Ok(CheckpointReader {
            resources: resources.select_ranges(ranges)?,
            end,
            fields,
        })
    }
    /// Recheck the chosen endpoint against this held version, not a later
    /// mutable index. It is invalid to combine payloads from different versions.
    pub fn checkpoint(&self, resources: &SessionResources, end: u64) -> Result<CheckpointRecord> {
        let index = self.index(resources)?;
        let position = index
            .entries
            .binary_search_by_key(&end, |e| e.end)
            .map_err(|_| DataFlowError::NotFound("checkpoint endpoint".into()))?;
        let fields = self
            .members
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let start: usize = index.entries[..position].iter().map(|e| e.counts[i]).sum();
                let pages = (start..start + index.entries[position].counts[i])
                    .map(|offset| resources.reference(&stream(i), offset))
                    .collect::<Result<Vec<_>>>()?;
                Ok(CheckpointField {
                    key: m.key.clone(),
                    pages,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(CheckpointRecord { end, fields })
    }
}

/// Portable schema for the shared distributed session publication transport.
/// Descriptors name immutable replicas; only global_param leases own pages.
#[derive(Clone)]
pub(crate) struct CheckpointManifest {
    pub contract: CheckpointContract,
    pub accepted_end: u64,
    pub records: Vec<CheckpointManifestRecord>,
}
#[derive(Clone)]
pub(crate) struct CheckpointManifestRecord {
    pub end: u64,
    pub prefix_identity:String,
    pub fields: Vec<Vec<Arc<crate::global_param::metadata::redis::JointDescriptor>>>,
}
impl serde::Serialize for CheckpointManifest {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        #[derive(serde::Serialize)]
        struct WireRecord<'a> {
            end: u64,
            prefix_identity: &'a str,
            field_indices: Vec<Vec<usize>>,
        }
        #[derive(serde::Serialize)]
        struct WireManifest<'a> {
            contract: &'a CheckpointContract,
            accepted_end: u64,
            descriptors: Vec<&'a crate::global_param::metadata::redis::JointDescriptor>,
            records: Vec<WireRecord<'a>>,
        }
        let mut descriptors: Vec<&crate::global_param::metadata::redis::JointDescriptor> = Vec::new();
        let mut index_by_desc: std::collections::HashMap<
            &crate::global_param::metadata::redis::JointDescriptor,
            usize,
        > = std::collections::HashMap::new();
        let mut wire_records = Vec::with_capacity(self.records.len());
        for record in &self.records {
            let mut field_indices = Vec::with_capacity(record.fields.len());
            for field in &record.fields {
                let mut indices = Vec::with_capacity(field.len());
                for descriptor in field {
                    let idx = *index_by_desc.entry(descriptor.as_ref()).or_insert_with(|| {
                        let next = descriptors.len();
                        descriptors.push(descriptor.as_ref());
                        next
                    });
                    indices.push(idx);
                }
                field_indices.push(indices);
            }
            wire_records.push(WireRecord {
                end: record.end,
                prefix_identity: record.prefix_identity.as_str(),
                field_indices,
            });
        }
        WireManifest {
            contract: &self.contract,
            accepted_end: self.accepted_end,
            descriptors,
            records: wire_records,
        }
        .serialize(serializer)
    }
}
impl<'de> serde::Deserialize<'de> for CheckpointManifest {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct WireRecord {
            end: u64,
            prefix_identity: String,
            #[serde(default)]
            fields: Option<Vec<Vec<Arc<crate::global_param::metadata::redis::JointDescriptor>>>>,
            #[serde(default)]
            field_indices: Option<Vec<Vec<usize>>>,
        }
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct WireManifest {
            contract: CheckpointContract,
            accepted_end: u64,
            #[serde(default)]
            descriptors: Vec<Arc<crate::global_param::metadata::redis::JointDescriptor>>,
            records: Vec<WireRecord>,
        }
        let wire = WireManifest::deserialize(deserializer)?;
        let mut records = Vec::with_capacity(wire.records.len());
        for rec in wire.records {
            let fields = match (rec.fields, rec.field_indices) {
                (Some(fields), None) => fields,
                (None, Some(field_indices)) => {
                    let mut decoded = Vec::with_capacity(field_indices.len());
                    for indices in field_indices {
                        let mut group = Vec::with_capacity(indices.len());
                        for idx in indices {
                            let descriptor = wire.descriptors.get(idx).ok_or_else(|| {
                                serde::de::Error::custom(format!(
                                    "checkpoint manifest descriptor index {idx} out of bounds (len={})",
                                    wire.descriptors.len()
                                ))
                            })?;
                            group.push(descriptor.clone());
                        }
                        decoded.push(group);
                    }
                    decoded
                }
                _ => {
                    return Err(serde::de::Error::custom(
                        "checkpoint manifest record must provide exactly one of fields or field_indices",
                    ));
                }
            };
            records.push(CheckpointManifestRecord {
                end: rec.end,
                prefix_identity: rec.prefix_identity,
                fields,
            });
        }
        Ok(CheckpointManifest {
            contract: wire.contract,
            accepted_end: wire.accepted_end,
            records,
        })
    }
}
/// Not deserializable: constructing a candidate requires actual native readers.
pub(crate) struct CheckpointManifestCandidate {
    pub data: CheckpointManifest,
    hold: CheckpointHold,
}
impl CheckpointContract {
    pub(crate) fn manifest_candidate(&self, resources: Arc<SessionResources>, identities:&std::collections::BTreeMap<u64,String>) -> Result<CheckpointManifestCandidate> {
        let index = self.index(&resources)?;
        let columns = (0..self.members.len()).map(|i| {
            resources.held_pages(&stream(i))?.map(|page| page?.publication_descriptor()).collect::<Result<Vec<_>>>()
        }).collect::<Result<Vec<_>>>()?;
        let mut offsets = vec![0; self.members.len()];
        let records = index.entries.iter().map(|entry| {
            let fields = entry.counts.iter().enumerate().map(|(i, count)| {
                let start = offsets[i]; offsets[i] += count;
                columns[i][start..offsets[i]].to_vec()
            }).collect();
            Ok(CheckpointManifestRecord {end: entry.end, fields,
                prefix_identity:identities.get(&entry.end).ok_or_else(||invalid("checkpoint prefix identity absent"))?.clone()})
        }).collect::<Result<Vec<_>>>()?;
        let data = CheckpointManifest {contract:self.clone(), accepted_end:index.accepted_end, records};
        data.validate()?;
        Ok(CheckpointManifestCandidate {data, hold:CheckpointHold::Session(resources)})
    }
}
impl CheckpointManifest {
    pub(crate) fn same_contract(&self,other:&Self)->bool {self.contract==other.contract}
    pub(crate) fn uses_parameter(&self,parameter:&str)->bool {
        self.contract.members.iter().all(|member|member.parameter==parameter)
    }
    /// Append actual captures to the immutable predecessor. Retained records
    /// come from the authoritative head, never from reconstructed client state.
    pub(crate) fn merge_successor(&self,prior:&Self,captured:&[u64])->Result<Self> {
        if self.contract!=prior.contract || self.accepted_end<prior.accepted_end
            || captured!=self.records.iter().map(|record|record.end).collect::<Vec<_>>() {
            return Err(invalid("checkpoint delta contract/capture coverage"));
        }
        let old=prior.records.iter().map(|record|record.end).collect::<Vec<_>>();
        let retained=self.contract.policy.plan_through(&old,captured,self.accepted_end)?.retained;
        let records=retained.into_iter().map(|end|prior.records.iter().chain(&self.records)
            .find(|record|record.end==end).cloned().ok_or_else(||invalid("checkpoint retained capture absent")))
            .collect::<Result<Vec<_>>>()?;
        let result=Self {contract:self.contract.clone(),accepted_end:self.accepted_end,records};
        result.validate_successor(prior,captured)?;
        Ok(result)
    }
    /// Retain only endpoints proven to belong to the incoming content prefix.
    /// A new request may branch before the previous terminal endpoint; leases
    /// on the old immutable generation remain valid through the shared CAS.
    pub(crate) fn merge_lineage(&self,prior:&Self,captured:&[u64],hash_ids:&[String])->Result<Self> {
        self.validate_delta()?; prior.validate()?;
        if !self.same_contract(prior) || captured!=self.records.iter().map(|r|r.end).collect::<Vec<_>>() {
            return Err(invalid("checkpoint lineage contract/capture coverage"));
        }
        let ends=prior.records.iter().filter(|r|r.end<=self.accepted_end).map(|r|r.end).collect::<Vec<_>>();
        let identities=crate::global_param::checkpoint::identity::checkpoint_prefixes_with_lookahead(hash_ids,&ends,self.contract.lookahead)?;
        let mut records=std::collections::BTreeMap::new();
        for record in &prior.records {
            if identities.get(&record.end)==Some(&record.prefix_identity) {
                records.insert(record.end,record.clone());
            }
        }
        for record in &self.records {
            // A fresh canonical producer proof refreshes physical locations for
            // the same immutable content; the prior index may outlive its cache.
            records.insert(record.end,record.clone());
        }
        let all=records.keys().copied().collect::<Vec<_>>();
        let retained=self.contract.policy.plan_through(&[],&all,self.accepted_end)?.retained;
        let result=Self {contract:self.contract.clone(),accepted_end:self.accepted_end,
            records:retained.into_iter().map(|end|records.remove(&end).unwrap()).collect()};
        result.validate()?;
        Ok(result)
    }
    pub(crate) fn members(&self)->impl Iterator<Item=&ComponentKey> {
        self.contract.members.iter().map(|member|&member.key)
    }
    pub(crate) fn validate(&self) -> Result<()> {
        self.validate_delta()?;
        let ends = self.records.iter().map(|record| record.end).collect::<Vec<_>>();
        let plan = self.contract.policy.plan_through(&[], &ends, self.accepted_end)?;
        if plan.retained != ends {return Err(invalid("checkpoint manifest retention"));}
        Ok(())
    }
    /// A capture delta is not a complete index. Only the metadata owner can
    /// validate interval coverage after merging the immutable predecessor.
    pub(crate) fn validate_delta(&self) -> Result<()> {
        let canonical = CheckpointContract::new_with_lookahead(self.contract.members.clone(), self.contract.policy,self.contract.lookahead)?;
        if canonical != self.contract {return Err(invalid("checkpoint manifest member order"));}
        if self.records.len()>65536 || self.records.iter().any(|r|r.end==0 || r.end>self.accepted_end)
            || self.records.windows(2).any(|r|r[0].end>=r[1].end) {
            return Err(invalid("checkpoint delta endpoint order/bound"));
        }
        let mut pages = 0usize;
        for record in &self.records {
            if record.prefix_identity.len()!=64 || !record.prefix_identity.bytes().all(|byte|byte.is_ascii_hexdigit()) {
                return Err(invalid("checkpoint content prefix identity"));
            }
            if record.fields.len() != self.contract.members.len() {return Err(invalid("checkpoint manifest field coverage"));}
            for (binding, descriptors) in self.contract.members.iter().zip(&record.fields) {
                pages = pages.checked_add(descriptors.len()).filter(|n| *n <= MAX_PAGES)
                    .ok_or_else(|| invalid("checkpoint manifest page bound"))?;
                if descriptors.is_empty() || descriptors.iter().any(|d| {
                    d.page.parameter.as_ref() != binding.parameter || d.page.revision.as_ref() != binding.revision
                    || d.page.schema.as_ref() != binding.schema || d.page.component.as_ref() != binding.component
                    || d.row.layout != binding.layout
                }) {return Err(invalid("checkpoint manifest content/layout binding"));}
            }
        }
        Ok(())
    }
    pub(crate) fn validate_initial(&self, captured:&[u64]) -> Result<()> {
        self.validate()?;
        let plan=self.contract.policy.plan_through(&[],captured,self.accepted_end)?;
        if plan.retained!=self.records.iter().map(|r|r.end).collect::<Vec<_>>() {
            return Err(invalid("initial checkpoint differs from actual captures"));
        }
        Ok(())
    }
    pub(crate) fn validate_successor(&self, prior: &Self, captured: &[u64]) -> Result<()> {
        self.validate()?; prior.validate()?;
        if self.contract != prior.contract || self.accepted_end < prior.accepted_end {
            return Err(invalid("checkpoint manifest contract or cursor changed"));
        }
        let old = prior.records.iter().map(|r| r.end).collect::<Vec<_>>();
        let plan = self.contract.policy.plan_through(&old, captured, self.accepted_end)?;
        if plan.retained != self.records.iter().map(|r| r.end).collect::<Vec<_>>() {
            return Err(invalid("checkpoint manifest successor retention"));
        }
        for before in &prior.records {
            if let Some(after) = self.records.iter().find(|r| r.end == before.end) {
                if before.fields != after.fields || before.prefix_identity != after.prefix_identity {return Err(invalid("retained checkpoint descriptors changed"));}
            }
        }
        Ok(())
    }
    pub(crate) fn restore_evidence(&self,
        other:&[crate::global_param::checkpoint::restore::RestoreEvidence],
        identities:&std::collections::BTreeMap<u64,String>) -> Result<Vec<crate::global_param::checkpoint::restore::RestoreEvidence>> {
        use crate::global_param::checkpoint::restore::{RestoreEvidence, RestoreCoverage};
        self.validate()?;
        let ends = self.records.iter().filter(|record|identities.get(&record.end)==Some(&record.prefix_identity)).map(|r|r.end).collect::<Vec<_>>();
        let mut evidence = self.contract.members.iter().map(|member| RestoreEvidence {
            key:member.key.clone(), coverage:RestoreCoverage::Checkpoints {ends:ends.clone()}
        }).collect::<Vec<_>>();
        evidence.extend_from_slice(other);
        Ok(evidence)
    }
}

/// Holds only canonical global_param capabilities, never caller-supplied proof.
enum CheckpointHold {
    Session(Arc<SessionResources>),
    Producers {scope:Arc<RequestScope>,proofs:Vec<Arc<crate::global_param::request_refs::StagedRankPages>>},
}
impl CheckpointManifestCandidate {
    pub(crate) fn scope(&self)->&Arc<RequestScope> {
        match &self.hold {CheckpointHold::Session(resources)=>resources.scope(),
            CheckpointHold::Producers {scope,..}=>scope}
    }
    pub(crate) fn check(&self)->Result<()> {
        self.scope().check()?;
        match &self.hold {
            CheckpointHold::Session(resources)=>{resources.identity()?;},
            CheckpointHold::Producers {scope,proofs}=>{
                if proofs.is_empty() || proofs.iter().any(|proof|!Arc::ptr_eq(&proof.scope,scope) || proof.staging.is_some()) {
                    return Err(invalid("checkpoint requires same-request completed public producers"));
                }
            },
        }
        Ok(())
    }
    pub(crate) fn from_producers(data:CheckpointManifest,scope:Arc<RequestScope>,
        proofs:Vec<Arc<crate::global_param::request_refs::StagedRankPages>>)->Result<Self> {
        data.validate_delta()?;
        let candidate=Self {data,hold:CheckpointHold::Producers {scope,proofs}};
        candidate.check()?;
        let CheckpointHold::Producers {proofs,..}=&candidate.hold else {unreachable!()};
        let mut held=std::collections::HashSet::new();
        for proof in proofs {
            if proof.rows.len()!=proof.row_participants.len() || proof.rows.len()!=proof.leases.len() {
                return Err(invalid("checkpoint producer proof coverage"));
            }
            for ((page,key,allocation),participant) in proof.rows.iter().zip(&proof.row_participants) {
                let row=crate::global_param::metadata::redis::PublishedReplica::from_allocation(key,allocation)?;
                held.insert((participant.rank,page.clone(),serde_json::to_string(&row)?));
            }
        }
        for record in &candidate.data.records {
            for (binding,descriptors) in candidate.data.contract.members.iter().zip(&record.fields) {
                for descriptor in descriptors {
                    if !held.contains(&(binding.key.rank,descriptor.page.clone(),serde_json::to_string(&descriptor.row)?)) {
                        return Err(invalid("checkpoint descriptor has no original completed rank proof"));
                    }
                }
            }
        }
        Ok(candidate)
    }
}

#[cfg(test)]
mod manifest_tests {
    use super::*;
    use crate::global_param::{metadata::redis::{JointDescriptor,PublishedReplica},replicas::PageIdentity};
    fn data(ends:&[u64],rows:&[String],seed:u64)->CheckpointManifest {
        let contract=CheckpointContract::new(vec![CheckpointBinding {key:ComponentKey {field:"state".into(),rank:0},
            parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"c".into(),layout:"l".into()}],
            RetentionPolicy::interval(4,true).unwrap()).unwrap();
        let identities=crate::global_param::checkpoint::identity::checkpoint_prefixes(rows,ends).unwrap();
        CheckpointManifest {contract,accepted_end:*ends.last().unwrap(),records:ends.iter().map(|end|
            CheckpointManifestRecord {end:*end,prefix_identity:identities[end].clone(),fields:vec![vec![Arc::new(JointDescriptor {
                page:PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"c".into(),page_id:seed+end},
                row:PublishedReplica {id:"i".into(),provider:"host".into(),epoch:"1".into(),layout:"l".into(),
                    generation:"1".into(),slot:"1".into(),bytes:"8".into(),state:"ready".into()}})]]}).collect()}
    }
    #[test]
    fn delta_needs_authoritative_anchors_and_preserves_old_readers() {
        let rows=(0..12).map(|n|n.to_string()).collect::<Vec<_>>();
        let old=data(&[4,6],&rows,10);old.validate().unwrap();
        let next=data(&[8],&rows,20);next.validate_delta().unwrap();
        assert!(next.validate().is_err());
        let merged=next.merge_lineage(&old,&[8],&rows).unwrap();
        assert_eq!(merged.records.iter().map(|r|r.end).collect::<Vec<_>>(),[4,8]);
        assert_eq!(merged.records[0].fields,old.records[0].fields);
        assert_eq!(old.records.iter().map(|r|r.end).collect::<Vec<_>>(),[4,6]);
        assert!(data(&[12],&rows,30).merge_lineage(&old,&[12],&rows).is_err());
    }
    #[test]
    fn successor_branch_replaces_dependent_anchor() {
        let rows=(0..10).map(|n|n.to_string()).collect::<Vec<_>>();
        let dependent=|ends:&[u64],rows:&[String],seed| {
            let mut value=data(ends,rows,seed);
            value.contract.lookahead=1;
            let ids=crate::global_param::checkpoint::identity::checkpoint_prefixes_with_lookahead(rows,ends,1).unwrap();
            for record in &mut value.records {record.prefix_identity=ids[&record.end].clone();}
            value
        };
        let old=dependent(&[4,6],&rows,10);
        let mut branch=rows.clone();branch[4]="99".into();
        // A replacement capture at cursor 4 differs despite identical rows 0..4.
        let fresh=dependent(&[4,8],&branch,30);
        let merged=fresh.merge_lineage(&old,&[4,8],&branch).unwrap();
        assert_eq!(merged.records[0].fields,fresh.records[0].fields);
        assert_ne!(merged.records[0].fields,old.records[0].fields);
        assert!(dependent(&[8],&branch,30).merge_lineage(&old,&[8],&branch).is_err());
        assert!(fresh.merge_lineage(&data(&[4,6],&rows,10),&[4,8],&branch).is_err());
    }
    #[test]
    fn branching_preserves_only_content_proven_anchors() {
        let rows=(0..12).map(|n|n.to_string()).collect::<Vec<_>>();
        let old=data(&[4,8,10],&rows,10);
        let mut changed=rows.clone();changed[5]="99".into();
        let next=data(&[7],&changed,30);
        let merged=next.merge_lineage(&old,&[7],&changed).unwrap();
        assert_eq!(merged.records.iter().map(|r|r.end).collect::<Vec<_>>(),[4,7]);
        changed[0]="100".into();
        assert!(data(&[7],&changed,40).merge_lineage(&old,&[7],&changed).is_err());
        assert!(data(&[4,7],&changed,40).merge_lineage(&old,&[4,7],&changed).is_ok());
    }
    #[test]
    fn packed_multi_field_manifest_deduplicates_shared_descriptors_wire_size() {
        let field_count = 70usize;
        let rank_count = 2usize;
        let checkpoint_count = 60usize;
        let mut members = Vec::with_capacity(field_count * rank_count);
        for field_idx in 0..field_count {
            for rank in 0..rank_count {
                members.push(CheckpointBinding {
                    key: ComponentKey {
                        field: format!("layer.{field_idx}.state"),
                        rank: rank as u32,
                    },
                    parameter: "kv_cache".into(),
                    revision: "rev1".into(),
                    schema: "native-paged-v2".into(),
                    component: format!("packed.rank.{rank}"),
                    layout: format!("layout.r{rank}"),
                });
            }
        }
        let contract = CheckpointContract::new(members, RetentionPolicy::interval(64, true).unwrap()).unwrap();
        let rows: Vec<String> = (0..(checkpoint_count * 64)).map(|n| n.to_string()).collect();
        let ends: Vec<u64> = (1..=checkpoint_count).map(|i| (i * 64) as u64).collect();
        let identities = crate::global_param::checkpoint::identity::checkpoint_prefixes(&rows, &ends).unwrap();
        let mut records = Vec::with_capacity(checkpoint_count);
        for &end in &ends {
            let rank_descs: Vec<Arc<JointDescriptor>> = (0..rank_count)
                .map(|rank| {
                    Arc::new(JointDescriptor {
                        page: PageIdentity {
                            parameter: "kv_cache".into(),
                            revision: "rev1".into(),
                            schema: "native-paged-v2".into(),
                            component: format!("packed.rank.{rank}").into(),
                            page_id: end * 10 + rank as u64,
                        },
                        row: PublishedReplica {
                            id: format!("replica-id-packed-rank-{rank}-node-10-238-143-179").into(),
                            provider: "10.238.143.179:46285".into(),
                            epoch: "1797906708995812941".into(),
                            layout: format!("layout.r{rank}"),
                            generation: "1".into(),
                            slot: format!("{}", end % 32),
                            bytes: "64700000".into(),
                            state: "ready".into(),
                        },
                    })
                })
                .collect();
            let mut fields = Vec::with_capacity(field_count * rank_count);
            for _ in 0..field_count {
                for desc in &rank_descs {
                    fields.push(vec![desc.clone()]);
                }
            }
            records.push(CheckpointManifestRecord {
                end,
                prefix_identity: identities[&end].clone(),
                fields,
            });
        }
        let manifest = CheckpointManifest {
            contract,
            accepted_end: *ends.last().unwrap(),
            records,
        };
        manifest.validate().unwrap();
        let wire = serde_json::to_string(&manifest).unwrap();
        assert!(
            wire.len() < 256 * 1024,
            "compact packed manifest must stay well below 256 KiB fast-path budget, got {} bytes",
            wire.len()
        );
        let roundtrip: CheckpointManifest = serde_json::from_str(&wire).unwrap();
        roundtrip.validate().unwrap();
        assert_eq!(roundtrip.accepted_end, manifest.accepted_end);
        assert_eq!(roundtrip.records.len(), manifest.records.len());
        for (lhs, rhs) in manifest.records.iter().zip(roundtrip.records.iter()) {
            assert_eq!(lhs.end, rhs.end);
            assert_eq!(lhs.prefix_identity, rhs.prefix_identity);
            assert_eq!(lhs.fields, rhs.fields);
        }
    }
}

fn checkpoint_lookahead_is_zero(value:&u64)->bool {*value==0}
