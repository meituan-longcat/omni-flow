//! Exact-descriptor reader transactions. No TTL unlock and no network in Drop.
use super::{
    CompactWireHeader, CompactWireHeaderTable, CompactWireRow, PageSuffixEncoder, PublishedReplica,
    RedisMetadata, hex,
};
use crate::{global_param::replicas::PageIdentity, types::{DataFlowError, Result}};
use serde_json::json;
use std::{collections::{BTreeMap, HashMap, HashSet}, sync::Arc};
use std::sync::atomic::{AtomicBool,AtomicUsize,Ordering};

#[derive(Clone,Copy,Debug)]
pub enum LeaseOrigin { Other, Sequence, Prefix, Preload, RemoteSource, PublishedRead }
#[derive(Default)]
pub(super) struct LeaseCounters {counts:[AtomicUsize;6]}
impl LeaseCounters {
    fn add(&self,origin:LeaseOrigin,count:usize) {self.counts[origin as usize].fetch_add(count,Ordering::Relaxed);}
    fn remove(&self,origin:LeaseOrigin,count:usize) {self.counts[origin as usize].fetch_sub(count,Ordering::Relaxed);}
    fn snapshot(&self)->serde_json::Value {
        let names=["other","sequence","prefix","preload","remote_source","published_read"];
        json!(names.iter().enumerate().map(|(index,name)|(*name,self.counts[index].load(Ordering::Relaxed)))
            .collect::<HashMap<_,_>>())
    }
}

/// Opaque ownership of one atomic descriptor set. Deliberately not Clone or
/// serializable: a poll response must not create a second release capability.
/// Abandonment retains Redis locks; durable reconciliation is not implemented.
#[must_use = "retain through IO; release only after every consumer has finished"]
pub struct RedisReadLease {
    authority: Arc<()>,
    items: Vec<(PageIdentity, PublishedReplica)>,
    token: String,
    released: AtomicBool,
    origin: LeaseOrigin,
    counters: Arc<LeaseCounters>,
    strict: bool,
}

impl Drop for RedisReadLease {
    fn drop(&mut self) {
        static ABANDONED:AtomicUsize=AtomicUsize::new(0);
        if self.released.load(Ordering::Acquire) || std::env::var_os("OMNI_FLOW_V2_TRACE_LEASE_DROP").is_none() {return;}
        let count=ABANDONED.fetch_add(1,Ordering::Relaxed)+1;
        if count<=4 {
            eprintln!("data flow v2 unreleased descriptor lease: batch={} origin={:?} pages={} first={:?} backtrace={}",
                count,self.origin,self.items.len(),self.items.first().map(|(page,_)|page),std::backtrace::Backtrace::force_capture());
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReleaseReconciliation { ReleasedNow, AlreadyReleased }
impl RedisReadLease {
    pub fn descriptors(&self) -> impl ExactSizeIterator<Item = (&PageIdentity, &PublishedReplica)> {
        self.items.iter().map(|(page, row)| (page, row))
    }
}

/// A bounded exact-descriptor transaction, independent of any session schema.
#[derive(Clone,Debug,serde::Serialize,serde::Deserialize,PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct LeaseGroup {
    pub(super) keys: Vec<String>,
    pub(super) pages: Vec<Vec<serde_json::Value>>,
}

#[cfg(test)]
#[derive(serde::Serialize)]
struct ReadyPages<'a> {
    pages: &'a [Vec<serde_json::Value>],
}
#[derive(serde::Serialize)]
struct CompactBatchLeasePayload<'a> {
    headers: Vec<CompactWireHeader<'a>>,
    token: &'a str,
    pages: Vec<Vec<CompactWireRow<'a>>>,
}

impl RedisMetadata {
    #[cfg(test)]
    fn ready_publication_command(group: &LeaseGroup) -> Result<redis::Cmd> {
        Self::command("publish_ready", &group.keys, ReadyPages { pages: &group.pages })
    }
    #[cfg(test)]
    pub(super) async fn publish_ready_pages(&self, groups: &[LeaseGroup]) -> Result<()> {
        if let Some(local)=self.local_state() {return local.lock().promote(groups);}
        if self.is_strict_testing() {
            for chunk in groups.chunks(256) {
                let commands=chunk.iter().map(Self::ready_publication_command)
                    .collect::<Result<Vec<_>>>()?;
                for value in self.run_commands(commands).await? {
                    let value=value.extract_error().map_err(|e|DataFlowError::Metadata(e.to_string()))?;
                    Self::expect_ok(redis::from_redis_value(&value)
                        .map_err(|e|DataFlowError::Metadata(e.to_string()))?)?;
                }
            }
        }
        Ok(())
    }
    pub fn lease_diagnostics(&self)->serde_json::Value {self.lease_counts.snapshot()}
    /// Compare the complete expected descriptor, not merely a provider ID.
    /// A slot/generation change between discovery and acquire must fail.
    pub async fn acquire(&self, page: &PageIdentity, expected: &PublishedReplica) -> Result<RedisReadLease> {
        self.acquire_batch(&[(page.clone(), expected.clone())]).await
    }

    /// One atomic same-domain set, including several TP replicas of one page.
    /// Distinct requests must not be merged into this transaction implicitly.
    pub async fn acquire_batch(&self, expected: &[(PageIdentity, PublishedReplica)]) -> Result<RedisReadLease> {
        self.acquire_batch_for(expected,LeaseOrigin::Other).await
    }
    pub async fn acquire_batch_for(&self, expected: &[(PageIdentity, PublishedReplica)],origin:LeaseOrigin) -> Result<RedisReadLease> {
        if expected.is_empty() || expected.len() > 256 {
            return Err(DataFlowError::Invalid("reader batch must have 1..256 descriptors".into()));
        }
        let items: Vec<_> = expected.to_vec();
        let strict = self.is_strict_testing();
        let token = if strict {
            let mut entropy = [0u8; 16];
            getrandom::fill(&mut entropy).map_err(|error| DataFlowError::Metadata(format!("lease entropy failed: {error}")))?;
            let token = hex(&entropy);
            Self::expect_ok(self.lease_command("acquire", &items, &token).await?)?;
            token
        } else {
            String::new()
        };
        self.lease_counts.add(origin,items.len());
        Ok(RedisReadLease { authority: self.lease_authority.clone(), items, token, released:AtomicBool::new(false),origin,
            counters:self.lease_counts.clone(), strict })
    }

    /// Explicit fence obligation. Never call on cancel/timeout alone; after an
    /// ambiguous reply do not automatically retry or assume the set is unlocked.
    pub async fn release(&self, lease: &RedisReadLease) -> Result<()> {
        self.check_lease(lease)?;
        if lease.strict {Self::expect_ok(self.lease_command("release", &lease.items, &lease.token).await?)?;}
        if !lease.released.swap(true,Ordering::AcqRel) {lease.counters.remove(lease.origin,lease.items.len());}
        Ok(())
    }

    /// Explicit release-only recovery after a confirmed acquire AND a proven
    /// consumer/IO boundary. It cannot recover a lost acquire or unknown DMA.
    /// A late original release commutes with this command: tokens are never
    /// reacquired/reused by this opaque capability. No other reader is removed.
    pub async fn reconcile_release(&self, lease: &RedisReadLease) -> Result<ReleaseReconciliation> {
        self.check_lease(lease)?;
        if !lease.strict {
            let was_released=lease.released.swap(true,Ordering::AcqRel);
            if !was_released {lease.counters.remove(lease.origin,lease.items.len());}
            return Ok(if was_released {ReleaseReconciliation::AlreadyReleased} else {ReleaseReconciliation::ReleasedNow});
        }
        let outcome=match self.lease_command("reconcile_release", &lease.items, &lease.token).await?.as_str() {
            "released_now" => Ok(ReleaseReconciliation::ReleasedNow),
            "already_released" => Ok(ReleaseReconciliation::AlreadyReleased),
            _ => Err(DataFlowError::Metadata("unexpected reader reconciliation acknowledgement".into())),
        }?;
        if !lease.released.swap(true,Ordering::AcqRel) {lease.counters.remove(lease.origin,lease.items.len());}
        Ok(outcome)
    }

    fn check_lease(&self, lease: &RedisReadLease) -> Result<()> {
        if !Arc::ptr_eq(&lease.authority, &self.lease_authority) {
            return Err(DataFlowError::Invalid("lease belongs to another Redis authority instance".into()));
        }
        Ok(())
    }
    fn expect_ok(reply: String) -> Result<()> {
        if reply != "ok" { return Err(DataFlowError::Metadata("unexpected reader lease acknowledgement".into())); }
        Ok(())
    }
    async fn lease_command(&self, op: &str, items: &[(PageIdentity, PublishedReplica)], token: &str) -> Result<String> {
        let first = &items[0].0;
        let prefix = self.prefix(first)?;
        let mut keys = Vec::with_capacity(2 + 2 * items.len());
        keys.push(format!("{prefix}:config"));
        keys.push(format!("{prefix}:live"));
        let mut positions: HashMap<&PageIdentity, usize, ahash::RandomState> =
            HashMap::with_capacity_and_hasher(items.len(), ahash::RandomState::new());
        let mut seen: HashSet<(&PageIdentity, &str), ahash::RandomState> =
            HashSet::with_capacity_and_hasher(items.len(), ahash::RandomState::new());
        let mut encoder = PageSuffixEncoder::new();
        if let Some(local) = self.local_state() {
            let mut pages: Vec<Vec<serde_json::Value>> = Vec::with_capacity(items.len());
            for (page, row) in items {
                page.validate()?;
                if page.parameter != first.parameter || page.revision != first.revision || page.schema != first.schema
                    || !seen.insert((page, row.id.as_ref()))
                {
                    return Err(DataFlowError::Invalid("reader batch has duplicate descriptors or different domains".into()));
                }
                let index = if let Some(&index) = positions.get(page) { index } else {
                    let index = pages.len();
                    positions.insert(page, index);
                    encoder.push_key_pair(&prefix, page, &mut keys)?;
                    pages.push(Vec::with_capacity(1));
                    index
                };
                pages[index].push(json!({"row":row,"token":token}));
            }
            return local.lock().readers_transaction(op, &LeaseGroup { keys, pages });
        }
        let mut table = CompactWireHeaderTable::new();
        let mut pages: Vec<Vec<CompactWireRow<'_>>> = Vec::with_capacity(items.len());
        for (page, row) in items {
            page.validate()?;
            if page.parameter != first.parameter || page.revision != first.revision || page.schema != first.schema
                || !seen.insert((page, row.id.as_ref()))
            {
                return Err(DataFlowError::Invalid("reader batch has duplicate descriptors or different domains".into()));
            }
            let index = if let Some(&index) = positions.get(page) { index } else {
                let index = pages.len();
                positions.insert(page, index);
                encoder.push_key_pair(&prefix, page, &mut keys)?;
                pages.push(Vec::with_capacity(1));
                index
            };
            pages[index].push(table.encode_row(row));
        }
        let command = Self::command(op, &keys, CompactBatchLeasePayload { headers: table.headers, token, pages })?;
        self.run_prepared(op, command).await
    }
}

impl RedisMetadata {
    pub(super) fn groups(&self,descriptors:&[Arc<super::JointDescriptor>],token:&str)->Result<Vec<LeaseGroup>> {
        if descriptors.is_empty() || descriptors.len()>65536 {return Err(DataFlowError::Invalid("joint descriptor bound 1..65536".into()));}
        let mut groups:BTreeMap<Vec<String>,BTreeMap<Vec<String>,Vec<serde_json::Value>>>=BTreeMap::new();
        let mut seen=HashSet::new();
        for d in descriptors {
            if !seen.insert((&d.page,&d.row.id)) {continue;}
            let keys=self.page_keys(&d.page)?;
            groups.entry(keys[..2].to_vec()).or_default().entry(keys[2..].to_vec()).or_default()
                .push(json!({"row":d.row,"token":token}));
        }
        let mut output=Vec::new();
        for (base,per_page) in groups {
            let mut keys=base.clone();let mut pages=Vec::new();let mut count=0;
            for (page_keys,rows) in per_page {
                if rows.len()>256 {return Err(DataFlowError::Invalid("joint per-page descriptor limit".into()));}
                if count+rows.len()>256 {output.push(LeaseGroup {keys,pages});keys=base.clone();pages=Vec::new();count=0;}
                count+=rows.len();keys.extend(page_keys);pages.push(rows);
            }
            if !pages.is_empty() {output.push(LeaseGroup {keys,pages});}
        }
        Ok(output)
    }
}

#[cfg(test)]
mod ready_encoding_tests {
    use super::*;
    fn group(pages: usize, replicas: usize) -> LeaseGroup {
        LeaseGroup {
            keys: (0..2+2*pages).map(|i| format!("key:{i}")).collect(),
            pages: (0..pages).map(|slot| (0..replicas).map(|rank| json!({
                "row":{"id":"ab".repeat(256),"provider":"provider","layout":format!("rank:{rank}"),
                    "epoch":"1","generation":"1","bytes":"4096","state":"ready","slot":slot.to_string()},
                "token":"a".repeat(32),"staging":"b".repeat(32)
            })).collect()).collect(),
        }
    }
    fn prior(group: &LeaseGroup) -> Result<redis::Cmd> {
        RedisMetadata::command("publish_ready", &group.keys, json!({"pages":group.pages}))
    }
    #[test]
    fn borrowed_ready_wire_and_limits_match_owned_encoding() {
        for pages in [0,1,64,256] { for replicas in [1,2] {
            let group=group(pages,replicas);
            assert_eq!(prior(&group).unwrap().get_packed_command(),
                RedisMetadata::ready_publication_command(&group).unwrap().get_packed_command());
        }}
        // The encoder must preserve malformed values for atomic server validation.
        let mut malformed=group(3,2);
        malformed.pages[2][1]["token"]=json!(null);
        assert_eq!(prior(&malformed).unwrap().get_packed_command(),
            RedisMetadata::ready_publication_command(&malformed).unwrap().get_packed_command());
        let mut oversized=group(1,1);
        oversized.pages[0][0]["row"]["id"]=json!("x".repeat(super::super::MAX_PIPELINE_BYTES));
        assert!(prior(&oversized).is_err());
        assert!(RedisMetadata::ready_publication_command(&oversized).is_err());
    }
    #[test]
    #[ignore = "isolated ready encoding ABBA; run without model CI"]
    fn borrowed_ready_encoding_abba() {
        // Production groups contain at most 256 descriptor rows across pages.
        for (pages, replicas) in [(64,1),(64,2),(128,2),(256,1)] {
            let group=group(pages,replicas);
            for round in 0..3 { for borrowed in [false,true,true,false] {
                let start=std::time::Instant::now();
                for _ in 0..64 {
                    let cmd=if borrowed {RedisMetadata::ready_publication_command(&group)} else {prior(&group)};
                    std::hint::black_box(cmd.unwrap());
                }
                eprintln!("ready_encoding pages={pages} replicas={replicas} round={round} borrowed={borrowed} mean_us={:.3}",
                    start.elapsed().as_secs_f64()*1e6/64.0);
            }}
        }
    }
}
