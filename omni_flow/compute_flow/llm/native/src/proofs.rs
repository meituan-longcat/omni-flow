//! Pending forward proofs indexed by canonical slot and component group.
//! This is compute-side retention only: publication still validates the real
//! native producer and MM remains the sole authority for physical completion.
use omni_flow_data_flow_v2::{
    sdk::forward_owner::{Lease, Producer},
    DataFlowError, Result,
};
use omni_native_runtime::io::StateMutex;
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

struct HeldState {
    producer: Option<Producer>,
    tail: bool,
    private: Option<crate::prefill::PrivateReceipts>,
}

struct PrivateBatch {
    selection: Selection<Producer>,
    receipts: crate::prefill::PrivateReceipts,
}

/// Drain unconsumed proofs through their original private receipts. A failed
/// observation retains the same selection; concurrent replacements survive
/// consume and are picked up in the next batch.
pub struct PrivateDrain {
    index: Arc<StateMutex<ProofIndex<Producer>>>,
    pending: StateMutex<Option<Arc<PrivateBatch>>>,
    lane: StateMutex<()>,
}
impl PrivateDrain {
    pub fn new(index: Arc<StateMutex<ProofIndex<Producer>>>) -> Self {
        Self {
            index,
            pending: StateMutex::new(None),
            lane: StateMutex::new(()),
        }
    }
    pub async fn finish(&self, cancelled: bool) -> std::result::Result<(), Arc<DataFlowError>> {
        let _lane = self.lane.lock_async().await;
        loop {
            let batch = {
                let mut pending = self.pending.lock_async().await;
                if pending.is_none() {
                    let index = self.index.lock_async().await;
                    if index.len() == 0 {
                        return Ok(());
                    }
                    let selection = index.all();
                    *pending = Some(Arc::new(PrivateBatch {
                        receipts: crate::prefill::PrivateReceipts::new(selection.proofs()),
                        selection,
                    }));
                }
                pending.as_ref().expect("retained batch").clone()
            };
            batch.receipts.finish(cancelled).await?;
            let retired = self.index.lock_async().await.consume(&batch.selection)?;
            let completed = self.pending.lock_async().await.take();
            drop(completed);
            drop(batch);
            drop(retired);
        }
    }
}

/// Retain the original held writer's proof and completion choice. This owns
/// neither allocation nor MM retirement: guards and leases remain authoritative.
pub struct HeldProducer {
    lease: Lease,
    ticket: String,
    state: StateMutex<HeldState>,
}
impl HeldProducer {
    pub fn new(lease: Lease, ticket: String) -> Self {
        Self {
            lease,
            ticket,
            state: StateMutex::new(HeldState {
                producer: None,
                tail: false,
                private: None,
            }),
        }
    }
    pub async fn stage_tail(
        &self,
        index: &StateMutex<ProofIndex<Producer>>,
        slots: Vec<u32>,
    ) -> Result<()> {
        if slots.is_empty() {
            return Err(DataFlowError::Invalid(
                "held tail requires selected slots".into(),
            ));
        }
        let mut state = self.state.lock_async().await;
        if state.private.is_some() {
            return Err(DataFlowError::Invalid(
                "held writer already finishing privately".into(),
            ));
        }
        if state.producer.is_none() {
            state.producer = Some(self.lease.import_producer(&self.ticket).await?);
        }
        let producer=state.producer.as_ref().expect("imported producer");
        let mut index=index.lock_async().await;
        // A lookahead-limited final page can already have a frozen child
        // proof. Keep it: the original parent still depends on that child.
        let slots=index.missing_slots(&slots,&producer.components());
        if slots.is_empty() {return Ok(());}
        let retired = index.insert(
            self.ticket.clone(),
            producer.clone(),
            Some(&slots),
        )?;
        drop(index);
        // Commit the completion choice only after the index accepts the proof.
        state.tail = true;
        drop(state);
        drop(retired);
        Ok(())
    }
    pub async fn finish_private(&self) -> std::result::Result<(), Arc<DataFlowError>> {
        let mut state = self.state.lock_async().await;
        if state.tail {
            return Ok(());
        }
        if state.private.is_none() {
            if state.producer.is_none() {
                state.producer = Some(self.lease.import_producer(&self.ticket).await?);
            }
            state.private = Some(crate::prefill::PrivateReceipts::new(vec![state
                .producer
                .as_ref()
                .expect("imported producer")
                .clone()]));
        }
        // The original receipt and its observation progress survive failure.
        state
            .private
            .as_ref()
            .expect("retained private owner")
            .finish(false)
            .await
    }
}

/// Import callback proofs directly through the original native lease. No index
/// lock is held while awaiting lease validation; removed handles drop after
/// unlock so backing destructors may reenter their owners.
/// Select only among actual retained allocations; ticket data never creates a
/// new lease or expands the permitted request scope.
pub async fn import_from_leases(leases:&[Lease],ticket:&str)->Result<Producer> {
    let value:serde_json::Value=serde_json::from_str(ticket)?;
    for lease in leases {
        match lease {
            Lease::Kv(kv) if value["allocation_operation"].as_u64()==Some(kv.operation)
                && value["request"].as_u64()==Some(kv.request)=>return lease.import_producer(ticket).await,
            _=>{},
        }
    }
    Err(DataFlowError::Invalid("forward producer is not from a retained allocation".into()))
}
pub async fn import_records(index:&StateMutex<ProofIndex<Producer>>,lease:&Lease,
    records:Vec<crate::forward_metadata::Record>,submitted_end:usize)->Result<()> {
    import_records_from(index,std::slice::from_ref(lease),records,submitted_end).await
}
pub async fn import_records_from(
    index: &StateMutex<ProofIndex<Producer>>,
    leases: &[Lease],
    records: Vec<crate::forward_metadata::Record>,
    submitted_end: usize,
) -> Result<()> {
    for record in records {
        if !record.replace && record.end <= submitted_end {
            continue;
        }
        let cached = index.lock_async().await.get(&record.ticket);
        let proof = match cached {
            Some(proof) if leases.iter().any(|lease|lease.owns(&proof)) => {
                for lease in leases.iter().filter(|lease|lease.owns(&proof)) {lease.check_open().await?;}
                proof
            }
            Some(_) => {
                return Err(DataFlowError::Invalid(
                    "forward proof belongs to another lease".into(),
                ))
            }
            None => import_from_leases(leases,&record.ticket).await?,
        };
        let retired = if record.replace {
            let slots=if record.end<=submitted_end {&[][..]}else {
                record.slots.as_deref().ok_or_else(||DataFlowError::Invalid("tail projection lacks selected slots".into()))?
            };
            index.lock_async().await.replace_projection(record.ticket,&proof,slots)?
        } else {
            index.lock_async().await.insert(record.ticket,proof,record.slots.as_deref())?
        };
        drop(retired);
    }
    Ok(())
}
pub trait Proof: Clone {
    fn slots(&self) -> Result<Vec<u32>>;
    fn components(&self) -> Vec<usize>;
    fn same_writer(&self, other: &Self) -> Result<bool>;
}

impl Proof for Producer {
    fn slots(&self) -> Result<Vec<u32>> {
        match self {
            Self::Kv(p) => p.canonical_slots(),
        }
    }
    fn components(&self) -> Vec<usize> {
        match self {
            Self::Kv(p) => p.component_indices().to_vec(),
        }
    }
    fn same_writer(&self, other: &Self) -> Result<bool> {
        let same_owner = match (self, other) {
            (Self::Kv(a), Self::Kv(b)) => a.lease.same_allocation(&b.lease),
        };
        Ok(same_owner && self.ticket_json()? == other.ticket_json()?)
    }
}
struct Entry<P> {
    proof: P,
    slots: HashSet<u32>,
    canonical: Vec<u32>,
    components: Vec<usize>,
}
/// Drop after releasing the caller's index lock: a retained compute backing
/// may have a destructor which re-enters its owner.
pub struct Discarded<P> {
    _entries: Vec<Arc<Entry<P>>>,
}

#[derive(Clone)]
pub struct Selection<P> {
    owner: Arc<()>,
    entries: Vec<Arc<Entry<P>>>,
    scopes: Vec<Vec<u32>>,
}
impl<P: Clone> Selection<P> {
    pub fn proofs(&self) -> Vec<P> {
        self.entries
            .iter()
            .map(|entry| entry.proof.clone())
            .collect()
    }
}
impl Selection<Producer> {
    /// Publication consumes only the slots selected by this index. A retained
    /// parent can cover older completed pages physically without re-publishing
    /// them alongside their child proofs.
    pub fn publication_proofs(&self)->Result<Vec<Producer>> {
        self.entries.iter().zip(&self.scopes).map(|(entry,slots)|match &entry.proof {
            Producer::Kv(producer)=>Ok(Producer::Kv(producer.publication_view(slots)?)),
        }).collect()
    }
}
pub struct ProofIndex<P> {
    owner: Arc<()>,
    tickets: HashMap<String, Arc<Entry<P>>>,
    order: Vec<String>,
    // Preserve insertion order of component groups, as in the original output
    // envelope; replacement of a group does not reorder other participants.
    slots: HashMap<u32, Vec<Arc<Entry<P>>>>,
}
impl<P> Default for ProofIndex<P> {
    fn default() -> Self {
        Self {
            owner: Arc::new(()),
            tickets: HashMap::new(),
            order: Vec::new(),
            slots: HashMap::new(),
        }
    }
}
impl<P: Proof> ProofIndex<P> {
    fn missing_slots(&self,slots:&[u32],components:&[usize])->Vec<u32> {
        slots.iter().copied().filter(|slot|!self.slots.get(slot)
            .is_some_and(|groups|groups.iter().any(|entry|entry.components==components))).collect()
    }
    pub fn get(&self, ticket: &str) -> Option<P> {
        self.tickets.get(ticket).map(|entry| entry.proof.clone())
    }
    pub fn len(&self) -> usize {
        self.tickets.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tickets.is_empty()
    }
    pub fn slots(&self) -> Vec<u32> {
        let mut slots: Vec<_> = self.slots.keys().copied().collect();
        slots.sort_unstable();
        slots
    }
    /// Logical prefix with retained proofs. Physical slot numbers need not be
    /// adjacent; final publication still checks complete component coverage.
    pub fn covered_prefix(&self,slots:&[u32])->usize {
        slots.iter().take_while(|slot|self.slots.get(slot)
            .is_some_and(|groups|!groups.is_empty())).count()
    }
    pub fn clear(&mut self) -> Discarded<P> {
        let entries = self.tickets.drain().map(|(_, entry)| entry).collect();
        self.slots.clear();
        self.order.clear();
        Discarded { _entries: entries }
    }
    pub fn insert(
        &mut self,
        ticket: String,
        proof: P,
        selected: Option<&[u32]>,
    ) -> Result<Discarded<P>> {
        let entry = if let Some(entry) = self.tickets.get(&ticket) {
            if !entry.proof.same_writer(&proof)? {
                return Err(DataFlowError::Invalid(
                    "forward ticket rebound to another producer".into(),
                ));
            }
            entry.clone()
        } else {
            let canonical = proof.slots()?;
            Arc::new(Entry {
                slots: canonical.iter().copied().collect(),
                canonical,
                components: proof.components(),
                proof,
            })
        };
        let slots = selected.unwrap_or(&entry.canonical);
        // Validate the entire record before changing either index. A malformed
        // later slot must not leave a partially installed authority projection.
        if slots.iter().any(|slot| !entry.slots.contains(slot)) {
            return Err(DataFlowError::Invalid(
                "forward receipt exceeds original allocation authority".into(),
            ));
        }
        let mut retired = Vec::new();
        for slot in slots {
            let groups = self.slots.entry(*slot).or_default();
            if let Some(previous) = groups
                .iter_mut()
                .find(|previous| previous.components == entry.components)
            {
                retired.push(std::mem::replace(previous, entry.clone()));
            } else {
                groups.push(entry.clone());
            }
        }
        if !self.tickets.contains_key(&ticket) {
            self.order.push(ticket.clone());
        }
        if let Some(previous) = self.tickets.insert(ticket, entry) {
            retired.push(previous);
        }
        self.prune(&mut retired);
        Ok(Discarded { _entries: retired })
    }
    /// Replace only this original ticket's current publication projection.
    /// Frozen child proofs and other component groups remain intact. Validation
    /// is complete before any slot is removed; physical producer/lease ownership
    /// is unchanged and discarded handles leave after the caller unlocks.
    pub fn replace_projection(&mut self,ticket:String,proof:&P,selected:&[u32])->Result<Discarded<P>> {
        let canonical=proof.slots()?;
        if selected.iter().any(|slot|!canonical.contains(slot)) {
            return Err(DataFlowError::Invalid("forward tail exceeds original allocation authority".into()));
        }
        if let Some(entry)=self.tickets.get(&ticket) {
            if !entry.proof.same_writer(proof)? {return Err(DataFlowError::Invalid("forward ticket rebound to another producer".into()));}
        }
        let incoming=Arc::new(Entry{proof:proof.clone(),slots:canonical.iter().copied().collect(),canonical,
            components:proof.components()});
        let mut retired=self.remove_ticket_projection(&ticket);
        // Even an empty or child-covered projection retains the incoming
        // backing until the caller releases its index lock and drops Discarded.
        retired._entries.push(incoming.clone());
        // Tail fills missing component groups only. A complete-page child may
        // already own the same canonical slot, and must never be overwritten.
        let selected=self.missing_slots(selected,&incoming.components);
        if !selected.is_empty() {
            // All authority/writer validation is complete. Install this same
            // immutable entry directly: re-querying a live producer after
            // removal could fail and leave a half-applied snapshot.
            for slot in selected {self.slots.entry(slot).or_default().push(incoming.clone());}
            self.order.push(ticket.clone());
            self.tickets.insert(ticket,incoming);
        }
        Ok(retired)
    }
    pub fn remove_ticket_projection(&mut self,ticket:&str)->Discarded<P> {
        let mut retired=Vec::new();
        if let Some(entry)=self.tickets.remove(ticket) {
            for groups in self.slots.values_mut() {groups.retain(|current|!Arc::ptr_eq(current,&entry));}
            self.slots.retain(|_,groups|!groups.is_empty());
            retired.push(entry);
        }
        self.order.retain(|current|current!=ticket);
        Discarded{_entries:retired}
    }

    fn prune(&mut self, retired: &mut Vec<Arc<Entry<P>>>) {
        let live: HashSet<_> = self.slots.values().flatten().map(Arc::as_ptr).collect();
        self.tickets.retain(|_, entry| {
            let keep = live.contains(&Arc::as_ptr(entry));
            if !keep {
                retired.push(entry.clone());
            }
            keep
        });
        self.order
            .retain(|ticket| self.tickets.contains_key(ticket));
    }
    pub fn select(&self, slots: &[u32]) -> Result<Selection<P>> {
        let mut seen = HashMap::new();
        let mut entries = Vec::new();
        let mut scopes:Vec<Vec<u32>> = Vec::new();
        for slot in slots {
            let groups = self
                .slots
                .get(slot)
                .filter(|groups| !groups.is_empty())
                .ok_or_else(|| {
                    DataFlowError::Invalid(format!(
                        "publication slot lacks its before-forward native proof: slot={slot}"
                    ))
                })?;
            for entry in groups {
                let index=*seen.entry(Arc::as_ptr(entry)).or_insert_with(|| {
                    let index=entries.len();entries.push(entry.clone());scopes.push(Vec::new());index
                });
                if !scopes[index].contains(slot) {scopes[index].push(*slot);}
            }
        }
        Ok(Selection {
            owner: self.owner.clone(),
            entries,
            scopes,
        })
    }
    pub fn all(&self) -> Selection<P> {
        // The ticket index contains exactly the live entries after prune.
        Selection {
            owner: self.owner.clone(),
            scopes: self.order.iter().map(|ticket|self.tickets[ticket].canonical.clone()).collect(),
            entries: self
                .order
                .iter()
                .map(|ticket| self.tickets[ticket].clone())
                .collect(),
        }
    }
    /// Only after successful native submission. A producer has one immutable
    /// seal: publication owns its complete physical receipt even when it selects
    /// only some slots. Remove all references to those producers so private drain
    /// cannot seal them again. Newer replacement producers remain untouched.
    pub fn consume(&mut self, selection: &Selection<P>) -> Result<Discarded<P>> {
        if !Arc::ptr_eq(&self.owner, &selection.owner) {
            return Err(DataFlowError::Invalid(
                "proof selection belongs to another owner".into(),
            ));
        }
        let submitted: HashSet<_> = selection.entries.iter().map(Arc::as_ptr).collect();
        let mut retired = Vec::new();
        self.slots.retain(|_, groups| {
            groups.retain(|entry| {
                let keep = !submitted.contains(&Arc::as_ptr(entry));
                if !keep {
                    retired.push(entry.clone());
                }
                keep
            });
            !groups.is_empty()
        });
        self.prune(&mut retired);
        Ok(Discarded { _entries: retired })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[derive(Clone, Debug, PartialEq)]
    struct Fake {
        id: u64,
        slots: Vec<u32>,
        components: Vec<usize>,
    }
    impl Proof for Fake {
        fn slots(&self) -> Result<Vec<u32>> {
            Ok(self.slots.clone())
        }
        fn components(&self) -> Vec<usize> {
            self.components.clone()
        }
        fn same_writer(&self, other: &Self) -> Result<bool> {
            Ok(self == other)
        }
    }
    fn proof(id: u64, slots: &[u32], components: &[usize]) -> Fake {
        Fake {
            id,
            slots: slots.to_vec(),
            components: components.to_vec(),
        }
    }
    #[test]
    fn exit_flush_only_selects_the_retained_logical_prefix() {
        let mut index=ProofIndex::default();
        index.insert("first".into(),proof(1,&[9,3],&[0]),None).unwrap();
        index.insert("later".into(),proof(2,&[8],&[0]),None).unwrap();
        assert_eq!(index.covered_prefix(&[9,3,7,8]),2);
        assert_eq!(index.covered_prefix(&[7,8]),0);
        let selected=index.select(&[9,3]).unwrap();
        index.consume(&selected).unwrap();
        assert_eq!(index.covered_prefix(&[9,3,7,8]),0);
        assert_eq!(index.covered_prefix(&[8]),1);
    }
    #[test]
    fn repeated_partial_forwards_are_bounded_and_old_selection_cannot_remove_new_proof() {
        let mut index = ProofIndex::default();
        index
            .insert("first".into(), proof(0, &[1], &[0]), None)
            .unwrap();
        let selected = index.select(&[1]).unwrap();
        for id in 1..1001 {
            index
                .insert(id.to_string(), proof(id, &[1], &[0]), None)
                .unwrap();
            assert_eq!(index.len(), 1);
        }
        index.consume(&selected).unwrap();
        assert_eq!(index.select(&[1]).unwrap().proofs()[0].id, 1000);
    }
    #[test]
    fn tail_only_fills_missing_component_groups_without_replacing_frozen_children() {
        let mut index=ProofIndex::default();
        index.insert("child".into(),proof(1,&[4],&[0]),None).unwrap();
        index.insert("peer".into(),proof(2,&[4,5],&[1]),None).unwrap();
        let missing=index.missing_slots(&[4,5],&[0]);
        assert_eq!(missing,vec![5]);
        index.insert("tail".into(),proof(3,&[4,5],&[0]),Some(&missing)).unwrap();
        assert_eq!(index.select(&[4]).unwrap().proofs().iter().map(|proof|proof.id).collect::<Vec<_>>(),vec![1,2]);
        assert_eq!(index.select(&[5]).unwrap().proofs().iter().map(|proof|proof.id).collect::<Vec<_>>(),vec![2,3]);
    }
    #[test]
    fn partial_submission_consumes_the_immutable_writer_but_preserves_replacements() {
        let mut index=ProofIndex::default();
        index.insert("parent".into(),proof(1,&[0,1,2],&[0]),Some(&[1,2])).unwrap();
        let first=index.select(&[1]).unwrap();
        assert_eq!(first.scopes,vec![vec![1]]);
        index.insert("replacement".into(),proof(2,&[2],&[1]),None).unwrap();
        index.consume(&first).unwrap();
        assert!(index.select(&[1]).is_err());
        assert_eq!(index.select(&[2]).unwrap().proofs(),vec![proof(2,&[2],&[1])]);
        assert_eq!(index.all().proofs(),vec![proof(2,&[2],&[1])]);
    }
    #[test]
    fn request_tail_preserves_completed_subset_and_all_component_groups() {
        let mut index = ProofIndex::default();
        index
            .insert("full".into(), proof(0, &[0], &[0]), None)
            .unwrap();
        index
            .insert("tail".into(), proof(1, &[0, 1, 2, 3], &[0]), Some(&[1]))
            .unwrap();
        for rank in 1..4 {
            index
                .insert(
                    format!("rank{rank}"),
                    proof(10 + rank, &[0], &[rank as usize]),
                    None,
                )
                .unwrap();
        }
        let selection = index.select(&[0, 1, 0]).unwrap();
        assert_eq!(
            selection.proofs().iter().map(|p| p.id).collect::<Vec<_>>(),
            [0, 11, 12, 13, 1]
        );
        assert_eq!(selection.scopes, vec![vec![0], vec![0], vec![0], vec![0], vec![1]]);
        assert!(index.select(&[2]).is_err());
        assert_eq!(index.len(), 5); // selection alone never consumes proofs
        index.consume(&selection).unwrap();
        assert!(index.is_empty());
    }
    #[test]
    fn invalid_record_is_atomic_and_selection_is_owner_bound() {
        let mut index = ProofIndex::default();
        assert!(index
            .insert(
                "bad".into(),
                proof(1, &[19, 23, 31], &[0, 2]),
                Some(&[19, 999])
            )
            .is_err());
        assert!(index.slots().is_empty());
        assert!(index.is_empty());
        index
            .insert(
                "ok".into(),
                proof(1, &[19, 23, 31], &[0, 2]),
                Some(&[31, 19]),
            )
            .unwrap();
        assert_eq!(index.slots(), [19, 31]);
        assert!(index
            .insert("ok".into(), proof(2, &[19, 23, 31], &[0, 2]), None)
            .is_err());
        let selected = index.select(&[31, 19]).unwrap();
        assert_eq!(selected.proofs().len(), 1);
        assert!(ProofIndex::<Fake>::default().consume(&selected).is_err());
        assert!(index.select(&[19, 999]).is_err());
        assert_eq!(index.len(), 1);
    }

    #[test]
    fn terminal_tail_snapshot_shrinks_exact_parent_without_losing_child_or_peer() {
        let mut index=ProofIndex::default();
        let parent=proof(1,&[4,5,6],&[0]);
        index.insert("tail".into(),parent.clone(),Some(&[4,5,6])).unwrap();
        index.insert("child".into(),proof(2,&[4],&[0]),None).unwrap();
        let previous=index.select(&[5]).unwrap();
        index.insert("peer".into(),proof(3,&[4,5,6],&[1]),None).unwrap();
        assert!(index.replace_projection("tail".into(),&parent,&[5,999]).is_err());
        assert_eq!(index.select(&[6]).unwrap().proofs().len(),2);
        let retired=index.replace_projection("tail".into(),&parent,&[4,5]).unwrap();
        assert_eq!(index.select(&[4]).unwrap().proofs(),vec![proof(2,&[4],&[0]),proof(3,&[4,5,6],&[1])]);
        assert_eq!(index.select(&[5]).unwrap().proofs().iter().map(|p|p.id).collect::<Vec<_>>(),vec![3,1]);
        assert_eq!(index.select(&[6]).unwrap().proofs(),vec![proof(3,&[4,5,6],&[1])]);
        index.consume(&previous).unwrap(); // stale selection cannot erase replacement
        assert!(index.get("tail").is_some());
        let removed=index.remove_ticket_projection("tail");
        assert!(index.get("tail").is_none());
        assert_eq!(index.select(&[5]).unwrap().proofs(),vec![proof(3,&[4,5,6],&[1])]);
        assert!(index.get("child").is_some());
        drop(retired);drop(removed);
    }

    #[test]
    fn replacing_tail_reads_fallible_authority_once_before_any_index_mutation() {
        #[derive(Clone)]
        struct OneRead(std::sync::Arc<std::sync::atomic::AtomicUsize>);
        impl Proof for OneRead {
            fn slots(&self)->Result<Vec<u32>> {
                if self.0.fetch_add(1,std::sync::atomic::Ordering::SeqCst)!=0 {
                    return Err(DataFlowError::Stale("producer authority no longer readable".into()));
                }
                Ok(vec![4,5])
            }
            fn components(&self)->Vec<usize> {vec![0]}
            fn same_writer(&self,other:&Self)->Result<bool> {Ok(Arc::ptr_eq(&self.0,&other.0))}
        }
        let reads=Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let proof=OneRead(reads.clone());
        let mut index=ProofIndex::default();
        index.replace_projection("tail".into(),&proof,&[4,5]).unwrap();
        assert_eq!(reads.load(std::sync::atomic::Ordering::SeqCst),1);
        assert_eq!(index.slots(),vec![4,5]);
        assert!(index.replace_projection("tail".into(),&proof,&[4]).is_err());
        assert_eq!(index.slots(),vec![4,5],"a failed preflight cannot shrink the existing index");
    }

    #[test]
    fn empty_or_child_covered_tail_keeps_incoming_backing_in_discarded() {
        for selected in [vec![],vec![4,5]] {
            let mut index=ProofIndex::default();
            index.insert("child".into(),proof(2,&[4,5],&[0]),None).unwrap();
            let parent=proof(1,&[4,5],&[0]);
            let retired=index.replace_projection("tail".into(),&parent,&selected).unwrap();
            assert!(index.get("tail").is_none());
            assert!(index.get("child").is_some());
            let incoming=Arc::downgrade(retired._entries.last().unwrap());
            assert!(incoming.upgrade().is_some());
            // In production the caller drops this only after its index guard.
            drop(retired);
            assert!(incoming.upgrade().is_none());
        }
    }

    #[test]
    fn removed_handles_survive_until_after_the_owner_unlocks() {
        let mut index = ProofIndex::default();
        index
            .insert("writer".into(), proof(1, &[7], &[0]), None)
            .unwrap();
        let weak = Arc::downgrade(&index.tickets["writer"]);
        let selection = index.select(&[7]).unwrap();
        let retired = index.consume(&selection).unwrap();
        drop(selection);
        assert!(index.is_empty());
        assert!(weak.upgrade().is_some());
        // The adapter drops this holder only after releasing its index lock.
        drop(retired);
        assert!(weak.upgrade().is_none());
    }
}
