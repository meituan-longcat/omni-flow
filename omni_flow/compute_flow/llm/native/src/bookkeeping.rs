//! Logical generation bookkeeping. The original sequence/MM leases still own
//! resources. This state owns their local cursors and content identities so a
//! native lifecycle can advance without projecting them through Python lists.
use std::{io,collections::BTreeMap};
pub type SlotMap=BTreeMap<String,Vec<u32>>;

/// Only accepted tokens that participated in forward can authorize a checkpoint.
/// Successor identities may be required by a declared content lookahead.
pub fn checkpoint_frontier(prompt:usize,outputs:usize,captured:usize,lookahead:usize)
    ->io::Result<Option<(usize,usize)>> {
    let total=prompt.checked_add(outputs).ok_or_else(||io::Error::new(
        io::ErrorKind::InvalidInput,"checkpoint identity length overflow"))?;
    let forwarded=prompt.checked_add(outputs.saturating_sub(1)).ok_or_else(||io::Error::new(
        io::ErrorKind::InvalidInput,"checkpoint forward length overflow"))?;
    let end=forwarded.min(captured).min(total.saturating_sub(lookahead));
    if end==0 {return Ok(None);}
    let count=end.checked_add(lookahead).ok_or_else(||io::Error::new(
        io::ErrorKind::InvalidInput,"checkpoint lookahead overflow"))?.saturating_sub(prompt);
    Ok(Some((end,count)))
}

#[cfg(test)]
mod checkpoint_frontier_tests {
    use super::checkpoint_frontier;
    #[test]
    fn admitted_prompt_and_accepted_suffix_match_worker_boundaries() {
        for (prompt,outputs,captured,lookahead,expected) in [
            (4,0,2,0,Some((2,0))), (4,0,4,0,Some((4,0))),
            (4,3,6,0,Some((6,2))), (4,3,6,1,Some((6,3))),
            (0,0,0,0,None), (4,3,0,0,None),
            (4,3,99,0,Some((6,2))), (4,3,99,1,Some((6,3))),
            (0,1,1,0,None), (4,3,6,8,None),
        ] {assert_eq!(checkpoint_frontier(prompt,outputs,captured,lookahead).unwrap(),expected);}
        assert!(checkpoint_frontier(usize::MAX,1,1,0).is_err());
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rows { ModelIds, Hashes, Dependencies, Pages, PendingPages, Slots, WritableSlots }
impl Rows {
    pub fn parse(name: &str) -> Option<Self> { Some(match name {
        "model_ids" => Self::ModelIds, "last_hash_ids" => Self::Hashes, "_dependency_hash_rows" => Self::Dependencies,
        "all_full_paged_hash_ids" => Self::Pages, "pending_prefill_pages" => Self::PendingPages,
        "slots" => Self::Slots, "unmatch_slots" => Self::WritableSlots, _ => return None,
    }) }
    pub fn validate(self, values: &[i128]) -> io::Result<()> {
        let limit = match self {Self::Pages | Self::PendingPages => Some(u64::MAX as i128),
            Self::Slots | Self::WritableSlots => Some(u32::MAX as i128),
            Self::ModelIds => Some(i32::MAX as i128), _ => None};
        if limit.is_some_and(|limit| values.iter().any(|v| *v < 0 || *v > limit)) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "bookkeeping page/slot identity out of range"));
        }
        Ok(())
    }
}
#[derive(Default, Clone)]
pub struct Bookkeeping {
    revision: u64,
    pub model_ids: Vec<i128>,
    pub hashes: Vec<i128>,
    pub dependencies: Option<Vec<i128>>,
    pub pages: Vec<i128>,
    pub pending_pages: Vec<i128>,
    pub slots: Vec<i128>,
    pub writable_slots: Vec<i128>,
    pub workspace_tail_slots: usize,
    pub rank_slots: Option<SlotMap>,
    pub pool_slots: Option<SlotMap>,
    pub next_slot: usize,
    pub prefix_hashes: usize,
    pub submitted_kv: usize,
    pub submitted_history: usize,
    pub verified_kv: usize,
    pub expected_history: usize,
    pub expected_kv: usize,
    pub matched_pages: usize,
    pub pending_hash: Option<i128>,
    pub last_page: Option<u64>,
    pub terminal_submitted: bool,
}
/// Immutable numerical layout snapshot only. Resources and cursor authority
/// remain with the original bookkeeping/lease. Capture under its lock, then
/// serialize outside it without copying unrelated token/history state.
pub struct KvLayoutSnapshot {
    slots: Vec<i128>,
    rank_slots: Option<SlotMap>,
    pool_slots: Option<SlotMap>,
    pages: Vec<i128>,
    pub matched_pages: usize,
}
fn i128_to_json_value(v: i128) -> serde_json::Value {
    if let Ok(n) = i64::try_from(v) {
        serde_json::Value::Number(n.into())
    } else if let Ok(n) = u64::try_from(v) {
        serde_json::Value::Number(n.into())
    } else {
        serde_json::to_value(v).expect("i128 json value")
    }
}
fn i128_vec_to_json_array(values: &[i128]) -> serde_json::Value {
    let mut out = Vec::with_capacity(values.len());
    for &v in values {
        out.push(i128_to_json_value(v));
    }
    serde_json::Value::Array(out)
}
fn u32_vec_to_json_array(values: &[u32]) -> serde_json::Value {
    let mut out = Vec::with_capacity(values.len());
    for &v in values {
        out.push(serde_json::Value::Number(v.into()));
    }
    serde_json::Value::Array(out)
}
fn slot_map_to_json_value(map: Option<SlotMap>) -> serde_json::Value {
    let Some(map) = map else { return serde_json::Value::Null; };
    let mut out = serde_json::Map::with_capacity(map.len());
    let mut first_entry: Option<(Vec<u32>, serde_json::Value)> = None;
    for (key, slots) in map {
        let val = match &first_entry {
            Some((first_slots, first_json)) if slots.as_slice() == first_slots.as_slice() => first_json.clone(),
            Some(_) => u32_vec_to_json_array(&slots),
            None => {
                let json = u32_vec_to_json_array(&slots);
                let val = json.clone();
                first_entry = Some((slots, json));
                val
            }
        };
        out.insert(key, val);
    }
    serde_json::Value::Object(out)
}
impl KvLayoutSnapshot {
    pub fn into_descriptor(self, opaque: bool, lookahead: usize) -> serde_json::Map<String,serde_json::Value> {
        let slots_json = i128_vec_to_json_array(&self.slots);
        let pools_redundant = !opaque
            && self.rank_slots.as_ref().is_some_and(|ranks| {
                ranks.len() == 1
                    && self.pool_slots.as_ref().is_some_and(|pools| {
                        !pools.is_empty() && {
                        let rank_slots = ranks.values().next().expect("single rank");
                        pools.values().all(|pool_slots| pool_slots == rank_slots)
                        }
                    })
            });
        let rank_slots_json = slot_map_to_json_value(self.rank_slots);
        let pool_slots_json = if pools_redundant {
            serde_json::Value::Null
        } else {
            slot_map_to_json_value(self.pool_slots)
        };
        let pages_json = i128_vec_to_json_array(&self.pages);
        let mut fields = serde_json::Map::with_capacity(8);
        fields.insert("kind".into(), serde_json::Value::String("kv".into()));
        fields.insert("allocation_layout".into(), serde_json::Value::String(if opaque {"opaque_slots"} else {"token_pages"}.into()));
        fields.insert("slots".into(), slots_json);
        fields.insert("slots_by_rank".into(), rank_slots_json);
        fields.insert("slots_by_pool".into(), pool_slots_json);
        fields.insert("slot_token_offset".into(), serde_json::Value::Number(0.into()));
        fields.insert("page_ids".into(), pages_json);
        fields.insert("kv_content_lookahead".into(), serde_json::Value::Number((lookahead as u64).into()));
        fields
    }
}
impl Bookkeeping {
    pub fn kv_layout_snapshot(&self)->KvLayoutSnapshot {
        KvLayoutSnapshot {slots:self.slots.clone(),rank_slots:self.rank_slots.clone(),
            pool_slots:self.pool_slots.clone(),pages:self.pages.clone(),matched_pages:self.matched_pages}
    }
}
/// A continuation accepted for one cursor revision. Owns only input identities;
/// history copies, allocation and physical completion stay with their IO owners.
/// Dropping an uncommitted change leaves the resident execution unchanged.
pub struct InputChange {
    revision: u64,
    base: (usize, usize, usize, usize, Option<usize>, Option<i128>, bool),
    start: usize,
    end: usize,
    ids: Vec<i128>,
    hashes: Vec<i128>,
}
impl InputChange {
    pub fn end(&self) -> usize { self.end }
}
impl Bookkeeping {
    pub fn revision(&self)->u64 {self.revision}
    /// A history-free append may omit only the physically resident prefix.
    /// The one unforwarded decode sample is replayed with the next prompt.
    pub fn resident_append(&self,step:Option<usize>)->io::Result<(usize,Vec<i128>)> {
        let invalid=|message:&str|io::Error::new(io::ErrorKind::InvalidData,message);
        if self.terminal_submitted {
            return Err(invalid("history-free append requires the current live resident cursor"));
        }
        let pending=self.model_ids.get(self.expected_kv..).ok_or_else(||invalid("resident KV exceeds model IDs"))?;
        let replay=match step {
            None=>pending,
            Some(s) if s==self.model_ids.len()=>pending,
            Some(s) if s==self.expected_kv=>&[],
            Some(_)=>return Err(invalid("history-free append requires the current live resident cursor")),
        };
        if pending.len()>1 || (!pending.is_empty() && self.pending_hash.is_none())
            || self.dependencies.as_ref().is_none_or(|rows|rows.len()<self.expected_kv) {
            return Err(invalid("resident append lacks exact input/hash coverage"));
        }
        Ok((self.expected_kv,replay.to_vec()))
    }
    pub fn rewind_private_suffix(
        &mut self,
        target: usize,
        page_size: usize,
        pending: Option<(i128, i128)>,
    ) -> io::Result<()> {
        let invalid = |message: &str| io::Error::new(io::ErrorKind::InvalidData, message);
        if page_size == 0 {
            return Err(invalid("private suffix rewind requires positive page size"));
        }
        if self.terminal_submitted {
            return Err(invalid("terminal execution cannot rewind private suffix"));
        }
        if self.submitted_kv % page_size != 0 {
            return Err(invalid("private suffix rewind requires page-aligned submitted KV"));
        }
        if target < self.submitted_kv || target > self.expected_kv {
            return Err(invalid("private suffix rewind target outside private frontier"));
        }
        let Some(deps) = self.dependencies.as_ref() else {
            return Err(invalid("private suffix rewind lacks dependency identities"));
        };
        if self.model_ids.len() < target || deps.len() < target {
            return Err(invalid("private suffix rewind exceeds tracked identities"));
        }
        if let Some((token_id, _)) = pending {
            Rows::ModelIds.validate(&[token_id])?;
        }
        self.mutation()?;
        self.model_ids.truncate(target);
        let deps = self.dependencies.as_mut().expect("validated dependencies");
        deps.truncate(target);
        self.hashes = deps[self.submitted_kv..target].to_vec();
        self.pages.truncate(self.submitted_kv / page_size);
        self.pending_pages.clear();
        self.prefix_hashes = 0;
        self.expected_kv = target;
        self.submitted_history = self.submitted_history.min(target);
        self.verified_kv = self.verified_kv.min(target);
        if let Some((token_id, token_hash)) = pending {
            self.model_ids.push(token_id);
            deps.push(token_hash);
            self.pending_hash = Some(token_hash);
            self.expected_history = target + 1;
        } else {
            self.pending_hash = None;
            self.expected_history = target;
        }
        Ok(())
    }


    /// Exact accepted content identity, including successor dependencies. The
    /// complete sequence is retained only when checkpoint/held semantics need it.
    pub fn checkpoint_hash_rows(&self,end:usize,lookahead:usize)->io::Result<Vec<String>> {
        let invalid=|message:&str|io::Error::new(io::ErrorKind::InvalidData,message);
        if end==0 || end>self.expected_kv {return Err(invalid("checkpoint exceeds accepted KV frontier"));}
        let limit=end.checked_add(lookahead).ok_or_else(||invalid("checkpoint dependency overflow"))?;
        let rows=self.dependencies.as_ref().and_then(|rows|rows.get(..limit))
            .ok_or_else(||invalid("checkpoint successor content unavailable"))?;
        Ok(rows.iter().map(ToString::to_string).collect())
    }

    /// Initialize once from the original prepared snapshot and allocation ACK.
    /// These are publication cursors, never new allocation/lifetime authority.
    pub fn from_allocation(prefill:usize,page_size:usize,
        assignment:Option<&omni_flow_data_flow_v2::global_param::allocation_plan::PageSlotAssignment>,
        page_ids:&[u64],tail:Vec<i128>,dependencies:Option<Vec<i128>>)->io::Result<Self> {
        let invalid=|message:&str|io::Error::new(io::ErrorKind::InvalidData,message);
        if page_size==0 {return Err(invalid("generation page size must be positive"));}
        if dependencies.as_ref().is_some_and(|rows|rows.len()!=prefill) {
            return Err(invalid("sequence dependencies require complete native input hash rows"));
        }
        let mut state=Self {dependencies,expected_history:prefill,expected_kv:prefill,
            submitted_history:prefill,..Self::default()};
        let Some(assignment)=assignment else {
            state.submitted_kv=prefill;state.verified_kv=prefill;return Ok(state);
        };
        let full=prefill/page_size;
        let pages=page_ids.get(..full).ok_or_else(||invalid("native prepare omitted complete content page IDs"))?;
        if assignment.read_slots.len()>full || tail.len()!=prefill%page_size {
            return Err(invalid("native allocation prefix/tail differs from prepared history"));
        }
        state.matched_pages=assignment.read_slots.len();
        state.pages=pages.iter().copied().map(i128::from).collect();
        state.pending_pages=state.pages[state.matched_pages..].to_vec();
        state.last_page=state.matched_pages.checked_sub(1).map(|index|pages[index]);
        state.slots=assignment.position_slots().into_iter().map(i128::from).collect();
        state.writable_slots=assignment.writable_slots().into_iter().map(i128::from).collect();
        state.hashes=tail;
        state.submitted_kv=state.matched_pages*page_size;
        state.prefix_hashes=prefill-state.submitted_kv;
        state.verified_kv=state.submitted_kv;
        Ok(state)
    }
    /// Preserve matched-tail evidence only inside the prefix accepted by the
    /// preparation policy. Recomputed rows no longer carry the old match proof.
    pub fn accept_matched_prefix(&mut self,matched:usize,accepted:usize) {
        self.verified_kv=self.verified_kv.max(matched.min(accepted));
    }
    pub fn reserve_workspace_tail(&mut self,workspace:usize)->io::Result<()> {
        if workspace==0 {return Ok(());}
        if workspace>self.writable_slots.len() || workspace>self.slots.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidData,"token workspace tail exceeds writable slots"));
        }
        self.mutation()?;
        let keep=self.writable_slots.len()-workspace;
        self.writable_slots.truncate(keep);
        self.workspace_tail_slots=workspace;
        Ok(())
    }
    /// Adopt only the empty private span returned by the original session
    /// allocator. Commit both cursor views atomically; this owns no MM pages.
    pub fn extend_private_allocation(&mut self,assignment:&omni_flow_data_flow_v2::global_param::allocation_plan::PageSlotAssignment, ranks:SlotMap,pools:SlotMap)->io::Result<usize> {
        if !assignment.read_slots.is_empty() || assignment.cow_slot.is_some() {
            return Err(io::Error::new(io::ErrorKind::InvalidData,"session growth must return only empty slots"));
        }
        let tail=self.workspace_tail_slots;
        if tail>self.slots.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidData,"token workspace tail exceeds slots"));
        }
        let first=self.slots.len()-tail;
        let count=assignment.private_slots.len();
        self.slots.try_reserve(count).map_err(io::Error::other)?;
        self.writable_slots.try_reserve(count).map_err(io::Error::other)?;
        fn extended(original:&Option<SlotMap>,addition:SlotMap,tail:usize)->io::Result<Option<SlotMap>> {
            let mut result=original.clone();
            if !addition.is_empty() {
                let result=result.get_or_insert_with(Default::default);
                for (name,slots) in addition {
                    let target=result.entry(name).or_default();
                    target.try_reserve(slots.len()).map_err(io::Error::other)?;
                    if tail>0 && target.len()>=tail {
                        let insert_at=target.len()-tail;
                        target.splice(insert_at..insert_at,slots);
                    } else {
                        target.extend(slots);
                    }
                }
            }
            Ok(result)
        }
        let ranks=extended(&self.rank_slots,ranks,tail)?;
        let pools=extended(&self.pool_slots,pools,tail)?;
        self.mutation()?;
        self.rank_slots=ranks;self.pool_slots=pools;
        if tail>0 {
            self.slots.splice(first..first,assignment.private_slots.iter().copied().map(i128::from));
        } else {
            self.slots.extend(assignment.private_slots.iter().copied().map(i128::from));
        }
        self.writable_slots.extend(assignment.private_slots.iter().copied().map(i128::from));
        Ok(first)
    }
    /// Accept delegated prefill submission on the original generation cursor.
    /// Verification remains in PrefillLedger; this only advances submitted rows.
    pub fn accept_prefill(&mut self, revision:u64, progress:crate::forward_ingest::Progress)->io::Result<()> {
        if progress.rows==0 {return Ok(());}
        let invalid=|message:&str|io::Error::new(io::ErrorKind::InvalidData,message);
        if self.revision!=revision {return Err(invalid("prefill cursor changed during ingestion"));}
        if self.submitted_kv.checked_add(progress.rows)!=Some(progress.offset)
            || progress.rows>self.prefix_hashes || progress.pages==0
            || progress.pages>self.pending_pages.len() {
            return Err(invalid("prefill progress differs from captured frontier"));
        }
        let index=progress.last_page_index.ok_or_else(||invalid("prefill progress page absent"))?;
        let page=u64::try_from(*self.pages.get(index).ok_or_else(||invalid("prefill progress page out of bounds"))?)
            .map_err(|_|invalid("prefill page identity out of range"))?;
        let next=self.next_slot.checked_add(progress.pages).ok_or_else(||invalid("prefill slot cursor overflow"))?;
        self.mutation()?;
        self.pending_pages.drain(..progress.pages);
        self.prefix_hashes-=progress.rows;
        self.next_slot=next;
        self.submitted_kv=progress.offset;
        self.last_page=Some(page);
        Ok(())
    }
    pub fn mutation(&mut self) -> io::Result<()> {
        self.revision=self.revision.checked_add(1).ok_or_else(||io::Error::new(io::ErrorKind::InvalidData,"bookkeeping revision exhausted"))?;
        Ok(())
    }
    pub fn rows(&self, key: Rows) -> Option<&Vec<i128>> { Some(match key {
        Rows::ModelIds=>&self.model_ids, Rows::Hashes=>&self.hashes, Rows::Dependencies=>return self.dependencies.as_ref(),
        Rows::Pages=>&self.pages, Rows::PendingPages=>&self.pending_pages,
        Rows::Slots=>&self.slots, Rows::WritableSlots=>&self.writable_slots,
    }) }
    pub fn rows_mut(&mut self, key: Rows) -> Option<&mut Vec<i128>> { Some(match key {
        Rows::ModelIds=>&mut self.model_ids, Rows::Hashes=>&mut self.hashes, Rows::Dependencies=>return self.dependencies.as_mut(),
        Rows::Pages=>&mut self.pages, Rows::PendingPages=>&mut self.pending_pages,
        Rows::Slots=>&mut self.slots, Rows::WritableSlots=>&mut self.writable_slots,
    }) }
    pub fn set_rows(&mut self, key: Rows, values: Option<Vec<i128>>) -> io::Result<()> {
        if let Some(values)=&values {key.validate(values)?;}
        if key==Rows::Dependencies {self.mutation()?;self.dependencies=values;return Ok(());}
        let values=values.ok_or_else(||io::Error::new(io::ErrorKind::InvalidInput,"only dependency rows may be absent"))?;
        self.mutation()?;*self.rows_mut(key).unwrap()=values;Ok(())
    }
    pub fn scalar(&self, name: &str) -> Option<Option<i128>> { Some(match name {
        "next_unmatch_idx"=>Some(self.next_slot as i128),
        "prefill_hash_prefix_len"=>Some(self.prefix_hashes as i128),
        "kv_session_offset"=>Some(self.submitted_kv as i128),
        "history_write_cursor"=>Some(self.submitted_history as i128),
        "_verified_kv_len"=>Some(self.verified_kv as i128),
        "_expected_history_end"=>Some(self.expected_history as i128),
        "_expected_kv_end"=>Some(self.expected_kv as i128),
        "match_full_pages"=>Some(self.matched_pages as i128),
        "pending_history_hash"=>self.pending_hash,
        "last_page_id"=>self.last_page.map(i128::from),
        "_terminal_publication_submitted"=>Some(i128::from(self.terminal_submitted)),
        _=>return None,
    }) }
    pub fn set_scalar(&mut self, name: &str, value: Option<i128>) -> io::Result<()> {
        let invalid=||io::Error::new(io::ErrorKind::InvalidInput,"invalid bookkeeping scalar");
        if name=="pending_history_hash" {self.mutation()?;self.pending_hash=value;return Ok(());}
        if name=="last_page_id" {
            let value=value.map(u64::try_from).transpose().map_err(|_|invalid())?;
            self.mutation()?;self.last_page=value;return Ok(());
        }
        let value=usize::try_from(value.ok_or_else(invalid)?).map_err(|_|invalid())?;
        match name {
            "next_unmatch_idx"|"prefill_hash_prefix_len"|"kv_session_offset"|"history_write_cursor"|
            "_verified_kv_len"|"_expected_history_end"|"_expected_kv_end"|"match_full_pages"=>{},
            "_terminal_publication_submitted" if value<=1=>{},
            _=>return Err(invalid()),
        }
        self.mutation()?;
        match name {
            "next_unmatch_idx"=>self.next_slot=value, "prefill_hash_prefix_len"=>self.prefix_hashes=value,
            "kv_session_offset"=>self.submitted_kv=value, "history_write_cursor"=>self.submitted_history=value,
            "_verified_kv_len"=>self.verified_kv=value, "_expected_history_end"=>self.expected_history=value,
            "_expected_kv_end"=>self.expected_kv=value, "match_full_pages"=>self.matched_pages=value,
            "_terminal_publication_submitted"=>self.terminal_submitted=value!=0,
            _=>unreachable!("validated scalar"),
        };Ok(())
    }
}

pub struct DecodeChange {
    revision: u64,
    base_history: usize, base_kv: usize, base_pending: Option<i128>,
    base_hashes: usize, base_dependencies: Option<usize>,
    samples: Vec<i128>, pub advance: crate::accounting::DecodeAdvance,
}
impl Bookkeeping {
    /// Prepare before Compute adapts tensor slices. No logical state advances
    /// until every fallible tensor operation has completed successfully.
    pub fn prepare_decode(&self,samples:Vec<i128>,tensor_rows:&[usize],lookahead:usize)->io::Result<Option<DecodeChange>> {
        let Some(advance)=crate::accounting::DecodeAdvance::prepare(&samples,self.pending_hash,tensor_rows,
            self.expected_history,self.expected_kv,self.submitted_history,lookahead)? else {return Ok(None)};
        Ok(Some(DecodeChange {revision:self.revision,base_history:self.expected_history,base_kv:self.expected_kv,
            base_pending:self.pending_hash,base_hashes:self.hashes.len(),
            base_dependencies:self.dependencies.as_ref().map(Vec::len),samples,advance}))
    }
    pub fn commit_decode(&mut self,change:DecodeChange)->io::Result<()> {
        if self.revision!=change.revision || (self.expected_history,self.expected_kv,self.pending_hash,self.hashes.len(),self.dependencies.as_ref().map(Vec::len))
            !=(change.base_history,change.base_kv,change.base_pending,change.base_hashes,change.base_dependencies) {
            return Err(io::Error::new(io::ErrorKind::InvalidData,"decode plan no longer identifies the current generation cursor"));
        }
        self.mutation()?;
        self.hashes.extend(change.advance.promoted);
        if let Some(dependencies)=&mut self.dependencies {dependencies.extend(change.samples);}
        self.pending_hash=Some(change.advance.pending);
        self.expected_history=change.advance.history_end;
        self.expected_kv=change.advance.kv_end;
        Ok(())
    }
    pub fn commit_model_decode(&mut self,change:DecodeChange,ids:&[i128])->io::Result<()> {
        Rows::ModelIds.validate(ids)?;
        if ids.len()!=change.samples.len() || self.model_ids.len()!=change.base_history {
            return Err(io::Error::new(io::ErrorKind::InvalidData,"accepted model IDs differ from decode history frontier"));
        }
        self.commit_decode(change)?;
        self.model_ids.extend_from_slice(ids);
        Ok(())
    }
    /// Commit only after the original publication submission accepted all
    /// inputs. This does not confirm its asynchronous publication receipts.
    pub fn commit_residual(&mut self, final_page:Option<u64>, submitted_kv:usize,
        submitted_history:usize,next_slot:usize,consumed_hashes:usize,consumed_pages:usize,
        prefix_rows:usize,finalized:bool)->io::Result<()> {
        if consumed_hashes>self.hashes.len() || consumed_pages>self.pending_pages.len()
            || next_slot>self.writable_slots.len() || submitted_kv<self.submitted_kv
            || submitted_history<self.submitted_history {
            return Err(io::Error::new(io::ErrorKind::InvalidData,"residual transition exceeds generation bookkeeping"));
        }
        self.mutation()?;
        if let Some(page)=final_page {self.last_page=Some(page);}
        self.submitted_kv=submitted_kv;self.submitted_history=submitted_history;self.next_slot=next_slot;
        self.hashes.drain(..consumed_hashes);self.pending_pages.drain(..consumed_pages);
        self.prefix_hashes=prefix_rows;
        if finalized {self.pending_hash=None;}
        Ok(())
    }
    /// Metadata-only finalization may reuse an entirely confirmed prefix.
    /// Keep the partial-page write cursor and its hashes for held continuation.
    pub fn matched_terminal_prefix(&self)->Option<usize> {
        (self.expected_history==self.submitted_history && self.expected_kv==self.expected_history
            && self.verified_kv==self.expected_kv && self.pending_hash.is_none())
            .then_some(self.verified_kv)
    }
    /// One atomic snapshot of the original generation cursors. The returned
    /// plan computes publication geometry; it does not confirm MM completion.
    pub fn publication_plan(&self,page_size:usize,lookahead:usize,whole_pages_only:bool,
        history_enabled:bool,kv_enabled:bool,prefill_len:usize)->crate::publication_plan::PublicationPlan {
        crate::publication_plan::PublicationPlan {
            page_size,lookahead,whole_pages_only,history_enabled,kv_enabled,prefill_len,
            dependency_rows:self.dependencies.as_ref().map_or(0,Vec::len),verified_kv:self.verified_kv,
            expected_history:self.expected_history,expected_kv:self.expected_kv,
            submitted_history:self.submitted_history,submitted_kv:self.submitted_kv,
        }
    }
    pub fn can_retain_private_tail(&self,policy:&crate::publication_plan::PublicationPlan,
        target:i128,tensor_rows:&[usize])->bool {
        let current=self.publication_plan(policy.page_size,policy.lookahead,policy.whole_pages_only,
            policy.history_enabled,policy.kv_enabled,policy.prefill_len);
        current.can_retain(target,crate::publication_plan::PrivateTail {
            terminal_submitted:self.terminal_submitted,pending_pages:self.pending_pages.len(),
            prefix_rows:self.prefix_hashes,hash_rows:self.hashes.len(),tensor_rows,
        })
    }
    /// This local transition follows the original session owner's private-tail
    /// rewind. It never truncates MM or grants access to retained physical KV.
    pub fn retain_private_tail(&mut self,policy:&crate::publication_plan::PublicationPlan,
        target:i128,tensor_rows:&[usize])->io::Result<usize> {
        if !self.can_retain_private_tail(policy,target,tensor_rows) {
            return Err(io::Error::new(io::ErrorKind::InvalidData,"private tail bookkeeping changed during transition"));
        }
        let target=usize::try_from(target).expect("validated retained target");
        let unpublished=target-self.submitted_history;
        self.mutation()?;
        self.hashes.truncate(target-self.submitted_kv);self.pending_hash=None;
        self.expected_history=target;self.expected_kv=target;
        Ok(unpublished)
    }
    pub fn sync_from_peer_meta(
        &mut self,
        page_size: usize,
        meta: &omni_flow_data_flow_v2::global_param::peer_session::PeerSessionMeta,
        page_ids: &[u64],
    ) -> io::Result<()> {
        if page_size == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "peer session page size must be positive"));
        }
        self.mutation()?;
        if !meta.token_delta.is_empty() {
            let offset = meta.delta_offset;
            if offset <= self.model_ids.len() {
                self.model_ids.truncate(offset);
                self.model_ids.extend_from_slice(&meta.token_delta);
            } else if offset == 0 {
                self.model_ids = meta.token_delta.clone();
            }
        }
        if !meta.hash_delta.is_empty() {
            let offset = meta.delta_offset;
            let deps = self.dependencies.get_or_insert_with(Vec::new);
            if offset <= deps.len() {
                deps.truncate(offset);
                deps.extend_from_slice(&meta.hash_delta);
            } else if offset == 0 {
                *deps = meta.hash_delta.clone();
            }
        }
        if self.model_ids.len() > meta.kv_len {
            self.model_ids.truncate(meta.kv_len);
        }
        if let Some(deps) = &mut self.dependencies {
            if deps.len() > meta.kv_len {
                deps.truncate(meta.kv_len);
            }
        }
        if let Some(pending_id) = meta.pending_token_id {
            self.model_ids.push(pending_id);
            self.pending_hash = meta.pending_token_hash;
        } else {
            self.pending_hash = None;
        }
        self.expected_kv = meta.kv_len;
        self.expected_history = meta.kv_len;
        self.submitted_kv = meta.kv_len;
        self.submitted_history = meta.kv_len;
        self.verified_kv = meta.kv_len;
        let full_pages = meta.kv_len / page_size;
        self.matched_pages = full_pages;
        self.pages = page_ids.iter().take(full_pages).copied().map(i128::from).collect();
        self.pending_pages.clear();
        self.hashes.clear();
        self.prefix_hashes = 0;
        self.terminal_submitted = false;
        Ok(())
    }

    pub fn apply_peer_overwrite(
        &mut self,
        start: usize,
        ids: &[i128],
        hashes: &[i128],
        page_size: usize,
        page_ids: &[u64],
    ) -> io::Result<usize> {
        Rows::ModelIds.validate(ids)?;
        if ids.len() != hashes.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "peer overwrite ID/hash length differs"));
        }
        if start > self.model_ids.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "peer overwrite start exceeds resident sequence"));
        }
        let total = start
            .checked_add(ids.len())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "peer overwrite length overflow"))?;
        self.mutation()?;
        self.model_ids.truncate(start);
        self.model_ids.extend_from_slice(ids);
        let deps = self.dependencies.get_or_insert_with(Vec::new);
        deps.truncate(start);
        deps.extend_from_slice(hashes);
        self.pending_hash = None;
        self.expected_kv = total;
        self.expected_history = total;
        self.submitted_kv = total;
        self.submitted_history = total;
        self.verified_kv = start;
        let full_pages = total / page_size.max(1);
        self.pages = page_ids.iter().take(full_pages).copied().map(i128::from).collect();
        self.pending_pages.clear();
        self.hashes.clear();
        self.prefix_hashes = 0;
        self.terminal_submitted = false;
        Ok(total)
    }
    /// Called only after the reset owner's physical drain. Drop the unpublished
    /// local suffix, leaving allocation, confirmed head and proof owners intact.
    /// Invalidate staged decode changes through the same mutation revision.
    pub fn discard_for_reset(&mut self,history_enabled:bool,target:i128,version:i128,
        history:usize,kv:usize)->io::Result<bool> {
        let Ok(target)=usize::try_from(target) else {return Ok(false);};
        if !(history_enabled && !self.terminal_submitted && version>0 && target<=self.submitted_history
            && history==self.submitted_history && kv==self.submitted_kv
            && self.submitted_kv<=self.submitted_history && self.submitted_history<=self.expected_kv
            && self.submitted_history<=self.expected_history) {return Ok(false);}
        self.mutation()?;
        self.pending_pages.clear();self.hashes.clear();self.pending_hash=None;self.prefix_hashes=0;
        self.expected_history=self.submitted_history;self.expected_kv=self.submitted_kv;
        Ok(true)
    }
    fn input_base(&self) -> (usize, usize, usize, usize, Option<usize>, Option<i128>, bool) {
        (self.expected_history, self.expected_kv, self.model_ids.len(), self.hashes.len(),
            self.dependencies.as_ref().map(Vec::len), self.pending_hash, self.terminal_submitted)
    }
    /// Stage before async copy/capacity IO, commit only after its actual fence.
    /// Does not clone the retained prompt or mutate publication cursors.
    pub fn prepare_model_input(&self, start: usize, ids: Vec<i128>, hashes: Vec<i128>) -> io::Result<InputChange> {
        Rows::ModelIds.validate(&ids)?;
        if ids.len()!=hashes.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidData,"model ID/hash continuation length differs"));
        }
        let end=self.check_continuation(start,self.model_ids.len(),hashes.len())?;
        Ok(InputChange {revision:self.revision,base:self.input_base(),start,end,ids,hashes})
    }
    fn check_input_change(&self, change: &InputChange) -> io::Result<()> {
        if self.revision!=change.revision || self.input_base()!=change.base {
            return Err(io::Error::new(io::ErrorKind::InvalidData,"input continuation no longer identifies the current generation cursor"));
        }
        Ok(())
    }
    /// Adopt a capacity grant for this exact continuation before its copy. The
    /// original span owner retains the grant even if subsequent IO is cancelled.
    pub fn extend_input_allocation(&mut self, change: &mut InputChange,
        assignment: &omni_flow_data_flow_v2::global_param::allocation_plan::PageSlotAssignment,
        ranks: SlotMap, pools: SlotMap) -> io::Result<usize> {
        self.check_input_change(change)?;
        let first=self.extend_private_allocation(assignment,ranks,pools)?;
        change.revision=self.revision;
        Ok(first)
    }
    pub fn commit_model_input(&mut self, change: InputChange) -> io::Result<usize> {
        self.check_input_change(&change)?;
        self.continue_model_input(change.start,&change.ids,&change.hashes)
    }
    /// Model IDs belong to this cursor, independently of content hashes. All
    /// checks precede either update so malformed input cannot advance only one.
    pub fn continue_model_input(&mut self,start:usize,ids:&[i128],hashes:&[i128])->io::Result<usize> {
        Rows::ModelIds.validate(ids)?;
        if ids.len()!=hashes.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidData,"model ID/hash continuation length differs"));
        }
        let total=self.continue_input(start,self.model_ids.len(),hashes)?;
        self.model_ids.truncate(start);
        self.model_ids.extend_from_slice(ids);
        Ok(total)
    }
    /// Continue only the private, unforwarded suffix. Validation precedes every
    /// mutation, including promotion of the previous activation's sample.
    pub fn continue_input(&mut self,start:usize,old_end:usize,hashes:&[i128])->io::Result<usize> {
        let total=self.check_continuation(start,old_end,hashes.len())?;
        let prefix=self.expected_kv;
        self.mutation()?;
        if start>prefix {self.hashes.push(self.pending_hash.unwrap());}
        self.hashes.extend_from_slice(hashes);
        if let Some(dependencies)=&mut self.dependencies {dependencies.truncate(start);dependencies.extend_from_slice(hashes);}
        self.pending_hash=None;self.expected_history=total;self.expected_kv=total;
        Ok(total)
    }
    fn check_continuation(&self,start:usize,old_end:usize,rows:usize)->io::Result<usize> {
        let invalid=|message:&str|io::Error::new(io::ErrorKind::InvalidData,message);
        if self.terminal_submitted {return Err(invalid("terminal execution cannot accept held input"));}
        let prefix=self.expected_kv;
        if !(prefix..=old_end).contains(&start) {return Err(invalid("held input can only append or replace its unforwarded tail"));}
        if start>prefix && (prefix.checked_add(1)!=Some(start) || self.pending_hash.is_none()) {
            return Err(invalid("held input omitted its exact pending hash row"));
        }
        if self.dependencies.as_ref().is_some_and(|rows|start>rows.len()) {
            return Err(invalid("held continuation lacks its native dependency prefix"));
        }
        start.checked_add(rows).ok_or_else(||invalid("held input length overflow"))
    }

}

#[cfg(test)]
mod tests {
    #[test]
    fn resident_append_replays_only_the_exact_pending_decode_token() {
        let mut book=Bookkeeping {model_ids:vec![1,2,3],dependencies:Some(vec![11,12,13]),expected_kv:2,pending_hash:Some(13),..Default::default()};
        assert_eq!(book.resident_append(Some(3)).unwrap(),(2,vec![3]));
        assert_eq!(book.resident_append(Some(2)).unwrap(),(2,vec![]));
        assert!(book.resident_append(Some(1)).is_err());
        book.pending_hash=None;assert!(book.resident_append(None).is_err());
        book.expected_kv=3;assert_eq!(book.resident_append(None).unwrap(),(3,vec![]));
        book.terminal_submitted=true;assert!(book.resident_append(None).is_err());
    }
    #[test]
    fn rewind_private_suffix_resets_unpublished_rows_and_preserves_submitted_pages() {
        let mut book = Bookkeeping {
            model_ids: vec![1, 2, 3, 4, 5, 6, 7],
            dependencies: Some(vec![11, 12, 13, 14, 15, 16, 17]),
            pages: vec![100, 200],
            pending_pages: vec![200],
            hashes: vec![15, 16],
            pending_hash: Some(17),
            prefix_hashes: 2,
            submitted_kv: 4,
            submitted_history: 6,
            expected_kv: 6,
            expected_history: 7,
            verified_kv: 6,
            ..Default::default()
        };
        assert!(book.rewind_private_suffix(3, 4, None).is_err());
        assert!(book.rewind_private_suffix(7, 4, None).is_err());
        book.rewind_private_suffix(5, 4, None).unwrap();
        assert_eq!(book.model_ids, vec![1, 2, 3, 4, 5]);
        assert_eq!(book.dependencies.as_deref(), Some(&[11, 12, 13, 14, 15][..]));
        assert_eq!(book.hashes, vec![15]);
        assert_eq!(book.pages, vec![100]);
        assert!(book.pending_pages.is_empty());
        assert_eq!(book.pending_hash, None);
        assert_eq!(book.prefix_hashes, 0);
        assert_eq!((book.expected_kv, book.expected_history, book.submitted_history, book.verified_kv), (5, 5, 5, 5));
        book.rewind_private_suffix(5, 4, Some((99, 999))).unwrap();
        assert_eq!(book.model_ids, vec![1, 2, 3, 4, 5, 99]);
        assert_eq!(book.dependencies.as_deref(), Some(&[11, 12, 13, 14, 15, 999][..]));
        assert_eq!(book.pending_hash, Some(999));
        assert_eq!((book.expected_kv, book.expected_history), (5, 6));
        assert_eq!(book.resident_append(None).unwrap(), (5, vec![99]));
        assert_eq!(book.resident_append(Some(6)).unwrap(), (5, vec![99]));
        assert_eq!(book.resident_append(Some(5)).unwrap(), (5, vec![]));
        book.submitted_kv = 5;
        assert!(book.rewind_private_suffix(5, 4, None).is_err());
    }

    #[test]
    fn matched_partial_terminal_retains_cow_cursor_and_rejects_unconfirmed_rows() {
        use omni_flow_data_flow_v2::global_param::allocation_plan::PageSlotAssignment;
        let assignment=PageSlotAssignment {read_slots:vec![],cow_slot:Some(7),private_slots:vec![8]};
        let mut state=Bookkeeping::from_allocation(2,4,Some(&assignment),&[],vec![61,62],None).unwrap();
        assert_eq!(state.matched_terminal_prefix(),None);
        state.verified_kv=2;
        assert_eq!(state.matched_terminal_prefix(),Some(2));
        assert_eq!((state.submitted_kv,state.next_slot,state.prefix_hashes),(0,0,2));
        assert_eq!(state.hashes,vec![61,62]);
        state.publication_plan(4,0,false,true,true,2).check_confirmed(Some(2),Some(2)).unwrap();
        for change in ["history", "kv", "unverified", "pending"] {
            let mut invalid=state.clone();
            match change {
                "history"=>invalid.expected_history=3,
                "kv"=>invalid.expected_kv=3,
                "unverified"=>invalid.verified_kv=1,
                "pending"=>invalid.pending_hash=Some(63),
                _=>unreachable!(),
            }
            assert_eq!(invalid.matched_terminal_prefix(),None);
        }
    }
    #[test]
    fn staged_continuation_waits_for_io_and_rejects_a_replaced_cursor() {
        let original=Bookkeeping {expected_history:3,expected_kv:2,pending_hash:Some(900),
            model_ids:vec![10,11,12],hashes:vec![800],dependencies:Some(vec![700,800,900]),..Default::default()};
        let mut state=original.clone();
        let pending=state.prepare_model_input(3,vec![13,14],vec![901,902]).unwrap();
        assert_eq!(pending.end(),5);
        assert_eq!(state.expected_kv,2);
        assert_eq!(state.model_ids,[10,11,12]);
        assert_eq!(state.pending_hash,Some(900));
        drop(pending); // cancelled IO does not publish input identities
        assert_eq!(state.revision(),original.revision());
        let pending=state.prepare_model_input(3,vec![13],vec![901]).unwrap();
        state.continue_model_input(2,&[20],&[990]).unwrap();
        assert!(state.commit_model_input(pending).is_err());
        assert_eq!(state.model_ids,[10,11,20]);
        assert_eq!(state.expected_kv,3);
        let mut state=original;
        let pending=state.prepare_model_input(3,vec![13,14],vec![901,902]).unwrap();
        assert_eq!(state.commit_model_input(pending).unwrap(),5);
        assert_eq!(state.model_ids,[10,11,12,13,14]);
        assert_eq!(state.hashes,[800,900,901,902]);
        state.terminal_submitted=true;
        assert!(state.prepare_model_input(5,vec![15],vec![903]).is_err());
        assert!(state.continue_input(5,5,&[903]).is_err());
    }
    #[test]
    fn continuation_growth_keeps_original_grants_and_rejects_stale_input() {
        use omni_flow_data_flow_v2::global_param::allocation_plan::PageSlotAssignment;
        let grant=PageSlotAssignment {read_slots:vec![],cow_slot:None,private_slots:vec![7,8]};
        let mut state=Bookkeeping {expected_history:2,expected_kv:2,model_ids:vec![10,11],..Default::default()};
        let mut input=state.prepare_model_input(2,vec![12],vec![900]).unwrap();
        assert_eq!(state.extend_input_allocation(&mut input,&grant,BTreeMap::new(),BTreeMap::new()).unwrap(),0);
        assert_eq!(state.expected_history,2);
        assert_eq!(state.commit_model_input(input).unwrap(),3);
        assert_eq!(state.slots,[7,8]);assert_eq!(state.model_ids,[10,11,12]);
        let mut input=state.prepare_model_input(3,vec![13],vec![901]).unwrap();
        state.continue_model_input(3,&[14],&[902]).unwrap();
        assert!(state.extend_input_allocation(&mut input,&grant,BTreeMap::new(),BTreeMap::new()).is_err());
        assert_eq!(state.slots,[7,8]);
        let mut input=state.prepare_model_input(4,vec![15],vec![903]).unwrap();
        let second=PageSlotAssignment {read_slots:vec![],cow_slot:None,private_slots:vec![9]};
        state.extend_input_allocation(&mut input,&second,BTreeMap::new(),BTreeMap::new()).unwrap();
        drop(input); // cancelled copy: keep the actual grants, not unaccepted IDs
        assert_eq!(state.model_ids,[10,11,12,14]);assert_eq!(state.slots,[7,8,9]);
    }
    #[test]
    fn private_growth_updates_both_slot_views_and_invalidates_staged_decode() {
        use omni_flow_data_flow_v2::global_param::allocation_plan::PageSlotAssignment;
        let mut state=Bookkeeping {slots:vec![1,2],writable_slots:vec![2],rank_slots:Some(BTreeMap::from([("0".into(),vec![1,2]),("1".into(),vec![11,12])])),pool_slots:Some(BTreeMap::from([("cpu".into(),vec![1,2])])),..Default::default()};
        let change=state.prepare_decode(vec![3],&[],0).unwrap().unwrap();
        let first=state.extend_private_allocation(&PageSlotAssignment {
            read_slots:vec![],cow_slot:None,private_slots:vec![7,8]},BTreeMap::from([("0".into(),vec![7,8])]),BTreeMap::from([("cpu".into(),vec![7,8])])).unwrap();
        assert_eq!(first,2);assert_eq!(state.slots,[1,2,7,8]);
        assert_eq!(state.writable_slots,[2,7,8]);
        assert_eq!(state.rank_slots.as_ref().unwrap()["0"],[1,2,7,8]);
        assert_eq!(state.pool_slots.as_ref().unwrap()["cpu"],[1,2,7,8]);
        assert_eq!(state.rank_slots.as_ref().unwrap()["1"],[11,12]);
        assert!(state.commit_decode(change).is_err());
    }
    #[test]
    fn rejected_growth_never_partially_advances_slot_views() {
        use omni_flow_data_flow_v2::global_param::allocation_plan::PageSlotAssignment;
        let mut state=Bookkeeping {slots:vec![1,2],writable_slots:vec![2],..Default::default()};
        for assignment in [
            PageSlotAssignment {read_slots:vec![3],cow_slot:None,private_slots:vec![4]},
            PageSlotAssignment {read_slots:vec![],cow_slot:Some(3),private_slots:vec![4]}] {
            assert!(state.extend_private_allocation(&assignment,BTreeMap::new(),BTreeMap::new()).is_err());
            assert_eq!(state.revision(),0);
            assert_eq!(state.slots,[1,2]);assert_eq!(state.writable_slots,[2]);
            assert!(state.rank_slots.is_none());assert!(state.pool_slots.is_none());
        }
        state.revision=u64::MAX;
        assert!(state.extend_private_allocation(&PageSlotAssignment {
            read_slots:vec![],cow_slot:None,private_slots:vec![4]},BTreeMap::from([("0".into(),vec![4])]),BTreeMap::new()).is_err());
        assert_eq!(state.slots,[1,2]);assert_eq!(state.writable_slots,[2]);
        assert!(state.rank_slots.is_none());assert!(state.pool_slots.is_none());
    }
    use super::*;
    #[test]
    fn reset_discards_only_unpublished_rows_and_invalidates_staged_decode() {
        let mut state=Bookkeeping {submitted_history:4,submitted_kv:4,expected_history:7,expected_kv:6,
            verified_kv:4,hashes:vec![5,6],pending_hash:Some(7),pending_pages:vec![31],prefix_hashes:2,
            slots:vec![2,3],writable_slots:vec![3],pages:vec![19],dependencies:Some(vec![1,2,3,4,5,6,7]),
            ..Default::default()};
        let change=state.prepare_decode(vec![8],&[],0).unwrap().unwrap();
        let revision=state.revision;
        for (enabled,target,version,history,kv) in [(false,4,1,4,4),(true,-1,1,4,4),
            (true,5,1,4,4),(true,4,0,4,4),(true,4,1,5,4),(true,4,1,4,3)] {
            assert!(!state.discard_for_reset(enabled,target,version,history,kv).unwrap());
            assert_eq!(state.revision,revision);assert_eq!(state.hashes,[5,6]);
        }
        assert!(state.discard_for_reset(true,0,1,4,4).unwrap());
        assert!(state.hashes.is_empty() && state.pending_pages.is_empty());
        assert_eq!(state.pending_hash,None);assert_eq!(state.prefix_hashes,0);
        assert_eq!((state.expected_history,state.expected_kv),(4,4));
        assert_eq!(state.slots,[2,3]);assert_eq!(state.writable_slots,[3]);assert_eq!(state.pages,[19]);
        assert_eq!(state.dependencies.as_ref().unwrap(),&vec![1,2,3,4,5,6,7]);
        assert!(state.commit_decode(change).is_err());
        state.terminal_submitted=true;
        assert!(!state.discard_for_reset(true,0,1,4,4).unwrap());
    }
    #[test]
    fn retaining_private_tail_keeps_confirmed_prefix_and_invalidates_decode() {
        let mut state=Bookkeeping {submitted_history:5,submitted_kv:4,expected_history:8,expected_kv:7,
            hashes:vec![5,6,7],pending_hash:Some(8),prefix_hashes:1,slots:vec![2,3],
            writable_slots:vec![3],..Default::default()};
        let policy=state.publication_plan(4,0,false,true,true,5);
        let change=state.prepare_decode(vec![9],&[],0).unwrap().unwrap();
        let revision=state.revision;
        assert!(state.retain_private_tail(&policy,8,&[3]).is_err());
        assert!(state.retain_private_tail(&policy,6,&[]).is_err());
        assert!(state.retain_private_tail(&policy,6,&[0]).is_err());
        assert_eq!(state.revision,revision);assert_eq!(state.hashes,[5,6,7]);
        assert_eq!(state.retain_private_tail(&policy,6,&[3]).unwrap(),1);
        assert_eq!(state.hashes,[5,6]);assert_eq!(state.pending_hash,None);
        assert_eq!((state.expected_history,state.expected_kv),(6,6));
        assert_eq!((state.submitted_history,state.submitted_kv,state.prefix_hashes),(5,4,1));
        assert_eq!(state.slots,[2,3]);assert_eq!(state.writable_slots,[3]);
        assert!(state.commit_decode(change).is_err());
        assert!(!state.can_retain_private_tail(&policy,7,&[3]));
    }
    #[test]
    fn publication_snapshot_uses_the_same_native_cursors() {
        let state=Bookkeeping {submitted_history:4,submitted_kv:3,expected_history:8,expected_kv:7,
            verified_kv:2,dependencies:Some(vec![1;8]),..Default::default()};
        let plan=state.publication_plan(4,1,true,true,true,6);
        assert_eq!((plan.expected_history,plan.expected_kv,plan.submitted_history,plan.submitted_kv),(8,7,4,3));
        assert_eq!((plan.dependency_rows,plan.verified_kv,plan.prefill_len),(8,2,6));
        assert_eq!((plan.page_size,plan.lookahead),(4,1));
        assert!(plan.whole_pages_only && plan.history_enabled && plan.kv_enabled);
    }
    #[test]
    fn decode_compute_failure_leaves_cursor_and_identity_unchanged() {
        let mut state=Bookkeeping {expected_history:7,expected_kv:7,submitted_history:7,
            dependencies:Some(vec![0;7]),..Default::default()};
        let abandoned=state.prepare_decode(vec![-7,u64::MAX as i128],&[2],0).unwrap().unwrap();
        assert_eq!((state.expected_history,state.expected_kv),(7,7));
        drop(abandoned);
        let change=state.prepare_decode(vec![-7,u64::MAX as i128],&[2],0).unwrap().unwrap();
        state.commit_decode(change).unwrap();
        assert_eq!(state.hashes,[-7]);assert_eq!(state.pending_hash,Some(u64::MAX as i128));
        assert_eq!((state.expected_history,state.expected_kv),(9,8));
        assert_eq!(&state.dependencies.unwrap()[7..],&[-7,u64::MAX as i128]);
    }
    #[test]
    fn reentrant_cursor_edit_rejects_stale_decode_without_partial_commit() {
        let mut state=Bookkeeping::default();
        let change=state.prepare_decode(vec![1],&[],0).unwrap().unwrap();
        state.set_rows(Rows::Hashes,Some(vec![])).unwrap();
        assert!(state.commit_decode(change).is_err());
        assert_eq!(state.expected_history,0);assert!(state.pending_hash.is_none());
    }
    #[test]
    fn invalid_mutations_do_not_invalidate_accepted_decode_plan() {
        let mut state=Bookkeeping::default();
        let change=state.prepare_decode(vec![7],&[],0).unwrap().unwrap();
        assert!(state.set_scalar("unknown",Some(1)).is_err());
        assert!(state.set_scalar("next_unmatch_idx",Some(-1)).is_err());
        assert!(state.set_scalar("last_page_id",Some(-1)).is_err());
        assert!(state.set_rows(Rows::Pages,Some(vec![-1])).is_err());
        assert!(state.set_rows(Rows::Hashes,None).is_err());
        state.commit_decode(change).unwrap();
        assert_eq!(state.pending_hash,Some(7));
    }
    #[test]
    fn continuation_validates_before_promoting_private_tail() {
        let mut state=Bookkeeping {expected_history:6,expected_kv:5,pending_hash:Some(5),
            hashes:vec![4],dependencies:Some(vec![0,1,2,3,4,5]),..Default::default()};
        assert!(state.continue_input(7,7,&[7]).is_err());
        assert_eq!(state.hashes,[4]);assert_eq!(state.pending_hash,Some(5));
        assert_eq!(state.continue_input(6,6,&[6,7]).unwrap(),8);
        assert_eq!(state.hashes,[4,5,6,7]);assert!(state.pending_hash.is_none());
        assert_eq!(state.dependencies.unwrap(),[0,1,2,3,4,5,6,7]);
    }
    #[test]
    fn held_model_ids_and_hashes_are_separate_and_commit_together() {
        let mut state=Bookkeeping {expected_history:3,expected_kv:2,pending_hash:Some(900),
            model_ids:vec![10,11,12],hashes:vec![800],dependencies:Some(vec![700,800,900]),..Default::default()};
        assert!(state.continue_model_input(3,&[13],&[]).is_err());
        assert!(state.continue_model_input(3,&[-1],&[901]).is_err());
        assert!(state.continue_model_input(4,&[13],&[901]).is_err());
        assert_eq!(state.model_ids,[10,11,12]);assert_eq!(state.hashes,[800]);
        assert_eq!(state.pending_hash,Some(900));
        assert_eq!(state.continue_model_input(3,&[13],&[901]).unwrap(),4);
        assert_eq!(state.model_ids,[10,11,12,13]);assert_eq!(state.hashes,[800,900,901]);
        let change=state.prepare_decode(vec![902],&[],0).unwrap().unwrap();
        state.commit_model_decode(change,&[14]).unwrap();
        assert_eq!(state.model_ids,[10,11,12,13,14]);assert_eq!(state.pending_hash,Some(902));
        state.continue_model_input(4,&[15,16],&[903,904]).unwrap();
        assert_eq!(state.model_ids,[10,11,12,13,15,16]);
        assert_eq!(state.dependencies.unwrap(),[700,800,900,901,903,904]);
        assert_eq!((state.expected_history,state.expected_kv),(6,6));
    }
    #[test]
    fn invalid_model_decode_keeps_accepted_hash_and_id_cursors_unchanged() {
        let mut state=Bookkeeping {expected_history:2,expected_kv:2,model_ids:vec![3,4],..Default::default()};
        let change=state.prepare_decode(vec![900],&[],0).unwrap().unwrap();
        assert!(state.commit_model_decode(change,&[5,6]).is_err());
        assert_eq!(state.expected_history,2);assert_eq!(state.model_ids,[3,4]);assert_eq!(state.pending_hash,None);
    }
    #[test]
    fn invalid_residual_cannot_consume_any_prefix() {
        let mut state=Bookkeeping {hashes:vec![1,2],pending_pages:vec![3],writable_slots:vec![0],..Default::default()};
        assert!(state.commit_residual(Some(9),2,3,1,3,1,0,true).is_err());
        assert_eq!(state.hashes,[1,2]);assert_eq!(state.pending_pages,[3]);assert_eq!(state.last_page,None);
        state.commit_residual(Some(9),2,3,1,1,1,0,true).unwrap();
        assert_eq!(state.hashes,[2]);assert!(state.pending_pages.is_empty());assert_eq!(state.last_page,Some(9));
    }
}

#[cfg(test)]
mod allocation_tests {
    use super::*;
    use omni_flow_data_flow_v2::global_param::allocation_plan::PageSlotAssignment as Slots;
    #[test]
    fn cold_warm_and_cow_share_exact_prefill_boundaries() {
        for read in 0..=2 {
            let slots=Slots {read_slots:(0..read).collect(),cow_slot:Some(10),private_slots:vec![11,12]};
            let state=Bookkeeping::from_allocation(10,4,Some(&slots),&[100,200,999],vec![8,9],Some((0..10).collect())).unwrap();
            assert_eq!(state.pages,vec![100,200]);
            assert_eq!(state.pending_pages,vec![100,200][read as usize..]);
            assert_eq!(state.submitted_kv,read as usize*4);
            assert_eq!(state.verified_kv,state.submitted_kv);
            assert_eq!(state.prefix_hashes+state.submitted_kv,10);
            assert_eq!(state.expected_history,10);assert_eq!(state.expected_kv,10);
            assert_eq!(state.submitted_history,10);assert_eq!(state.writable_slots,vec![10,11,12]);
            assert_eq!(state.last_page,if read==0 {None}else{Some([100,200][read as usize-1])});
        }
    }
    #[test]
    fn policy_rewind_does_not_keep_discarded_partial_match_evidence() {
        let slots=Slots {read_slots:vec![],cow_slot:Some(0),private_slots:vec![1]};
        for (accepted,verified) in [(0,0),(1,1),(3,3),(4,3)] {
            let mut state=Bookkeeping::from_allocation(4,8,Some(&slots),&[],vec![0;4],None).unwrap();
            state.accept_matched_prefix(3,accepted);
            assert_eq!(state.verified_kv,verified);
            assert_eq!(state.submitted_kv,0);
        }
    }
    #[test]
    fn opaque_or_history_only_has_no_token_page_publication() {
        let state=Bookkeeping::from_allocation(7,4,None,&[],vec![],None).unwrap();
        assert_eq!((state.submitted_kv,state.verified_kv,state.submitted_history),(7,7,7));
        assert!(state.slots.is_empty());assert!(state.hashes.is_empty());
    }
    #[test]
    fn invalid_snapshot_is_rejected_before_any_state_is_installed() {
        let slots=Slots {read_slots:vec![],cow_slot:None,private_slots:vec![0,1]};
        assert!(Bookkeeping::from_allocation(5,0,Some(&slots),&[1],vec![4],None).is_err());
        assert!(Bookkeeping::from_allocation(5,4,Some(&slots),&[],vec![4],None).is_err());
        assert!(Bookkeeping::from_allocation(5,4,Some(&slots),&[1],vec![],None).is_err());
        assert!(Bookkeeping::from_allocation(5,4,Some(&slots),&[1],vec![4],Some(vec![0;4])).is_err());
    }
}

#[cfg(test)]
mod kv_layout_snapshot_tests {
    use super::*;
    use serde_json::{json,Value,Map};
    fn frozen(book:&Bookkeeping,opaque:bool,lookahead:usize)->Map<String,Value> {
        let book=book.clone();
        let pools_redundant = !opaque && book.rank_slots.as_ref().is_some_and(|ranks| {
            ranks.len() == 1 && book.pool_slots.as_ref().is_some_and(|pools| {
                !pools.is_empty() && {
                    let rank_slots = ranks.values().next().unwrap();
                    pools.values().all(|pool_slots| pool_slots == rank_slots)
                }
            })
        });
        json!({"kind":"kv","allocation_layout":if opaque {"opaque_slots"}else{"token_pages"},"slots":book.slots,
            "slots_by_rank":book.rank_slots,"slots_by_pool":if pools_redundant {None} else {book.pool_slots},"slot_token_offset":0,
            "page_ids":book.pages,"kv_content_lookahead":lookahead}).as_object().unwrap().clone()
    }
    fn fixture(tokens:usize,pages:usize,pools:usize)->Bookkeeping {
        Bookkeeping {model_ids:vec![17;tokens],hashes:vec![19;tokens],dependencies:Some(vec![23;tokens]),
            slots:(0..pages as i128).collect(),writable_slots:vec![0;pages],
            pages:(0..tokens/128).map(|i|u64::MAX as i128-i as i128).collect(),
            rank_slots:Some(SlotMap::from([("0".into(),(0..pages as u32).collect())])),
            pool_slots:Some((0..pools).map(|i|(format!("pool-{i}"),(0..pages as u32).collect())).collect()),
            matched_pages:pages/2,..Default::default()}
    }
    #[test]
    fn layout_snapshot_preserves_wire_and_is_independent_of_later_cursor_changes() {
        for (tokens,pages,pools) in [(0,0,0),(9,17,1),(2178,33,27),(9,17,96),(2178,33,96),(4815,49,96)] {
            for opaque in [false,true] {for lookahead in [0,1,3] {
                let mut book=fixture(tokens,pages,pools);
                let expected=frozen(&book,opaque,lookahead);
                let snapshot=book.kv_layout_snapshot();assert_eq!(snapshot.matched_pages,book.matched_pages);
                book.slots.clear();book.pages.clear();book.pool_slots=None;
                assert_eq!(snapshot.into_descriptor(opaque,lookahead),expected);
            }}
        }
        let book=Bookkeeping::default();
        assert_eq!(book.kv_layout_snapshot().into_descriptor(false,0),frozen(&book,false,0));
    }
    #[test]
    fn heterogeneous_rank_and_opaque_pool_layouts_preserve_exact_projection() {
        let mut book=fixture(257,3,2);
        book.rank_slots=Some(SlotMap::from([("0".into(),vec![7,9,12]),("1".into(),vec![80,4,5])]));
        book.pool_slots=Some(SlotMap::from([("arena".into(),vec![99]),("state".into(),vec![3,8])]));
        book.matched_pages=2;
        for opaque in [false,true] {
            let snapshot=book.kv_layout_snapshot();assert_eq!(snapshot.matched_pages,2);
            assert_eq!(snapshot.into_descriptor(opaque,2),frozen(&book,opaque,2));
        }
        book.slots.clear();book.rank_slots=None;book.pages.clear();
        assert_eq!(book.kv_layout_snapshot().into_descriptor(true,0),frozen(&book,true,0));
    }
    #[test]
    fn reserve_workspace_tail_and_growth_splice_before_tail() {
        let mut book = Bookkeeping {
            slots: vec![1, 2, 3, 90, 91],
            writable_slots: vec![2, 3, 90, 91],
            rank_slots: Some(SlotMap::from([("0".into(), vec![1, 2, 3, 90, 91])])),
            pool_slots: Some(SlotMap::from([("kv".into(), vec![1, 2, 3, 90, 91])])),
            ..Default::default()
        };
        book.reserve_workspace_tail(2).unwrap();
        assert_eq!(book.workspace_tail_slots, 2);
        assert_eq!(book.writable_slots, vec![2, 3]);
        assert_eq!(book.slots, vec![1, 2, 3, 90, 91]);
        let assignment = omni_flow_data_flow_v2::global_param::allocation_plan::PageSlotAssignment {
            read_slots: vec![],
            cow_slot: None,
            private_slots: vec![4, 5],
        };
        let first = book.extend_private_allocation(
            &assignment,
            SlotMap::from([("0".into(), vec![4, 5])]),
            SlotMap::from([("kv".into(), vec![4, 5])]),
        ).unwrap();
        assert_eq!(first, 3);
        assert_eq!(book.slots, vec![1, 2, 3, 4, 5, 90, 91]);
        assert_eq!(book.writable_slots, vec![2, 3, 4, 5]);
        assert_eq!(book.rank_slots.as_ref().unwrap()["0"], vec![1, 2, 3, 4, 5, 90, 91]);
        assert_eq!(book.pool_slots.as_ref().unwrap()["kv"], vec![1, 2, 3, 4, 5, 90, 91]);
    }
    #[test]
    fn peer_session_meta_sync_and_overwrite_preserve_resident_append_and_truncation() {
        use omni_flow_data_flow_v2::global_param::peer_session::PeerSessionMeta;
        let mut prefill_book = Bookkeeping::default();
        let page_ids = vec![1001, 1002, 1003, 1004];
        prefill_book
            .apply_peer_overwrite(0, &[10, 11, 12, 13], &[110, 111, 112, 113], 2, &page_ids)
            .unwrap();
        assert_eq!(prefill_book.expected_kv, 4);
        assert_eq!(prefill_book.model_ids, vec![10, 11, 12, 13]);

        let mut decode_book = Bookkeeping::default();
        let p_to_d_meta = PeerSessionMeta {
            kv_len: 4,
            pending_token_id: Some(14),
            pending_token_hash: Some(114),
            delta_offset: 0,
            token_delta: vec![10, 11, 12, 13],
            hash_delta: vec![110, 111, 112, 113],
            ..Default::default()
        };
        decode_book.sync_from_peer_meta(2, &p_to_d_meta, &page_ids).unwrap();
        assert_eq!(decode_book.resident_append(Some(5)).unwrap(), (4, vec![14]));

        let d_to_p_meta = PeerSessionMeta {
            kv_len: 6,
            pending_token_id: Some(16),
            pending_token_hash: Some(116),
            delta_offset: 4,
            token_delta: vec![14, 15],
            hash_delta: vec![114, 115],
            ..Default::default()
        };
        prefill_book.sync_from_peer_meta(2, &d_to_p_meta, &page_ids).unwrap();
        assert_eq!(prefill_book.expected_kv, 6);
        assert_eq!(prefill_book.model_ids, vec![10, 11, 12, 13, 14, 15, 16]);
        assert_eq!(prefill_book.resident_append(Some(7)).unwrap(), (6, vec![16]));
        assert_eq!(prefill_book.resident_append(Some(6)).unwrap(), (6, vec![]));

        prefill_book
            .apply_peer_overwrite(3, &[99, 100], &[199, 200], 2, &page_ids)
            .unwrap();
        assert_eq!(prefill_book.expected_kv, 5);
        assert_eq!(prefill_book.model_ids, vec![10, 11, 12, 99, 100]);
        assert_eq!(prefill_book.dependencies.as_ref().unwrap(), &vec![110, 111, 112, 199, 200]);
    }
    #[test]
    #[ignore="exclusive local CPU measurement, no IO or end-to-end claim"]
    fn layout_snapshot_local_benchmark() {
        use std::{hint::black_box,time::Instant};
        for (tokens,pages,pools) in [(9,17,1),(2178,33,27),(9,17,96),(2178,33,96),(4815,49,96)] {
            let book=fixture(tokens,pages,pools);let expected=frozen(&book,false,0);
            for round in 0..5 {for optimized in if round%2==0 {[false,true]}else{[true,false]} {
                let begin=Instant::now();let n=500;
                for _ in 0..n {
                    let result=if optimized {black_box(&book).kv_layout_snapshot().into_descriptor(false,0)}else{frozen(black_box(&book),false,0)};
                    assert_eq!(result,expected);black_box(result);
                }
                println!("layout tokens={tokens} pages={pages} pools={pools} round={round} optimized={optimized} ns_per_call={}",begin.elapsed().as_nanos()/n);
            }}
        }
    }
}
