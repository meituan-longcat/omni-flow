//! Shared SGLang/diffusion allocation contract, independent of Python and tensors.
//! Mirrors PageAllocationIntent/PageSlotAssignment, not the native allocator.
use crate::types::{DataFlowError,Result};
use serde::{Deserialize,Serialize};
use std::collections::{HashSet,BTreeMap};
use super::replicas::{PageIdentity,ReplicaKey};
pub use super::read_pages::ReadPages;
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllocationPlan {
    pub target: ReplicaKey,
    pub page_bytes: usize,
    /// Ordered immutable prefix in the target pool, acquired in full before
    /// reserving writes. Duplicate reads share a lease, preserving input order.
    pub read_pages: ReadPages,
    /// Ordered immutable sources; each gets a distinct writable COW target.
    pub cow_sources: Vec<(PageIdentity, ReplicaKey)>,
    /// Uninitialized private slots, following the COW slots in the result.
    pub scratch_pages: usize,
    /// Optional per-COW-source valid byte cap (`<= page_bytes`). When set for
    /// a partial page, Tier-2 COW copies only `[0, valid_bytes)` rather than
    /// the full page. Empty or `None` defaults to full `page_bytes`.
    pub cow_copy_bytes: Vec<Option<usize>>,
}
// This is an internal replay description, not the public service wire DTO.
// Intern template/key repetitions so a large semantic allocation does not
// expand compact page IDs into tens of MB merely to compute its replay hash.
impl serde::Serialize for AllocationPlan {
    fn serialize<S:serde::Serializer>(&self,serializer:S)->std::result::Result<S::Ok,S::Error> {
        use serde::ser::Error;
        self.count().map_err(S::Error::custom)?;
        // A uniform immutable identity template is common to many layouts.
        // Preserve its exact first-occurrence index without cloning/hashing the
        // same four Arc strings for every row. Mixed templates retain interning.
        type Template<'a>=(&'a std::sync::Arc<str>,&'a std::sync::Arc<str>,&'a std::sync::Arc<str>,&'a std::sync::Arc<str>);
        fn template(page:&PageIdentity)->Template<'_> {(&page.parameter,&page.revision,&page.schema,&page.component)}
        fn intern<'a>(page:&'a PageIdentity,templates:&mut Vec<Template<'a>>,
            ids:&mut std::collections::HashMap<Template<'a>,usize>)->(usize,u64) {
            let key=template(page);let next=templates.len();
            let index=*ids.entry(key).or_insert_with(||{templates.push(key);next});
            (index,page.page_id)
        }
        let mut templates=Vec::new();let mut template_ids=std::collections::HashMap::new();
        let reads:Vec<_>=if let Some((first,ids))=self.read_pages.uniform_parts() {
            let first=template(first);templates.push(first);template_ids.insert(first,0);
            ids.iter().map(|id|(0usize,*id)).collect()
        } else if self.read_pages.is_empty() {Vec::new()}
        else if let Some(first)=self.read_pages.expanded_rows().unwrap_or(&[]).first().filter(|first|
            self.read_pages.expanded_rows().unwrap_or(&[]).iter().all(|page|template(page)==template(first))) {
            let first=template(first);templates.push(first);template_ids.insert(first,0);
            self.read_pages.expanded_rows().unwrap_or(&[]).iter().map(|page|(0usize,page.page_id)).collect()
        } else {self.read_pages.expanded_rows().unwrap_or(&[]).iter().map(|page|intern(page,&mut templates,&mut template_ids)).collect()};
        let mut keys=Vec::new();let mut key_ids=std::collections::HashMap::new();
        let cows:Vec<_>=self.cow_sources.iter().map(|(page,key)| {
            let next=keys.len();let index=*key_ids.entry(key).or_insert_with(||{keys.push(key);next});
            (intern(page,&mut templates,&mut template_ids),index)
        }).collect();
        if self.cow_copy_bytes.iter().any(Option::is_some) {
            (&self.target,self.page_bytes,templates,keys,reads,cows,self.scratch_pages,&self.cow_copy_bytes).serialize(serializer)
        } else {
            (&self.target,self.page_bytes,templates,keys,reads,cows,self.scratch_pages).serialize(serializer)
        }
    }
}
impl AllocationPlan {
    /// Bind the post-model-policy read/COW/private intent to one registered
    /// consumer pool. This performs no matching, transfer or source acquisition.
    pub fn from_intent(template:&PageIdentity,target:ReplicaKey,cow_source:ReplicaKey,page_bytes:usize,
        intent:&PageAllocationIntent)->Result<Self> {
        let mut plan = Self::from_shared_ids(template,target,cow_source,page_bytes,intent.read_page_ids.clone().into(),
            intent.cow_source_page_id,intent.private_pages)?;
        if let Some(bytes) = intent.cow_valid_bytes {
            if bytes > page_bytes {
                return Err(DataFlowError::Invalid("COW valid byte bound exceeds page_bytes".into()));
            }
            if !plan.cow_sources.is_empty() {
                plan.cow_copy_bytes = vec![Some(bytes); plan.cow_sources.len()];
            }
        }
        Ok(plan)
    }
    /// Keep the original wire page-set sharing through native planning. This
    /// constructs identity metadata only; every physical source is still
    /// validated/acquired by the original request allocation owner.
    pub(crate) fn from_shared_ids(template:&PageIdentity,target:ReplicaKey,cow_source:ReplicaKey,page_bytes:usize,
        read_page_ids:Arc<[u64]>,cow_page_ids:impl IntoIterator<Item=u64>,scratch_pages:usize)->Result<Self> {
        let page=|id| {let mut page=template.clone();page.page_id=id;page};
        let plan=Self {target,page_bytes,read_pages:ReadPages::uniform(template.clone(),read_page_ids),
            cow_sources:cow_page_ids.into_iter().map(|id|(page(id),cow_source.clone())).collect(),scratch_pages,
            cow_copy_bytes:Vec::new()};
        plan.count()?;Ok(plan)
    }
    pub(crate) fn cow_bytes_for(&self, index: usize) -> Result<usize> {
        match self.cow_copy_bytes.get(index).copied().flatten() {
            Some(bytes) if bytes > self.page_bytes => {
                Err(DataFlowError::Invalid("COW valid byte bound exceeds page_bytes".into()))
            }
            Some(bytes) => Ok(bytes),
            None => Ok(self.page_bytes),
        }
    }
    pub(crate) fn count(&self) -> Result<usize> {
        self.target.validate()?;
        let count = self.cow_sources.len().checked_add(self.scratch_pages)
            .ok_or_else(|| DataFlowError::Invalid("private page count overflow".into()))?;
        // Reservation is whole-request; the bounded COW IO waves are separate.
        if (count == 0 && self.read_pages.is_empty()) || count > 65536 || self.page_bytes == 0
            || self.read_pages.len()>65536 {
            return Err(DataFlowError::Invalid("allocation needs reads or 1..65536 writable pages".into()));
        }
        if !self.cow_copy_bytes.is_empty() && self.cow_copy_bytes.len() != self.cow_sources.len() {
            return Err(DataFlowError::Invalid("cow_copy_bytes length must match cow_sources".into()));
        }
        for &bound in &self.cow_copy_bytes {
            if bound.is_some_and(|b| b > self.page_bytes) {
                return Err(DataFlowError::Invalid("cow_copy_bytes exceeds page_bytes".into()));
            }
        }
        if let Some((template,_))=self.read_pages.uniform_parts() {template.validate()?;}
        else {self.read_pages.visit(PageIdentity::validate)?;}
        for (page, key) in &self.cow_sources {
            page.validate()?; key.validate()?;
            if key.layout != self.target.layout {
                return Err(DataFlowError::Invalid("COW requires identical layouts".into()));
            }
        }
        Ok(count)
    }
}

#[cfg(test)]
mod compact_construction_tests {
    use super::*;
    use crate::{global_param::allocation_group::{AllocationBranch,AllocationGroup},memory::{Location,StorageMedium}};
    fn template(component:usize)->PageIdentity {PageIdentity {parameter:"resource".into(),revision:"revision".into(),
        schema:"registered-schema".into(),component:format!("field-{component}").into(),page_id:0}}
    fn key(component:usize)->ReplicaKey {ReplicaKey {layout:format!("layout-{component}"),location:Location {
        endpoint:"local".into(),epoch:1,pool:format!("pool-{component}"),storage:if component%2==0 {
            StorageMedium::Host {numa:None,pinned:false}}else{StorageMedium::File {volume:"file".into()}}}}}
    // Exact former production construction after registered template/pool
    // resolution. Registry lookup and IO are unchanged and excluded in both.
    fn original(template:&PageIdentity,target:ReplicaKey,source:ReplicaKey,bytes:usize,
        ids:&[u64],cows:&[u64],scratch:usize)->Result<AllocationPlan> {
        let page=|id|{let mut page=template.clone();page.page_id=id;page};
        let plan=AllocationPlan {target,page_bytes:bytes,read_pages:ids.iter().copied().map(page).collect(),
            cow_sources:cows.iter().copied().map(|id|(page(id),source.clone())).collect(),scratch_pages:scratch, cow_copy_bytes: Vec::new()};
        plan.count()?;Ok(plan)
    }
    fn group(width:usize,ids:&Arc<[u64]>,compact:bool)->AllocationGroup {
        AllocationGroup {aligned:width>1,persistent_workspace:false,reuse:None,branches:(0..width).map(|index| {
            let page=template(index);let target=key(index);let mut source=key(index+width);source.layout=target.layout.clone();
            let plan=if compact {AllocationPlan::from_shared_ids(&page,target,source,8+index*8,ids.clone(),[u64::MAX],68)}
                else {original(&page,target,source,8+index*8,ids,&[u64::MAX],68)}.unwrap();
            AllocationBranch {branch:index as u64,plan}
        }).collect()}
    }
    #[test]
    fn shared_page_construction_preserves_original_order_cow_counts_and_replay() {
        for width in [1,3,27] {for ids in [vec![],vec![7,0,7,u64::MAX],(0..960).collect()] {
            let ids:Arc<[u64]>=ids.into();let old=group(width,&ids,false);let new=group(width,&ids,true);
            assert_eq!(old,new);assert_eq!(old.counts().unwrap(),new.counts().unwrap());
            assert_eq!(serde_json::to_vec(&old).unwrap(),serde_json::to_vec(&new).unwrap());
            for branch in &new.branches {
                assert_eq!(branch.plan.read_pages.page_ids().collect::<Vec<_>>(),ids.as_ref());
                assert!(!branch.plan.read_pages.is_materialized(),"normal counts/replay must not expand compact rows");
                if !ids.is_empty() {assert!(Arc::ptr_eq(branch.plan.read_pages.uniform_parts().unwrap().1,&ids));}
            }
        }}
    }
    #[test]
    #[ignore="explicit original/current production allocation construction and replay CPU experiment; no IO/TTFT claim"]
    fn shared_page_construction_local_cost() {
        use std::{hint::black_box,sync::Barrier,time::Instant};
        let concurrency=std::env::var("OMNI_ALLOCATION_CONSTRUCTION_CONCURRENCY").map(|value|value.parse::<usize>().unwrap()).unwrap_or(1);
        assert!((1..=128).contains(&concurrency));
        for width in [1,27] {for case in ["empty","ordered","shuffled","duplicates"] {
            let mut ids=if case=="empty" {vec![]}else{(0..960u64).collect::<Vec<_>>()};
            if case=="shuffled" {let mut seed=20261124u64;for index in (1..ids.len()).rev() {
                seed^=seed<<13;seed^=seed>>7;seed^=seed<<17;ids.swap(index,seed as usize%(index+1));}}
            if case=="duplicates" {for id in &mut ids {*id%=17;}}
            let ids:Arc<[u64]>=ids.into();
            for round in 0..7 {for compact in if round%2==0 {[false,true]}else{[true,false]} {
                let ready=Barrier::new(concurrency+1);let begin=Instant::now();
                let rows=std::thread::scope(|scope| {
                    let tasks=(0..concurrency).map(|_|{let ids=&ids;let ready=&ready;scope.spawn(move|| {
                        // Each request owns its ID vector; only its component branches share it.
                        let ids:Arc<[u64]>=ids.as_ref().to_vec().into();
                        ready.wait();let cpu=crate::util::thread_cpu_ns();let began=Instant::now();
                        let value=black_box(group(width,&ids,compact));let build_wall=began.elapsed().as_nanos();
                        let build_cpu=crate::util::thread_cpu_ns()-cpu;
                        let cpu=crate::util::thread_cpu_ns();let began=Instant::now();
                        let replay=black_box(serde_json::to_vec(&value).unwrap());let replay_wall=began.elapsed().as_nanos();
                        let replay_cpu=crate::util::thread_cpu_ns()-cpu;
                        if compact {assert!(value.branches.iter().all(|branch|!branch.plan.read_pages.is_materialized()));}
                        let cpu=crate::util::thread_cpu_ns();let began=Instant::now();drop(value);
                        let drop_wall=began.elapsed().as_nanos();let drop_cpu=crate::util::thread_cpu_ns()-cpu;
                        serde_json::json!({"build_wall_ns":build_wall,"build_cpu_ns":build_cpu,"replay_wall_ns":replay_wall,
                            "replay_cpu_ns":replay_cpu,"drop_wall_ns":drop_wall,"drop_cpu_ns":drop_cpu,"replay_bytes":replay.len()})
                    })}).collect::<Vec<_>>();ready.wait();tasks.into_iter().map(|task|task.join().unwrap()).collect::<Vec<_>>()
                });
                eprintln!("allocation_construction {}",serde_json::json!({"width":width,"case":case,"compact":compact,
                    "concurrency":concurrency,"round":round,"harness_wall_ns":begin.elapsed().as_nanos(),"calls":rows,
                    "semantic_read_rows":width*ids.len(),"page_identity_bytes":std::mem::size_of::<PageIdentity>(),
                    "read_pages_struct_bytes":std::mem::size_of::<ReadPages>(),
                    "read_identity_payload_bytes":width*std::mem::size_of::<ReadPages>()+if compact {ids.len()*std::mem::size_of::<u64>()}else{width*ids.len()*std::mem::size_of::<PageIdentity>()},
                    "storage_scope":"structs + live row/ID payload only; excludes allocator/control blocks, shared string contents, common target/COW metadata and real leases",
                    "timing_scope":"build/replay/drop independent per-thread clocks; harness includes thread creation and barrier"}));
            }}
        }}
    }
}

#[derive(Clone,Debug,PartialEq,Eq,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct PageAllocationIntent {
    pub read_page_ids:Vec<u64>,
    pub cow_source_page_id:Option<u64>,
    pub private_pages:usize,
    /// Optional byte cap `[0, cow_valid_bytes)` when copying a partial tail
    /// page in Tier-2 valid-prefix-only COW. Omitted on full copies.
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub cow_valid_bytes:Option<usize>,
}
#[derive(Clone,Debug,PartialEq,Eq,Serialize)]
pub struct PageSlotAssignment {pub read_slots:Vec<u32>,pub cow_slot:Option<u32>,pub private_slots:Vec<u32>}
#[cfg(test)]
mod aligned_receipt_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn slot_views_index_branches_and_preserve_rank_and_pool_layout() {
        let receipt=json!({"branches":[
            {"branch":1,"assignment":{"read_slots":[8],"cow_slot":9,"private_slots":[10]}},
            {"branch":0,"assignment":{"read_slots":[1],"cow_slot":2,"private_slots":[3]}}
        ]});
        let views=AllocationSlotViews::from_receipt(&receipt,[(0,"first"),(1,"second")]).unwrap();
        assert_eq!(views.ranks,BTreeMap::from([(0,vec![1,2,3]),(1,vec![8,9,10])]));
        assert_eq!(views.pools,BTreeMap::from([("first".into(),vec![1,2,3]),("second".into(),vec![8,9,10])]));
        assert!(AllocationSlotViews::from_receipt(&receipt,[(0,"first"),(0,"second")]).is_err());
        assert_eq!(AllocationSlotViews::from_receipt(&receipt,[(0,"same"),(1,"same")]).unwrap().pools["same"],vec![8,9,10]);
        assert!(AllocationSlotViews::from_receipt(&receipt,[(0,"first"),(1,"second"),(2,"missing")]).is_err());
    }

    #[test]
    fn slot_views_accept_repeated_aligned_rank_and_pool_and_reject_bad_slots() {
        let assignment=json!({"read_slots":[],"cow_slot":null,"private_slots":[4,5]});
        let mut receipt=json!({"branches":[{"branch":0,"assignment":assignment},{"branch":1,"assignment":assignment}]});
        let views=AllocationSlotViews::from_receipt(&receipt,[(0,"shared"),(0,"shared")]).unwrap();
        assert_eq!(views.ranks.len(),1);assert_eq!(views.pools.len(),1);
        receipt["branches"][1]["assignment"]["private_slots"]=json!([4294967296u64]);
        assert!(AllocationSlotViews::from_receipt(&receipt,[(0,"first"),(1,"second")]).is_err());
        assert!(AllocationSlotViews::from_receipt(&json!({}),[(0,"missing")]).is_err());
    }

    #[test]
    fn projects_slots_and_checks_complete_branch_agreement() {
        let assignment = json!({"read_slots":[1,2],"cow_slot":3,"private_slots":[4,5],"extension":7});
        let mut receipt = json!({"branches":[{"assignment":assignment},{"assignment":assignment}]});
        assert_eq!(PageSlotAssignment::from_aligned_receipt(&receipt).unwrap(),
            PageSlotAssignment {read_slots:vec![1,2],cow_slot:Some(3),private_slots:vec![4,5]});
        receipt["branches"][1]["assignment"]["extension"] = json!(8);
        assert!(PageSlotAssignment::from_aligned_receipt(&receipt).is_err());
    }

    #[test]
    fn rank_specific_slots_preserve_logical_coverage_and_extra_contract_fields() {
        let a=json!({"read_slots":[3,4],"cow_slot":8,"private_slots":[9],"extension":1});
        let b=json!({"read_slots":[6,7],"cow_slot":10,"private_slots":[11],"extension":1});
        let receipt=json!({"branches":[{"branch":1,"assignment":b},{"branch":0,"assignment":a}]});
        let result=PageSlotAssignment::from_ranked_receipt(&receipt).unwrap();
        assert_eq!(result.position_slots(),vec![3,4,8,9]);
        let views=AllocationSlotViews::from_receipt(&receipt,[(0,"rank0"),(1,"rank1")]).unwrap();
        assert_eq!(views.ranks[&1],vec![6,7,10,11]);
        assert!(PageSlotAssignment::from_aligned_receipt(&receipt).is_err());
        for (key,value) in [("read_slots",json!([6])),("cow_slot",json!(null)),
                            ("private_slots",json!([10,11])),("extension",json!(2))] {
            let mut broken=receipt.clone();broken["branches"][0]["assignment"][key]=value;
            assert!(PageSlotAssignment::from_ranked_receipt(&broken).is_err());
        }
        assert!(AllocationSlotViews::from_receipt(&receipt,[(0,"layer0"),(0,"layer1")]).is_err());
    }

    #[test]
    fn rejects_missing_malformed_or_out_of_range_slots() {
        for receipt in [json!({}),json!({"branches":[]}),json!({"branches":[{}]}),
            json!({"branches":[{"assignment":null}]}),json!({"branches":[{"assignment":{}}]})] {
            assert!(PageSlotAssignment::from_aligned_receipt(&receipt).is_err());
        }
        for slot in [json!(-1),json!(4294967296u64),json!(true),json!(1.5),json!("1")] {
            for field in ["read_slots","cow_slot","private_slots"] {
                let mut assignment = json!({"read_slots":[],"cow_slot":null,"private_slots":[]});
                assignment[field] = if field=="cow_slot" {slot.clone()} else {json!([slot])};
                assert!(PageSlotAssignment::from_aligned_receipt(&json!({"branches":[{"assignment":assignment}]})).is_err());
            }
        }
        let empty = json!({"branches":[{"assignment":{"read_slots":[],"cow_slot":null,"private_slots":[]}}]});
        assert_eq!(PageSlotAssignment::from_aligned_receipt(&empty).unwrap().position_slots(), Vec::<u32>::new());
    }
}
impl PageSlotAssignment {
    pub fn branch_assignment<'a>(
        receipt: &'a serde_json::Value,
        branch: &'a serde_json::Value,
    ) -> &'a serde_json::Value {
        let assignment = &branch["assignment"];
        if assignment.is_null() && receipt["shared_assignment"].as_bool() == Some(true) {
            if let Some(first) = receipt["branches"].as_array().and_then(|arr| arr.first()) {
                return &first["assignment"];
            }
        }
        assignment
    }
    /// Project an aligned group receipt without serializing every branch across
    /// the language boundary. Compare the complete assignments before projecting
    /// so additional protocol fields cannot conceal a disagreement.
    pub fn from_aligned_receipt(receipt: &serde_json::Value) -> Result<Self> {
        let invalid = || DataFlowError::Invalid("native allocation did not return aligned physical slots".into());
        let branches = receipt.get("branches").and_then(serde_json::Value::as_array).ok_or_else(invalid)?;
        let first = branches.first().and_then(|branch| branch.get("assignment"))
            .filter(|item| item.is_object()).ok_or_else(invalid)?;
        let shared = receipt.get("shared_assignment").and_then(serde_json::Value::as_bool) == Some(true);
        if branches.iter().skip(1).any(|branch| {
            let item = branch.get("assignment");
            !(item == Some(first) || (shared && matches!(item, None | Some(serde_json::Value::Null))))
        }) {
            return Err(invalid());
        }
        Self::from_assignment(first)
    }
    /// Rank-local physical slots may differ; logical read/COW/private coverage
    /// must match. Consumers additionally validate same-rank component views.
    pub fn from_ranked_receipt(receipt: &serde_json::Value) -> Result<Self> {
        let invalid = || DataFlowError::Invalid("native allocation rank coverage differs".into());
        let branches = receipt.get("branches").and_then(serde_json::Value::as_array).ok_or_else(invalid)?;
        let primary = branches.iter().find(|branch| branch.get("branch").and_then(serde_json::Value::as_u64) == Some(0)).ok_or_else(invalid)?;
        let shared = receipt.get("shared_assignment").and_then(serde_json::Value::as_bool) == Some(true);
        let first_val = &primary["assignment"];
        let first = Self::from_assignment(first_val)?;
        for branch in branches {
            let raw = &branch["assignment"];
            let resolved = if shared && raw.is_null() { first_val } else { raw };
            let other = Self::from_assignment(resolved)?;
            if other.read_slots.len() != first.read_slots.len()
                || other.cow_slot.is_some() != first.cow_slot.is_some()
                || other.private_slots.len() != first.private_slots.len() { return Err(invalid()); }
            // Retain equality for any protocol extensions not yet projected.
            let a=first_val.as_object().ok_or_else(invalid)?;
            let b=resolved.as_object().ok_or_else(invalid)?;
            if a.len()!=b.len() || a.iter().any(|(key,value)|
                !matches!(key.as_str(),"read_slots"|"cow_slot"|"private_slots") && b.get(key)!=Some(value)) {
                return Err(invalid());
            }
        }
        Ok(first)
    }
    /// Convert physical slots in one declared anchor pool into logical writable
    /// positions. Both history-backed and history-free producers use these
    /// positions to authorize the corresponding slots on every rank.
    pub fn writable_indices(assignment:&serde_json::Value,slots:&[u32])->Result<Vec<usize>> {
        let writable=Self::writable_from_assignment(assignment)?;
        slots.iter().map(|slot|writable.iter().position(|value|value==slot)
            .ok_or_else(||DataFlowError::Invalid("KV producer slot not writable".into()))).collect()
    }
    pub fn writable_from_assignment(assignment:&serde_json::Value)->Result<Vec<u32>> {
        let private:Vec<u32>=serde_json::from_value(assignment["private_slots"].clone())?;
        let cow:Option<u32>=serde_json::from_value(assignment["cow_slot"].clone())?;
        Ok(cow.into_iter().chain(private).collect())
    }
    pub fn from_assignment(first: &serde_json::Value) -> Result<Self> {
        let invalid = || DataFlowError::Invalid("invalid physical slot assignment".into());
        let slots = |name| -> Result<Vec<u32>> {
            first.get(name).and_then(serde_json::Value::as_array).ok_or_else(invalid)?
                .iter().map(|slot| slot.as_u64().and_then(|slot| u32::try_from(slot).ok()).ok_or_else(invalid)).collect()
        };
        let cow_slot = match first.get("cow_slot") {
            Some(serde_json::Value::Null) => None,
            Some(slot) => Some(slot.as_u64().and_then(|slot| u32::try_from(slot).ok()).ok_or_else(invalid)?),
            None => return Err(invalid()),
        };
        Ok(Self {read_slots: slots("read_slots")?, cow_slot, private_slots: slots("private_slots")?})
    }
    pub fn writable_slots(&self)->Vec<u32> {self.cow_slot.into_iter().chain(self.private_slots.iter().copied()).collect()}
    pub fn position_slots(&self)->Vec<u32> {self.read_slots.iter().chain(self.cow_slot.iter()).chain(self.private_slots.iter()).copied().collect()}
}
/// Physical positions grouped by declared rank and pool, independently of
/// model identity. Different ranks/pools may use different physical positions.
#[derive(Debug,PartialEq,Eq)]
pub struct AllocationSlotViews {
    pub ranks: BTreeMap<u32,Vec<u32>>,
    pub pools: BTreeMap<String,Vec<u32>>,
}
impl AllocationSlotViews {
    pub fn from_receipt<'a>(receipt: &serde_json::Value,
        layout: impl IntoIterator<Item=(u32,&'a str)>) -> Result<Self> {
        let branches = receipt.get("branches").and_then(serde_json::Value::as_array)
            .ok_or_else(||DataFlowError::Invalid("KV allocation branches absent".into()))?;
        // Index once, preserving the original first matching branch semantics.
        let mut assignments = BTreeMap::new();
        let shared = receipt.get("shared_assignment").and_then(serde_json::Value::as_bool) == Some(true);
        let shared_first = branches.first().map(|branch| &branch["assignment"]);
        for branch in branches {
            if let Some(index) = branch.get("branch").and_then(serde_json::Value::as_u64) {
                let raw = &branch["assignment"];
                let resolved = if shared && raw.is_null() {
                    shared_first.unwrap_or(raw)
                } else {
                    raw
                };
                assignments.entry(index).or_insert(resolved);
            }
        }
        let mut views = Self {ranks:BTreeMap::new(),pools:BTreeMap::new()};
        let mut cached_assignment: Option<(*const serde_json::Value, Vec<u32>)> = None;
        for (index,(rank,pool)) in layout.into_iter().enumerate() {
            let assignment = assignments.get(&(index as u64))
                .ok_or_else(||DataFlowError::Invalid("KV allocation branch absent".into()))?;
            let slots = if let Some((ptr, ref cached)) = cached_assignment {
                if std::ptr::eq(*assignment, ptr) {
                    cached.clone()
                } else {
                    let parsed = PageSlotAssignment::from_assignment(assignment)?;
                    let mut slots = parsed.read_slots;
                    slots.reserve(usize::from(parsed.cow_slot.is_some()) + parsed.private_slots.len());
                    slots.extend(parsed.cow_slot);
                    slots.extend(parsed.private_slots);
                    slots
                }
            } else {
                let parsed = PageSlotAssignment::from_assignment(assignment)?;
                let mut slots = parsed.read_slots;
                slots.reserve(usize::from(parsed.cow_slot.is_some()) + parsed.private_slots.len());
                slots.extend(parsed.cow_slot);
                slots.extend(parsed.private_slots);
                if shared {
                    cached_assignment = Some((*assignment as *const serde_json::Value, slots.clone()));
                }
                slots
            };
            match views.ranks.entry(rank) {
                std::collections::btree_map::Entry::Vacant(entry)=>{entry.insert(slots.clone());},
                std::collections::btree_map::Entry::Occupied(entry) if entry.get()==&slots=>{},
                _=>return Err(DataFlowError::Invalid("KV components of one rank have different slot assignments".into())),
            }
            // Preserve the KV SDK's pool projection: the last declared
            // component supplies a repeated pool. History allocations validate logical
            // coverage; same-rank component positions are checked above.
            views.pools.insert(pool.to_owned(),slots);
        }
        Ok(views)
    }
}

impl PageAllocationIntent {
    pub fn contiguous(mut full:Vec<u64>,total_pages:usize,partial:Option<u64>,rewrite_last_full:bool)->Result<Self> {
        if partial.is_some() && rewrite_last_full {return Err(DataFlowError::Invalid("two COW sources in contiguous layout".into()));}
        let cow=if rewrite_last_full {Some(full.pop().ok_or_else(||DataFlowError::Invalid("full-page rewrite without prefix".into()))?)} else {partial};
        let occupied=full.len().checked_add(usize::from(cow.is_some())).ok_or_else(||DataFlowError::Invalid("page count overflow".into()))?;
        let private_pages=total_pages.checked_sub(occupied).ok_or_else(||DataFlowError::Invalid("prefix exceeds allocation".into()))?;
        Ok(Self {read_page_ids:full,cow_source_page_id:cow,private_pages,cow_valid_bytes:None})
    }
    /// Attach an explicit valid-byte bound for a partial-page COW target.
    pub fn with_cow_valid_bytes(mut self, valid_bytes: Option<usize>) -> Self {
        self.cow_valid_bytes = if self.cow_source_page_id.is_some() { valid_bytes } else { None };
        self
    }
    /// A strict immutable query must hit in full. Scratch slots and a COW slot
    /// cannot alias any read slot or each other, even if slot counts look valid.
    pub fn bind(&self,matched:Vec<u32>,fresh:Vec<u32>)->Result<PageSlotAssignment> {
        let expected=self.read_page_ids.len().checked_add(usize::from(self.cow_source_page_id.is_some()))
            .ok_or_else(||DataFlowError::Invalid("page count overflow".into()))?;
        if matched.len()!=expected {return Err(DataFlowError::NotFound("immutable page query did not match in full".into()));}
        if fresh.len()!=self.private_pages {return Err(DataFlowError::Invalid("private slot count".into()));}
        let read_slots=matched[..self.read_page_ids.len()].to_vec();
        let cow_slot=self.cow_source_page_id.map(|_|matched[self.read_page_ids.len()]);
        let mut occupied:HashSet<u32,ahash::RandomState>=HashSet::with_capacity_and_hasher(read_slots.len()+fresh.len()+1,ahash::RandomState::new());
        occupied.extend(read_slots.iter().copied());
        for slot in cow_slot.into_iter().chain(fresh.iter().copied()) {
            if !occupied.insert(slot) {return Err(DataFlowError::Invalid("writable slot aliases another allocation".into()));}
        }
        Ok(PageSlotAssignment {read_slots,cow_slot,private_slots:fresh})
    }
}

pub use crate::global_param::sequence::sequence_prepare::SequenceBoundary;

#[cfg(test)]
mod replay_template_tests {
    use super::*;
    use serde::ser::Error;
    use std::{collections::HashMap,sync::Arc,time::Instant};

    // Frozen reference of the previous production replay serializer. Exact
    // bytes, including first-occurrence template/key order, remain the contract.
    struct Original<'a>(&'a AllocationPlan);
    impl Serialize for Original<'_> {
        fn serialize<S:serde::Serializer>(&self,serializer:S)->std::result::Result<S::Ok,S::Error> {
            let plan=self.0;plan.count().map_err(S::Error::custom)?;
            let mut templates=Vec::new();let mut template_ids=HashMap::new();
            let mut page_ref=|page:&PageIdentity| {
                let template=(page.parameter.clone(),page.revision.clone(),page.schema.clone(),page.component.clone());
                let next=templates.len();let index=*template_ids.entry(template.clone()).or_insert_with(||{templates.push(template);next});
                (index,page.page_id)
            };
            let reads:Vec<_>=plan.read_pages.as_slice().iter().map(&mut page_ref).collect();
            let mut keys=Vec::new();let mut key_ids=HashMap::new();
            let cows:Vec<_>=plan.cow_sources.iter().map(|(page,key)| {
                let next=keys.len();let index=*key_ids.entry(key).or_insert_with(||{keys.push(key);next});
                (page_ref(page),index)
            }).collect();
            (&plan.target,plan.page_bytes,templates,keys,reads,cows,plan.scratch_pages).serialize(serializer)
        }
    }
    fn page(component:&str,id:u64)->PageIdentity {
        PageIdentity {parameter:"parameter".into(),revision:"revision".into(),schema:"schema".into(),component:component.into(),page_id:id}
    }
    fn key(pool:&str)->ReplicaKey {
        ReplicaKey {layout:"layout".into(),location:crate::memory::Location {endpoint:"endpoint".into(),epoch:1,pool:pool.into(),
            storage:crate::memory::StorageMedium::Host {numa:None,pinned:false}}}
    }
    fn plan(reads:Vec<PageIdentity>,cows:Vec<(PageIdentity,ReplicaKey)>)->AllocationPlan {
        AllocationPlan {target:key("target"),page_bytes:8,read_pages:reads.into(),cow_sources:cows,scratch_pages:2,cow_copy_bytes:Vec::new()}
    }
    #[test]
    fn uniform_and_mixed_templates_preserve_exact_original_replay_bytes() {
        let cases=[
            plan(vec![page("a",3),page("a",1),page("a",3),page("a",u64::MAX)],vec![]),
            plan(vec![page("a",3),page("a",1)],vec![(page("a",3),key("x")),(page("b",9),key("x")),(page("a",3),key("y"))]),
            plan(vec![page("a",0),page("b",1),page("a",0),page("c",u64::MAX),page("b",2)],
                vec![(page("a",0),key("x")),(page("d",9),key("y")),(page("a",0),key("y"))]),
            plan(vec![],vec![(page("a",9),key("x")),(page("b",9),key("y")),(page("a",9),key("x"))]),
            plan(vec![],vec![]),
        ];
        for plan in cases {assert_eq!(serde_json::to_vec(&plan).unwrap(),serde_json::to_vec(&Original(&plan)).unwrap());}
        // Equal values in independent Arcs must use the same semantic template.
        let a=page("equal",1);let mut b=page("equal",2);
        b.parameter=Arc::from(a.parameter.to_string());b.component=Arc::from(a.component.to_string());
        let plan=plan(vec![a,b],vec![]);
        assert_eq!(serde_json::to_vec(&plan).unwrap(),serde_json::to_vec(&Original(&plan)).unwrap());
    }
    #[test]
    fn template_factoring_preserves_original_schema_rejections() {
        for field in 0..4 {
            let mut invalid=page("a",0);
            match field {0=>invalid.parameter="".into(),1=>invalid.revision="".into(),2=>invalid.schema="".into(),_=>invalid.component="".into()};
            let plan=plan(vec![page("a",1),invalid],vec![]);
            assert_eq!(serde_json::to_vec(&plan).unwrap_err().to_string(),serde_json::to_vec(&Original(&plan)).unwrap_err().to_string());
        }
    }
    #[test]
    #[ignore = "local production replay serialization cost; no IO"]
    fn allocation_replay_template_local_cost() {
        let plans=(0..27).map(|component|plan((0..960).map(|id|page(&format!("component-{component}"),id)).collect(),vec![])).collect::<Vec<_>>();
        for round in 0..7 {
            let measure=|original:bool| {
                let start=Instant::now();let mut bytes=0;
                for _ in 0..32 {for plan in &plans {
                    let encoded=if original {serde_json::to_vec(&Original(plan)).unwrap()} else {serde_json::to_vec(plan).unwrap()};
                    bytes+=encoded.len();std::hint::black_box(encoded);
                }}
                (start.elapsed().as_secs_f64()*1000./32.,bytes/32)
            };
            let (old,new)=if round%2==0 {(measure(true),measure(false))} else {let new=measure(false);(measure(true),new)};
            assert_eq!(old.1,new.1);
            eprintln!("allocation_replay_template round={round} original_ms={:.6} borrowed_uniform_ms={:.6} bytes={}",old.0,new.0,new.1);
        }
    }
}
