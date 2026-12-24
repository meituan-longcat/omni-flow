use super::*;
use crate::service::transfers::{AllocationGroupItem,TransferRequest,MAX_ALLOCATION_READ_PAGE_SET_IDS};

fn branches(width:usize,ids:&[u64],mixed:bool)->Vec<NativeAllocationBranch> {
    (0..width).map(|index|NativeAllocationBranch {branch:(width-index) as u64,
        resource:format!("resource-{}",index%2),component:format!("component-{index}"),
        source:format!("source-{index}"),target:format!("target-{index}"),
        read_page_ids:if mixed && index%2==1 {ids.iter().copied().rev().collect()}else{ids.to_vec()},
        cow_page_ids:if index%2==0 {vec![u64::MAX]}else{vec![]},scratch_pages:index+3}).collect()
}
fn original_wire(operation:u64,branches:&[NativeAllocationBranch],aligned:bool)->Value {
    json!({"operation":operation,"branches":branches,"aligned":aligned})
}
fn normalize(group:AllocationGroupItem)->Result<Value> {
    let group=group.resolve_page_sets()?;
    Ok(json!({"operation":group.operation,"aligned":group.aligned,"persistent_workspace":group.persistent_workspace,
        "reuse":group.reuse,"branches":group.branches.into_iter().map(|branch|json!({
            "branch":branch.branch,"resource":branch.resource,"component":branch.component,
            "source":branch.source,"target":branch.target,
            "read_page_ids":branch.read_page_ids.as_ref().unwrap().iter().copied().collect::<Vec<_>>(),
            "cow_page_ids":branch.cow_page_ids,"scratch_pages":branch.scratch_pages})).collect::<Vec<_>>()}))
}
fn decode(wire:&Value)->Result<Value> {
    normalize(serde_json::from_value(wire.clone())?)
}
fn request(group:Value)->Value {
    json!({"operation":"submit_allocation_groups","owner":{"epoch":7,"id":9},"request":3,"items":[group]})
}
fn decode_request(wire:Value)->Result<Value> {
    match serde_json::from_value::<TransferRequest>(wire)? {
        TransferRequest::SubmitAllocationGroups {owner,request,items}=>
            Ok(json!({"owner":owner,"request":request,"groups":items.into_iter().map(normalize).collect::<Result<Vec<_>>>()?})),
        _=>panic!("unexpected original allocation request variant"),
    }
}

#[test]
fn sequence_allocation_wire_preserves_full_branches_order_duplicates_and_original_vectors() {
    let rows=branches(4,&[u64::MAX,7,7,0],true);
    let original=serde_json::to_value(&rows).unwrap();
    let wire=allocation_group_wire(41,&rows,true);
    assert_eq!(wire["read_page_sets"].as_array().unwrap().len(),2);
    assert_eq!(wire["branches"][0]["read_page_set"],wire["branches"][2]["read_page_set"]);
    assert_ne!(wire["branches"][0]["read_page_set"],wire["branches"][1]["read_page_set"]);
    assert!(wire["branches"].as_array().unwrap().iter().all(|row|row.get("read_page_ids").is_none()));
    assert_eq!(decode(&wire).unwrap(),decode(&original_wire(41,&rows,true)).unwrap());
    assert_eq!(serde_json::to_value(&rows).unwrap(),original,"wire projection must not mutate policy vectors");
}

#[test]
fn sequence_allocation_wire_all_distinct_id_sets_remain_independent() {
    let mut rows=branches(27,&[1,u64::MAX,1],false);
    for (index,row) in rows.iter_mut().enumerate() {
        for id in &mut row.read_page_ids {*id=id.wrapping_add(index as u64);}
    }
    let new=allocation_group_wire(41,&rows,true);
    assert!(new.get("read_page_sets").is_none());
    assert_eq!(new,original_wire(41,&rows,true));
    assert_eq!(decode(&new).unwrap(),decode(&original_wire(41,&rows,true)).unwrap());
}

#[test]
fn sequence_allocation_wire_only_interns_repeated_nonempty_eligible_sets() {
    for ids in [vec![],vec![7,7,0],vec![u64::MAX;MAX_ALLOCATION_READ_PAGE_SET_IDS+1]] {
        let rows=branches(1,&ids,false);
        assert_eq!(allocation_group_wire(41,&rows,true),original_wire(41,&rows,true));
    }
    let mut rows=branches(7,&[5,5],false);
    rows[1].read_page_ids=vec![7,8];
    rows[3].read_page_ids.clear();rows[4].read_page_ids.clear();
    rows[5].read_page_ids=vec![u64::MAX;MAX_ALLOCATION_READ_PAGE_SET_IDS+1];
    rows[6].read_page_ids=rows[5].read_page_ids.clone();
    let new=allocation_group_wire(41,&rows,true);
    assert_eq!(new["read_page_sets"],json!([[5,5]]));
    for index in [0,2] {assert_eq!(new["branches"][index]["read_page_set"],json!(0));}
    for index in [1,3,4,5,6] {
        assert!(new["branches"][index].get("read_page_set").is_none());
        assert_eq!(new["branches"][index]["read_page_ids"],json!(rows[index].read_page_ids));
    }
    assert_eq!(decode_request(request(new.clone())).unwrap(),
        decode_request(request(original_wire(41,&rows,true))).unwrap());
}

#[test]
fn sequence_allocation_wire_both_request_routes_keep_reuse_aligned_and_snapshot_identity() {
    let rows=branches(3,&[8,5,8],false);
    for aligned in [false,true] {for reuse in [Value::Null,
        json!({"operation":31,"branches":[{"branch":3,"indices":[2,0,2]}]})] {
        let mut old=original_wire(41,&rows,aligned);old["reuse"]=reuse.clone();
        let mut new=allocation_group_wire(41,&rows,aligned);new["reuse"]=reuse;
        assert_eq!(decode_request(request(new)).unwrap(),decode_request(request(old)).unwrap());
    }}
    // Checkpoint/independent-resource submission originally omits reuse.
    let new=allocation_group_wire(41,&rows,true);
    assert!(new.get("reuse").is_none());
    assert_eq!(decode_request(request(new)).unwrap(),
        decode_request(request(original_wire(41,&rows,true))).unwrap());
}

#[test]
fn sequence_allocation_wire_empty_reads_and_empty_group_keep_protocol_results() {
    for width in [1,27] {
        let rows=branches(width,&[],false);
        let new=allocation_group_wire(41,&rows,true);
        assert!(new.get("read_page_sets").is_none());
        assert_eq!(new,original_wire(41,&rows,true));
        assert_eq!(decode(&new).unwrap(),decode(&original_wire(41,&rows,true)).unwrap());
    }
    assert!(decode(&allocation_group_wire(41,&[],true)).is_err());
    assert!(decode(&original_wire(41,&[],true)).is_err());
}

#[test]
fn sequence_allocation_wire_set_bound_retains_legacy_large_inline_and_mixed_inputs() {
    let short=vec![u64::MAX;MAX_ALLOCATION_READ_PAGE_SET_IDS];
    let mut rows=branches(3,&short,false);
    rows[1].read_page_ids.push(7);
    let new=allocation_group_wire(41,&rows,true);
    assert_eq!(new["read_page_sets"].as_array().unwrap().len(),1);
    assert!(new["branches"][0].get("read_page_ids").is_none());
    assert!(new["branches"][1].get("read_page_set").is_none());
    assert_eq!(new["branches"][1]["read_page_ids"].as_array().unwrap().len(),MAX_ALLOCATION_READ_PAGE_SET_IDS+1);
    assert_eq!(decode(&new).unwrap(),decode(&original_wire(41,&rows,true)).unwrap());
}

#[test]
fn sequence_allocation_wire_does_not_change_aggregate_read_bound() {
    for width in [16,17] {
        let rows=branches(width,&vec![1;MAX_ALLOCATION_READ_PAGE_SET_IDS],false);
        let old=decode(&original_wire(41,&rows,true));
        let new=decode(&allocation_group_wire(41,&rows,true));
        assert_eq!(old.is_ok(),width==16);assert_eq!(new.is_ok(),old.is_ok());
        if let (Ok(old),Ok(new))=(old,new) {assert_eq!(new,old);}
    }
}

// This is the real final production projection + serde encoder and the real
// daemon AllocationGroupItem decoder/resolver. It performs no MM allocation,
// read acquisition, capacity wait, data copy, publication or physical fence.
// A separate artifact driver alternates saved before/candidate libtest binaries.
#[test]
#[ignore="explicit sequence allocation wire CPU/wall experiment"]
fn sequence_allocation_wire_local_cost() {
    use std::{sync::{Arc,Barrier},time::Instant};
    let setting=|name:&str,default:usize|std::env::var(name).ok().map(|value|value.parse::<usize>().unwrap()).unwrap_or(default);
    let width=setting("OMNI_WIRE_FIELDS",27);let pages=setting("OMNI_WIRE_PAGES",960);
    let concurrency=setting("OMNI_WIRE_CONCURRENCY",1);let repeats=setting("OMNI_WIRE_REPEATS",16);
    let mixed=setting("OMNI_WIRE_MIXED",0)!=0;let unique=setting("OMNI_WIRE_UNIQUE",0)!=0;
    assert!(concurrency>0 && repeats>0);
    let ids=(0..pages as u64).map(|i|i.wrapping_mul(6364136223846793005).wrapping_add(1)).collect::<Vec<_>>();
    let mut rows=branches(width,&ids,mixed);
    if unique {for (index,row) in rows.iter_mut().enumerate() {
        for id in &mut row.read_page_ids {*id=id.wrapping_add(index as u64);}
    }}
    assert_eq!(decode(&allocation_group_wire(41,&rows,true)).unwrap(),decode(&original_wire(41,&rows,true)).unwrap());
    let gate=Arc::new(Barrier::new(concurrency));
    let workers=(0..concurrency).map(|worker| {
        let rows=rows.clone();let gate=gate.clone();
        std::thread::spawn(move || {
            let mut wall=[0.;5];let mut cpu=[0.;5];let mut bytes=0;
            let stamp=|| (Instant::now(),crate::service::observability::thread_cpu_ns());
            let elapsed=|(at,used):(Instant,u64)| (at.elapsed().as_secs_f64()*1000.,
                (crate::service::observability::thread_cpu_ns()-used) as f64/1e6);
            gate.wait();let full=stamp();
            for _ in 0..repeats {
                let stage=stamp();let wire=allocation_group_wire(41,&rows,true);
                let (w,c)=elapsed(stage);wall[0]+=w;cpu[0]+=c;
                let stage=stamp();let encoded=serde_json::to_vec(&wire).unwrap();bytes=encoded.len();
                let (w,c)=elapsed(stage);wall[1]+=w;cpu[1]+=c;
                let stage=stamp();let resolved=serde_json::from_slice::<AllocationGroupItem>(&encoded).unwrap().resolve_page_sets().unwrap();
                let (w,c)=elapsed(stage);wall[2]+=w;cpu[2]+=c;
                let stage=stamp();drop(std::hint::black_box((wire,encoded,resolved)));
                let (w,c)=elapsed(stage);wall[3]+=w;cpu[3]+=c;
            }
            let (w,c)=elapsed(full);wall[4]=w;cpu[4]=c;
            for value in &mut wall {*value/=repeats as f64;}for value in &mut cpu {*value/=repeats as f64;}
            json!({"worker":worker,"fields":width,"pages":pages,"mixed":mixed,"unique":unique,"concurrency":concurrency,
                "repeats":repeats,"wire_bytes":bytes,"wall_ms":wall,"cpu_ms":cpu,
                "stages":["construct","encode","decode_resolve","drop","full"]})
        })
    }).collect::<Vec<_>>();
    let rows=workers.into_iter().map(|worker|worker.join().unwrap()).collect::<Vec<_>>();
    // Logging runs only after all timed workers have stopped.
    for row in rows {eprintln!("sequence_wire_cost {}",row);}
}
