//! Full-schema metadata fixtures, not allocator or physical-IO benchmarks.
//! Export calls use the production SDK client, owner check and operation issuer;
//! prepared receipts below are synthetic. Real MM handoff CI remains required.
use super::*;
use crate::global_param::allocation_plan::PageSlotAssignment;
use std::{io::{Read, Write}, os::unix::net::UnixListener, time::Instant};

struct Fixture {
    lease:Arc<KvLease>,
    owner_thread:Option<std::thread::JoinHandle<()>>,
    _directory:tempfile::TempDir,
}
impl Fixture {
    fn new(width:usize,reads:usize,private:usize,independent:bool)->Self {
        let directory=tempfile::tempdir().unwrap();let socket=directory.path().join("mm");
        let listener=UnixListener::bind(crate::service::protocol::owner_socket(&socket)).unwrap();
        let owner_thread=std::thread::spawn(move || {
            let (mut stream,_)=listener.accept().unwrap();
            writeln!(stream,"{}",json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},
                "endpoint":"metadata-fixture","wire_revision":crate::protocol::SERVICE_WIRE_REVISION}})).unwrap();
            assert_eq!(stream.read(&mut [0]).unwrap(),0);
        });
        let client=Arc::new(RpcClient::connect(&socket,super::super::RpcLimits::default()).unwrap());
        let components=(0..width).map(|index|NativeKvComponent {component:format!("field-{index}"),
            pool:format!("pool-{index}"),rank:RankComponent {rank:0,component:index as u32},resource:None,page_stripe:None}).collect::<Vec<_>>();
        let config:NativeKvConfig=serde_json::from_value(json!({"resource":"resource","component":"kv",
            "pool":null,"rank":null,"components":components,"independent_groups":independent,
            "resource_groups":if independent {(0..width).map(|index|json!({"group_id":format!("group-{index}"),
                "kind":if index==0 {"token_pages"}else{"state_slots"},"components":[index]})).collect::<Vec<_>>()}else{vec![]}})).unwrap();
        let assignment=|index:usize| {
            let offset=if independent {(index*65536) as u32}else{0};
            json!({"read_slots":(0..reads).map(|slot|slot as u32+offset).collect::<Vec<_>>(),
                "cow_slot":null,"private_slots":(reads..reads+private).map(|slot|slot as u32+offset).collect::<Vec<_>>()})
        };
        let mut receipt=json!({"state":"prepared_group","branches":(0..width).map(|index|
            json!({"branch":index,"assignment":assignment(index)})).collect::<Vec<_>>()});
        if independent {receipt["resource_demands"]=json!((0..width).map(|index|json!({"group_id":format!("group-{index}"),
            "resident_slots":reads,"workspace_slots":private})).collect::<Vec<_>>());}
        let owner=client.owner().unwrap();
        let lease=Arc::new(KvLease {publication_request_owner:None,preparation_context:None,_admission:client.bind_admission_pools(components.iter().map(|c|(true,c.pool.clone()))),writer:super::super::publication::PublicationWriter::new().unwrap(),
            client,request:1,operation:7,receipt,config,components,closed:AtomicBool::new(false),closing:AtomicBool::new(false),
            close_guard:omni_native_runtime::io::StateMutex::new(()),owner,ids:None,operation_budget:262144});
        Self {lease,owner_thread:Some(owner_thread),_directory:directory}
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {self.lease.client.close();self.owner_thread.take().unwrap().join().unwrap();}
}

#[test]
fn borrowed_authority_has_exact_owned_wire_and_fresh_ranges() {
    for independent in [false,true] {for width in [1,2,27] {
        let f=Fixture::new(width,17,5,independent);let lease=&f.lease;
        let view=lease.export_forward_view().unwrap();
        assert!(std::ptr::eq(view.receipt,&lease.receipt));
        let owned=KvAuthority {config:view.config.clone(),components:view.components.to_vec(),owner:view.owner,
            request:view.request,operation:view.operation,receipt:view.receipt.clone(),
            first_operation:view.first_operation,operation_count:view.operation_count,preparation_context:view.preparation_context.clone()};
        let expected=serde_json::to_vec(&owned).unwrap();
        assert_eq!(serde_json::to_vec(&view).unwrap(),expected);
        let decoded:KvAuthority=serde_json::from_slice(&expected).unwrap();
        assert_eq!(serde_json::to_vec(&decoded).unwrap(),expected);
        let next=lease.export_forward().unwrap();
        assert_eq!(view.first_operation+view.operation_count,next.first_operation);
        let delegated=KvLease::import_forward(lease.client.clone(),decoded,0).unwrap();
        assert!(delegated.export_forward_view().err().unwrap().to_string().contains("redelegated"));
        assert!(!omni_native_runtime::task::block_on(delegated.close_async()).unwrap());
        lease.closing.store(true,Ordering::Release);
        assert!(lease.export_forward_view().is_err());assert!(lease.export_forward().is_err());
        lease.closing.store(false,Ordering::Release);
        lease.closed.store(true,Ordering::Release);assert!(lease.export_forward_view().is_err());
    }}
}

#[test]
fn concurrent_borrowed_exports_reserve_independent_dynamic_ranges() {
    let f=Fixture::new(2,3,1,false);
    let mut ranges=std::thread::scope(|threads|(0..8).map(|_| {
        let lease=&f.lease;threads.spawn(move ||(0..8).map(|_| {
            let view=lease.export_forward_view().unwrap();
            let _:KvAuthority=serde_json::from_str(&serde_json::to_string(&view).unwrap()).unwrap();
            (view.first_operation,view.operation_count)
        }).collect::<Vec<_>>())
    }).collect::<Vec<_>>().into_iter().flat_map(|thread|thread.join().unwrap()).collect::<Vec<_>>());
    ranges.sort_unstable();
    assert!(ranges.windows(2).all(|pair|pair[0].0+pair[0].1==pair[1].0));
    f.lease.client.close();assert!(f.lease.export_forward_view().is_err());
}

// Frozen prior full adapter, including its original partial-row writes.
fn original_roles(row:&mut Value,config:&NativeKvConfig,receipt:&Value,component:usize,positions:&[usize])->Result<()> {
    let branch=receipt["branches"].as_array().and_then(|branches|branches.iter()
        .find(|branch|branch["branch"].as_u64()==Some(component as u64)))
        .ok_or_else(||DataFlowError::Invalid("resource access allocation branch absent".into()))?;
    let assignment=PageSlotAssignment::from_assignment(&branch["assignment"])?;
    let count=assignment.read_slots.len()+usize::from(assignment.cow_slot.is_some())+assignment.private_slots.len();
    if positions.iter().any(|position|*position>=count) {return Err(DataFlowError::Invalid("resource access exceeds original slot assignment".into()));}
    row["slot_access"]=json!(positions.iter().map(|position|if *position<assignment.read_slots.len() {"read"}else{"write"}).collect::<Vec<_>>());
    if let Some(group)=config.resource_groups.iter().find(|group|group.components.contains(&(component as u64))) {
        row["resource_group"]=json!({"group_id":group.group_id,"kind":group.kind});
        if let Some(values)=receipt.get("resource_demands") {
            let demands:Vec<ResourceDemand>=serde_json::from_value(values.clone())?;
            let demand=demands.iter().find(|demand|demand.group_id==group.group_id)
                .ok_or_else(||DataFlowError::Invalid("resource role descriptor missing".into()))?;
            if demand.resident_slots.checked_add(demand.workspace_slots)!=Some(count) || positions.iter().any(|position|*position>=count) {
                return Err(DataFlowError::Invalid("resource roles differ from original slot assignment".into()));
            }
            row["slot_roles"]=json!(positions.iter().map(|position|if *position<demand.resident_slots {"resident"}else{"workspace"}).collect::<Vec<_>>());
        }
    }
    Ok(())
}

fn original_bindings(lease:&KvLease,pools:&[String])->Result<Vec<Value>> {
    lease.check()?;
    if pools.is_empty() {return Err(DataFlowError::Invalid("local KV pool selection is empty".into()));}
    let assignments=lease.assignments()?;let mut rows=Vec::with_capacity(pools.len());let mut selected=std::collections::BTreeSet::new();
    for pool in pools {
        let branch=lease.components.iter().position(|component|&component.pool==pool)
            .ok_or_else(||DataFlowError::Invalid("local KV pool absent from authority".into()))?;
        if !selected.insert(branch) {return Err(DataFlowError::Invalid("duplicate local KV component selection".into()));}
        let assignment=PageSlotAssignment::from_assignment(assignments[branch])?;
        let slots=assignment.position_slots();let positions=(0..slots.len()).collect::<Vec<_>>();
        let mut row=json!({"component_index":branch,"pool":pool,"registered_component":lease.components[branch].component,
            "rank":lease.components[branch].rank.rank,"canonical_positions":positions,"position_space":"logical","slots":slots});
        original_roles(&mut row,&lease.config,&lease.receipt,branch,&positions)?;rows.push(row);
    }
    Ok(rows)
}

#[test]
fn parsed_roles_preserve_first_match_errors_and_partial_rows() {
    let mut f=Fixture::new(2,1,2,true);
    let base=f.lease.receipt.clone();let mut cases=vec![base.clone()];
    for field in ["read_slots","cow_slot","private_slots"] {
        let mut bad=base.clone();bad["branches"][0]["assignment"][field]=json!(["bad"]);cases.push(bad);
    }
    for demands in [json!(null),json!([]),json!([{"group_id":"group-0","resident_slots":1,"workspace_slots":1}]),
        json!([{"group_id":"group-0","resident_slots":usize::MAX,"workspace_slots":1}])] {
        let mut bad=base.clone();bad["resource_demands"]=demands;cases.push(bad);
    }
    let mut missing=base.clone();missing["branches"]=json!([]);cases.push(missing);
    let mut duplicate=base.clone();let mut second=duplicate["branches"][0].clone();
    second["assignment"]["private_slots"]=json!(["bad-first"]);
    duplicate["branches"].as_array_mut().unwrap().insert(0,second);cases.push(duplicate.clone());
    duplicate["branches"].as_array_mut().unwrap().reverse();cases.push(duplicate);
    let mut reversed=base.clone();reversed["branches"].as_array_mut().unwrap().reverse();cases.push(reversed);
    for demands in [
        json!([{"group_id":"group-0","resident_slots":1,"workspace_slots":2},{"bad":"late malformed descriptor"}]),
        json!([{"group_id":"group-0","resident_slots":1,"workspace_slots":2},{"group_id":"group-0","resident_slots":0,"workspace_slots":3}]),
        json!([{"group_id":"group-0","resident_slots":0,"workspace_slots":1},{"group_id":"group-0","resident_slots":1,"workspace_slots":2}])] {
        let mut receipt=base.clone();receipt["resource_demands"]=demands;cases.push(receipt);
    }
    for receipt in cases {
        for positions in [vec![],vec![2,0,1,0],vec![3]] {
            let mut old=json!({"initial":true,"opaque_extension":serde_json::from_str::<Value>(
                r#"{"integer":340282366920938463463374607431768211455,"float":-0.0,"text":"你🙂\n"}"#).unwrap()});let mut new=old.clone();
            let a=original_roles(&mut old,&f.lease.config,&receipt,0,&positions).map_err(|e|e.to_string());
            let b=attach_resource_roles(&mut new,&f.lease.config,&receipt,0,&positions).map_err(|e|e.to_string());
            assert_eq!(a,b);assert_eq!(old,new);
            assert_eq!(serde_json::to_string(&old).unwrap(),serde_json::to_string(&new).unwrap());
        }
        Arc::get_mut(&mut f.lease).unwrap().receipt=receipt;
        for pools in [vec![],vec!["pool-1".into(),"pool-0".into()],vec!["pool-0".into(),"pool-0".into()],vec!["missing".into()]] {
            assert_eq!(original_bindings(&f.lease,&pools).map_err(|e|e.to_string()),
                f.lease.local_component_bindings(&pools).map_err(|e|e.to_string()));
        }
    }
    f.lease.closing.store(true,Ordering::Release);
    assert_eq!(original_bindings(&f.lease,&["pool-0".into()]).map_err(|e|e.to_string()),
        f.lease.local_component_bindings(&["pool-0".into()]).map_err(|e|e.to_string()));
}

#[test]
#[ignore="production SDK export/role CPU AB with synthetic full-schema receipts; no MM allocation or E2E claim"]
fn forward_metadata_local_cost() {
    use std::hint::black_box;
    let get=|key,default|std::env::var(key).map_or(default,|value|value.parse::<usize>().unwrap());
    let width=get("KV_METADATA_WIDTH",27);let reads=get("KV_METADATA_READS",960);let private=get("KV_METADATA_PRIVATE",68);
    let concurrency=get("KV_METADATA_CONCURRENCY",1);let rounds=get("KV_METADATA_ROUNDS",6);let repeats=get("KV_METADATA_REPEATS",4);
    assert!([1,128].contains(&concurrency));assert!((1..=256).contains(&width));assert!(rounds>0 && repeats>0 && reads+private<=65536);
    let independent=std::env::var("KV_METADATA_INDEPENDENT").as_deref()==Ok("1");
    let f=Fixture::new(width,reads,private,independent);
    let pools=f.lease.components.iter().map(|c|c.pool.clone()).collect::<Vec<_>>();
    assert_eq!(original_bindings(&f.lease,&pools).unwrap(),f.lease.local_component_bindings(&pools).unwrap());
    let pools=Arc::new(pools);
    // Start the existing eight-worker continuation runtime before timing. No
    // barrier may block its workers while the remaining requests are queued.
    omni_native_runtime::task::block_on(omni_native_runtime::task::submit_cpu(||()).unwrap()).unwrap();
    // Match independent requests: share the original SDK client, not a single
    // request counter or an artificially shared hot receipt. Setup is untimed.
    let leases=(0..concurrency).map(|worker| {
        let original=&f.lease;
        Arc::new(KvLease {publication_request_owner:None,preparation_context:original.preparation_context.clone(),_admission:original._admission.clone(),writer:super::super::publication::PublicationWriter::new().unwrap(),
            client:original.client.clone(),request:worker as u64+1,operation:original.operation,
            receipt:original.receipt.clone(),config:original.config.clone(),components:original.components.clone(),
            closed:AtomicBool::new(false),closing:AtomicBool::new(false),close_guard:omni_native_runtime::io::StateMutex::new(()),
            owner:original.owner,ids:None,operation_budget:original.operation_budget})
    }).collect::<Vec<_>>();
    for phase in ["export","roles"] {for round in 0..rounds {for candidate in if round%2==0 {[false,true]}else{[true,false]} {
        // Capture all input owners outside the cohort window. Each native task
        // then measures its own execution, separately from original queue time.
        let work=leases.iter().map(|lease| {
            let lease=lease.clone();let pools=pools.clone();
            move || {
                let began=Instant::now();let cpu=crate::service::observability::thread_cpu_ns();
                for _ in 0..repeats {
                    if phase=="export" {
                        let json=if candidate {serde_json::to_string(&lease.export_forward_view().unwrap()).unwrap()}
                            else {serde_json::to_string(&lease.export_forward().unwrap()).unwrap()};black_box(json);
                    }else {
                        let rows=if candidate {lease.local_component_bindings(&pools).unwrap()}else{original_bindings(&lease,&pools).unwrap()};black_box(rows);
                    }
                }
                (began.elapsed().as_secs_f64()*1000./repeats as f64,
                    (crate::service::observability::thread_cpu_ns()-cpu) as f64/1e6/repeats as f64,
                    std::thread::current().id())
            }
        }).collect::<Vec<_>>();
        let cohort=Instant::now();
        let pending=work.into_iter().map(omni_native_runtime::task::submit_cpu).collect::<std::result::Result<Vec<_>,_>>().unwrap();
        let outcomes=omni_native_runtime::task::block_on(omni_native_runtime::task::collect_bounded(
            pending,std::num::NonZeroUsize::new(concurrency).unwrap()));
        let cohort_wall_ms=cohort.elapsed().as_secs_f64()*1000.;
        let samples=outcomes.into_iter().map(Option::unwrap).collect::<Vec<_>>();
        let workers=samples.iter().map(|sample|sample.2).collect::<std::collections::HashSet<_>>();
        // task.rs currently fixes NATIVE_FUTURE_WORKERS=8. Also report the
        // actual thread IDs seen; C1 need not visit every configured worker.
        eprintln!("KV_METADATA phase={phase} round={round} candidate={candidate} width={width} reads={reads} private={private} independent={independent} concurrency={concurrency} repeats={repeats} executor=native_submit_cpu configured_workers=8 observed_workers={} cohort_wall_ms={cohort_wall_ms:.6} fixture=synthetic_receipt_real_sdk_owner_and_issuer wall_ms={:.6} cpu_ms={:.6} samples={samples:?}",workers.len(),
            samples.iter().map(|s|s.0).sum::<f64>()/concurrency as f64,samples.iter().map(|s|s.1).sum::<f64>()/concurrency as f64);
    }}}
}

// Frozen r25 role logic: do not share the candidate resident helper.
fn r25_roles_from_assignment(row:&mut Value,config:&NativeKvConfig,receipt:&Value,
    component:usize,positions:&[usize],assignment:&crate::global_param::allocation_plan::PageSlotAssignment)->Result<()> {
    let count=assignment.read_slots.len()+usize::from(assignment.cow_slot.is_some())+assignment.private_slots.len();
    if positions.iter().any(|position|*position>=count) {
        return Err(DataFlowError::Invalid("resource access exceeds original slot assignment".into()));
    }
    row["slot_access"]=json!(positions.iter().map(|position|
        if *position<assignment.read_slots.len() {"read"} else {"write"}).collect::<Vec<_>>());
    if let Some(group)=config.resource_groups.iter().find(|group|group.components.contains(&(component as u64))) {
        row["resource_group"]=json!({"group_id":group.group_id,"kind":group.kind});
        if let Some(values)=receipt.get("resource_demands") {
            let demands:Vec<ResourceDemand>=serde_json::from_value(values.clone())?;
            let demand=demands.iter().find(|demand|demand.group_id==group.group_id)
                .ok_or_else(||DataFlowError::Invalid("resource role descriptor missing".into()))?;
            // The immutable receipt and this branch's complete slot assignment
            // were validated above. Roles describe those same positions.
            if demand.resident_slots.checked_add(demand.workspace_slots)!=Some(count) || positions.iter().any(|position|*position>=count) {
                return Err(DataFlowError::Invalid("resource roles differ from original slot assignment".into()));
            }
            row["slot_roles"]=json!(positions.iter().map(|position|
                if *position<demand.resident_slots {"resident"} else {"workspace"}).collect::<Vec<_>>());
        }
    }
    Ok(())
}
// Frozen r25 production method; only the receiver spelling changes.
fn r25_bindings(lease:&KvLease,pools:&[String])->Result<Vec<Value>> {
        lease.check()?;
        if pools.is_empty() {return Err(DataFlowError::Invalid("local KV pool selection is empty".into()));}
        let assignments=lease.assignments()?;
        let mut rows=Vec::with_capacity(pools.len());
        let mut selected=std::collections::BTreeSet::new();
        for pool in pools {
            let branch=lease.components.iter().position(|component|&component.pool==pool)
                .ok_or_else(||DataFlowError::Invalid("local KV pool absent from authority".into()))?;
            if !selected.insert(branch) {return Err(DataFlowError::Invalid("duplicate local KV component selection".into()));}
            let assignment=crate::global_param::allocation_plan::PageSlotAssignment::from_assignment(assignments[branch])?;
            let slots=assignment.position_slots();
            let positions=(0..slots.len()).collect::<Vec<_>>();
            let mut row=json!({"component_index":branch,"pool":pool,"registered_component":lease.components[branch].component,
                "rank":lease.components[branch].rank.rank,"canonical_positions":positions,
                "position_space":"logical","slots":slots});
            r25_roles_from_assignment(&mut row,&lease.config,&lease.receipt,branch,&positions,&assignment)?;
            rows.push(row);
        }
        Ok(rows)
    }

#[test]
fn typed_binding_projection_matches_r25_value_wire_errors_and_first_matches() {
    for independent in [false,true] {for width in [1,2,27] {
        let mut fixture=Fixture::new(width,3,2,independent);
        let original=fixture.lease.receipt.clone();let config=fixture.lease.config.clone();
        let pools=fixture.lease.components.iter().map(|component|component.pool.clone()).collect::<Vec<_>>();
        let mut cases=vec![original.clone()];
        for field in ["read_slots","cow_slot","private_slots"] {
            let mut bad=original.clone();bad["branches"][0]["assignment"][field]=json!(["bad"]);cases.push(bad);
        }
        for slot in [json!(-1),json!(4294967296u64),json!(true),json!(1.5),json!("1")] {
            for field in ["read_slots","cow_slot","private_slots"] {
                let mut bad=original.clone();bad["branches"][0]["assignment"][field]=if field=="cow_slot" {slot.clone()}else{json!([slot])};cases.push(bad);
            }
        }
        let mut duplicate=original.clone();duplicate["branches"][0]["assignment"]["private_slots"]=json!([0,0]);cases.push(duplicate);
        let mut cow=original.clone();cow["branches"][0]["assignment"]["cow_slot"]=json!(9);cases.push(cow);
        let mut reversed=original.clone();reversed["branches"].as_array_mut().unwrap().reverse();cases.push(reversed);
        let mut missing=original.clone();missing["branches"].as_array_mut().unwrap().pop();cases.push(missing);
        let mut first=original.clone();let mut branch=first["branches"][0].clone();branch["assignment"]["cow_slot"]=json!("bad-first");
        first["branches"].as_array_mut().unwrap().insert(0,branch);cases.push(first.clone());
        first["branches"].as_array_mut().unwrap().reverse();cases.push(first);
        for demands in [json!(null),json!([]),json!([{"group_id":"group-0","resident_slots":usize::MAX,"workspace_slots":1}]),
            json!([{"group_id":"group-0","resident_slots":3,"workspace_slots":2},{"bad":"later-unselected"}]),
            json!([{"group_id":"group-0","resident_slots":3,"workspace_slots":2},{"group_id":"group-0","resident_slots":0,"workspace_slots":5}])] {
            let mut receipt=original.clone();receipt["resource_demands"]=demands;cases.push(receipt);
        }
        for receipt in cases {
            let lease=Arc::get_mut(&mut fixture.lease).unwrap();lease.receipt=receipt;lease.config=config.clone();
            for selection in [pools.clone(),pools.iter().rev().cloned().collect(),vec![],vec![pools[0].clone();2],vec!["missing".into()]] {
                let old=r25_bindings(lease,&selection).map_err(|e|e.to_string());
                let public=lease.local_component_bindings(&selection).map_err(|e|e.to_string());
                let typed=lease.local_component_bindings_typed(&selection).map_err(|e|e.to_string());
                assert_eq!(old,public);
                match (old,typed) {
                    (Ok(old),Ok(typed))=>{
                        assert_eq!(serde_json::to_value(&typed).unwrap(),json!(old));
                        assert_eq!(serde_json::to_string(&typed).unwrap(),serde_json::to_string(&old).unwrap());
                    },
                    (Err(old),Err(typed))=>assert_eq!(old,typed),
                    _=>panic!("typed projection changed success/error boundary"),
                }
            }
        }
        // Overlapping resource declarations preserve the first matching group.
        let lease=Arc::get_mut(&mut fixture.lease).unwrap();lease.receipt=original;lease.config=config;
        if independent {
            let mut group=lease.config.resource_groups[0].clone();group.group_id="missing-first".into();
            lease.config.resource_groups.insert(0,group);
            assert_eq!(r25_bindings(lease,&pools).map_err(|e|e.to_string()),lease.local_component_bindings(&pools).map_err(|e|e.to_string()));
        }
        lease.closing.store(true,Ordering::Release);
        assert!(lease.local_component_bindings_typed(&pools).is_err());
    }}
}
