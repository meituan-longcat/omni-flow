use super::*;

fn rows(width: usize, pages: usize) -> Vec<Value> {
    (0..width).map(|component| json!({
        "component_index":component,"pool":format!("pool-{component}"),"rank":0,
        "slots":(0..pages).collect::<Vec<_>>(),"canonical_positions":(0..pages).collect::<Vec<_>>(),
        "position_space":"logical","registered_component":format!("field-{component}"),
        "slot_access":(0..pages).map(|position|if position<960 {"read"} else {"write"}).collect::<Vec<_>>(),
        "slot_roles":(0..pages).map(|_|"resident").collect::<Vec<_>>(),
        "resource_group":{"group_id":"tokens","kind":"token_pages"}
    })).collect()
}

#[test]
fn component_wire_preserves_original_bytes_and_original_placement_validation() {
    let mut components=rows(2,1028);
    components[0]["opaque_extension"]=serde_json::from_str(
        r#"{"integer":340282366920938463463374607431768211455,"float":-0.0,"text":"你🙂\n"}"#).unwrap();
    let old=serde_json::to_string(&json!({"components":components})).unwrap();
    let current=component_slots_wire(components.clone()).unwrap();
    assert_eq!(old,current);
    let pools=vec!["pool-0".into(),"pool-1".into()];
    let receipt=PlacementReceipt::parse_owned(&current,&pools,0).unwrap();
    assert_eq!(receipt.components.len(),2);
    assert_eq!(receipt.components[0].slots.len(),1028);
    assert!(PlacementReceipt::parse_owned(&current,&pools,1).is_err());
    assert!(PlacementReceipt::parse_owned(&current,&pools[..1],0).is_err());
    components[1]["pool"]=json!("pool-0");
    assert!(PlacementReceipt::parse_owned(&component_slots_wire(components).unwrap(),&pools,0).is_err());
}

#[test]
#[ignore="exact component wire CPU A/B; run without end-to-end traffic or builds"]
fn component_wire_local_cost() {
    use std::{hint::black_box,time::Instant};
    let concurrency=std::env::var("COMPONENT_WIRE_BENCH_CONCURRENCY")
        .map(|value|value.parse::<usize>().unwrap()).unwrap_or(1);
    assert!([1,128].contains(&concurrency));
    omni_native_runtime::task::block_on(omni_native_runtime::task::submit_cpu(||()).unwrap()).unwrap();
    for width in [1,27] {
        let fixture=rows(width,1028);
        for pair in 0..6 {for direct in if pair%2==0 {[false,true]} else {[true,false]} {
            let inputs=(0..concurrency).map(|_|fixture.clone()).collect::<Vec<_>>();
            let start=Instant::now();
            let jobs=inputs.into_iter().map(|rows|omni_native_runtime::task::submit_cpu(move|| {
                let start=Instant::now();
                let wire=if direct {component_slots_wire(rows)} else {serde_json::to_string(&json!({"components":rows}))}.unwrap();
                drop(black_box(wire));
                start.elapsed().as_nanos() as u64
            }).unwrap()).collect::<Vec<_>>();
            let rows=jobs.into_iter().map(|job|omni_native_runtime::task::block_on(job).unwrap()).collect::<Vec<_>>();
            eprintln!("component_wire_ab width={width} pages=1028 c={concurrency} pair={pair} direct={direct} calls={concurrency} worker_wall_ns={} total_wall_ns={}",
                rows.iter().sum::<u64>(),start.elapsed().as_nanos());
        }}
    }
}

// State fixture exercises the actual shared cache/check predicates; it is not a
// producer, allocation, grant, cancellation or physical-IO simulation.
fn cache_state()->WorkerState {
    WorkerState {
        request_mount: None,
        publication_cancelled: false,
        completion_templates: None,
        component_slots: None,
        publication_receipts: Vec::new(),
        output_copies: Vec::new(),
        output_copy_failed: None,
        output_copy_pending: false,
        output_copy_uncertain: false,
        state_group: None,
        frozen_sources: Vec::new(),
        frozen_children: Vec::new(),
        span: None,
        canonical_slots: vec![],
        page_size: None,
        cursor: None,
        activation_start: None,
        activation: None,
        checkpoint_end: None,
        checkpoint_failed: false,
        checkpoint_pending: false,
        checkpoint_ready: false,
        attempted: false,
        ready: false,
        closed: false,
        recorded: false,
        recording: false,
        recorded_grants: 0,
        stream: None,
        lease: None,
        producer: None,
        grants: vec![],
        rank:0,
        slots: vec![],
    }
}

#[test]
fn prepared_component_cache_is_lazy_exact_and_independent_of_active_span() {
    let components=rows(2,1028);
    let expected=component_slots_wire(components.clone()).unwrap();
    let mut state=cache_state();
    state.component_slots=Some(ComponentSlots::Rows(components));
    assert!(matches!(state.component_slots,Some(ComponentSlots::Rows(_))));
    assert_eq!(state.component_slots.as_mut().unwrap().wire().unwrap(),expected);
    assert!(matches!(state.component_slots,Some(ComponentSlots::Wire(_))));
    // Active writer-span views are separate from complete allocation geometry.
    state.slots=vec![999];state.canonical_slots=vec![123];
    state.span=Some((64,128));state.page_size=Some(64);state.cursor=Some(96);
    assert_eq!(state.component_slots.as_mut().unwrap().wire().unwrap(),expected);
    let receipt=PlacementReceipt::parse_owned(&expected,&["pool-0".into(),"pool-1".into()],0).unwrap();
    assert_eq!(receipt.components[0].slots.len(),1028);
    assert!(PlacementReceipt::parse_owned(&expected,&["pool-0".into()],0).is_err());
    assert!(PlacementReceipt::parse_owned(&expected,&["pool-0".into(),"pool-1".into()],1).is_err());
}

#[test]
fn component_cache_does_not_cache_original_sdk_lease_or_client_validity() {
    use std::{io::{Read,Write},os::unix::net::UnixListener};
    // Same minimal SDK owner handshake as data-flow metadata tests. Receipts
    // are explicitly synthetic; this does not replace real MM handoff CI.
    let directory=std::env::temp_dir().join(format!("component-cache-{}",std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let socket=directory.join("owner");
    let endpoint=omni_flow_data_flow_v2::service::protocol::owner_socket(&socket);
    let listener=UnixListener::bind(&endpoint).unwrap();
    let owner_thread=std::thread::spawn(move|| {
        let (mut stream,_)=listener.accept().unwrap();
        writeln!(stream,"{}",json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},
            "endpoint":"component-cache-synthetic-fixture",
            "wire_revision":omni_flow_data_flow_v2::protocol::SERVICE_WIRE_REVISION}})).unwrap();
        assert_eq!(stream.read(&mut [0]).unwrap(),0);
    });
    let client=Arc::new(RpcClient::connect(&socket,omni_flow_data_flow_v2::sdk::RpcLimits::default()).unwrap());
    let components=json!([{"component":"field-0","pool":"pool-0","rank":{"rank":0,"component":0}}]);
    let authority=||serde_json::from_value(json!({
        "config":{"resource":"resource","component":"kv","pool":null,"rank":null,
            "components":components,"independent_groups":false,"resource_groups":[]},
        "components":components,"owner":client.owner().unwrap(),"request":1,"operation":7,
        "receipt":{"branches":[{"branch":0,"assignment":{"read_slots":[0],"cow_slot":null,"private_slots":[1]}}]},
        "first_operation":1024,"operation_count":1024
    })).unwrap();
    let first=KvLease::import_forward(client.clone(),authority(),0).unwrap();
    let second=KvLease::import_forward(client.clone(),authority(),0).unwrap();
    let mut state=cache_state();state.ready=true;
    state.lease=Some(HeldLease::Kv(first.clone()));
    state.component_slots=Some(ComponentSlots::Rows(rows(1,2)));
    check_kv_component_lease(&state).unwrap();
    let wire=state.component_slots.as_mut().unwrap().wire().unwrap();
    check_kv_component_lease(&state).unwrap();
    // Closing a delegated lease retires only that original local handle: no
    // fake MM receipt or physical resource release is supplied by this fixture.
    assert!(!omni_native_runtime::task::block_on(first.close_async()).unwrap());
    assert!(check_kv_component_lease(&state).unwrap_err().to_string().contains("closing or closed"));
    assert_eq!(state.component_slots.as_mut().unwrap().wire().unwrap(),wire);
    state.lease=Some(HeldLease::Kv(second));
    check_kv_component_lease(&state).unwrap();
    client.close();
    assert!(check_kv_component_lease(&state).is_err());
    owner_thread.join().unwrap();
    std::fs::remove_file(endpoint).unwrap();std::fs::remove_dir(directory).unwrap();
}

#[test]
#[ignore="isolated synthetic-receipt SDK prepare/consume metadata A/B; no grant/MMIO or WorkerGuard/E2E claim"]
fn prepared_component_cache_local_cost() {
    use std::{hint::black_box,io::{Read,Write},os::unix::net::UnixListener,time::Instant};
    use omni_flow_data_flow_v2::service::observability::thread_cpu_ns;
    struct Fixture {
        client:Arc<RpcClient>,owner:Option<std::thread::JoinHandle<()>>,
        directory:std::path::PathBuf,endpoint:std::path::PathBuf,
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            self.client.close();self.owner.take().unwrap().join().unwrap();
            std::fs::remove_file(&self.endpoint).unwrap();std::fs::remove_dir(&self.directory).unwrap();
        }
    }
    fn fixture()->Fixture {
        let directory=std::env::temp_dir().join(format!("component-cache-bench-{}",std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let socket=directory.join("owner");
        let endpoint=omni_flow_data_flow_v2::service::protocol::owner_socket(&socket);
        let listener=UnixListener::bind(&endpoint).unwrap();
        let owner=std::thread::spawn(move|| {
            let (mut stream,_)=listener.accept().unwrap();
            writeln!(stream,"{}",json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},
                "endpoint":"component-cache-benchmark-synthetic-receipts",
                "wire_revision":omni_flow_data_flow_v2::protocol::SERVICE_WIRE_REVISION}})).unwrap();
            assert_eq!(stream.read(&mut [0]).unwrap(),0);
        });
        Fixture {client:Arc::new(RpcClient::connect(&socket,omni_flow_data_flow_v2::sdk::RpcLimits::default()).unwrap()),
            owner:Some(owner),directory,endpoint}
    }
    fn leases(fixture:&Fixture,width:usize,reads:usize,private:usize,independent:bool)->Vec<Arc<KvLease>> {
        let components=(0..width).map(|index|json!({"component":format!("field-{index}"),
            "pool":format!("pool-{index}"),"rank":{"rank":0,"component":index}})).collect::<Vec<_>>();
        let groups=if independent {(0..width).map(|index|json!({"group_id":format!("group-{index}"),
            "kind":if index==0 {"token_pages"}else{"state_slots"},"components":[index]})).collect::<Vec<_>>()}else{vec![]};
        let mut receipt=json!({"branches":(0..width).map(|index| {
            let offset=if independent {index*65536}else{0};
            json!({"branch":index,"assignment":{"read_slots":(offset..offset+reads).collect::<Vec<_>>(),
                "cow_slot":null,"private_slots":(offset+reads..offset+reads+private).collect::<Vec<_>>()}})
        }).collect::<Vec<_>>()});
        if independent {receipt["resource_demands"]=json!((0..width).map(|index|json!({
            "group_id":format!("group-{index}"),"resident_slots":reads,"workspace_slots":private})).collect::<Vec<_>>());}
        (0..128).map(|request| {
            let authority=serde_json::from_value(json!({
                "config":{"resource":"resource","component":"kv","pool":null,"rank":null,
                    "components":components,"independent_groups":independent,"resource_groups":groups},
                "components":components,"owner":fixture.client.owner().unwrap(),"request":request+1,"operation":7,
                "receipt":receipt,"first_operation":1024,"operation_count":1024
            })).unwrap();
            KvLease::import_forward(fixture.client.clone(),authority,0).unwrap()
        }).collect()
    }
    // Exact metadata checks used by KV prepare_native, without inventing any
    // grant, attach, readiness, IO or cancellation event between the two phases.
    fn prepare_rows(lease:&KvLease,pools:&[String],state:&mut WorkerState,calls:&mut usize)->Vec<Value> {
        *calls+=1;
        let rows=lease.local_component_bindings(pools).unwrap();
        let rank=rows[0]["rank"].as_u64().unwrap() as u32;
        assert!(rows.iter().all(|row|row["rank"].as_u64()==Some(rank as u64)));
        let slots=if rows.iter().all(|row|row["slots"]==rows[0]["slots"]) {
            serde_json::from_value(rows[0]["slots"].clone()).unwrap()
        }else{Vec::new()};
        assert_eq!(state.rank,rank);state.slots=slots;rows
    }
    // Lower-bound live heap estimate, not RSS: Vec capacities and String
    // capacities are counted; object entries use len, excluding hash/tree spare
    // capacity, Number backing (feature-dependent), allocator headers/rounding,
    // SDK leases and thread stacks.
    fn value_heap(value:&Value)->(usize,usize) {
        match value {
            Value::String(text)=>(text.capacity(),0),
            Value::Array(values)=> {
                let mut bytes=values.capacity()*std::mem::size_of::<Value>();let mut capacity=values.capacity();
                for value in values {let (b,c)=value_heap(value);bytes+=b;capacity+=c;}
                (bytes,capacity)
            },
            Value::Object(values)=> {
                let mut bytes=values.len()*std::mem::size_of::<(String,Value)>();let mut capacity=0;
                for (key,value) in values {let (b,c)=value_heap(value);bytes+=key.capacity()+b;capacity+=c;}
                (bytes,capacity)
            },
            _=>(0,0),
        }
    }
    let fixture=fixture();
    omni_native_runtime::task::block_on(omni_native_runtime::task::submit_cpu(||()).unwrap()).unwrap();
    eprintln!("component_cache_ab fixture=synthetic_receipts_real_SDK_lease_and_owner executor=original_native_submit_cpu workers=8 scope=metadata_prepare_then_consume_only gap=no_await_no_fake_IO not=WorkerGuard_grants_MMIO_E2E");
    for (width,reads,private,independent) in [(27,960,68,false),(2,17,5,true),(1,0,1,false)] {
        let leases=leases(&fixture,width,reads,private,independent);
        let pools=Arc::new((0..width).map(|index|format!("pool-{index}")).collect::<Vec<_>>());
        let expected=Arc::new(component_slots_wire(leases[0].local_component_bindings(&pools).unwrap()).unwrap());
        // Explicitly retain 128 unconsumed Rows at once outside all timing.
        // This estimates cross-await retained geometry without fabricating an IO.
        let mut retained=Vec::with_capacity(128);let mut heap=0;let mut capacity=0;
        for lease in &leases {
            let rows=lease.local_component_bindings(&pools).unwrap();
            heap+=rows.capacity()*std::mem::size_of::<Value>();capacity+=rows.capacity();
            for value in &rows {let (b,c)=value_heap(value);heap+=b;capacity+=c;}
            retained.push(ComponentSlots::Rows(rows));
        }
        heap+=retained.capacity()*std::mem::size_of::<ComponentSlots>();
        eprintln!("component_cache_retention width={width} reads={reads} private={private} independent={independent} unconsumed_rows=128 heap_payload_lower_bound_bytes={heap} summed_Value_Vec_capacity={capacity} one_wire_bytes={} excludes=map_spare_capacity_Number_backing_allocator_overhead_SDK_threads RSS=not_measured",expected.len());
        drop(black_box(retained));
        for concurrency in [1,128] {
            // The no-consume case is reported only for the tiny layout. It
            // includes dropping retained Rows, rather than hiding their cost.
            for consume in if width==1 {vec![true,false]}else{vec![true]} {
                for pair in 0..6 {
                    for local in if pair%2==0 {[false,true]}else{[true,false]} {
                        let inputs=leases[..concurrency].iter().map(|lease| {
                            let lease=lease.clone();let pools=pools.clone();let expected=expected.clone();
                            let mut state=cache_state();state.lease=Some(HeldLease::Kv(lease.clone()));
                            move|| {
                                let began=Instant::now();let cpu=thread_cpu_ns();let mut calls=0;
                                let rows=prepare_rows(&lease,&pools,&mut state,&mut calls);
                                if local {state.component_slots=Some(ComponentSlots::Rows(rows));}else{drop(rows);}
                                let wire=if consume {
                                    Some(if local {
                                        check_kv_component_lease(&state).unwrap();
                                        state.component_slots.as_mut().unwrap().wire().unwrap()
                                    }else {
                                        calls+=1;
                                        let wire=component_slots_wire(lease.local_component_bindings(&pools).unwrap()).unwrap();
                                        // Old getter likewise retains one cached wire and returns a copy.
                                        state.component_slots=Some(ComponentSlots::Wire(wire.clone()));wire
                                    })
                                }else{None};
                                drop(state.component_slots.take());drop(std::mem::take(&mut state.slots));
                                let cpu=thread_cpu_ns()-cpu;let wall=began.elapsed().as_nanos();
                                // Equality checks outside execution clocks; all actual
                                // production metadata construction is inside them.
                                if let Some(wire)=wire {assert_eq!(wire,*expected);}
                                assert_eq!(calls,if consume && !local {2}else{1});
                                (wall,cpu,calls,std::thread::current().id())
                            }
                        }).collect::<Vec<_>>();
                        let began=Instant::now();
                        let pending=inputs.into_iter().map(|input|omni_native_runtime::task::submit_cpu(input).unwrap()).collect::<Vec<_>>();
                        let outcomes=omni_native_runtime::task::block_on(omni_native_runtime::task::collect_bounded(
                            pending,std::num::NonZeroUsize::new(concurrency).unwrap()));
                        let cohort=began.elapsed().as_nanos();
                        let samples=outcomes.into_iter().map(Option::unwrap).collect::<Vec<_>>();
                        let observed=samples.iter().map(|sample|sample.3).collect::<std::collections::HashSet<_>>().len();
                        eprintln!("component_cache_ab width={width} reads={reads} private={private} independent={independent} C={concurrency} pair={pair} local={local} consume={consume} wire_check={} bindings_calls={} constructed_component_rows={} worker_wall_ns_per_request={:.1} thread_cpu_ns_per_request={:.1} cohort_wall_ns={cohort} observed_workers={observed}",
                            if consume {"exact_match"}else{"not_consumed"},
                            samples.iter().map(|sample|sample.2).sum::<usize>(),
                            samples.iter().map(|sample|sample.2).sum::<usize>()*width,
                            samples.iter().map(|sample|sample.0).sum::<u128>() as f64/concurrency as f64,
                            samples.iter().map(|sample|sample.1).sum::<u64>() as f64/concurrency as f64);
                    }
                }
            }
        }
    }
}

fn typed_rows(width:usize,pages:usize)->Vec<ComponentBindingProjection> {
    use omni_flow_data_flow_v2::{global_param::allocation_plan::PageSlotAssignment,
        sdk::sequence::{NativeResourceGroup,ResourceGroupKind}};
    (0..width).map(|component|ComponentBindingProjection {
        component_index:component,pool:format!("pool-{component}"),rank:0,
        registered_component:format!("field-{component}"),
        assignment:PageSlotAssignment {read_slots:(0..pages.min(960) as u32).collect(),cow_slot:None,
            private_slots:(pages.min(960) as u32..pages as u32).collect()},
        resource_group:Some(NativeResourceGroup {group_id:"tokens".into(),kind:ResourceGroupKind::TokenPages,components:vec![component as u64]}),
        resident_slots:Some(pages),
    }).collect()
}
fn equal_receipts(left:&PlacementReceipt,right:&PlacementReceipt) {
    assert_eq!(left.components.len(),right.components.len());
    for (left,right) in left.components.iter().zip(&right.components) {
        assert_eq!(left.component_index,right.component_index);assert_eq!(left.pool,right.pool);assert_eq!(left.rank,right.rank);
        assert_eq!(left.slots,right.slots);assert_eq!(left.canonical_positions,right.canonical_positions);
        assert_eq!(left.position_space,right.position_space);assert_eq!(left.slot_access,right.slot_access);
        assert_eq!(left.slot_roles,right.slot_roles);assert_eq!(left.registered_component,right.registered_component);
        assert_eq!(left.resource_group.as_ref().map(|g|(&g.group_id,&g.kind)),right.resource_group.as_ref().map(|g|(&g.group_id,&g.kind)));
    }
}
#[test]
fn typed_cache_direct_placement_and_wire_have_identical_consumer_validation() {
    for width in [1,2,27] {
        let pools=(0..width).map(|i|format!("pool-{i}")).collect::<Vec<_>>();
        let mut cache=ComponentSlots::Typed {rows:typed_rows(width,1028),wire:None};
        let direct=cache.receipt().unwrap().validate(&pools,0).unwrap();
        // Direct placement must not require or populate intermediate JSON.
        assert!(matches!(cache,ComponentSlots::Typed {wire:None,..}));
        let wire=cache.wire().unwrap();assert_eq!(cache.wire().unwrap(),wire);
        equal_receipts(&direct,&PlacementReceipt::parse_owned(&wire,&pools,0).unwrap());
        assert!(cache.receipt().unwrap().validate(&pools,1).is_err());
        assert!(cache.receipt().unwrap().validate(&pools[..0],0).is_err());
        let mut duplicate=typed_rows(width,1028);
        duplicate[0].assignment.private_slots[0]=0;
        // Producer projection construction and serialization accept the same
        // duplicate geometry as r25. Only the original placement boundary fails.
        let mut cache=ComponentSlots::Typed {rows:duplicate,wire:None};
        let direct=cache.receipt().unwrap().validate(&pools,0).err().unwrap().to_string();
        let wire=cache.wire().unwrap();
        assert_eq!(direct,PlacementReceipt::parse_owned(&wire,&pools,0).err().unwrap().to_string());
    }
}

// Frozen r25 production Value projection and helpers. Baseline algorithm is
// copied verbatim apart from explicit test-only receiver/input spelling.
fn r25_component_assignments(receipt: &Value, count: usize) -> omni_flow_data_flow_v2::types::Result<Vec<&Value>> {
    let branches = receipt["branches"].as_array()
        .ok_or_else(|| DataFlowError::Invalid("KV branches absent".into()))?;
    let missing = || DataFlowError::Invalid("KV branch absent".into());
    // There is no repeated scan to eliminate for a single component.
    if count == 0 {
        return Ok(Vec::new());
    }
    if count == 1 {
        let branch = branches.iter().find(|branch| branch["branch"].as_u64() == Some(0))
            .ok_or_else(missing)?;
        return Ok(vec![&branch["assignment"]]);
    }
    let mut assignments = vec![None; count];
    for branch in branches {
        let index = branch["branch"].as_u64().and_then(|index| usize::try_from(index).ok());
        if let Some(assignment) = index.and_then(|index| assignments.get_mut(index)) {
            assignment.get_or_insert(&branch["assignment"]);
        }
    }
    assignments.into_iter().map(|assignment| assignment.ok_or_else(missing)).collect()
}
fn r25_attach_roles(row:&mut Value,config:&omni_flow_data_flow_v2::sdk::sequence::NativeKvConfig,receipt:&Value,
    component:usize,positions:&[usize],assignment:&omni_flow_data_flow_v2::global_param::allocation_plan::PageSlotAssignment)->omni_flow_data_flow_v2::types::Result<()> {
    let count=assignment.read_slots.len()+usize::from(assignment.cow_slot.is_some())+assignment.private_slots.len();
    if positions.iter().any(|position|*position>=count) {
        return Err(DataFlowError::Invalid("resource access exceeds original slot assignment".into()));
    }
    row["slot_access"]=json!(positions.iter().map(|position|
        if *position<assignment.read_slots.len() {"read"} else {"write"}).collect::<Vec<_>>());
    if let Some(group)=config.resource_groups.iter().find(|group|group.components.contains(&(component as u64))) {
        row["resource_group"]=json!({"group_id":group.group_id,"kind":group.kind});
        if let Some(values)=receipt.get("resource_demands") {
            let demands:Vec<omni_flow_data_flow_v2::sdk::kv_sequence::ResourceDemand>=serde_json::from_value(values.clone())?;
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
    fn r25_value_bindings(lease:&KvLease,config:&omni_flow_data_flow_v2::sdk::sequence::NativeKvConfig,receipt:&Value,components:&[omni_flow_data_flow_v2::sdk::sequence::NativeKvComponent],pools:&[String])->omni_flow_data_flow_v2::types::Result<Vec<Value>> {
        lease.check()?;
        if pools.is_empty() {return Err(DataFlowError::Invalid("local KV pool selection is empty".into()));}
        let assignments=r25_component_assignments(receipt,components.len())?;
        let mut rows=Vec::with_capacity(pools.len());
        let mut selected=std::collections::BTreeSet::new();
        for pool in pools {
            let branch=components.iter().position(|component|&component.pool==pool)
                .ok_or_else(||DataFlowError::Invalid("local KV pool absent from authority".into()))?;
            if !selected.insert(branch) {return Err(DataFlowError::Invalid("duplicate local KV component selection".into()));}
            let assignment=omni_flow_data_flow_v2::global_param::allocation_plan::PageSlotAssignment::from_assignment(assignments[branch])?;
            let slots=assignment.position_slots();
            let positions=(0..slots.len()).collect::<Vec<_>>();
            let mut row=json!({"component_index":branch,"pool":pool,"registered_component":components[branch].component,
                "rank":components[branch].rank.rank,"canonical_positions":positions,
                "position_space":"logical","slots":slots});
            r25_attach_roles(&mut row,config,receipt,branch,&positions,&assignment)?;
            rows.push(row);
        }
        Ok(rows)
    }

#[test]
#[ignore="r26 vs frozen r25 production metadata generation/placement; synthetic receipts, original SDK and eight workers; no MMIO/E2E claim"]
fn typed_component_projection_local_cost() {
    use std::{hint::black_box,io::{Read,Write},os::unix::net::UnixListener,time::Instant};
    use omni_flow_data_flow_v2::service::observability::thread_cpu_ns;
    struct Fixture {
        client:Arc<RpcClient>,owner:Option<std::thread::JoinHandle<()>>,
        directory:std::path::PathBuf,endpoint:std::path::PathBuf,
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            self.client.close();self.owner.take().unwrap().join().unwrap();
            std::fs::remove_file(&self.endpoint).unwrap();std::fs::remove_dir(&self.directory).unwrap();
        }
    }
    fn fixture()->Fixture {
        let directory=std::env::temp_dir().join(format!("component-cache-bench-{}",std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let socket=directory.join("owner");
        let endpoint=omni_flow_data_flow_v2::service::protocol::owner_socket(&socket);
        let listener=UnixListener::bind(&endpoint).unwrap();
        let owner=std::thread::spawn(move|| {
            let (mut stream,_)=listener.accept().unwrap();
            writeln!(stream,"{}",json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},
                "endpoint":"component-cache-benchmark-synthetic-receipts",
                "wire_revision":omni_flow_data_flow_v2::protocol::SERVICE_WIRE_REVISION}})).unwrap();
            assert_eq!(stream.read(&mut [0]).unwrap(),0);
        });
        Fixture {client:Arc::new(RpcClient::connect(&socket,omni_flow_data_flow_v2::sdk::RpcLimits::default()).unwrap()),
            owner:Some(owner),directory,endpoint}
    }
    fn leases(fixture:&Fixture,width:usize,reads:usize,private:usize,independent:bool)->(Vec<Arc<KvLease>>,Vec<(omni_flow_data_flow_v2::sdk::sequence::NativeKvConfig,Value,Vec<omni_flow_data_flow_v2::sdk::sequence::NativeKvComponent>)>) {
        let components=(0..width).map(|index|json!({"component":format!("field-{index}"),
            "pool":format!("pool-{index}"),"rank":{"rank":0,"component":index}})).collect::<Vec<_>>();
        let groups=if independent {(0..width).map(|index|json!({"group_id":format!("group-{index}"),
            "kind":if index==0 {"token_pages"}else{"state_slots"},"components":[index]})).collect::<Vec<_>>()}else{vec![]};
        let mut receipt=json!({"branches":(0..width).map(|index| {
            let offset=if independent {index*65536}else{0};
            json!({"branch":index,"assignment":{"read_slots":(offset..offset+reads).collect::<Vec<_>>(),
                "cow_slot":null,"private_slots":(offset+reads..offset+reads+private).collect::<Vec<_>>()}})
        }).collect::<Vec<_>>()});
        if independent {receipt["resource_demands"]=json!((0..width).map(|index|json!({
            "group_id":format!("group-{index}"),"resident_slots":reads,"workspace_slots":private})).collect::<Vec<_>>());}
        let mut raw=Vec::new();
        let leases=(0..128).map(|request| {
            let authority_json=json!({
                "config":{"resource":"resource","component":"kv","pool":null,"rank":null,
                    "components":components,"independent_groups":independent,"resource_groups":groups},
                "components":components,"owner":fixture.client.owner().unwrap(),"request":request+1,"operation":7,
                "receipt":receipt,"first_operation":1024,"operation_count":1024
            });
            raw.push((serde_json::from_value(authority_json["config"].clone()).unwrap(),
                authority_json["receipt"].clone(),serde_json::from_value(authority_json["components"].clone()).unwrap()));
            let authority=serde_json::from_value(authority_json).unwrap();
            KvLease::import_forward(fixture.client.clone(),authority,0).unwrap()
        }).collect();
        (leases,raw)
    }

    fn value_heap_lower_bound(value:&Value)->usize {
        match value {
            Value::Number(number)=>number.as_str().len(), // arbitrary_precision backing payload
            Value::String(text)=>text.capacity(),
            Value::Array(values)=>values.capacity()*std::mem::size_of::<Value>()+values.iter().map(value_heap_lower_bound).sum::<usize>(),
            Value::Object(values)=>values.len()*std::mem::size_of::<(String,Value)>()+
                values.iter().map(|(key,value)|key.capacity()+value_heap_lower_bound(value)).sum::<usize>(),
            _=>0,
        }
    }
    let fixture=fixture();
    omni_native_runtime::task::block_on(omni_native_runtime::task::submit_cpu(||()).unwrap()).unwrap();
    for (width,reads,private,independent) in [(27,960,68,false),(2,17,5,true),(1,0,1,false)] {
        let (leases,raw)=leases(&fixture,width,reads,private,independent);
        let raw=raw.into_iter().map(Arc::new).collect::<Vec<_>>();
        let pools=Arc::new((0..width).map(|i|format!("pool-{i}")).collect::<Vec<_>>());
        let prior=r25_value_bindings(&leases[0],&raw[0].0,&raw[0].1,&raw[0].2,&pools).unwrap();
        let typed=leases[0].local_component_bindings_typed(&pools).unwrap();
        assert_eq!(serde_json::to_value(&typed).unwrap(),json!(prior));
        assert_eq!(component_slots_wire(&typed).unwrap(),component_slots_wire(&prior).unwrap());
        let expected=Arc::new(component_slots_wire(&prior).unwrap());
        let old_retained=(0..128).map(|index|r25_value_bindings(&leases[index],&raw[index].0,&raw[index].1,&raw[index].2,&pools).unwrap()).collect::<Vec<_>>();
        let old_bytes=old_retained.iter().map(|rows|rows.capacity()*std::mem::size_of::<Value>()+
            rows.iter().map(value_heap_lower_bound).sum::<usize>()).sum::<usize>();
        eprintln!("typed_bindings_retention C=128 width={width} reads={reads} private={private} independent={independent} baseline_r25_Value_heap_lower_bound_bytes={old_bytes} includes=Number_payload_and_Vec_String_capacities excludes=allocator_map_spare_SDK_outer_Vec RSS=not_measured");
        drop(black_box(old_retained));
        // Actual 128 live typed projections. Capacity-based owned heap lower
        // bound excludes allocator/SDK and struct/map overhead; no RSS claim.
        let retained=leases.iter().map(|lease|lease.local_component_bindings_typed(&pools).unwrap()).collect::<Vec<_>>();
        let bytes=retained.iter().map(|rows|rows.capacity()*std::mem::size_of::<ComponentBindingProjection>()+
            rows.iter().map(|row| {
                let assignment=&row.assignment;
                (assignment.read_slots.capacity()+assignment.private_slots.capacity())*std::mem::size_of::<u32>()+
                    row.pool.capacity()+row.registered_component.capacity()+row.resource_group.as_ref().map_or(0,|group|
                        group.group_id.capacity()+group.components.capacity()*std::mem::size_of::<u64>())
            }).sum::<usize>()).sum::<usize>();
        eprintln!("typed_bindings_retention C=128 width={width} reads={reads} private={private} independent={independent} typed_heap_lower_bound_bytes={bytes} excludes=allocator_SDK_outer_Vec RSS=not_measured source=actual_retained_owned_assignments");
        let hot_wires=retained.iter().map(|rows|component_slots_wire(rows).unwrap()).collect::<Vec<_>>();
        let wire_bytes=hot_wires.iter().map(String::capacity).sum::<usize>();
        eprintln!("typed_bindings_retention C=128 width={width} independent={independent} wire_hot_r25_cached_String_capacity_bytes={wire_bytes} typed_plus_wire_heap_lower_bound_bytes={} excludes=consumer_DTO_and_allocator RSS=not_measured",bytes+wire_bytes);
        drop(black_box(hot_wires));drop(black_box(retained));drop(prior);drop(typed);
        for concurrency in [1,128] {for phase in ["generation","prepare_to_placement"] {for pair in 0..6 {
            for candidate in if pair%2==0 {[false,true]}else{[true,false]} {
                let inputs=(0..concurrency).map(|index| {
                    let lease=leases[index].clone();let raw=raw[index].clone();let pools=pools.clone();let expected=expected.clone();
                    let mut state=cache_state();state.lease=Some(HeldLease::Kv(lease.clone()));
                    move|| {
                        let began=Instant::now();let cpu=thread_cpu_ns();let mut bindings_calls=0;
                        if candidate {
                            bindings_calls+=1;
                            let rows=lease.local_component_bindings_typed(&pools).unwrap();
                            if phase=="generation" {drop(black_box(rows));}
                            else {
                                let rank=rows[0].rank;assert!(rows.iter().all(|row|row.rank==rank));assert_eq!(state.rank,rank);
                                state.slots=if rows.iter().all(|row|row.slots().eq(rows[0].slots())) {rows[0].slots().collect()}else{vec![]};
                                state.component_slots=Some(ComponentSlots::Typed {rows,wire:None});
                                check_kv_component_lease(&state).unwrap();
                                let receipt=state.component_slots.as_ref().unwrap().receipt().unwrap().validate(&pools,0).unwrap();
                                // Both routes execute the original consumer validation.
                                drop(black_box(receipt));
                                assert!(matches!(state.component_slots,Some(ComponentSlots::Typed {wire:None,..})));
                            }
                        }else {
                            bindings_calls+=1;
                            let rows=r25_value_bindings(&lease,&raw.0,&raw.1,&raw.2,&pools).unwrap();
                            if phase=="generation" {drop(black_box(rows));}
                            else {
                                let rank=rows[0]["rank"].as_u64().unwrap() as u32;
                                assert!(rows.iter().all(|row|row["rank"].as_u64()==Some(rank as u64)));assert_eq!(state.rank,rank);
                                state.slots=if rows.iter().all(|row|row["slots"]==rows[0]["slots"]) {serde_json::from_value(rows[0]["slots"].clone()).unwrap()}else{vec![]};
                                state.component_slots=Some(ComponentSlots::Rows(rows));
                                check_kv_component_lease(&state).unwrap();
                                let wire=state.component_slots.as_mut().unwrap().wire().unwrap();
                                let receipt=PlacementReceipt::parse_owned(&wire,&pools,0).unwrap();drop(black_box(receipt));
                                // Equality is checked below after CPU clocks. Keep
                                // the reference's wire materialization in this window.
                                black_box(wire);
                            }
                        }
                        drop(state.component_slots.take());drop(std::mem::take(&mut state.slots));
                        let cpu=thread_cpu_ns()-cpu;let wall=began.elapsed().as_nanos();
                        // Exact wire oracle was checked before the measured cohort;
                        // do not serialize the new native path merely to time it.
                        black_box(expected);
                        assert_eq!(bindings_calls,1);
                        (wall,cpu,std::thread::current().id(),bindings_calls)
                    }
                }).collect::<Vec<_>>();
                let began=Instant::now();
                let pending=inputs.into_iter().map(|work|omni_native_runtime::task::submit_cpu(work).unwrap()).collect::<Vec<_>>();
                let results=omni_native_runtime::task::block_on(omni_native_runtime::task::collect_bounded(pending,std::num::NonZeroUsize::new(concurrency).unwrap()));
                let cohort=began.elapsed().as_nanos();let samples=results.into_iter().map(Option::unwrap).collect::<Vec<_>>();
                let workers=samples.iter().map(|sample|sample.2).collect::<std::collections::HashSet<_>>().len();
                eprintln!("typed_bindings_ab baseline=r25_frozen_production fixture=synthetic_receipt_real_SDK_owner_lease workers=original8 observed_workers={workers} C={concurrency} width={width} reads={reads} private={private} independent={independent} phase={phase} pair={pair} candidate={candidate} actual_bindings_calls={} wire_oracle=exact_outside_clock validation=original_in_clock gap=no_await_no_fake_IO thread_cpu_ns_per_request={:.1} worker_wall_ns_per_request={:.1} cohort_wall_ns={cohort}",
                    samples.iter().map(|sample|sample.3).sum::<usize>(),
                    samples.iter().map(|sample|sample.1).sum::<u64>() as f64/concurrency as f64,
                    samples.iter().map(|sample|sample.0).sum::<u128>() as f64/concurrency as f64);
            }
        }}}
    }
}

// Frozen r25 complete decode+validate oracle, independent of candidate split.
    fn r25_parse_owned(payload: &str, pools: &[String], rank: u32) -> omni_flow_data_flow_v2::types::Result<PlacementReceipt> {
        use std::collections::HashSet;
        let value: PlacementReceipt = serde_json::from_str(payload)
            .map_err(|error| DataFlowError::Invalid((format!("invalid native component placement: {error}")).into()))?;
        let mut seen = HashSet::new();
        let mut identities = HashSet::new();
        for row in &value.components {
            if !pools.contains(&row.pool) || !seen.insert(&row.pool)
                || !identities.insert(row.component_index) || row.rank != rank {
                return Err(DataFlowError::Invalid(("native component identity, pool or rank differs from worker registration").into()));
            }
            if row.slots.len() != row.canonical_positions.len()
                || row.slots.iter().collect::<HashSet<_>>().len() != row.slots.len()
                || row.canonical_positions.iter().collect::<HashSet<_>>().len() != row.canonical_positions.len()
                || !matches!(row.position_space.as_str(), "logical" | "writable") {
                return Err(DataFlowError::Invalid(("invalid native slots, canonical positions or position space").into()));
            }
            if let Some(group) = &row.resource_group {
                if group.group_id.is_empty() || group.group_id.chars().count() > 128
                    || !matches!(group.kind.as_str(), "token_pages" | "window_pages" | "state_slots" | "workspace_slots" | "arena_slots") {
                    return Err(DataFlowError::Invalid(("invalid native resource group identity or kind").into()));
                }
            }
            if let Some(roles) = &row.slot_roles {
                if row.resource_group.is_none() || roles.len() != row.slots.len()
                    || roles.iter().any(|role| !matches!(role.as_str(), "resident" | "workspace")) {
                    return Err(DataFlowError::Invalid(("native slot roles must cover the declared resource group slots").into()));
                }
            }
            if let Some(access) = &row.slot_access {
                if access.len() != row.slots.len()
                    || access.iter().any(|mode| !matches!(mode.as_str(), "read" | "write")) {
                    return Err(DataFlowError::Invalid(("native slot access must cover original assignment slots").into()));
                }
            }
            if row.registered_component.as_ref().is_some_and(String::is_empty) {
                return Err(DataFlowError::Invalid(("invalid registered component identity").into()));
            }
        }
        if seen.len() != pools.len() {
            return Err(DataFlowError::Invalid(("native component placements do not cover worker pools").into()));
        }
        Ok(value)
    }

#[test]
fn wire_decode_and_validation_keep_r25_unknown_extension_and_error_precedence() {
    let base=rows(2,3);let mut cases=vec![base.clone()];
    let mut extension=base.clone();extension[0]["unknown_extension"]=serde_json::from_str(
        r#"{"integer":340282366920938463463374607431768211455,"float":-0.0,"text":"你🙂\n"}"#).unwrap();cases.push(extension);
    for (field,value) in [("slot_access",json!(["write","invalid","read"])),
        ("slot_roles",json!(["resident","bad","workspace"])),("slot_access",json!([1,2,3])),
        ("position_space",json!("bad")),("registered_component",json!("")),
        ("canonical_positions",json!([0,0,1])),("slots",json!([0,0,1])),
        ("resource_group",json!({"group_id":"tokens","kind":"token_pages","unknown":1}))] {
        let mut value_case=base.clone();value_case[0][field]=value;cases.push(value_case);
    }
    let mut combined=base.clone();combined[0]["pool"]=json!("wrong");combined[0]["slot_access"]=json!(["bad"]);
    combined[0]["slots"]=json!([0,0]);cases.push(combined);
    for components in cases {
        let wire=component_slots_wire(components).unwrap();
        for (pools,rank) in [(vec!["pool-0".into(),"pool-1".into()],0),
            (vec!["pool-0".into()],0),(vec!["pool-0".into(),"pool-1".into()],1)] {
            match (r25_parse_owned(&wire,&pools,rank),PlacementReceipt::parse_owned(&wire,&pools,rank)) {
                (Ok(old),Ok(new))=>equal_receipts(&old,&new),
                (Err(old),Err(new))=>assert_eq!(old.to_string(),new.to_string()),
                _=>panic!("decode/validate split changed original failure phase"),
            }
        }
    }
}

// Keep original Rust type names in a separate test-only module: serde's
// expected-struct diagnostics use the Rust identifier, not serde(rename).
mod r26_label_reference {
use super::*;
// Frozen r26 original DTO and complete parse/validate implementation.
// Independently retains Vec<String>; never calls the candidate label visitor.
#[derive(serde::Deserialize)]
#[serde(rename="PlacementFields")]
pub(crate) struct PlacementFields {
    pub(crate) component_index: usize, pub(crate) pool: String, pub(crate) rank: u32,
    pub(crate) slots: Vec<usize>, pub(crate) canonical_positions: Vec<usize>, pub(crate) position_space: String,
    pub(crate) resource_group: Option<PlacementGroup>, pub(crate) slot_roles: Option<Vec<String>>,
    pub(crate) slot_access: Option<Vec<String>>, pub(crate) registered_component: Option<String>,
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
#[serde(rename="PlacementGroup")]
pub(crate) struct PlacementGroup {pub(super) group_id: String, pub(crate) kind: String}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
#[serde(rename="PlacementReceipt")]
pub(crate) struct PlacementReceipt {pub(crate) components: Vec<PlacementFields>}

impl PlacementReceipt {
    pub(super) fn parse(payload:&str,pools:&[String],rank:u32)->PyResult<Self> {
        Self::parse_owned(payload,pools,rank).map_err(error)
    }
    pub(super) fn parse_owned(payload: &str, pools: &[String], rank: u32) -> omni_flow_data_flow_v2::types::Result<Self> {
        let value: Self = serde_json::from_str(payload)
            .map_err(|error| DataFlowError::Invalid((format!("invalid native component placement: {error}")).into()))?;
        value.validate(pools,rank)
    }
    // Called at the original placement boundary for both external wire and
    // locally generated typed projections, never during producer preparation.
    pub(super) fn validate(self,pools:&[String],rank:u32)->omni_flow_data_flow_v2::types::Result<Self> {
        use std::collections::HashSet;
        let value=self;
        let mut seen = HashSet::new();
        let mut identities = HashSet::new();
        for row in &value.components {
            if !pools.contains(&row.pool) || !seen.insert(&row.pool)
                || !identities.insert(row.component_index) || row.rank != rank {
                return Err(DataFlowError::Invalid(("native component identity, pool or rank differs from worker registration").into()));
            }
            if row.slots.len() != row.canonical_positions.len()
                || row.slots.iter().collect::<HashSet<_>>().len() != row.slots.len()
                || row.canonical_positions.iter().collect::<HashSet<_>>().len() != row.canonical_positions.len()
                || !matches!(row.position_space.as_str(), "logical" | "writable") {
                return Err(DataFlowError::Invalid(("invalid native slots, canonical positions or position space").into()));
            }
            if let Some(group) = &row.resource_group {
                if group.group_id.is_empty() || group.group_id.chars().count() > 128
                    || !matches!(group.kind.as_str(), "token_pages" | "window_pages" | "state_slots" | "workspace_slots" | "arena_slots") {
                    return Err(DataFlowError::Invalid(("invalid native resource group identity or kind").into()));
                }
            }
            if let Some(roles) = &row.slot_roles {
                if row.resource_group.is_none() || roles.len() != row.slots.len()
                    || roles.iter().any(|role| !matches!(role.as_str(), "resident" | "workspace")) {
                    return Err(DataFlowError::Invalid(("native slot roles must cover the declared resource group slots").into()));
                }
            }
            if let Some(access) = &row.slot_access {
                if access.len() != row.slots.len()
                    || access.iter().any(|mode| !matches!(mode.as_str(), "read" | "write")) {
                    return Err(DataFlowError::Invalid(("native slot access must cover original assignment slots").into()));
                }
            }
            if row.registered_component.as_ref().is_some_and(String::is_empty) {
                return Err(DataFlowError::Invalid(("invalid registered component identity").into()));
            }
        }
        if seen.len() != pools.len() {
            return Err(DataFlowError::Invalid(("native component placements do not cover worker pools").into()));
        }
        Ok(value)
    }
    pub(super) fn from_projections(rows:&[ComponentBindingProjection])->Self {
        use omni_flow_data_flow_v2::sdk::sequence::ResourceGroupKind;
        Self {components:rows.iter().map(|row|PlacementFields {
            component_index:row.component_index,pool:row.pool.clone(),rank:row.rank,
            slots:row.slots().map(|slot|slot as usize).collect(),canonical_positions:(0..row.len()).collect(),
            position_space:"logical".into(),registered_component:Some(row.registered_component.clone()),
            resource_group:row.resource_group.as_ref().map(|group|PlacementGroup {
                group_id:group.group_id.clone(),kind:match group.kind {
                    ResourceGroupKind::TokenPages=>"token_pages",ResourceGroupKind::WindowPages=>"window_pages",
                    ResourceGroupKind::StateSlots=>"state_slots",ResourceGroupKind::WorkspaceSlots=>"workspace_slots",
                    ResourceGroupKind::ArenaSlots=>"arena_slots",
                }.into(),
            }),
            slot_access:Some((0..row.len()).map(|position|row.access(position).to_owned()).collect()),
            slot_roles:row.resident_slots.map(|_|(0..row.len()).map(|position|row.role(position).unwrap().to_owned()).collect()),
        }).collect()}
    }
    pub(super) fn into_python(self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        let mut rows = Vec::with_capacity(self.components.len());
        for row in self.components {
            let (resource_group, resource_kind) = match row.resource_group {
                Some(group) => (Some(group.group_id), Some(group.kind)), None => (None, None),
            };
            rows.push(Py::new(py, ComponentPlacement {
                component_index: row.component_index, pool: row.pool, rank: row.rank,
                slots: PyTuple::new(py, row.slots)?.unbind(),
                canonical_positions: PyTuple::new(py, row.canonical_positions)?.unbind(),
                position_space: row.position_space, resource_group, resource_kind,
                slot_roles: row.slot_roles.map(|items| PyTuple::new(py, items).map(Bound::unbind)).transpose()?,
                slot_access: row.slot_access.map(|items| PyTuple::new(py, items).map(Bound::unbind)).transpose()?,
                registered_component: row.registered_component,
            })?);
        }
        Ok(PyTuple::new(py, rows)?.unbind())
    }
}


}
use r26_label_reference::PlacementReceipt as R26PlacementReceipt;

fn r26_equal_labels(old: &R26PlacementReceipt, new: &PlacementReceipt) {
    assert_eq!(old.components.len(), new.components.len());
    for (old, new) in old.components.iter().zip(&new.components) {
        assert_eq!(old.component_index, new.component_index);
        assert_eq!(old.pool, new.pool); assert_eq!(old.rank, new.rank);
        assert_eq!(old.slots, new.slots); assert_eq!(old.canonical_positions, new.canonical_positions);
        assert_eq!(old.position_space, new.position_space);
        assert_eq!(old.registered_component, new.registered_component);
        assert_eq!(old.resource_group.as_ref().map(|g|(&g.group_id,&g.kind)),
            new.resource_group.as_ref().map(|g|(&g.group_id,&g.kind)));
        assert_eq!(old.slot_roles.as_ref().map(|v|v.iter().map(String::as_str).collect::<Vec<_>>()),
            new.slot_roles.as_ref().map(|v|v.iter().map(PlacementLabel::as_str).collect::<Vec<_>>()));
        assert_eq!(old.slot_access.as_ref().map(|v|v.iter().map(String::as_str).collect::<Vec<_>>()),
            new.slot_access.as_ref().map(|v|v.iter().map(PlacementLabel::as_str).collect::<Vec<_>>()));
    }
}

fn r26_label_oracle(payload: &str, pools: &[String], rank: u32) {
    match (R26PlacementReceipt::parse_owned(payload,pools,rank), PlacementReceipt::parse_owned(payload,pools,rank)) {
        (Ok(old),Ok(new)) => r26_equal_labels(&old,&new),
        (Err(old),Err(new)) => assert_eq!(old.to_string(),new.to_string(),"payload={payload}"),
        (old,new) => panic!("oracle result differs old_ok={} new_ok={} payload={payload}",old.is_ok(),new.is_ok()),
    }
}

#[test]
fn placement_labels_match_independent_r26_full_parse_error_and_string_oracle() {
    let pools=vec!["pool-0".into(),"pool-1".into()];
    let base=rows(2,3);
    let mut variants=vec![base.clone()];
    for field in ["slot_access","slot_roles"] {
        for label in ["unknown","read","write","resident","workspace","读🙂", "", "read\0"] {
            let mut value=base.clone();value[0][field]=json!([label,label,label]);variants.push(value);
        }
        for label in [json!(null),json!(42),json!(true),json!([]),json!({})] {
            let mut value=base.clone();value[0][field]=json!([label,"read","write"]);variants.push(value);
        }
        for value in [json!(null),json!(false),json!({}),json!([]),json!(["read"])] {
            let mut rows=base.clone();rows[0][field]=value;variants.push(rows);
        }
        let mut absent=base.clone();absent[0].as_object_mut().unwrap().remove(field);variants.push(absent);
    }
    // Deserialize always completes before semantic validation: a later nonstring
    // label still wins over an earlier identity error. String labels must retain
    // the original identity -> geometry -> group -> roles -> access ordering.
    for field in ["slot_roles","slot_access"] {
        for label in [json!("invalid"),json!(13)] {
            let mut value=base.clone();value[0]["pool"]=json!("wrong");
            value[1][field]=json!([label,"resident","workspace"]);variants.push(value);
            let mut value=base.clone();value[0]["slots"]=json!([0,0,2]);
            value[0][field]=json!(["invalid","invalid","invalid"]);variants.push(value);
            let mut value=base.clone();value[0]["resource_group"]["kind"]=json!("wrong");
            value[0][field]=json!(["invalid","invalid","invalid"]);variants.push(value);
        }
    }
    let mut both=base.clone();both[0]["slot_roles"]=json!(["read","read","read"]);
    both[0]["slot_access"]=json!(["resident","resident","resident"]);variants.push(both);
    let mut unknown=base.clone();unknown[0]["extension"]=serde_json::from_str(
        r#"{"number":340282366920938463463374607431768211455,"text":"你🙂"}"#).unwrap();variants.push(unknown);
    let mut group_extra=base.clone();group_extra[0]["resource_group"]["extra"]=json!(true);variants.push(group_extra);
    for value in [json!(3),json!([]),json!("bad"),json!(null)] {
        let mut changed=base.clone();changed[0]["resource_group"]=value;variants.push(changed);
    }
    for value in variants {
        let wire=component_slots_wire(value).unwrap();
        for rank in [0,1] { r26_label_oracle(&wire,&pools,rank); }
    }
    let wire=component_slots_wire(base).unwrap();
    for value in [wire.clone(),wire.replace("\"read\"",r#""re\u0061d""#),
        wire.replace("\"resident\"",r#""resid\u0065nt""#),
        wire.replace("\"read\"",r#""\u8bfb\ud83d\ude42""#),
        wire.replace("\"read\"",r#""bad\uD800""#),
        wire.replace("\"read\"",r#""bad\q""#),
        wire.replace("\"slot_access\":", "\"slot_access\":null,\"slot_access\":"),
        wire.replace("{\"components\":", "{\"unknown\":true,\"components\":"),
        format!("\n  {}",wire.replace("\"read\"","false")),
        "{\"components\":[false]}".into(),"{\"components\":false}".into()] {
        r26_label_oracle(&value,&pools,0);
    }
    // Unknown and wrong-category labels are lossless during deserialization;
    // rejection occurs in the unchanged validate phase, after the entire DTO.
    for (text,expected) in [("读🙂","读🙂"),("resident","resident"),("read","read")] {
        let raw=wire.replace("\"read\"",&serde_json::to_string(text).unwrap());
        let receipt:PlacementReceipt=serde_json::from_str(&raw).unwrap();
        assert_eq!(receipt.components[0].slot_access.as_ref().unwrap()[0].as_str(),expected);
    }
}

fn placement_python_snapshot(py: Python<'_>, rows: &Py<PyTuple>) -> Value {
    Value::Array(rows.bind(py).iter().map(|item| {
        let row=item.extract::<pyo3::PyRef<'_,ComponentPlacement>>().unwrap();
        json!({"component_index":row.component_index,"pool":row.pool,"rank":row.rank,
            "slots":row.slots.bind(py).extract::<Vec<usize>>().unwrap(),
            "canonical_positions":row.canonical_positions.bind(py).extract::<Vec<usize>>().unwrap(),
            "position_space":row.position_space,"resource_group":row.resource_group,"resource_kind":row.resource_kind,
            "slot_roles":row.slot_roles.as_ref().map(|v|v.bind(py).extract::<Vec<String>>().unwrap()),
            "slot_access":row.slot_access.as_ref().map(|v|v.bind(py).extract::<Vec<String>>().unwrap()),
            "registered_component":row.registered_component})
    }).collect())
}

#[test]
fn placement_labels_preserve_original_python_tuple_values_and_optional_boundaries() {
    pyo3::prepare_freethreaded_python();
    Python::with_gil(|py| {
        for pages in [0,3,1028] {
            let mut projections=typed_rows(2,pages);
            // A second independent group and a mixed resident/workspace role
            // boundary exercise both label categories without new authority.
            let group=projections[1].resource_group.as_mut().unwrap();
            group.group_id="independent".into();
            group.kind=omni_flow_data_flow_v2::sdk::sequence::ResourceGroupKind::StateSlots;
            projections[1].resident_slots=Some(pages/2);
            let pools=vec!["pool-0".into(),"pool-1".into()];
            let old=R26PlacementReceipt::from_projections(&projections).validate(&pools,0).unwrap();
            let new=PlacementReceipt::from_projections(&projections).validate(&pools,0).unwrap();
            r26_equal_labels(&old,&new);
            assert_eq!(placement_python_snapshot(py,&old.into_python(py).unwrap()),
                placement_python_snapshot(py,&new.into_python(py).unwrap()));
            let mut value=rows(2,pages);
            value[0].as_object_mut().unwrap().remove("slot_roles");
            value[1].as_object_mut().unwrap().remove("slot_access");
            let wire=component_slots_wire(value).unwrap();
            let old=R26PlacementReceipt::parse_owned(&wire,&pools,0).unwrap().into_python(py).unwrap();
            let new=PlacementReceipt::parse_owned(&wire,&pools,0).unwrap().into_python(py).unwrap();
            assert_eq!(placement_python_snapshot(py,&old),placement_python_snapshot(py,&new));
        }
    });
}

#[test]
#[ignore="isolated r26 DTO label construction/parse A/B; synthetic metadata only, no MM/WorkerGuard/E2E claim"]
fn placement_labels_local_cost() {
    use std::{hint::black_box,mem::size_of,time::Instant};
    use omni_flow_data_flow_v2::service::observability::thread_cpu_ns;
    // submit_cpu uses the unmodified eight native continuation workers. No
    // replacement executor, grant, owner/lease simulation or fake IO clock.
    omni_native_runtime::task::block_on(omni_native_runtime::task::submit_cpu(||()).unwrap()).unwrap();
    eprintln!("placement_labels_representation String_bytes={} PlacementLabel_bytes={} RSS=not_measured",
        size_of::<String>(),size_of::<PlacementLabel>());
    for (width,pages,independent) in [(27,1028,false),(2,22,true),(1,1,false)] {
        // Fixtures and serialization stay outside clocks. Both arms receive the
        // identical projection/wire; only r26 String DTO vs label DTO differs.
        let fixtures=(0..128).map(|request| {
            let mut rows=typed_rows(width,pages);
            for (index,row) in rows.iter_mut().enumerate() {
                if independent {
                    row.assignment.read_slots=(0..17).collect();
                    row.assignment.private_slots=(17..pages as u32).collect();
                }
                let offset=(request*2048+if independent {index*65536}else{0}) as u32;
                row.assignment.read_slots.iter_mut().for_each(|slot|*slot+=offset);
                row.assignment.private_slots.iter_mut().for_each(|slot|*slot+=offset);
                if independent {
                    let group=row.resource_group.as_mut().unwrap();
                    group.group_id=format!("independent-{index}");
                    group.kind=if index==0 {omni_flow_data_flow_v2::sdk::sequence::ResourceGroupKind::TokenPages}
                        else {omni_flow_data_flow_v2::sdk::sequence::ResourceGroupKind::StateSlots};
                    row.resident_slots=Some(pages.min(17));
                }
            }
            let wire=component_slots_wire(&rows).unwrap();
            let pools=(0..width).map(|index|format!("pool-{index}")).collect::<Vec<_>>();
            r26_label_oracle(&wire,&pools,0);
            r26_equal_labels(&R26PlacementReceipt::from_projections(&rows).validate(&pools,0).unwrap(),
                &PlacementReceipt::from_projections(&rows).validate(&pools,0).unwrap());
            Arc::new((rows,wire,pools))
        }).collect::<Vec<_>>();
        // Actual 128 simultaneously retained DTOs, separate old/new lifetimes.
        // This counts label Vec capacity and String/unknown payload capacity,
        // excludes common slots/positions/pool/group, allocator headers and RSS.
        for parse in [false,true] {
            let retained=fixtures.iter().map(|input|if parse {
                R26PlacementReceipt::parse_owned(&input.1,&input.2,0).unwrap()
            }else{R26PlacementReceipt::from_projections(&input.0).validate(&input.2,0).unwrap()}).collect::<Vec<_>>();
            let old_bytes=retained.iter().flat_map(|r|&r.components).flat_map(|r|[&r.slot_access,&r.slot_roles])
                .flatten().map(|v|v.capacity()*size_of::<String>()+v.iter().map(String::capacity).sum::<usize>()).sum::<usize>();
            drop(black_box(retained));
            let retained=fixtures.iter().map(|input|if parse {
                PlacementReceipt::parse_owned(&input.1,&input.2,0).unwrap()
            }else{PlacementReceipt::from_projections(&input.0).validate(&input.2,0).unwrap()}).collect::<Vec<_>>();
            let new_bytes=retained.iter().flat_map(|r|&r.components).flat_map(|r|[&r.slot_access,&r.slot_roles])
                .flatten().map(|v|v.capacity()*size_of::<PlacementLabel>()+v.iter().map(|label|match label {
                    PlacementLabel::Unknown(text)=>text.len(),_=>0,
                }).sum::<usize>()).sum::<usize>();
            eprintln!("placement_labels_retained c=128 width={width} pages={pages} independent={independent} parse={parse} old_label_capacity_bytes={old_bytes} new_label_capacity_bytes={new_bytes} labels={} excludes=common_geometry_allocator_RSS source=actual_retained_DTOs",128*width*pages*2);
            drop(black_box(retained));
        }
        for concurrency in [1,128] {for parse in [false,true] {for pair in 0..6 {
            for candidate in if pair%2==0 {[false,true]}else{[true,false]} {
                let inputs=fixtures[..concurrency].to_vec();
                let began=Instant::now();
                let pending=inputs.into_iter().map(|input|omni_native_runtime::task::submit_cpu(move|| {
                    let began=Instant::now();let cpu=thread_cpu_ns();
                    let labels=if candidate {
                        let receipt=if parse {PlacementReceipt::parse_owned(&input.1,&input.2,0).unwrap()}
                            else {PlacementReceipt::from_projections(&input.0).validate(&input.2,0).unwrap()};
                        let labels=receipt.components.iter().map(|row|row.slot_access.as_ref().map_or(0,Vec::len)
                            +row.slot_roles.as_ref().map_or(0,Vec::len)).sum::<usize>();
                        drop(black_box(receipt));labels
                    }else{
                        let receipt=if parse {R26PlacementReceipt::parse_owned(&input.1,&input.2,0).unwrap()}
                            else {R26PlacementReceipt::from_projections(&input.0).validate(&input.2,0).unwrap()};
                        let labels=receipt.components.iter().map(|row|row.slot_access.as_ref().map_or(0,Vec::len)
                            +row.slot_roles.as_ref().map_or(0,Vec::len)).sum::<usize>();
                        drop(black_box(receipt));labels
                    };
                    (thread_cpu_ns()-cpu,began.elapsed().as_nanos(),labels)
                }).unwrap()).collect::<Vec<_>>();
                // Await every actual task before the next arm/pair. Cohort wall
                // includes submit/queue/observation; worker clocks include full
                // DTO construction or parse, validate and destruction only.
                let results=pending.into_iter().map(|job|omni_native_runtime::task::block_on(job).unwrap()).collect::<Vec<_>>();
                eprintln!("placement_labels_ab baseline=r26 width={width} pages={pages} independent={independent} c={concurrency} parse={parse} pair={pair} candidate={candidate} dto_constructions={} labels={} worker_cpu_ns={} worker_wall_ns={} cohort_wall_ns={} fixture=synthetic_metadata excludes=SDK_prepare_MM_Python",
                    results.len(),results.iter().map(|v|v.2).sum::<usize>(),results.iter().map(|v|v.0).sum::<u64>(),
                    results.iter().map(|v|v.1).sum::<u128>(),began.elapsed().as_nanos());
                assert_eq!(results.iter().map(|v|v.2).sum::<usize>(),concurrency*width*pages*2);
            }
        }}}
    }
}
