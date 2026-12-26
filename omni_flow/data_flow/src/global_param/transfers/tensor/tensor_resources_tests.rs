use super::*;
use crate::{global_param::local_transport::LocalTransport,memory::{ImportedHostWrite,ImportedHostRead,StorageMedium},
    tmp_param::TmpLimits,weight_share::{Dtype,WeightKey,WeightLimits},transport::Transport};
use crate::global_param::request_refs::RankComponent;
struct Resources {tmp:Arc<TmpParams>,weights:Arc<WeightShare>,owner:OwnerToken}
impl OwnerResources for Resources {fn release_request(&self,request:u64)->Result<()> {self.tmp.release_request(self.owner,request).map(|_|())}}
impl Drop for Resources {fn drop(&mut self) {let _=self.tmp.close(self.owner);self.weights.close_owner(self.owner);}}
struct Fixture {scheduler:PhysicalTransfers,backend:Arc<LocalTransport>,tmp:Arc<TmpParams>,weights:Arc<WeightShare>,arena:TensorArena,owner:OwnerToken}
#[test]
fn completed_snapshot_batch_preserves_order_overlap_and_live_producer_readers() {
    let f=Fixture::new();let spec=TensorSpec::contiguous(Dtype::U8,vec![8]);
    let mut plan=f.plan(None);plan.names=vec!["first".into(),"second".into()];plan.specs=vec![spec.clone();2];
    f.scheduler.submit_tmp_tensor(f.owner,1,1,plan,f.arena.clone(),f.tmp.clone()).unwrap();
    let (server,client)=UnixStream::pair().unwrap();
    let descriptor=f.scheduler.export_native_host(f.owner,1,1,RankComponent {rank:0,component:0},server).unwrap();
    let mut writer=unsafe {ImportedHostWrite::open(descriptor,client)}.unwrap();
    unsafe {let views=writer.views().unwrap();std::ptr::write_bytes(views[0].address as *mut u8,7,8);std::ptr::write_bytes(views[1].address as *mut u8,9,8);}
    let mut overlap=TensorSpec::contiguous(Dtype::U8,vec![4]);overlap.offset=2;
    let snapshot=unsafe {f.scheduler.publish_completed_tensors(f.owner,1,1,2,vec![
        (1,"second-snapshot".into(),spec.clone()),(0,"first-snapshot".into(),spec.clone()),
        (0,"overlap-snapshot".into(),overlap.clone()),
    ])}.unwrap();
    assert_eq!(snapshot.views.iter().map(|view|view.spec.clone()).collect::<Vec<_>>(),vec![spec.clone(),spec.clone(),overlap]);
    let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    for (name,binding) in ["second-snapshot","first-snapshot","overlap-snapshot"].iter().zip(&snapshot.bindings) {
        assert_eq!(&f.tmp.acquire_tensor(&scope,name).unwrap().binding,binding);
    }
    // Publishing another overlapping immutable range preserves the existing
    // capability and does not require the enclosing producer to finish.
    unsafe {f.scheduler.publish_completed_tensor(f.owner,1,1,3,0,"repeat-snapshot".into(),spec)}.unwrap();
    f.scheduler.submit_tmp_tensor_reader(f.owner,1,4,vec!["second-snapshot".into(),"first-snapshot".into(),"overlap-snapshot".into()],f.arena.clone(),f.tmp.clone()).unwrap();
    let (server,client)=UnixStream::pair().unwrap();
    let descriptor=f.scheduler.export_native_host(f.owner,1,4,RankComponent {rank:0,component:0},server).unwrap();
    let mut reader=unsafe {ImportedHostRead::open(descriptor,client)}.unwrap();
    unsafe {let views=reader.views().unwrap();assert_eq!(*(views[0].address as *const u8),9);assert_eq!(*(views[1].address as *const u8),7);assert_eq!(*(views[2].address as *const u8),7);reader.close().unwrap();}
    assert!(matches!(f.wait(4),TransferStatus::TensorReady {..}));
    assert!(!f.scheduler.poll_request(f.owner,1).unwrap().iter().find(|report|report.operation==1).unwrap().status.has_result());
    unsafe {writer.close()}.unwrap();assert!(matches!(f.wait(1),TransferStatus::TensorReady {..}));
}
#[test]
fn completed_snapshot_batch_failure_is_atomic_and_cancel_preserves_writer_fence() {
    let f=Fixture::new();let spec=TensorSpec::contiguous(Dtype::U8,vec![8]);
    let mut plan=f.plan(None);plan.specs=vec![spec.clone()];
    f.scheduler.submit_tmp_tensor(f.owner,1,1,plan,f.arena.clone(),f.tmp.clone()).unwrap();
    let (server,client)=UnixStream::pair().unwrap();
    let descriptor=f.scheduler.export_native_host(f.owner,1,1,RankComponent {rank:0,component:0},server).unwrap();
    let mut writer=unsafe {ImportedHostWrite::open(descriptor,client)}.unwrap();
    unsafe {std::ptr::write_bytes(writer.views().unwrap()[0].address as *mut u8,7,8);}
    let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    let publish=|operation,items|unsafe {f.scheduler.publish_completed_tensors(f.owner,1,1,operation,items)};
    assert!(publish(2,vec![(0,"fresh".into(),spec.clone()),(1,"invalid".into(),spec.clone())]).is_err());
    assert!(f.tmp.acquire_tensor(&scope,"fresh").is_err());
    assert!(publish(3,vec![(0,"duplicate".into(),spec.clone());2]).is_err());
    assert!(f.tmp.acquire_tensor(&scope,"duplicate").is_err());
    publish(4,vec![(0,"existing".into(),spec.clone())]).unwrap();
    assert!(publish(5,vec![(0,"fresh".into(),spec.clone()),(0,"existing".into(),spec.clone())]).is_err());
    assert!(f.tmp.acquire_tensor(&scope,"fresh").is_err());
    assert!(publish(6,vec![(0,"fresh".into(),spec.clone()),(0,"output".into(),spec.clone())]).is_err());
    assert!(f.tmp.acquire_tensor(&scope,"fresh").is_err());
    assert!(publish(7,vec![]).is_err());
    assert!(publish(8,vec![(0,"too-many".into(),spec.clone());257]).is_err());
    f.scheduler.cancel_request(f.owner,1).unwrap();
    assert!(matches!(publish(9,vec![(0,"cancelled".into(),spec)]),Err(DataFlowError::Cancelled)));
    assert!(f.scheduler.shared.state.lock().bytes.active()>0,"cancel is not the writer's physical completion");
    unsafe {writer.close()}.unwrap();assert!(matches!(f.wait(1),TransferStatus::Cancelled));
}
#[test]
fn described_reader_preserves_order_original_bindings_and_omits_replay_metadata() {
    let f=Fixture::new();
    let mut plan=f.plan(Some(vec![vec![7;8],vec![9;8]]));
    plan.names=vec!["z".into(),"a".into()];plan.specs=vec![plan.specs[0].clone();2];
    f.scheduler.submit_tmp_tensor(f.owner,1,1,plan,f.arena.clone(),f.tmp.clone()).unwrap();
    assert!(matches!(f.wait(1),TransferStatus::TensorReady {..}));
    let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    let names:Vec<String>=vec!["a".into(),"z".into()];
    let original=names.iter().map(|name|f.tmp.acquire_tensor(&scope,name).unwrap().binding).collect::<Vec<_>>();
    let (_,layouts)=f.scheduler.submit_tmp_tensor_reader_described(f.owner,1,2,names.clone(),f.arena.clone(),f.tmp.clone()).unwrap();
    let layouts=layouts.unwrap();assert_eq!(layouts.bindings,original);assert_eq!(layouts.views.len(),2);
    assert_ne!(layouts.views[0].allocation,layouts.views[1].allocation);
    // Replace the same names while the original reader still pins its storage.
    f.tmp.release_request_names(f.owner,1,&names).unwrap();
    let mut replacement=f.plan(Some(vec![vec![3;8],vec![4;8]]));
    replacement.names=names.clone();replacement.specs=vec![replacement.specs[0].clone();2];
    f.scheduler.submit_tmp_tensor(f.owner,1,3,replacement,f.arena.clone(),f.tmp.clone()).unwrap();
    assert!(matches!(f.wait(3),TransferStatus::TensorReady {..}));
    for (name,view) in names.iter().zip(&layouts.views) {
        let replacement=f.tmp.acquire_tensor(&scope,name).unwrap();
        assert_ne!(replacement.tensor().unwrap().allocation(),&view.allocation);
        assert!(!layouts.bindings.contains(&replacement.binding));
    }
    let (_,replayed)=f.scheduler.submit_tmp_tensor_reader_described(f.owner,1,2,names,f.arena.clone(),f.tmp.clone()).unwrap();
    assert!(replayed.is_none(),"replay must not describe replacement name bindings");
    let (server,client)=UnixStream::pair().unwrap();
    let descriptor=f.scheduler.export_native_host(f.owner,1,2,RankComponent {rank:0,component:0},server).unwrap();
    let mut reader=unsafe {ImportedHostRead::open(descriptor,client)}.unwrap();
    unsafe {let views=reader.views().unwrap();assert_eq!(*(views[0].address as *const u8),9);assert_eq!(*(views[1].address as *const u8),7);reader.close().unwrap();}
    assert!(matches!(f.wait(2),TransferStatus::TensorReady {..}));
}
#[test]
fn described_reader_rejects_unpublished_and_cancelled_requests_without_metadata() {
    let f=Fixture::new();
    f.scheduler.submit_tmp_tensor(f.owner,1,1,f.plan(None),f.arena.clone(),f.tmp.clone()).unwrap();
    assert!(f.scheduler.submit_tmp_tensor_reader_described(f.owner,1,2,vec!["output".into()],f.arena.clone(),f.tmp.clone()).is_err());
    assert!(f.scheduler.poll_request(f.owner,1).unwrap().iter().all(|report|report.operation!=2));
    f.scheduler.cancel_request(f.owner,1).unwrap();
    assert!(f.scheduler.submit_tmp_tensor_reader_described(f.owner,1,3,vec!["output".into()],f.arena.clone(),f.tmp.clone()).is_err());
}
#[test]
fn parked_tensor_reader_retirement_uses_actual_allocation_locations() {
    let f=Fixture::new();
    f.scheduler.submit_tmp_tensor(f.owner,1,1,f.plan(Some(vec![vec![7;8]])),f.arena.clone(),f.tmp.clone()).unwrap();
    assert!(matches!(f.wait(1),TransferStatus::TensorReady {..}));
    f.scheduler.submit_tmp_tensor_reader(f.owner,1,2,vec!["output".into()],f.arena.clone(),f.tmp.clone()).unwrap();
    let (server,client)=UnixStream::pair().unwrap();
    let descriptor=f.scheduler.export_native_host(f.owner,1,2,RankComponent {rank:0,component:0},server).unwrap();
    let mut reader=unsafe {ImportedHostRead::open(descriptor,client)}.unwrap();
    let location=f.arena.location().clone();
    let other=Location {pool:"unrelated-registration".into(),..location.clone()};
    {
        let state=f.scheduler.shared.state.lock();
        let work=state.jobs.values().filter_map(|job|job.pending.as_ref()).find_map(|pending|match &pending.plan {
            WorkPlan::Tensor(work) if matches!(work.target,Target::Reader(_))=>Some(work),_=>None}).unwrap();
        assert!(work.blocks_pool_retirement(&[location.clone()]));
        assert!(!work.blocks_pool_retirement(&[other.clone()]));
        assert!(work.blocks_pool_retirement(&[other,location]));
    }
    unsafe {reader.close()}.unwrap();
    assert!(matches!(f.wait(2),TransferStatus::TensorReady {..}));
}
#[test]
fn tensor_remote_busy_retries_only_explicit_non_admission_and_releases_reserved_storage() {
    use std::io::{BufRead,BufReader,Write};
    let f=Fixture::new();let listener=std::net::TcpListener::bind("127.0.0.1:0").unwrap();let address=listener.local_addr().unwrap();
    let attempts=Arc::new(std::sync::atomic::AtomicUsize::new(0));let observed=attempts.clone();
    let peer=std::thread::spawn(move || {
        for n in 0..3 {
            let (mut channel,_)=listener.accept().unwrap();channel.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut line=String::new();BufReader::new(channel.try_clone().unwrap()).read_line(&mut line).unwrap();
            let _:crate::service::remote::RemoteRequest=serde_json::from_str(&line).unwrap();observed.fetch_add(1,Ordering::SeqCst);
            let response=if n<2 {b"{\"status\":\"busy\",\"message\":\"no source capacity\"}\n".as_slice()}else{b"{\"status\":\"error\",\"message\":\"terminal source rejection\"}\n".as_slice()};
            channel.write_all(response).unwrap();
        }
    });
    let selector=super::super::tensor_remote::RemoteTensorSelector::Weight {
        key:TensorWeightKey {key:WeightKey {model:"model".into(),revision:"r".into(),tensor:"weight".into()},location:f.arena.location().clone()},
        spec:TensorSpec::contiguous(Dtype::I64,vec![1]),
        allocation:super::super::tensor_remote::TensorAllocationDescriptor {location:f.arena.location().clone(),slot:0,generation:1,bytes:8}};
    // This admission-only fixture uses LocalTransport, not registered TE
    // memory. Supply its explicit staging arena; the peer never admits IO.
    f.scheduler.submit_tmp_remote_tensor(f.owner,1,1,address,vec![selector],vec!["remote".into()],f.arena.clone(),f.tmp.clone(),"test".into(),"token".into(),Some(f.arena.clone())).unwrap();
    f.scheduler.submit_tmp_tensor(f.owner,1,2,f.plan(Some(vec![vec![9;8]])),f.arena.clone(),f.tmp.clone()).unwrap();
    assert!(matches!(f.wait(2),TransferStatus::TensorReady {..}),"remote Busy must not occupy the sole worker");
    let status=f.wait(1);assert!(status.has_result());assert!(!matches!(status,TransferStatus::TensorReady {..}));
    peer.join().unwrap();assert_eq!(attempts.load(Ordering::SeqCst),3,"ordinary remote errors must not be replayed");
    f.scheduler.release_request(f.owner,1).unwrap();
    let until=Instant::now()+Duration::from_secs(5);while f.tmp.used_bytes()!=0 {assert!(Instant::now()<until);std::thread::yield_now();}
    let slots=f.backend.allocate_replicas(f.arena.location(),4096,4).unwrap();f.backend.free_replicas(&slots).unwrap();
}
impl Fixture {
    fn new()->Self {
        Self::with_budget(16384)
    }
    fn with_budget(max_active_bytes:usize)->Self {Self::with_output_budget(max_active_bytes,4096)}
    fn with_output_budget(max_active_bytes:usize,max_output_bytes:usize)->Self {
        let backend=Arc::new(LocalTransport::default());let location=Location {endpoint:"local".into(),epoch:1,pool:"tmp-native".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        backend.register_location(location.clone(),4,4096).unwrap();let arena=TensorArena::new(backend.clone(),location,4096).unwrap();
        let scheduler=PhysicalTransfers::new(1,Arc::new(ReplicaStore::new(backend.clone())),TransferLimits {workers:1,capacity:8,reserved_demand:1,max_records:64,max_active_bytes,aging_ms:100}).unwrap();
        let tmp=Arc::new(TmpParams::new(1,TmpLimits {capacity_bytes:16384,max_owners:8,max_outputs_per_owner:16,max_output_bytes,max_cache_entries:4}).unwrap());
        let weights=Arc::new(WeightShare::new(1,WeightLimits {capacity_bytes:16384,max_weights:8,max_weight_bytes:4096}).unwrap());
        let owner=scheduler.open_owner().unwrap();scheduler.bind_owner_resources(owner,|closed| {
            tmp.bind_owner(owner,closed.clone())?;weights.bind_owner(owner,closed)?;
            Ok(Arc::new(Resources {tmp:tmp.clone(),weights:weights.clone(),owner}))
        }).unwrap();
        Self {scheduler,backend,tmp,weights,arena,owner}
    }
    fn plan(&self,bytes:Option<Vec<Vec<u8>>>)->TmpTensorPlan {TmpTensorPlan {participants:1,location:self.arena.location().clone(),names:vec!["output".into()],specs:vec![TensorSpec::contiguous(Dtype::I64,vec![1])],bytes}}
    fn wait(&self,operation:u64)->TransferStatus {
        let until=Instant::now()+Duration::from_secs(5);
        loop {
            let reports=self.scheduler.poll_request(self.owner,1).unwrap();
            let status=reports.into_iter().find(|r|r.operation==operation).unwrap().status;
            if status.has_result() {return status;}
            assert!(Instant::now()<until,"tensor job did not complete");std::thread::sleep(Duration::from_millis(1));
        }
    }
}
#[test]
fn tensor_native_active_budget_survives_export_cancel_and_real_close() {
    let f=Fixture::with_budget(4096);
    let mut plan=f.plan(None);plan.specs=vec![TensorSpec::contiguous(Dtype::U8,vec![4096])];
    f.scheduler.submit_tmp_tensor(f.owner,1,1,plan.clone(),f.arena.clone(),f.tmp.clone()).unwrap();
    let (server,client)=UnixStream::pair().unwrap();
    let descriptor=f.scheduler.export_native_host(f.owner,1,1,RankComponent {rank:0,component:0},server).unwrap();
    let mut writer=unsafe {ImportedHostWrite::open(descriptor,client)}.unwrap();
    unsafe {writer.views()}.unwrap();
    assert_eq!(f.scheduler.shared.state.lock().bytes.active(),4096);
    assert!(matches!(f.scheduler.submit_tmp_tensor(f.owner,2,2,plan.clone(),f.arena.clone(),f.tmp.clone()),Err(DataFlowError::Exhausted(_))));
    f.scheduler.cancel_request(f.owner,1).unwrap();
    assert_eq!(f.scheduler.shared.state.lock().bytes.active(),4096);
    unsafe {writer.close()}.unwrap();assert!(matches!(f.wait(1),TransferStatus::Cancelled));
    assert_eq!(f.scheduler.shared.state.lock().bytes.active(),0);
    f.scheduler.submit_tmp_tensor(f.owner,2,3,plan,f.arena.clone(),f.tmp.clone()).unwrap();
    f.scheduler.cancel_request(f.owner,2).unwrap();
}
#[test]
fn tensor_unknown_keeps_budget_but_independent_remainder_can_progress() {
    let f=Fixture::with_budget(8192);
    let mut plan=f.plan(None);plan.specs=vec![TensorSpec::contiguous(Dtype::U8,vec![4096])];
    f.scheduler.submit_tmp_tensor(f.owner,1,1,plan,f.arena.clone(),f.tmp.clone()).unwrap();
    let (server,client)=UnixStream::pair().unwrap();
    let descriptor=f.scheduler.export_native_host(f.owner,1,1,RankComponent {rank:0,component:0},server).unwrap();
    let writer=unsafe {ImportedHostWrite::open(descriptor,client)}.unwrap();
    unsafe {writer.views()}.unwrap();drop(writer);
    let _=f.wait(1);assert_eq!(f.scheduler.quarantined_bytes(),4096);
    f.scheduler.submit_tmp_tensor(f.owner,2,2,f.plan(Some(vec![vec![7;8]])),f.arena.clone(),f.tmp.clone()).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        let status=f.scheduler.poll_request(f.owner,2).unwrap().remove(0).status;
        if status.has_result() {assert!(matches!(status,TransferStatus::TensorReady {..}));break;}
        assert!(Instant::now()<deadline);std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(f.scheduler.quarantined_bytes(),4096);
}
#[test]
fn tensor_scheduler_cache_query_and_reference_replay_use_canonical_operation_namespace() {
    let f=Fixture::new();f.scheduler.submit_tmp_tensor(f.owner,1,1,f.plan(Some(vec![vec![7;8]])),f.arena.clone(),f.tmp.clone()).unwrap();
    assert!(matches!(f.wait(1),TransferStatus::TensorReady {..}));
    let cache=TmpTensorMutation::Cache {items:vec![crate::tmp_param::CachePublication {name:"output".into(),key:"k".into(),aux:Some(serde_json::json!("aux"))}]};
    f.scheduler.submit_tmp_mutation(f.owner,1,2,cache.clone(),f.tmp.clone()).unwrap();assert!(matches!(f.wait(2),TransferStatus::TensorReady {..}));
    f.scheduler.submit_tmp_mutation(f.owner,1,2,cache,f.tmp.clone()).unwrap();
    let query=TmpTensorMutation::Query {items:vec![(crate::tmp_param::CacheQuery {name:"hit".into(),key:"k".into(),preferred_pools:vec![]},f.plan(None).specs.remove(0)),
        (crate::tmp_param::CacheQuery {name:"miss".into(),key:"absent".into(),preferred_pools:vec![]},TensorSpec::contiguous(Dtype::I64,vec![1]))]};
    f.scheduler.submit_tmp_mutation(f.owner,1,3,query.clone(),f.tmp.clone()).unwrap();
    let TransferStatus::TensorReady {receipt:first,..}=f.wait(3) else {panic!("query did not commit")};
    assert!(first.cache_hits[0].hit);assert!(!first.cache_hits[1].hit);
    f.scheduler.submit_tmp_mutation(f.owner,1,3,query,f.tmp.clone()).unwrap();
    let TransferStatus::TensorReady {receipt:retry,..}=f.wait(3) else {panic!("query replay did not commit")};
    assert_eq!(serde_json::to_value(first).unwrap(),serde_json::to_value(retry).unwrap());assert_eq!(f.tmp.used_bytes(),4096);
    assert!(f.scheduler.submit_tmp_tensor(f.owner,1,3,f.plan(None),f.arena.clone(),f.tmp.clone()).is_err());
    f.scheduler.release_request(f.owner,1).unwrap();
    assert_eq!(f.tmp.clear_cache(),1);assert_eq!(f.tmp.used_bytes(),0);
}
#[test]
fn tensor_scheduler_weight_producer_rejects_wrong_owner_and_layout_before_allocation() {
    let f=Fixture::new();let token=f.weights.try_tensor_load_lock(f.owner,f.arena.location()).unwrap();
    let key=TensorWeightKey {key:WeightKey {model:"m".into(),revision:"r".into(),tensor:"x".into()},location:f.arena.location().clone()};
    let spec=TensorSpec::contiguous(Dtype::U8,vec![8]);let ticket=f.weights.begin_tensor(token,key.clone(),spec.clone(),&f.arena).unwrap();
    let mut plan=WeightTensorPlan {key:key.clone(),ticket,spec:TensorSpec::contiguous(Dtype::U8,vec![4]),bytes:None};
    assert!(f.scheduler.submit_weight_tensor(f.owner,1,1,plan.clone(),f.arena.clone(),f.weights.clone()).is_err());
    plan.spec=spec;
    let other=f.scheduler.open_owner().unwrap();
    assert!(f.scheduler.submit_weight_tensor(other,1,1,plan,f.arena.clone(),f.weights.clone()).is_err());
    let slots=f.backend.allocate_replicas(f.arena.location(),4096,4).unwrap();f.backend.free_replicas(&slots).unwrap();
    assert_eq!(f.weights.used_bytes(),4096);
}
#[test]
fn tensor_scheduler_cancel_unexposed_weight_releases_loading_ticket_and_capacity() {
    let f=Fixture::new();let token=f.weights.try_tensor_load_lock(f.owner,f.arena.location()).unwrap();
    let key=TensorWeightKey {key:WeightKey {model:"m".into(),revision:"r".into(),tensor:"x".into()},location:f.arena.location().clone()};
    let spec=TensorSpec::contiguous(Dtype::U8,vec![8]);let ticket=f.weights.begin_tensor(token,key.clone(),spec.clone(),&f.arena).unwrap();
    f.scheduler.submit_weight_tensor(f.owner,1,1,WeightTensorPlan {key:key.clone(),ticket,spec:spec.clone(),bytes:None},f.arena.clone(),f.weights.clone()).unwrap();
    f.scheduler.cancel_request(f.owner,1).unwrap();assert!(matches!(f.wait(1),TransferStatus::Cancelled));
    let deadline=Instant::now()+Duration::from_secs(5);
    while f.weights.used_bytes()!=0 {assert!(Instant::now()<deadline);std::thread::yield_now();}
    assert!(f.weights.tensor_status(&key,&spec).is_err());
    let slots=f.backend.allocate_replicas(f.arena.location(),4096,4).unwrap();f.backend.free_replicas(&slots).unwrap();
    f.weights.begin_tensor(token,key,spec,&f.arena).unwrap();
}
#[test]
fn tensor_scheduler_host_ipc_producer_reader_real_close_and_operation_replay() {
    let f=Fixture::new();let plan=f.plan(None);
    f.scheduler.submit_tmp_tensor(f.owner,1,1,plan.clone(),f.arena.clone(),f.tmp.clone()).unwrap();
    assert_eq!(f.tmp.used_bytes(),4096,"unpublished native producers already own physical capacity");
    f.scheduler.submit_tmp_tensor(f.owner,1,1,plan,f.arena.clone(),f.tmp.clone()).unwrap();
    assert_eq!(f.scheduler.poll_request(f.owner,1).unwrap().len(),1);
    let (server,client)=UnixStream::pair().unwrap();
    let descriptor=f.scheduler.export_native_host(f.owner,1,1,RankComponent {rank:0,component:0},server).unwrap();
    let mut writer=unsafe {ImportedHostWrite::open(descriptor,client)}.unwrap();
    let view=unsafe {writer.views()}.unwrap()[0];unsafe {std::ptr::copy_nonoverlapping(42i64.to_le_bytes().as_ptr(),view.address as *mut u8,8);}
    let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    assert!(f.tmp.acquire_tensor(&scope,"output").is_err());
    unsafe {writer.close()}.unwrap();assert!(matches!(f.wait(1),TransferStatus::TensorReady {..}));
    assert_eq!(f.tmp.acquire_tensor(&scope,"output").unwrap().read_bytes().unwrap(),42i64.to_le_bytes());
    f.scheduler.submit_tmp_tensor_reader(f.owner,1,2,vec!["output".into()],f.arena.clone(),f.tmp.clone()).unwrap();
    let (server,client)=UnixStream::pair().unwrap();let descriptor=f.scheduler.export_native_host(f.owner,1,2,RankComponent {rank:0,component:0},server).unwrap();
    assert!(descriptor.read_only);let mut reader=unsafe {ImportedHostRead::open(descriptor,client)}.unwrap();
    let view=unsafe {reader.views()}.unwrap()[0];assert_eq!(unsafe {std::slice::from_raw_parts(view.address as *const u8,8)},42i64.to_le_bytes());
    f.scheduler.cancel_request(f.owner,1).unwrap();
    assert!(f.backend.allocate_replicas(f.arena.location(),4096,4).is_err());
    unsafe {reader.close()}.unwrap();assert!(matches!(f.wait(2),TransferStatus::Cancelled));
    // Terminal status is published before the worker drops its last native
    // guard. Observe actual allocator reclamation, not the status alone.
    let deadline=Instant::now()+Duration::from_secs(5);
    while f.backend.pool_usage(f.arena.location()).unwrap().available!=4 {assert!(Instant::now()<deadline);std::thread::yield_now();}
    let all=f.backend.allocate_replicas(f.arena.location(),4096,4).unwrap();f.backend.free_replicas(&all).unwrap();
    assert_eq!(f.tmp.used_bytes(),0);f.scheduler.release_request(f.owner,1).unwrap();
}
#[test]
fn tensor_scheduler_host_eof_is_unknown_and_never_publishes_or_reuses_slot() {
    let f=Fixture::new();f.scheduler.submit_tmp_tensor(f.owner,1,1,f.plan(None),f.arena.clone(),f.tmp.clone()).unwrap();
    let (server,client)=UnixStream::pair().unwrap();let descriptor=f.scheduler.export_native_host(f.owner,1,1,RankComponent {rank:0,component:0},server).unwrap();
    let writer=unsafe {ImportedHostWrite::open(descriptor,client)}.unwrap();drop(writer);
    assert!(matches!(f.wait(1),TransferStatus::Failed {quarantined:true,..}));
    let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);assert!(f.tmp.acquire_tensor(&scope,"output").is_err());
    assert!(f.backend.allocate_replicas(f.arena.location(),4096,4).is_err());
    f.scheduler.cancel_request(f.owner,1).unwrap();assert!(!f.scheduler.release_request(f.owner,1).unwrap());
}
#[test]
fn tensor_scheduler_weight_host_ipc_ready_survives_loader_owner_exit() {
    let f=Fixture::new();let token=f.weights.try_tensor_load_lock(f.owner,f.arena.location()).unwrap();
    let key=TensorWeightKey {key:WeightKey {model:"same-checkpoint".into(),revision:"r".into(),tensor:"shared-y".into()},location:f.arena.location().clone()};
    let spec=TensorSpec::contiguous(Dtype::F32,vec![2]);let ticket=f.weights.begin_tensor(token,key.clone(),spec.clone(),&f.arena).unwrap();
    let plan=WeightTensorPlan {key:key.clone(),ticket,spec:spec.clone(),bytes:None};
    f.scheduler.submit_weight_tensor(f.owner,1,1,plan,f.arena.clone(),f.weights.clone()).unwrap();
    let (server,client)=UnixStream::pair().unwrap();let descriptor=f.scheduler.export_native_host(f.owner,1,1,RankComponent {rank:0,component:0},server).unwrap();
    let mut writer=unsafe {ImportedHostWrite::open(descriptor,client)}.unwrap();let view=unsafe {writer.views()}.unwrap()[0];
    unsafe {std::ptr::copy_nonoverlapping([1u8;8].as_ptr(),view.address as *mut u8,8);writer.close().unwrap();}
    assert!(matches!(f.wait(1),TransferStatus::TensorReady {..}));let lease=f.weights.acquire_tensor(&key,&spec).unwrap();
    f.scheduler.close_owner(f.owner).unwrap();assert_eq!(lease.tensor().read().unwrap(),vec![1;8]);
    assert_eq!(f.weights.acquire_tensor(&key,&spec).unwrap().tensor().read().unwrap(),vec![1;8]);
}

#[test]
fn parked_native_readers_do_not_starve_tier_backup_admission() {
    use crate::global_param::transfers::{TierMaintenance,TierPolicy};
    use crate::memory::FileDurability;
    let f=Fixture::with_budget(4096);
    f.scheduler.submit_tmp_tensor(f.owner,1,1,f.plan(Some(vec![vec![7;8]])),f.arena.clone(),f.tmp.clone()).unwrap();
    assert!(matches!(f.wait(1),TransferStatus::TensorReady {..}));
    let mut readers=Vec::new();
    for operation in 2..=13 {
        f.scheduler.submit_tmp_tensor_reader(f.owner,1,operation,vec!["output".into()],f.arena.clone(),f.tmp.clone()).unwrap();
        let (server,client)=UnixStream::pair().unwrap();
        let descriptor=f.scheduler.export_native_host(f.owner,1,operation,RankComponent {rank:0,component:0},server).unwrap();
        readers.push(unsafe {ImportedHostRead::open(descriptor,client)}.unwrap());
    }
    assert!(f.scheduler.shared.state.lock().queue.len()>f.scheduler.shared.limits.capacity);
    let hot=ReplicaKey {layout:"full".into(),location:Location {pool:"backup-hot".into(),..f.arena.location().clone()}};
    let cold=ReplicaKey {layout:"full".into(),location:Location {pool:"backup-file".into(),storage:StorageMedium::File {volume:"backup".into()},..hot.location.clone()}};
    let directory=tempfile::tempdir().unwrap();
    f.backend.register_location(hot.location.clone(),4,8).unwrap();
    f.backend.register_temporary_file_location(cold.location.clone(),directory.path(),4,8,FileDurability::SyncData).unwrap();
    let page=PageIdentity {parameter:"backup".into(),revision:"r".into(),schema:"s".into(),component:"state".into(),page_id:1};drop(omni_native_runtime::task::block_on(f.scheduler.shared.store.initialize(&page,&hot,&[19;8])).unwrap());
    let tiers=TierMaintenance::new(vec![TierPolicy {watermark_enabled:true,source:hot.clone(),target:cold.clone(),high_percent:20,low_percent:10,batch_pages:1}]).unwrap();
    assert_eq!(tiers.tick_with_foreground(&f.scheduler,true).unwrap().queued,1);
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        tiers.tick_with_foreground(&f.scheduler,true).unwrap();
        if let Ok(lease)=f.scheduler.shared.store.acquire(&page,&cold) {
            assert_eq!(lease.read().unwrap(),vec![19;8]);break;
        }
        assert!(Instant::now()<deadline,"parked readers starved background transfer");
        std::thread::sleep(Duration::from_millis(2));
    }
    // The backup did not close or consume the unrelated physical readers.
    assert_eq!(f.scheduler.shared.state.lock().queue.native.len(),12);
    for reader in &mut readers {unsafe {reader.close()}.unwrap();}
    for operation in 2..=13 {assert!(f.wait(operation).has_result());}
    f.scheduler.cancel_request(f.owner,1).unwrap();
    f.tmp.release_request(f.owner,1).unwrap();
    f.scheduler.release_request(f.owner,1).unwrap();
}

#[test]
fn parked_native_readers_preserve_execution_admission_and_record_bound() {
    let f=Fixture::with_budget(4096);
    f.scheduler.submit_tmp_tensor(f.owner,1,1,f.plan(Some(vec![vec![7;8]])),f.arena.clone(),f.tmp.clone()).unwrap();
    assert!(matches!(f.wait(1),TransferStatus::TensorReady {..}));
    let mut readers=Vec::new();
    // More real, exported readers than the execution admission watermark (8).
    // All read the same immutable allocation; each remains physically pinned.
    for operation in 2..=13 {
        f.scheduler.submit_tmp_tensor_reader(f.owner,1,operation,vec!["output".into()],f.arena.clone(),f.tmp.clone()).unwrap();
        let (server,client)=UnixStream::pair().unwrap();
        let descriptor=f.scheduler.export_native_host(f.owner,1,operation,RankComponent {rank:0,component:0},server).unwrap();
        readers.push(unsafe {ImportedHostRead::open(descriptor,client)}.unwrap());
    }
    {
        let state=f.scheduler.shared.state.lock();
        assert_eq!(state.queue.len(),12);assert_eq!(state.queue.native.len(),12);
        assert!(state.queue.runnable.iter().next().is_none(),"physical readers must not consume executable scans");
        assert_eq!(state.admission_load(),0);assert_eq!(state.bytes.active(),0);
    }
    // Ordinary work can complete while every native read is still alive.
    let mut progress=f.plan(Some(vec![vec![9;8]]));progress.names=vec!["progress".into()];
    f.scheduler.submit_tmp_tensor(f.owner,1,14,progress,f.arena.clone(),f.tmp.clone()).unwrap();
    assert!(matches!(f.wait(14),TransferStatus::TensorReady {..}));
    for operation in 15..=64 {
        f.scheduler.submit_tmp_tensor_reader(f.owner,1,operation,vec!["output".into()],f.arena.clone(),f.tmp.clone()).unwrap();
    }
    let next=f.scheduler.shared.state.lock().next;
    let error=f.scheduler.submit_tmp_tensor_reader(f.owner,1,65,vec!["output".into()],f.arena.clone(),f.tmp.clone()).unwrap_err();
    assert!(matches!(error,DataFlowError::Exhausted(ref message) if message.contains("records_full=true")),"{error}");
    assert_eq!(f.scheduler.shared.state.lock().next,next);
    f.scheduler.cancel_request(f.owner,1).unwrap();
    assert!(f.backend.allocate_replicas(f.arena.location(),4096,4).is_err(),"cancellation is not a physical close");
    for reader in &mut readers {unsafe {reader.close()}.unwrap();}
    for operation in 2..=64 {assert!(f.wait(operation).has_result());}
    let deadline=Instant::now()+Duration::from_secs(5);
    while f.backend.pool_usage(f.arena.location()).unwrap().available!=4 {
        assert!(Instant::now()<deadline,"native grants did not drain");std::thread::yield_now();
    }
    f.scheduler.release_request(f.owner,1).unwrap();
}


#[test]
#[ignore = "explicit release-mode borrowed versus owned fence inspection benchmark"]
fn benchmark_native_fence_inspection() {
    use std::hint::black_box;
    let f=Fixture::new();
    f.scheduler.submit_tmp_tensor(f.owner,1,1,f.plan(Some(vec![vec![7;8]])),f.arena.clone(),f.tmp.clone()).unwrap();
    assert!(matches!(f.wait(1),TransferStatus::TensorReady {..}));
    f.scheduler.submit_tmp_tensor_reader(f.owner,1,2,vec!["output".into()],f.arena.clone(),f.tmp.clone()).unwrap();
    let (server,client)=UnixStream::pair().unwrap();
    let descriptor=f.scheduler.export_native_host(f.owner,1,2,RankComponent {rank:0,component:0},server).unwrap();
    let mut reader=unsafe {ImportedHostRead::open(descriptor,client)}.unwrap();
    {
        let state=f.scheduler.shared.state.lock();
        assert_eq!(state.queue.len(),1);
        let job=&state.jobs[state.queue.first().unwrap()];
        let plan=&job.pending.as_ref().unwrap().plan;
        assert!(matches!(plan,WorkPlan::Tensor(_)));
        assert!(!plan.native_ready());assert!(plan.owns_producer());
        for sample in 0..20 {
            for variant in [sample%2,1-sample%2] {
                let start=Instant::now();
                for _ in 0..100000 {
                    let plan=black_box(plan);
                    let result=if variant==0 {
                        // Previous Tensor inspection: two owned snapshots,
                        // neither escapes this boolean query pair.
                        (plan.native_events().is_none_or(|events|events.ready()),plan.native_events().is_some())
                    } else {(plan.native_ready(),plan.owns_producer())};
                    black_box(result);
                }
                println!("sample={sample} variant={variant} ns={}",start.elapsed().as_nanos() as f64/100000.0);
            }
        }
    }
    unsafe {reader.close()}.unwrap();assert!(f.wait(2).has_result());
    f.scheduler.release_request(f.owner,1).unwrap();
}

#[test]
fn tensor_native_capacity_wait_resumes_after_physical_free_without_resubmission() {
    let f=Fixture::new();
    let occupied=f.backend.allocate_replicas(f.arena.location(),4096,4).unwrap();
    let plan=f.plan(None);
    f.scheduler.submit_tmp_tensor(f.owner,1,1,plan.clone(),f.arena.clone(),f.tmp.clone()).unwrap();
    f.scheduler.submit_tmp_tensor(f.owner,1,1,plan,f.arena.clone(),f.tmp.clone()).unwrap();
    assert_eq!(f.scheduler.poll_request(f.owner,1).unwrap().len(),1);
    assert!(matches!(f.scheduler.tensor_producer_layout(f.owner,1,1),Err(DataFlowError::Busy(_))));
    use std::future::Future;
    let mut observer=Box::pin(f.scheduler.wait_tensor_producer_layout(f.owner,1,1));
    let mut context=std::task::Context::from_waker(std::task::Waker::noop());
    assert!(observer.as_mut().poll(&mut context).is_pending(),"no grant may be invented while the pool is full");
    assert_eq!(f.tmp.used_bytes(),0);
    f.backend.free_replicas(&occupied).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    let views=loop {
        if let Poll::Ready(result)=observer.as_mut().poll(&mut context) {break result.unwrap();}
        assert!(Instant::now()<deadline,"physical free must wake the original admitted producer");
        std::thread::sleep(Duration::from_millis(1));
    };
    assert_eq!(views.len(),1);
    let (server,client)=UnixStream::pair().unwrap();
    let descriptor=f.scheduler.export_native_host(f.owner,1,1,RankComponent {rank:0,component:0},server).unwrap();
    let mut writer=unsafe {ImportedHostWrite::open(descriptor,client)}.unwrap();
    let view=unsafe {writer.views()}.unwrap()[0];
    unsafe {std::ptr::copy_nonoverlapping(42i64.to_le_bytes().as_ptr(),view.address as *mut u8,8);writer.close().unwrap();}
    assert!(matches!(f.wait(1),TransferStatus::TensorReady {..}));
    let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    assert_eq!(f.tmp.acquire_tensor(&scope,"output").unwrap().read_bytes().unwrap(),42i64.to_le_bytes());
}

#[test]
fn tensor_native_capacity_wait_cancels_without_a_grant_or_late_allocation() {
    let f=Fixture::new();
    let occupied=f.backend.allocate_replicas(f.arena.location(),4096,4).unwrap();
    f.scheduler.submit_tmp_tensor(f.owner,1,1,f.plan(None),f.arena.clone(),f.tmp.clone()).unwrap();
    f.scheduler.cancel_request(f.owner,1).unwrap();
    assert!(matches!(f.wait(1),TransferStatus::Cancelled));
    assert!(matches!(omni_native_runtime::task::block_on(
        f.scheduler.wait_tensor_producer_layout(f.owner,1,1)),Err(DataFlowError::Cancelled)));
    f.backend.free_replicas(&occupied).unwrap();
    let all=f.backend.allocate_replicas(f.arena.location(),4096,4).unwrap();
    assert_eq!(f.tmp.used_bytes(),0);
    f.backend.free_replicas(&all).unwrap();
}

#[test]
fn tensor_native_competing_growth_does_not_park_both_holders_forever() {
    let f=Fixture::with_output_budget(16384,16384);
    for request in [1,2] {
        f.scheduler.submit_tmp_tensor(f.owner,request,1,{let mut p=f.plan(Some(vec![vec![7;8192]]));p.specs=vec![TensorSpec::contiguous(Dtype::U8,vec![8192])];p},f.arena.clone(),f.tmp.clone()).unwrap();
        let deadline=Instant::now()+Duration::from_secs(5);
        loop {
            if f.scheduler.poll_request(f.owner,request).unwrap()[0].status.has_result() {break;}
            assert!(Instant::now()<deadline);std::thread::yield_now();
        }
    }
    for request in [1,2] {
        let mut plan=f.plan(None);plan.names=vec!["growth".into()];
        f.scheduler.submit_tmp_tensor(f.owner,request,2,plan,f.arena.clone(),f.tmp.clone()).unwrap();
    }
    let deadline=Instant::now()+Duration::from_secs(5);
    let failed=loop {
        let failed=[1,2].into_iter().find(|request|f.scheduler.poll_request(f.owner,*request).unwrap().iter()
            .any(|report|report.operation==2 && matches!(&report.status,TransferStatus::Failed {..})));
        if let Some(request)=failed {break request;}
        assert!(Instant::now()<deadline,"competing holders must not both wait indefinitely");std::thread::yield_now();
    };
    f.scheduler.cancel_request(f.owner,failed).unwrap();f.tmp.release_request(f.owner,failed).unwrap();
    let survivor=3-failed;
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        match f.scheduler.tensor_producer_layout(f.owner,survivor,2) {
            Ok(views)=>{assert_eq!(views.len(),1);break;},
            Err(DataFlowError::Busy(_))=>{},Err(error)=>panic!("survivor failed: {error}")}
        assert!(Instant::now()<deadline);std::thread::yield_now();
    }
    f.scheduler.cancel_request(f.owner,survivor).unwrap();
}

#[test]
fn tensor_native_growth_keeps_waiting_when_other_requests_can_release_enough_space() {
    let f=Fixture::new();
    f.scheduler.request_scopes(&[(f.owner,10)]).unwrap();
    f.scheduler.begin_request_children(f.owner,10,&[(1,"first".into()),(2,"second".into())]).unwrap();
    for request in [1,2] {
        f.scheduler.submit_tmp_tensor(f.owner,request,1,f.plan(Some(vec![vec![7;8]])),f.arena.clone(),f.tmp.clone()).unwrap();
        let deadline=Instant::now()+Duration::from_secs(5);
        loop {
            if f.scheduler.poll_request(f.owner,request).unwrap()[0].status.has_result() {break;}
            assert!(Instant::now()<deadline);std::thread::yield_now();
        }
    }
    // Multiple names for the same physical allocation must not inflate the
    // blocked holders' byte count into a false admission cycle.
    for request in [1,2] {
        f.scheduler.submit_tmp_mutation(f.owner,request,7,TmpTensorMutation::Share {
            targets:vec![TensorRefTarget {owner:f.owner,request,names:vec![("output".into(),"alias".into())]}],moving:false},f.tmp.clone()).unwrap();
        let deadline=Instant::now()+Duration::from_secs(5);
        loop {
            if f.scheduler.poll_request(f.owner,request).unwrap().iter().any(|r|r.operation==7 && r.status.has_result()) {break;}
            assert!(Instant::now()<deadline);std::thread::yield_now();
        }
    }
    let occupied=f.backend.allocate_replicas(f.arena.location(),4096,2).unwrap();
    for request in [1,2] {
        let mut plan=f.plan(None);plan.names=vec!["growth".into()];
        f.scheduler.submit_tmp_tensor(f.owner,request,2,plan,f.arena.clone(),f.tmp.clone()).unwrap();
    }
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        let reports=[1,2].map(|request|f.scheduler.poll_request(f.owner,request).unwrap().into_iter().find(|r|r.operation==2).unwrap());
        assert!(reports.iter().all(|r|!r.status.has_result()),"releasable outsider capacity must not be treated as a cycle");
        if reports.iter().all(|r|matches!(r.status,TransferStatus::WaitingCapacity)) {break;}
        assert!(Instant::now()<deadline);std::thread::yield_now();
    }
    f.backend.free_replicas(&occupied).unwrap();
    for request in [1,2] {
        let deadline=Instant::now()+Duration::from_secs(5);
        loop {
            match f.scheduler.tensor_producer_layout(f.owner,request,2) {
                Ok(views)=>{assert_eq!(views.len(),1);break;},
                Err(DataFlowError::Busy(_))=>{},Err(error)=>panic!("waiter failed: {error}")}
            assert!(Instant::now()<deadline);std::thread::yield_now();
        }
        f.scheduler.cancel_request(f.owner,request).unwrap();
    }
}

#[test]
fn tensor_native_smaller_waiter_can_finish_before_larger_holder_grows() {
    let f=Fixture::with_output_budget(16384,16384);
    for (request,bytes) in [(1,8192),(2,4096)] {
        let mut plan=f.plan(Some(vec![vec![7;bytes]]));plan.specs=vec![TensorSpec::contiguous(Dtype::U8,vec![bytes])];
        f.scheduler.submit_tmp_tensor(f.owner,request,1,plan,f.arena.clone(),f.tmp.clone()).unwrap();
        let deadline=Instant::now()+Duration::from_secs(5);
        loop {
            if f.scheduler.poll_request(f.owner,request).unwrap()[0].status.has_result() {break;}
            assert!(Instant::now()<deadline);std::thread::yield_now();
        }
    }
    let occupied=f.backend.allocate_replicas(f.arena.location(),4096,1).unwrap();
    for (request,bytes) in [(2,4096),(1,8192)] {
        let mut plan=f.plan(None);plan.names=vec!["growth".into()];plan.specs=vec![TensorSpec::contiguous(Dtype::U8,vec![bytes])];
        f.scheduler.submit_tmp_tensor(f.owner,request,2,plan,f.arena.clone(),f.tmp.clone()).unwrap();
        let deadline=Instant::now()+Duration::from_secs(5);
        loop {
            let status=f.scheduler.poll_request(f.owner,request).unwrap().into_iter().find(|r|r.operation==2).unwrap().status;
            assert!(!status.has_result(),"the smaller peer can progress when outsider capacity is released: {status:?}");
            if matches!(status,TransferStatus::WaitingCapacity) {break;}
            assert!(Instant::now()<deadline);std::thread::yield_now();
        }
    }
    f.backend.free_replicas(&occupied).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        if f.scheduler.tensor_producer_layout(f.owner,2,2).is_ok() {break;}
        assert!(Instant::now()<deadline);std::thread::yield_now();
    }
    f.scheduler.cancel_request(f.owner,2).unwrap();f.tmp.release_request(f.owner,2).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        match f.scheduler.tensor_producer_layout(f.owner,1,2) {
            Ok(_)=>break,Err(DataFlowError::Busy(_))=>{},Err(error)=>panic!("large waiter failed: {error}")}
        assert!(Instant::now()<deadline);std::thread::yield_now();
    }
    f.scheduler.cancel_request(f.owner,1).unwrap();
}

#[test]
fn joined_tensor_private_allocation_reuses_views_and_waits_for_all_participants() {
    let f=Fixture::with_budget(4096);let mut plan=f.plan(None);plan.participants=2;
    f.scheduler.submit_tmp_tensor(f.owner,1,1,plan.clone(),f.arena.clone(),f.tmp.clone()).unwrap();
    // Replay preserves the same original allocation; participant coverage is
    // part of that operation's identity and may not be silently changed.
    f.scheduler.submit_tmp_tensor(f.owner,1,1,plan.clone(),f.arena.clone(),f.tmp.clone()).unwrap();
    plan.participants=3;
    assert!(f.scheduler.submit_tmp_tensor(f.owner,1,1,plan,f.arena.clone(),f.tmp.clone()).is_err());
    let mut peers=Vec::new();
    for rank in 0..2 {
        let (server,client)=UnixStream::pair().unwrap();
        let descriptor=f.scheduler.export_native_host(f.owner,1,1,RankComponent {rank,component:0},server).unwrap();
        peers.push(unsafe {ImportedHostWrite::open(descriptor,client)}.unwrap());
    }
    let (server,_client)=UnixStream::pair().unwrap();
    assert!(f.scheduler.export_native_host(f.owner,1,1,RankComponent {rank:2,component:0},server).is_err());
    for value in 0u8..100 {
        unsafe {
            let view=&peers[0].views().unwrap()[0];std::ptr::write_bytes(view.address as *mut u8,value,8);
            let view=&peers[1].views().unwrap()[0];assert_eq!(std::slice::from_raw_parts(view.address as *const u8,8),&[value;8]);
        }
    }
    assert_eq!(f.tmp.used_bytes(),4096);assert_eq!(f.scheduler.shared.state.lock().bytes.active(),4096);
    unsafe {peers[0].close().unwrap();}
    assert!(f.tmp.acquire_tensor(&f.scheduler.request_scopes(&[(f.owner,1)]).unwrap()[0],"output").is_err());
    // Unrelated work cannot consume the private allocation's still-live budget.
    assert!(f.scheduler.submit_tmp_tensor(f.owner,2,2,f.plan(None),f.arena.clone(),f.tmp.clone()).is_err());
    unsafe {peers[1].close().unwrap();}
    assert!(matches!(f.wait(1),TransferStatus::TensorReady {..}));
    let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    {let tensor=f.tmp.acquire_tensor(&scope,"output").unwrap();assert_eq!(tensor.tensor().unwrap().read().unwrap(),vec![99;8]);}
    f.scheduler.release_request(f.owner,1).unwrap();
    assert_eq!(f.tmp.used_bytes(),0);
}

#[test]
fn joined_tensor_unknown_peer_still_drains_live_peer_and_preserves_charge() {
    let f=Fixture::with_budget(4096);let mut plan=f.plan(None);plan.participants=2;
    f.scheduler.submit_tmp_tensor(f.owner,1,1,plan,f.arena.clone(),f.tmp.clone()).unwrap();
    let mut peers=Vec::new();for rank in 0..2 {
        let (server,client)=UnixStream::pair().unwrap();
        let descriptor=f.scheduler.export_native_host(f.owner,1,1,RankComponent {rank,component:0},server).unwrap();
        peers.push(unsafe {ImportedHostWrite::open(descriptor,client)}.unwrap());
    }
    unsafe {peers[0].views().unwrap();peers[1].views().unwrap();}
    drop(peers.pop().unwrap());
    f.scheduler.cancel_request(f.owner,1).unwrap();
    let (events,waker)={let state=f.scheduler.shared.state.lock();let id=requests::operation_job(&state,f.owner,1,1).unwrap();
        (state.jobs[&id].pending.as_ref().unwrap().plan.native_events().unwrap().clone(),f.scheduler.shared.native_ready.waker(id))};
    // Observe with the canonical scheduler waker; a noop probe would replace
    // the actual IO completion subscription and strand the owner.
    events.poll_with(true,&mut crate::memory::PollContext {waker:&waker,sampling:false});assert!(!events.ready(),"unknown peer must not bypass the live peer's fence");
    assert_eq!(f.tmp.used_bytes(),4096);
    unsafe {peers[0].close().unwrap();}
    let _=f.wait(1);assert_eq!(f.scheduler.quarantined_bytes(),4096);
    assert_eq!(f.tmp.used_bytes(),4096);
}

#[test]
fn tensor_native_family_retained_sibling_cannot_self_wait_forever() {
    for upload in [false,true] {
    let f=Fixture::with_output_budget(32768,16384);
    f.scheduler.request_scopes(&[(f.owner,10)]).unwrap();
    f.scheduler.begin_request_children(f.owner,10,&[(1,"first".into()),(2,"second".into())]).unwrap();
    let mut first=f.plan(Some(vec![vec![7;12288]]));
    first.specs=vec![TensorSpec::contiguous(Dtype::U8,vec![12288])];
    f.scheduler.submit_tmp_tensor(f.owner,1,1,first,f.arena.clone(),f.tmp.clone()).unwrap();
    assert!(matches!(f.wait(1),TransferStatus::TensorReady {..}));
    // First sample has finished producing, but its caller still owns the output.
    // It is not a blocked waiter and must still count against family capacity.
    let mut second=f.plan(upload.then(||vec![vec![5;8192]]));second.specs=vec![TensorSpec::contiguous(Dtype::U8,vec![8192])];
    f.scheduler.submit_tmp_tensor(f.owner,2,1,second,f.arena.clone(),f.tmp.clone()).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        let status=f.scheduler.poll_request(f.owner,2).unwrap().remove(0).status;
        if status.has_result() {
            assert!(matches!(status,TransferStatus::Failed {..}),"{status:?}");
            assert!(format!("{status:?}").contains("request family retains"),"{status:?}");break;
        }
        assert!(Instant::now()<deadline,"family allocation waited on its own retained output");std::thread::yield_now();
    }
    f.scheduler.cancel_request(f.owner,10).unwrap();
    for request in [1,2,10] {f.tmp.release_request(f.owner,request).unwrap();}
    f.scheduler.release_request(f.owner,10).unwrap();
    assert_eq!(f.tmp.used_bytes(),0);
    let slots=f.backend.allocate_replicas(f.arena.location(),4096,4).unwrap();
    f.backend.free_replicas(&slots).unwrap();
    }
}

struct CountCleanup {scope:Arc<RequestScope>,count:Arc<std::sync::atomic::AtomicUsize>,fail:bool,before:Option<usize>}
impl super::super::RequestCleanup for CountCleanup {
    fn scope(&self)->&Arc<RequestScope> {&self.scope}
    fn identity(&self)->Result<serde_json::Value> {Ok(serde_json::json!({"cleanup":self.scope.request(),"fail":self.fail}))}
    fn close(&self)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<()>>+Send+'_>> {
        Box::pin(async move {
            let previous=self.count.fetch_add(1,Ordering::SeqCst);
            if self.before.is_some_and(|expected|previous!=expected) {return Err(DataFlowError::Stale("cleanup family order".into()));}
            if self.fail {Err(DataFlowError::Metadata("cleanup failure".into()))} else {Ok(())}
        })
    }
}
#[test]
fn request_cleanup_waits_for_cancelled_native_physical_fence() {
    let f=Fixture::new();let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    let count=Arc::new(std::sync::atomic::AtomicUsize::new(0));
    f.scheduler.submit_request_cleanup(f.owner,1,2,Arc::new(CountCleanup {scope,count:count.clone(),fail:false,before:None})).unwrap();
    f.scheduler.submit_tmp_tensor(f.owner,1,1,f.plan(None),f.arena.clone(),f.tmp.clone()).unwrap();
    let (server,client)=UnixStream::pair().unwrap();
    let descriptor=f.scheduler.export_native_host(f.owner,1,1,RankComponent {rank:0,component:0},server).unwrap();
    let mut writer=unsafe {ImportedHostWrite::open(descriptor,client)}.unwrap();
    unsafe {writer.views()}.unwrap();
    assert!(!f.scheduler.release_request(f.owner,1).unwrap());
    assert_eq!(count.load(Ordering::SeqCst),0,"cleanup cannot precede outstanding physical IO");
    unsafe {writer.close()}.unwrap();
    let until=Instant::now()+Duration::from_secs(5);
    while !f.scheduler.release_request(f.owner,1).unwrap() {
        assert!(Instant::now()<until,"mandatory cleanup did not retire");std::thread::yield_now();
    }
    assert_eq!(count.load(Ordering::SeqCst),1);
}
#[test]
fn request_cleanup_failure_preserves_original_owner_and_error() {
    let f=Fixture::new();let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    let count=Arc::new(std::sync::atomic::AtomicUsize::new(0));
    f.scheduler.submit_request_cleanup(f.owner,1,1,Arc::new(CountCleanup {scope,count:count.clone(),fail:true,before:None})).unwrap();
    assert!(!f.scheduler.release_request(f.owner,1).unwrap());
    assert!(matches!(f.wait(1),TransferStatus::Failed {quarantined:true,..}));
    assert!(!f.scheduler.release_request(f.owner,1).unwrap());
    assert_eq!(count.load(Ordering::SeqCst),1);
}

#[test]
fn request_cleanup_owner_close_drains_children_before_parent() {
    let f=Fixture::new();let parent=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    f.scheduler.begin_request_children(f.owner,1,&[(2,"child".into())]).unwrap();
    let child=f.scheduler.request_scopes(&[(f.owner,2)]).unwrap().remove(0);
    let count=Arc::new(std::sync::atomic::AtomicUsize::new(0));
    for (request,scope,before) in [(1,parent,1),(2,child,0)] {
        f.scheduler.submit_request_cleanup(f.owner,request,1,Arc::new(CountCleanup {
            scope,count:count.clone(),fail:false,before:Some(before)})).unwrap();
    }
    f.scheduler.close_owner(f.owner).unwrap();
    let until=Instant::now()+Duration::from_secs(5);
    while !f.scheduler.request_retired(f.owner,1) {
        assert!(Instant::now()<until,"owner cleanup did not drain children before parent");std::thread::yield_now();
    }
    assert_eq!(count.load(Ordering::SeqCst),2);
}

#[test]
fn tensor_remote_source_preparation_is_owned_by_original_job_after_admission() {
    let f=Fixture::new();
    f.scheduler.submit_tmp_tensor(f.owner,1,1,f.plan(Some(vec![vec![7;8]])),f.arena.clone(),f.tmp.clone()).unwrap();
    assert!(matches!(f.wait(1),TransferStatus::TensorReady {..}));
    let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    let lease=f.tmp.acquire_tensor(&scope,"output").unwrap();let tensor=lease.tensor().unwrap();
    let a=tensor.allocation();
    let selector=super::super::tensor_remote::RemoteTensorSelector::Tmp {
        owner:f.owner,request:1,name:"output".into(),binding:lease.binding.clone(),spec:tensor.spec().clone(),
        allocation:super::super::tensor_remote::TensorAllocationDescriptor {location:a.location.clone(),slot:a.slot,generation:a.generation,bytes:a.bytes},
        compact:false,slice:None};
    // LocalTransport deliberately has no registered remote export engine.
    // This physical preparation failure belongs to the admitted original job,
    // not synchronous submission-time IO outside its cancellation/budget scope.
    f.scheduler.submit_remote_tensor_source(f.owner,1,2,vec![selector],f.tmp.clone(),f.weights.clone(),Some(f.arena.clone())).unwrap();
    assert!(matches!(f.wait(2),TransferStatus::Failed {quarantined:false,..}));
    assert_eq!(tensor.read().unwrap(),vec![7;8]);
    let state=f.scheduler.shared.state.lock();let id=requests::operation_job(&state,f.owner,1,2).unwrap();
    assert!(state.jobs[&id].native_reader);
}

#[test]
fn completed_subview_remote_selector_uses_compacted_wire_bounds_and_checks_mode() {
    let f=Fixture::new();
    let parent_spec=TensorSpec::contiguous(Dtype::U8,vec![16]);
    let mut plan=f.plan(None);plan.specs=vec![parent_spec];
    f.scheduler.submit_tmp_tensor(f.owner,1,1,plan,f.arena.clone(),f.tmp.clone()).unwrap();
    let (server,client)=UnixStream::pair().unwrap();
    let descriptor=f.scheduler.export_native_host(f.owner,1,1,RankComponent {rank:0,component:0},server).unwrap();
    let mut writer=unsafe {ImportedHostWrite::open(descriptor,client)}.unwrap();
    unsafe {let views=writer.views().unwrap();std::ptr::write_bytes(views[0].address as *mut u8,5,16);}
    let mut slice_spec=TensorSpec::contiguous(Dtype::U8,vec![4]);slice_spec.offset=6;
    let snapshot=unsafe {f.scheduler.publish_completed_tensor(f.owner,1,1,2,0,"slice-snap".into(),slice_spec.clone())}.unwrap();
    assert!(snapshot.views[0].compact);
    let alloc=&snapshot.views[0].allocation;
    let desc=super::super::tensor_remote::TensorAllocationDescriptor {
        location:alloc.location.clone(),slot:alloc.slot,generation:alloc.generation,bytes:alloc.bytes};
    let non_compact=super::super::tensor_remote::RemoteTensorSelector::Tmp {
        owner:f.owner,request:1,name:"slice-snap".into(),binding:snapshot.bindings[0].clone(),
        spec:slice_spec.clone(),allocation:desc.clone(),compact:false,slice:None};
    assert!(f.scheduler.resolve_tensor_sources(&[non_compact],&f.tmp,&f.weights).is_err());
    let compact=super::super::tensor_remote::RemoteTensorSelector::Tmp {
        owner:f.owner,request:1,name:"slice-snap".into(),binding:snapshot.bindings[0].clone(),
        spec:slice_spec,allocation:desc,compact:true,slice:None};
    assert_eq!(compact.transfer_bytes().unwrap(),4);
    assert_eq!(compact.transfer_spec(),TensorSpec::contiguous(Dtype::U8,vec![4]));
    assert_eq!(f.scheduler.resolve_tensor_sources(&[compact],&f.tmp,&f.weights).unwrap().len(),1);
    unsafe {writer.close()}.unwrap();
    assert!(matches!(f.wait(1),TransferStatus::TensorReady {..}));
}

#[test]
fn subslice_remote_selector_and_local_sliced_copy_transfer_exact_row_shards() {
    let f=Fixture::new();
    let parent_spec=TensorSpec::contiguous(Dtype::U8,vec![8,4]);
    let mut payload=Vec::with_capacity(32);
    for row in 0u8..8 {payload.extend_from_slice(&[row;4]);}
    let mut plan=f.plan(Some(vec![payload]));plan.specs=vec![parent_spec.clone()];
    f.scheduler.submit_tmp_tensor(f.owner,1,1,plan,f.arena.clone(),f.tmp.clone()).unwrap();
    assert!(matches!(f.wait(1),TransferStatus::TensorReady {..}));
    let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    let lease=f.tmp.acquire_tensor(&scope,"output").unwrap();
    let tensor=lease.tensor().unwrap();
    let a=tensor.allocation();

    // 1. Remote sub-slice selector for rows [2, 6) -> 16 bytes at offset 8.
    let mut sub=TensorSpec::contiguous(Dtype::U8,vec![4,4]);
    sub.offset=8;
    let selector=super::super::tensor_remote::RemoteTensorSelector::Tmp {
        owner:f.owner,request:1,name:"output".into(),binding:lease.binding.clone(),
        spec:parent_spec.clone(),
        allocation:super::super::tensor_remote::TensorAllocationDescriptor {
            location:a.location.clone(),slot:a.slot,generation:a.generation,bytes:a.bytes,
        },
        compact:false,
        slice:Some(sub.clone()),
    };
    assert_eq!(selector.transfer_bytes().unwrap(),16);
    assert_eq!(selector.transfer_spec(),TensorSpec::contiguous(Dtype::U8,vec![4,4]));
    let resolved=f.scheduler.resolve_tensor_sources(&[selector],&f.tmp,&f.weights).unwrap();
    assert_eq!(resolved[0].read().unwrap(),vec![2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5]);

    // 2. Local sliced CopyTensors compacts both shard 0 (offset 0) and shard 1 (offset 16).
    let mut shard0=TensorSpec::contiguous(Dtype::U8,vec![4,4]);shard0.offset=0;
    let mut shard1=TensorSpec::contiguous(Dtype::U8,vec![4,4]);shard1.offset=16;
    f.scheduler.submit_tmp_tensor_copy_sliced(
        f.owner,1,2,f.owner,1,
        vec![("output".into(),"s0".into()),("output".into(),"s1".into())],
        Some(vec![lease.binding.clone(),lease.binding.clone()]),
        Some(vec![Some(shard0),Some(shard1)]),
        f.arena.clone(),f.tmp.clone(),
    ).unwrap();
    assert!(matches!(f.wait(2),TransferStatus::TensorReady {..}));
    let s0=f.tmp.acquire_tensor(&scope,"s0").unwrap().tensor().unwrap().read().unwrap();
    let s1=f.tmp.acquire_tensor(&scope,"s1").unwrap().tensor().unwrap().read().unwrap();
    assert_eq!(s0,vec![0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3]);
    assert_eq!(s1,vec![4,4,4,4,5,5,5,5,6,6,6,6,7,7,7,7]);
}

#[test]
fn subslice_remote_selector_on_f64_bundle_and_key_part_cache_reuse() {
    let f=Fixture::new();
    // Pack a 64-byte F64 carrier bundle containing a [4, 4] U16 (32B) tensor at offset 16.
    let bundle_spec=TensorSpec::contiguous(Dtype::F64,vec![8]);
    let mut bundle_bytes=vec![0u8;64];
    for row in 0u8..4 {
        let off=16+(row as usize)*8;
        bundle_bytes[off..off+8].fill(row+10);
    }
    let mut plan=f.plan(Some(vec![bundle_bytes]));plan.specs=vec![bundle_spec.clone()];
    f.scheduler.submit_tmp_tensor(f.owner,1,1,plan,f.arena.clone(),f.tmp.clone()).unwrap();
    assert!(matches!(f.wait(1),TransferStatus::TensorReady {..}));
    let scope=f.scheduler.request_scopes(&[(f.owner,1)]).unwrap().remove(0);
    let lease=f.tmp.acquire_tensor(&scope,"output").unwrap();
    let tensor=lease.tensor().unwrap();
    let a=tensor.allocation();

    // 1. Remote subslice with different view dtype (U16 inside F64 bundle) extracts rows [1, 3).
    let mut sub=TensorSpec::contiguous(Dtype::U16,vec![2,4]);
    sub.offset=16+8;
    let selector=super::super::tensor_remote::RemoteTensorSelector::Tmp {
        owner:f.owner,request:1,name:"output".into(),binding:lease.binding.clone(),
        spec:bundle_spec.clone(),
        allocation:super::super::tensor_remote::TensorAllocationDescriptor {
            location:a.location.clone(),slot:a.slot,generation:a.generation,bytes:a.bytes,
        },
        compact:false,
        slice:Some(sub.clone()),
    };
    let resolved=f.scheduler.resolve_tensor_sources(&[selector],&f.tmp,&f.weights).unwrap();
    assert_eq!(resolved[0].read().unwrap(),vec![11,11,11,11,11,11,11,11,12,12,12,12,12,12,12,12]);

    // 2. Pool usage reflects live free/capacity bytes.
    let (free_before,cap)=f.arena.usage_bytes().unwrap();
    assert!(cap>=free_before && free_before>0);

    // 3. Sliced local copy + key+part cache publish + warm borrow skips copy on turn 2.
    let mut part0=TensorSpec::contiguous(Dtype::U16,vec![2,4]);part0.offset=16;
    let mut part1=TensorSpec::contiguous(Dtype::U16,vec![2,4]);part1.offset=16+16;
    f.scheduler.submit_tmp_tensor_copy_sliced(
        f.owner,1,2,f.owner,1,
        vec![("output".into(),"p0".into()),("output".into(),"p1".into())],
        Some(vec![lease.binding.clone(),lease.binding.clone()]),
        Some(vec![Some(part0),Some(part1)]),
        f.arena.clone(),f.tmp.clone(),
    ).unwrap();
    assert!(matches!(f.wait(2),TransferStatus::TensorReady {..}));
    let k0=crate::sdk::sharded_tmp::sharded_tmp_cache_key("bundle-img",0,2,0,2,2,"host").unwrap();
    let k1=crate::sdk::sharded_tmp::sharded_tmp_cache_key("bundle-img",1,2,2,4,2,"host").unwrap();
    f.tmp.publish_tensor_cache(&scope,vec![
        crate::tmp_param::CachePublication {name:"p0".into(),key:k0.clone(),aux:None},
        crate::tmp_param::CachePublication {name:"p1".into(),key:k1.clone(),aux:None},
    ]).unwrap();
    let hits=f.tmp.query_tensor_cache(&scope,vec![
        (crate::tmp_param::CacheQuery {name:"hit0".into(),key:k0,preferred_pools:vec![]},TensorSpec::contiguous(Dtype::U16,vec![2,4])),
        (crate::tmp_param::CacheQuery {name:"hit1".into(),key:k1,preferred_pools:vec![]},TensorSpec::contiguous(Dtype::U16,vec![2,4])),
    ]).unwrap();
    assert!(hits.iter().all(|h|h.hit));
    assert_eq!(f.tmp.acquire_tensor(&scope,"hit0").unwrap().tensor().unwrap().read().unwrap(),
        vec![10,10,10,10,10,10,10,10,11,11,11,11,11,11,11,11]);
    assert_eq!(f.tmp.acquire_tensor(&scope,"hit1").unwrap().tensor().unwrap().read().unwrap(),
        vec![12,12,12,12,12,12,12,12,13,13,13,13,13,13,13,13]);
}
