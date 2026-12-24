use super::*;
fn wait(socket:&Path,owner:&Value,op:usize,wanted:&str)->Value {
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {let value=poll(socket,owner,1);let status=&value["data"]["operations"][op]["status"];
        if status["state"]==wanted {return status.clone();}
        assert!(Instant::now()<deadline,"{value}");thread::sleep(Duration::from_millis(1));}
}
fn run(mode:&str) {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut config=config(dir.path(),true);
    let ordinal=std::env::var("OMNI_FLOW_V2_CUDA_DEVICE").unwrap().parse().unwrap();
    config.max_host_bytes+=4*1024*1024;config.io_timeout_ms=3000;
    config.pools.push(PoolConfig {name:"gpu".into(),slots:2,page_bytes:8,storage:PoolStorage::device(ordinal,omni_flow_data_flow_v2::memory::DeviceKind::Cuda),reserved_prefix_slots:0});
    let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);
    assert_eq!(request(&config.socket,json!({"method":"initialize","resource":"cache","component":"kv","page_id":1,"pool":"gpu","bytes":vec![55;8]})).unwrap()["status"],"ok");
    let writer_owner=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();let owner=writer_owner.token();
    let mut reader_owner=Some(OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap());let reader_id=reader_owner.as_ref().unwrap().token();
    assert_eq!(private_alloc::submit(&config.socket,json!(owner),1,vec![private_alloc::private(1,"gpu",vec![],1)])["status"],"ok");
    wait_state(&config.socket,&json!(owner),1,"prepared");
    assert_eq!(control(&config.socket,json!({"operation":"submit_native_producer","owner":owner,"request":1,"producer_operation":2,"allocation_operation":1,
        "ranks":[{"participant":{"rank":0,"component":0},"branch":0,"indices":[0]}],
        "pages":[{"resource":"cache","component":"kv","page_id":2}]}))["status"],"ok");
    let submitted=json!({"operation":"submit_native_reader","owner":reader_id,"request":1,"reader_operation":1,
        "pages":[{"resource":"cache","component":"kv","page_id":1,"pool":"gpu"}]});
    assert_eq!(control(&config.socket,submitted.clone())["status"],"ok");assert_eq!(control(&config.socket,submitted)["status"],"ok");
    // Exercise the shared SDK attachment used by native engines and Python
    // adapters; all original CUDA event/cancel/quarantine checks remain below.
    use omni_flow_data_flow_v2::sdk::grant::{Backend,attach_backend_async};
    let Backend::DeviceRead(mut read)=omni_native_runtime::task::block_on(unsafe {
        attach_backend_async(&config.socket,&ProducerAttach {owner:reader_id,request:1,operation:1,
            participant:RankComponent {rank:0,component:0}},ordinal,false,true)
    }).unwrap() else {panic!("device reader returned another backend")};
    let Backend::DeviceWrite(mut write)=omni_native_runtime::task::block_on(unsafe {
        attach_backend_async(&config.socket,&ProducerAttach {owner,request:1,operation:2,
            participant:RankComponent {rank:0,component:0}},ordinal,false,false)
    }).unwrap() else {panic!("device writer returned another backend")};
    let mut stream=cuda::Stream::new(ordinal);stream.block();
    unsafe {stream.copy(write.views().unwrap()[0].address,read.views().unwrap()[0].address,8);
        read.record_completion(stream.stream).unwrap();write.record_completion(stream.stream).unwrap();}
    assert!(read.poll().is_pending());
    if mode=="cancel" {assert_eq!(end(&config.socket,&json!(reader_id),1,"cancel_request")["status"],"ok");}
    if mode=="eof" {reader_owner.take();}
    let evict=||request(&config.socket,json!({"method":"evict","resource":"cache","component":"kv","page_id":1,"pool":"gpu"})).unwrap();
    assert_eq!(evict()["kind"],"busy","in-flight reader protects source after cancel/EOF");
    if mode=="abandon" {drop(read);} else {stream.open();cuda::ready(||read.poll()).unwrap();}
    stream.open();cuda::ready(||write.poll()).unwrap();wait(&config.socket,&json!(owner),1,"native_produced");
    let read_back=request(&config.socket,json!({"method":"read","resource":"cache","component":"kv","page_id":2,"pool":"gpu"})).unwrap();
    assert_eq!(read_back["data"]["bytes"],json!(vec![55;8]));
    if mode=="abandon" {
        assert_eq!(wait(&config.socket,&json!(reader_id),0,"failed")["quarantined"],true);
        assert_eq!(evict()["kind"],"busy");return;
    }
    if mode!="eof" {wait(&config.socket,&json!(reader_id),0,if mode=="cancel" {"cancelled"} else {"native_read"});
        assert_eq!(end(&config.socket,&json!(reader_id),1,"release_request")["status"],"ok");}
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {let value=evict();if value["status"]=="ok" {break;}assert!(Instant::now()<deadline,"{value}");thread::sleep(Duration::from_millis(1));}
    assert_eq!(end(&config.socket,&json!(owner),1,"release_request")["status"],"ok");
    assert_eq!(request(&config.socket,json!({"method":"initialize","resource":"cache","component":"kv","page_id":3,"pool":"gpu","bytes":vec![77;8]})).unwrap()["status"],"ok");
    drop(reader_owner);drop(writer_owner);assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}
#[test] fn reader_writer_shared_pool_and_exact_bytes() {if cuda::isolated("native_producer::reader::reader_writer_shared_pool_and_exact_bytes") {run("success");}}
#[test] fn reader_cancel_drains_before_source_reuse() {if cuda::isolated("native_producer::reader::reader_cancel_drains_before_source_reuse") {run("cancel");}}
#[test] fn reader_owner_eof_drains_before_source_reuse() {if cuda::isolated("native_producer::reader::reader_owner_eof_drains_before_source_reuse") {run("eof");}}
#[test] fn reader_abandon_quarantines_without_breaking_writer() {if cuda::isolated("native_producer::reader::reader_abandon_quarantines_without_breaking_writer") {run("abandon");}}
