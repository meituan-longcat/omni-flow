//! Real daemon, Redis and CUDA IPC; no synthetic completion messages.
use super::*;
use super::private_alloc::{control,poll,wait_state,end};
use omni_flow_data_flow_v2::{service::{producer::attach,protocol::ProducerAttach},
    global_param::request_refs::RankComponent};
#[path="../support/cuda_producer.rs"] mod cuda;
#[path="native_shared_mapping.rs"] mod shared_mapping;
#[path="native_reader.rs"] mod reader;

fn run(mode:&str) {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut config=config(dir.path(),true);
    let ordinal=std::env::var("OMNI_FLOW_V2_CUDA_DEVICE").expect("explicit CUDA device").parse().unwrap();
    config.max_host_bytes+=4*1024*1024;config.io_timeout_ms=3000;
    config.workers=1;config.transfers.workers=1;
    config.pools.push(PoolConfig {name:"gpu".into(),slots:2,page_bytes:8,storage:PoolStorage::device(ordinal,omni_flow_data_flow_v2::memory::DeviceKind::Cuda),reserved_prefix_slots:0});
    let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);
    let owner=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();let token=owner.token();let owner_json=json!(token);
    let branches:Vec<_>=(0..2).map(|rank|json!({"branch":rank,"resource":"cache","component":"kv","source":"gpu","target":"gpu",
        "read_page_ids":[],"cow_page_ids":[],"scratch_pages":1})).collect();
    let alloc=control(&config.socket,json!({"operation":"submit_allocation_groups","owner":token,"request":1,
        "items":[{"operation":1,"branches":branches}]}));assert_eq!(alloc["status"],"ok","{alloc}");
    wait_state(&config.socket,&owner_json,1,"prepared_group");
    let submit=json!({"operation":"submit_native_producer","owner":token,"request":1,"producer_operation":2,"allocation_operation":1,
        "ranks":[{"participant":{"rank":0,"component":0},"branch":0,"indices":[0]},
                 {"participant":{"rank":1,"component":0},"branch":1,"indices":[0]}],
        "pages":[{"resource":"cache","component":"kv","page_id":21},{"resource":"cache","component":"kv","page_id":22}]});
    let accepted=control(&config.socket,submit.clone());assert_eq!(accepted["status"],"ok","{accepted}");
    assert_eq!(control(&config.socket,submit.clone())["status"],"ok","exact replay must not take producer pins twice");
    let mut changed=submit;changed["pages"][0]["page_id"]=json!(99);
    assert_eq!(control(&config.socket,changed)["kind"],"invalid");
    let identity=|rank|ProducerAttach {owner:token,request:1,operation:2,participant:RankComponent {rank,component:0}};
    assert!(unsafe {attach(&config.socket,&identity(9),ordinal,Duration::from_secs(2))}.is_err());
    if mode=="unattached" {
        assert_eq!(end(&config.socket,&owner_json,1,"cancel_request")["status"],"ok");
        wait_operation(&config.socket,&owner_json,"cancelled");drop(owner);
    } else {
        let mut ranks:Vec<_>=(0..2).map(|rank| {
            let mut command=Command::new(std::env::current_exe().unwrap());
            command.args(["--exact","native_producer::daemon_producer_rank_child","--nocapture"])
                .env("DFV2_PRODUCER_SOCKET",&config.socket).env("DFV2_PRODUCER_ID",serde_json::to_string(&identity(rank)).unwrap())
                .stdin(Stdio::piped()).stdout(Stdio::piped());
            let mut child=disposable_child::spawn(&mut command).unwrap();
            let mut output=BufReader::new(child.0.stdout.take().unwrap());
            loop {let mut line=String::new();assert!(output.read_line(&mut line).unwrap()>0,"producer exited before gate");if line.trim()=="PRODUCER_PENDING" {break;}}
            (child,output)
        }).collect();
        // No idle native wait may occupy the only business or physical worker.
        let host=control(&config.socket,json!({"operation":"submit_allocation","owner":token,"request":2,
            "items":[private_alloc::private(1,"host",vec![],1)]}));assert_eq!(host["status"],"ok","{host}");
        wait_state(&config.socket,&owner_json,2,"prepared");
        assert_ne!(poll(&config.socket,&owner_json,1)["data"]["operations"][1]["status"]["state"],"native_produced");
        if mode=="cancel" {assert_eq!(end(&config.socket,&owner_json,1,"cancel_request")["status"],"ok");}
        if mode=="exit" {ranks[0].0.0.kill().unwrap();ranks[0].0.0.wait().unwrap();}
        if mode=="eof" {drop(owner);} else { // keep the owner live until native drain below
            for (index,(child,_)) in ranks.iter_mut().enumerate() {
                if mode=="exit" && index==0 {continue;}
                child.0.stdin.as_mut().unwrap().write_all(b"G").unwrap();assert!(child.0.wait().unwrap().success());
            }
            let result=wait_operation(&config.socket,&owner_json,match mode {"cancel"=>"cancelled","exit"=>"failed",_=>"native_produced"});
            if mode=="exit" {
                assert_eq!(result["quarantined"],true,"{result}");
                assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["kind"],"busy");
                return; // uncertain producer backing remains quarantined until MM exit
            }
            if mode=="success" {
                assert_eq!(result["pages"].as_array().unwrap().len(),2);
                for (page,value) in [(21,41),(22,42)] {
                    let read=request(&config.socket,json!({"method":"read","resource":"cache","component":"kv","page_id":page,"pool":"gpu"})).unwrap();
                    assert_eq!(read["data"]["bytes"],json!(vec![value;8]),"{read}");
                }
            }
            assert_eq!(end(&config.socket,&owner_json,1,"release_request")["status"],"ok");drop(owner);
        }
        if mode=="eof" {for (child,_) in &mut ranks {
            child.0.stdin.as_mut().unwrap().write_all(b"G").unwrap();assert!(child.0.wait().unwrap().success());
        }}
    }
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        let health=request(&config.socket,json!({"method":"health"})).unwrap();
        if health["data"]["global_private_reserved_pages"]==0 && health["data"]["global_held_references"]==0 {break;}
        assert!(Instant::now()<deadline,"not drained: {health}");thread::sleep(Duration::from_millis(2));
    }
    if mode=="success" {for page in [21,22] {
        let evict=request(&config.socket,json!({"method":"evict","resource":"cache","component":"kv","page_id":page,"pool":"gpu"})).unwrap();
        assert_eq!(evict["status"],"ok","{evict}");
    }}
    // Actual slot reuse proves more than reference counters alone.
    for page in [31,32] {
        let written=request(&config.socket,json!({"method":"initialize","resource":"cache","component":"kv","page_id":page,"pool":"gpu","bytes":vec![8;8]})).unwrap();
        assert_eq!(written["status"],"ok","slot leak: {written}");
    }
    assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}
fn wait_operation(socket:&Path,owner:&Value,state:&str)->Value {
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        let response=poll(socket,owner,1);let status=&response["data"]["operations"][1]["status"];
        if status["state"]==state {return status.clone();}
        assert!(Instant::now()<deadline,"expected {state}: {response}");thread::sleep(Duration::from_millis(1));
    }
}
#[test]
fn daemon_producer_real_rank_fan_in_replay_and_staging() {
    if cuda::isolated("native_producer::daemon_producer_real_rank_fan_in_replay_and_staging") {run("success");}
}
#[test]
fn daemon_producer_cancel_drains_actual_events_and_reuses_slots() {
    if cuda::isolated("native_producer::daemon_producer_cancel_drains_actual_events_and_reuses_slots") {run("cancel");}
}
#[test]
fn daemon_producer_owner_eof_drains_actual_events_and_reuses_slots() {
    if cuda::isolated("native_producer::daemon_producer_owner_eof_drains_actual_events_and_reuses_slots") {run("eof");}
}
#[test]
fn daemon_producer_cancel_before_attach_reuses_slots() {run("unattached");}

#[test]
fn daemon_producer_rank_exit_quarantines() {run("exit");}

#[test]
fn daemon_producer_rank_child() {
    let Ok(socket)=std::env::var("DFV2_PRODUCER_SOCKET") else {return;};
    let identity:ProducerAttach=serde_json::from_str(&std::env::var("DFV2_PRODUCER_ID").unwrap()).unwrap();
    let ordinal=std::env::var("OMNI_FLOW_V2_CUDA_DEVICE").unwrap().parse().unwrap();
    let mut grant=unsafe {attach(Path::new(&socket),&identity,ordinal,Duration::from_secs(3))}.unwrap();
    assert!(unsafe {attach(Path::new(&socket),&identity,ordinal,Duration::from_secs(3))}.is_err());
    let mut stream=cuda::Stream::new(ordinal);stream.block();
    unsafe {
        for view in grant.views().unwrap() {stream.fill(view.address,41+identity.participant.rank as u8,view.bytes);}
        grant.record_completion(stream.stream).unwrap();
    }
    assert!(grant.poll().is_pending());
    println!("PRODUCER_PENDING");std::io::stdout().flush().unwrap();
    std::io::stdin().read_exact(&mut [0;1]).unwrap();stream.open();cuda::ready(||grant.poll()).unwrap();
}
