//! Unified declaration against the real daemon. No Python, mock allocator or
//! business callback supplies a hit, assignment, COW completion or release ACK.
use super::*;
use omni_flow_data_flow_v2::sdk::{RpcClient, RpcLimits};
use omni_native_runtime::{
    promise::promise,
    task::{block_on, Task},
};
use std::sync::Arc;

fn declaration(pages: Vec<u64>, rows: usize, budget: usize) -> Value {
    json!({"source_operation":1,"allocation_operation":2,"receipt_operation":3,
        "source":{"kind":"new_input","page_ids":pages,"total_len":rows,"kv_end":rows},
        "kv":{"resource":"cache","component":"kv","pool":"host","rank":{"rank":0,"component":0}},
        "page_size":4,"allocation_budget":budget,"prefix":{"kind":"max_available"}})
}

async fn prepare(
    client: &RpcClient,
    request: u64,
    declaration: Value,
) -> omni_flow_data_flow_v2::Result<Value> {
    client
        .call_async(
            json!({"method":"transfer","request":{"operation":"prepare_resources",
        "owner":client.owner()?,"request":request,"prepare":declaration}}),
        )
        .await
}

fn receipt(reply: &Value) -> &Value {
    let status = &reply["operations"]
        .as_array()
        .expect("operation reply")
        .iter()
        .find(|row| row["operation"] == 3)
        .expect("original receipt operation")["status"];
    assert_eq!(status["state"], "native_operation", "{reply}");
    let receipt = &status["receipt"];
    assert_eq!(receipt["source_operation"], 1, "{reply}");
    assert_eq!(receipt["receipt_operation"], 3, "{reply}");
    receipt
}

fn assignment(receipt: &Value) -> &Value {
    assert_eq!(receipt["allocation_operation"], 2, "{receipt}");
    if receipt["kv"]["state"]=="prepared" {&receipt["kv"]["assignment"]}
    else {&receipt["kv"]["branches"][0]["assignment"]}
}

async fn retire(client: &RpcClient, name: &str, cancel: bool) {
    let result = client
        .finish_named_request_async(name, Some(name), cancel)
        .await
        .unwrap();
    assert!(
        result["released"] == true || result["already_closed"] == true,
        "{result}"
    );
    assert_eq!(
        client.cleanup_named_request_id(name, Some(name)).unwrap(),
        None
    );
}

async fn empty(client: &RpcClient) {
    let health = client.call_async(json!({"method":"health"})).await.unwrap();
    for key in [
        "global_held_references",
        "global_private_reserved_pages",
        "global_private_quarantined_pages",
        "transfer_quarantined_bytes",
    ] {
        assert_eq!(health[key].as_u64(), Some(0), "{key}: {health}");
    }
}

async fn seed(client: &RpcClient, ids: &[u64]) {
    for id in ids {
        client
            .call_async(
                json!({"method":"initialize","resource":"cache","component":"kv",
            "page_id":id,"pool":"host","bytes":vec![(*id%256) as u8;8]}),
            )
            .await
            .unwrap();
    }
}

#[test]
fn resource_prepare_native_worker_one_cold_hot_partial_cow_and_replay() {
    let redis = RedisServer::start();
    let dir = tempfile::tempdir().unwrap();
    let mut c = config(dir.path(), true);
    c.workers = 1;
    c.transfers.workers = 1;
    c.pools[0].slots = 16;
    let mut daemon = spawn(&c, dir.path(), &redis);
    ready(&mut daemon, &c.socket);
    let client = Arc::new(RpcClient::connect(&c.socket, RpcLimits::default()).unwrap());
    block_on(async {
        let ids = vec![101, 102, 103, 104];
        let cold = client
            .begin_named_request_async("cold", Some("cold"))
            .await
            .unwrap();
        let mut invalid = declaration(ids.clone(), 16, 4);
        invalid["source"]["page_ids"] = json!([101]);
        assert!(
            prepare(&client, cold, invalid).await.is_err(),
            "bad geometry must fail before operation admission"
        );
        empty(&client).await;
        let raw = prepare(&client, cold, declaration(ids.clone(), 16, 4))
            .await
            .unwrap();
        let ready = receipt(&raw);
        assert_eq!(ready["prefix_len"], 0);
        assert_eq!(ready["capacity_rows"], 20);
        let slots = assignment(ready);
        assert_eq!(slots["read_slots"], json!([]));
        assert!(slots["cow_slot"].is_null());
        assert_eq!(slots["private_slots"].as_array().unwrap().len(), 5);
        retire(&client, "cold", false).await;
        empty(&client).await;

        seed(&client, &ids).await;
        let hot = client
            .begin_named_request_async("hot", Some("hot"))
            .await
            .unwrap();
        let declared = declaration(ids.clone(), 16, 4);
        let original = prepare(&client, hot, declared.clone()).await.unwrap();
        let ready = receipt(&original);
        assert_eq!(ready["prefix_len"], 16);
        assert_eq!(ready["capacity_rows"], 20);
        let slots = assignment(ready);
        assert_eq!(slots["read_slots"].as_array().unwrap().len(), 4);
        assert!(slots["cow_slot"].is_null());
        assert_eq!(slots["private_slots"].as_array().unwrap().len(), 1);
        let replay = prepare(&client, hot, declared.clone()).await.unwrap();
        assert_eq!(
            receipt(&replay),
            receipt(&original),
            "replay must preserve original slots/operations"
        );
        let mut changed = declared.clone();
        changed["allocation_budget"] = json!(8);
        assert!(
            prepare(&client, hot, changed).await.is_err(),
            "changed original declaration must conflict"
        );
        assert_eq!(
            receipt(&prepare(&client, hot, declared).await.unwrap()),
            receipt(&original)
        );
        retire(&client, "hot", false).await;
        empty(&client).await;

        let cow = client
            .begin_named_request_async("cow", Some("cow"))
            .await
            .unwrap();
        let mut declared = declaration(ids, 16, 4);
        declared["prefix"] = json!({"kind":"exact","rows":6});
        let raw = prepare(&client, cow, declared.clone()).await.unwrap();
        let ready = receipt(&raw);
        assert_eq!(ready["prefix_len"], 6);
        let slots = assignment(ready);
        assert_eq!(slots["read_slots"].as_array().unwrap().len(), 1);
        assert!(
            slots["cow_slot"].as_u64().is_some(),
            "partial retained prefix requires real COW"
        );
        assert_eq!(slots["private_slots"].as_array().unwrap().len(), 3);
        // Matching pins remain request-owned after COW. Explicitly release the
        // source pin before eviction; neither a result nor replay implies free.
        client.call_async(json!({"method":"transfer","request":{"operation":"release_matched_pages",
            "owner":client.owner().unwrap(),"request":cow,
            "components":[{"resource":"cache","component":"kv","pool":"host"}],"page_ids":[102]}})).await.unwrap();
        client.call_async(json!({"method":"evict","resource":"cache","component":"kv","page_id":102,"pool":"host"})).await.unwrap();
        assert_eq!(
            receipt(&prepare(&client, cow, declared).await.unwrap()),
            ready
        );
        retire(&client, "cow", false).await;
        empty(&client).await;
    });
    client.close();
    assert_eq!(
        request(&c.socket, json!({"method":"shutdown"})).unwrap()["status"],
        "ok"
    );
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn resource_prepare_capacity_wait_is_cancellable_without_blocking_one_worker() {
    let redis = RedisServer::start();
    let dir = tempfile::tempdir().unwrap();
    let mut c = config(dir.path(), true);
    c.workers = 1;
    c.transfers.workers = 1;
    c.pools[0].slots = 1;
    let mut daemon = spawn(&c, dir.path(), &redis);
    ready(&mut daemon, &c.socket);
    let client = Arc::new(RpcClient::connect(&c.socket, RpcLimits::default()).unwrap());
    block_on(async {
        let holding = client
            .begin_named_request_async("holding", Some("holding"))
            .await
            .unwrap();
        let raw = prepare(&client, holding, declaration(vec![201], 4, 0))
            .await
            .unwrap();
        assert_eq!(
            assignment(receipt(&raw))["private_slots"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        let blocked = client
            .begin_named_request_async("blocked", Some("blocked"))
            .await
            .unwrap();
        let (complete, pending) = promise();
        let waiting = client.clone();
        Task::spawn_background(async move {
            complete.resolve(prepare(&waiting, blocked, declaration(vec![202], 4, 0)).await);
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let poll = client
                .call_async(
                    json!({"method":"transfer","request":{"operation":"poll_request",
                "owner":client.owner().unwrap(),"request":blocked}}),
                )
                .await;
            let poll = match poll {
                Ok(value) => value,
                Err(omni_flow_data_flow_v2::DataFlowError::NotFound(_)) => {
                    assert!(
                        Instant::now() < deadline,
                        "prepare submission never became visible"
                    );
                    thread::sleep(Duration::from_millis(1));
                    continue;
                }
                Err(error) => panic!("capacity observation failed: {error}"),
            };
            if poll["operations"].as_array().is_some_and(|rows| {
                rows.iter()
                    .any(|row| row["status"]["state"] == "waiting_capacity")
            }) {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "allocation never reached capacity wait: {poll}"
            );
            thread::sleep(Duration::from_millis(1));
        }
        // A distinct pool must still make progress with both worker counts1.
        for operation in [1,3] {
            assert!(client.call_async(json!({"method":"transfer","request":{
                "operation":"retire_native_operations","owner":client.owner().unwrap(),
                "request":blocked,"operations":[operation]}})).await.is_err(),
                "pending preparation must retain its source and terminal receipt before cancellation");
        }
        let other = client
            .begin_named_request_async("other", Some("other"))
            .await
            .unwrap();
        let mut declared = declaration(vec![203], 4, 0);
        declared["kv"]["pool"] = json!("ssd");
        let raw = prepare(&client, other, declared).await.unwrap();
        assert_eq!(receipt(&raw)["prefix_len"], 0);
        retire(&client, "other", false).await;
        client
            .cancel_named_request_generation_async("blocked", Some("blocked"), blocked)
            .await
            .unwrap();
        if let Ok(reply)=pending.await.expect("prepare completion owner") {
            let state=&reply["operations"][0]["status"]["state"];
            assert!(state=="cancelled" || state=="failed" || state=="expired",
                "cancelled prepare cannot return successful authority: {reply}");
        }
        retire(&client, "blocked", true).await;
        let health = client.call_async(json!({"method":"health"})).await.unwrap();
        assert_eq!(
            health["global_private_reserved_pages"], 1,
            "cancellation cannot release another request's allocation"
        );
        retire(&client, "holding", false).await;
        empty(&client).await;
    });
    client.close();
    assert_eq!(
        request(&c.socket, json!({"method":"shutdown"})).unwrap()["status"],
        "ok"
    );
    assert!(exit_status(&mut daemon).success());
}


#[test]
fn resource_prepare_declared_prefix_and_serving_hold_original_allocation() {
    use omni_flow_data_flow_v2::global_param::transfers::ServingDeclaration;
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);
    c.transfers.workers=1;c.pools[0].slots=16;
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    block_on(async {
        let serving=client.begin_named_request_async("serving",Some("serving")).await.unwrap();
        client.register_serving_async(serving,ServingDeclaration {revision:"v1".into(),participants:vec![0],bundle:vec!["engine".into()]}).await.unwrap();
        let request=client.begin_named_request_async("activation",Some("activation")).await.unwrap();
        seed(&client,&[101,102,103,104]).await;
        let mut declared=declaration(vec![101,102,103,104],16,4);
        declared["serving"]=json!([{"operation":2,"binding":{"serving_owner":client.owner().unwrap(),"serving_request":serving,"epoch":1}}]);
        declared["prefix"]=json!({"kind":"declared","constraints":{"required_available_rows":16,"min_forward_rows":1,"atomic_ranges":[[12,16]],"chunk_rows":4}});
        let original=prepare(&client,request,declared.clone()).await.unwrap();
        assert_eq!(receipt(&original)["prefix_len"],12);assert_eq!(receipt(&original)["kv_hit_len"],16);
        let draining=client.begin_serving_drain_async(serving,1,100).await.unwrap();
        assert_eq!(draining["active_activations"],1);assert_eq!(draining["drained"],false);
        assert_eq!(prepare(&client,request,declared.clone()).await.unwrap(),original);
        declared["serving"][0]["binding"]["epoch"]=json!(2);
        assert!(prepare(&client,request,declared).await.is_err());
        assert_eq!(client.serving_status_async(serving).await.unwrap()["active_activations"],1);
        retire(&client,"activation",false).await;
        assert_eq!(client.wait_serving_drained_async(serving,1,100).await.unwrap()["drained"],true);
        retire(&client,"serving",false).await;empty(&client).await;
    });
    client.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}


#[test]
fn resource_prepare_unowned_readonly_has_explicit_idempotent_close() {
    use omni_flow_data_flow_v2::sdk::resource_prepare::{prepare_async,PrepareRequest,ResourcePrepareSource,ResourcePrefixPolicy};
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let c=config(dir.path(),true);
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    block_on(async {
        let request=client.begin_named_request_async("readonly-receipt",Some("readonly-receipt")).await.unwrap();
        let result=prepare_async(client.clone(),request,PrepareRequest {kv_options:None,existing_allocations:vec![],publication_context:None,session:None,demand_policy:None,serving:None,
            source:ResourcePrepareSource::NewInput {page_ids:vec![],total_len:0,kv_end:0},kv:None,allocate_kv:false,
            page_size:4,allocation_budget:0,prefix:ResourcePrefixPolicy::Exact {rows:0},demands:vec![]}).await.unwrap();
        result.close_readonly_async().await.unwrap();result.close_readonly_async().await.unwrap();
        let observed=client.call_async(json!({"method":"transfer","request":{"operation":"poll_request",
            "owner":client.owner().unwrap(),"request":request}})).await.unwrap();
        assert!(observed["operations"].as_array().unwrap().is_empty());
        retire(&client,"readonly-receipt",false).await;empty(&client).await;
    });
    client.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn resource_prepare_owned_and_readonly_activation_receipts_are_bounded() {
    use omni_flow_data_flow_v2::sdk::resource_prepare::{prepare_async,PrepareRequest,PreparationSession,ResourcePrepareSource,ResourcePrefixPolicy};
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);
    c.transfers.max_records=16;c.pools[0].slots=16;
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    block_on(async {
        seed(&client,&[101]).await;
        for owned in [true,false] {
            let name=if owned {"bounded-owned"}else{"bounded-readonly"};
            let request=client.begin_named_request_async(name,Some(name)).await.unwrap();
            for iteration in 0..64 {
                let hot=owned && iteration%2==0;
                let result=prepare_async(client.clone(),request,PrepareRequest {kv_options:None,existing_allocations:vec![],publication_context:None,
                    session:Some(PreparationSession {session:name.into(),service_id:"service-a".into()}),
                    demand_policy:None,serving:None,
                    source:ResourcePrepareSource::NewInput {page_ids:if hot {vec![101]}else{vec![]},total_len:if hot {4}else{0},kv_end:if hot {4}else{0}},
                    kv:owned.then(||serde_json::from_value(declaration(vec![],0,4)["kv"].clone()).unwrap()),
                    allocate_kv:owned,page_size:4,allocation_budget:if owned {4}else{0},
                    prefix:ResourcePrefixPolicy::MaxAvailable {limit:None,min_forward_rows:0},demands:vec![],
                }).await.unwrap();
                if let Some(kv)=&result.kv {
                    kv.close_async().await.unwrap();kv.close_async().await.unwrap();
                    let allocation=result.raw["allocation_operation"].as_u64().unwrap();
                    client.call_async(json!({"method":"transfer","request":{"operation":"release_prepared_allocation",
                        "owner":client.owner().unwrap(),"request":request,"allocation_operation":allocation,"retire_receipt":true}})).await.unwrap();
                    assert!(client.call_async(json!({"method":"transfer","request":{"operation":"release_prepared_allocation",
                        "owner":client.owner().unwrap(),"request":request,"allocation_operation":u64::MAX,"retire_receipt":true}})).await.is_err());
                }
                else {result.close_readonly_async().await.unwrap();result.close_readonly_async().await.unwrap();}
                let poll=client.call_async(json!({"method":"transfer","request":{"operation":"poll_request",
                    "owner":client.owner().unwrap(),"request":request}})).await.unwrap();
                assert!(poll["operations"].as_array().unwrap().is_empty(),"iteration {iteration}: {poll}");
            }
            retire(&client,name,false).await;empty(&client).await;
        }
    });
    client.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn prefill_receipt_failure_still_drains_real_host_sibling_and_retry_skips_acked_id() {
    use omni_flow_data_flow_v2::{sdk::{kv_sequence::{KvLease,KvPublication},kv_receipt::KvReceipt},
        global_param::{allocation_plan::PageAllocationIntent,request_refs::RankComponent}};
    use omni_flow_llm_engine::prefill::PrefillReceipts;
    use std::{future::Future,task::Poll};
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let c=config(dir.path(),true);
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    block_on(omni_native_runtime::io::submit(async move {
        for mode in 0..3 {
            let name=format!("prefill-sibling-{mode}");
            let request=client.begin_named_request_async(&name,Some(&name)).await.unwrap();
            let config=serde_json::from_value(declaration(vec![],0,4)["kv"].clone()).unwrap();
            let lease=KvLease::prepare_async(client.clone(),request,config,PageAllocationIntent {
                read_page_ids:vec![],cow_source_page_id:None,private_pages:1, cow_valid_bytes: None},false).await.unwrap();
            let slots=lease.allocation_assignment().unwrap().private_slots;
            let producer=lease.begin_kv_for_pool_async(slots,"host").await.unwrap();
            let mut grant=unsafe {omni_flow_data_flow_v2::sdk::host::attach_async(&c.socket,
                &omni_flow_data_flow_v2::service::protocol::HostAttach {host:true,owner:client.owner().unwrap(),
                    request,operation:producer.operation,participant:RankComponent {rank:0,component:0}},Duration::from_secs(2)).await.unwrap()};
            unsafe {for view in grant.views().unwrap() {std::ptr::write_bytes(view.address as *mut u8,19,view.bytes);}}
            producer.finish_private_async().await.unwrap();
            let (reject,pending)=promise::<std::result::Result<KvPublication,Arc<omni_flow_data_flow_v2::DataFlowError>>>();
            let expected=match mode {0=>omni_flow_data_flow_v2::DataFlowError::OperationFailed("injected submission failure".into()),
                1=>omni_flow_data_flow_v2::DataFlowError::Cancelled,
                _=>omni_flow_data_flow_v2::DataFlowError::Quarantined("injected unknown submission".into())};
            reject.resolve(Err(Arc::new(expected)));
            let receipts=PrefillReceipts::new(vec![
                KvReceipt::from_submission(lease.clone(),pending,None),
                KvReceipt::new(lease.clone(),vec![producer.operation],true)],4,0).unwrap();
            let mut finish=Box::pin(receipts.finish());
            std::future::poll_fn(|cx| {assert!(matches!(finish.as_mut().poll(cx),Poll::Pending),"failed head skipped live Host fence");Poll::Ready(())}).await;
            unsafe {grant.close_async().await.unwrap();}
            let first=finish.await.unwrap_err();
            assert!(match mode {0=>matches!(first.as_ref(),omni_flow_data_flow_v2::DataFlowError::OperationFailed(_)),
                1=>matches!(first.as_ref(),omni_flow_data_flow_v2::DataFlowError::Cancelled),
                _=>matches!(first.as_ref(),omni_flow_data_flow_v2::DataFlowError::Quarantined(_))});
            // Successful sibling was retired by its original KvReceipt. Retry
            // must retain failure without polling that evicted operation again.
            assert_eq!(receipts.finish().await.unwrap_err().to_string(),first.to_string());
            let poll=client.call_async(json!({"method":"transfer","request":{"operation":"poll_request",
                "owner":client.owner().unwrap(),"request":request}})).await.unwrap();
            assert!(!poll["operations"].as_array().unwrap().iter().any(|row|row["operation"]==producer.operation));
            lease.close_async().await.unwrap();retire(&client,&name,false).await;empty(&client).await;
        }
        client.close();assert_eq!(super::request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
        assert!(exit_status(&mut daemon).success());
    }).unwrap()).unwrap();
}

#[test]
fn preparation_batch_cancellation_closes_late_admission_and_preserves_prior_allocation() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();
    let mut c=config(dir.path(),true);c.workers=1;c.transfers.workers=1;c.pools[0].slots=16;
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    block_on(async {
        let request=client.begin_named_request_async("batch-cancel",Some("batch-cancel")).await.unwrap();
        let first=prepare(&client,request,declaration(vec![901],4,4)).await.unwrap();
// Budget is additional token capacity: four input rows plus four
// future rows, at four rows/page, require exactly two cold pages.
let expected_pages=(4usize+4).div_ceil(4);
assert!(assignment(receipt(&first))["read_slots"].as_array().unwrap().is_empty());
assert_eq!(assignment(receipt(&first))["private_slots"].as_array().unwrap().len(),expected_pages);
        let owner=client.owner().unwrap();
        let cancel=|receipt|client.call_async(json!({"method":"transfer","request":{
            "operation":"cancel_resource_preparation","owner":owner,"request":request,"receipt_operation":receipt}}));
        // A negative admission is an exact original ID tombstone. It does not
        // revoke this request or the earlier successful allocation.
        cancel(13).await.unwrap();cancel(13).await.unwrap();
        let mut late=declaration(vec![902],4,4);
        late["source_operation"]=json!(11);late["allocation_operation"]=json!(12);late["receipt_operation"]=json!(13);
        assert!(prepare(&client,request,late).await.is_err(),"cancelled R must reject late atomic admission");
        let mut second=declaration(vec![903],4,4);
        second["source_operation"]=json!(21);second["allocation_operation"]=json!(22);second["receipt_operation"]=json!(23);
        prepare(&client,request,second.clone()).await.unwrap();
let close=json!({"method":"transfer","request":{"operation":"release_prepared_allocation",
    "owner":owner,"request":request,"allocation_operation":22,"retire_receipt":true}});
let cancel_body=json!({"method":"transfer","request":{"operation":"cancel_resource_preparation",
    "owner":owner,"request":request,"receipt_operation":23}});
let race=omni_native_runtime::task::collect_bounded(vec![client.call_async(close.clone()),client.call_async(cancel_body)],std::num::NonZeroUsize::new(2).unwrap()).await;
assert!(race[1].is_ok(),"batch cancellation must survive concurrent allocation close: {:?}",race[1]);
if let Err(error)=&race[0] {assert!(matches!(error,omni_flow_data_flow_v2::DataFlowError::Busy(_)),"{error}");}
client.call_async(close).await.unwrap(); // Exact retired ID is idempotent.
cancel(23).await.unwrap();cancel(23).await.unwrap();

        assert!(prepare(&client,request,second).await.is_err(),"retired batch cannot reopen");
        let reports=client.call_async(json!({"method":"transfer","request":{
            "operation":"poll_request","owner":owner,"request":request}})).await.unwrap();
        let rows=reports["operations"].as_array().unwrap();
        assert!(rows.iter().any(|row|row["operation"]==2 && matches!(row["status"]["state"].as_str(),Some("prepared"|"prepared_group"))),"prior allocation must remain live: {reports}");
        assert!(!rows.iter().any(|row|[21,22,23].contains(&row["operation"].as_u64().unwrap())),"cancelled batch must retire: {reports}");
        client.call_async(json!({"method":"transfer","request":{
            "operation":"release_prepared_allocation","owner":owner,"request":request,"allocation_operation":2,"retire_receipt":true}})).await.unwrap();
        retire(&client,"batch-cancel",true).await;empty(&client).await;
    });
    request(&c.socket,json!({"method":"shutdown"}));assert!(exit_status(&mut daemon).success());
}

#[test]
fn resource_prepare_kv_input_consumes_original_match_and_replays_one_allocation() {
    use omni_flow_data_flow_v2::sdk::kv_sequence::KvInput;
    use omni_flow_data_flow_v2::sdk::sequence::NativeKvConfig;
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let c=config(dir.path(),true);
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    block_on(async {
        for rows in [1usize,5,8] {
            let name=format!("input-original-match-{rows}");
            let request=client.begin_named_request_async(&name,Some(&name)).await.unwrap();
            let kv:NativeKvConfig=serde_json::from_value(json!({"resource":"cache","component":"kv",
                "pool":"host","rank":{"rank":0,"component":0}})).unwrap();
            let ids=(0..rows).map(|id|id as i128+1).collect::<Vec<_>>().into();
            let input=KvInput::prepare_async(client.clone(),request,kv,ids,Vec::<i128>::new().into(),4,3,if rows==1 {Some(0)}else{None}).await.unwrap();
            let before=client.call_async(json!({"method":"transfer","request":{"operation":"poll_request",
                "owner":client.owner().unwrap(),"request":request}})).await.unwrap();
            let matches=before["operations"].as_array().unwrap().iter().filter(|row|row["status"]["state"]=="prefix_matched")
                .map(|row|row["operation"].as_u64().unwrap()).collect::<Vec<_>>();
            assert_eq!(matches.len(),usize::from(rows>1));
            // Geometry rejection occurs before the original Attempted gate.
            assert!(input.finish_alloc_async(0,rows+4).await.is_err());
            let lease=input.finish_alloc_async(0,rows+3).await.unwrap();
            let replay=input.finish_alloc_async(0,rows+3).await.unwrap();
            assert!(Arc::ptr_eq(&lease,&replay));
            let after=client.call_async(json!({"method":"transfer","request":{"operation":"poll_request",
                "owner":client.owner().unwrap(),"request":request}})).await.unwrap();
            if let Some(original)=matches.first() {
                assert!(after["operations"].as_array().unwrap().iter().any(|row|
                    row["status"]["receipt"]["source_operation"].as_u64()==Some(*original)),"{after}");
                assert!(!after["operations"].as_array().unwrap().iter().any(|row|row["operation"].as_u64()==Some(*original)));
            }
            lease.close_async().await.unwrap();
            retire(&client,&name,false).await;empty(&client).await;
        }
    });
    client.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn resource_prepare_static_missing_prefix_preserves_capacity_and_original_replay() {
    use omni_flow_data_flow_v2::sdk::{kv_sequence::KvStatic,sequence::NativeKvConfig};
    use omni_flow_data_flow_v2::global_param::allocation_plan::PageAllocationIntent;
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let c=config(dir.path(),true);
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    block_on(async {
        for allow_miss in [false,true] {
            let name=format!("static-original-match-{allow_miss}");
            let request=client.begin_named_request_async(&name,Some(&name)).await.unwrap();
            let kv:NativeKvConfig=serde_json::from_value(json!({"resource":"cache","component":"kv",
                "pool":"host","rank":{"rank":0,"component":0}})).unwrap();
            let intent=PageAllocationIntent {read_page_ids:vec![91,93],cow_source_page_id:None,private_pages:1, cow_valid_bytes: None};
            let input=KvStatic::prepare_async(client.clone(),request,kv,intent,4,allow_miss).await;
            if !allow_miss {assert!(input.is_err());retire(&client,&name,true).await;empty(&client).await;continue;}
            let input=input.unwrap();assert_eq!(input.snapshot().1,0);
            assert!(input.finish_alloc_async(1).await.is_err());
            let lease=input.finish_alloc_async(0).await.unwrap();
            assert!(Arc::ptr_eq(&lease,&input.finish_alloc_async(0).await.unwrap()));
            lease.close_async().await.unwrap();retire(&client,&name,false).await;empty(&client).await;
        }
    });
    client.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn resource_prepare_original_request_owner_joins_registered_aliases_without_scratch_coverage() {
    use omni_flow_data_flow_v2::sdk::{kv_sequence::KvStatic,sequence::NativeKvConfig};
    use omni_flow_data_flow_v2::global_param::allocation_plan::PageAllocationIntent;
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);
    let mut second=c.resources[0].clone();second.name="cache_second".into();second.parameter="kv_second".into();c.resources.push(second);
    c.max_frame_bytes=65536;
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    block_on(async {
        let name="shared-original-publication-owner";
        let request=client.begin_named_request_async(name,Some(name)).await.unwrap();
        let configs=["cache","cache_second"].into_iter().map(|resource|
            serde_json::from_value::<NativeKvConfig>(json!({"resource":resource,"component":"kv","pool":"host",
                "rank":{"rank":0,"component":0}})).unwrap()).collect::<Vec<_>>();
        let owner=client.publication_owner(name,Some(name),request,configs.clone()).unwrap();
        assert!(Arc::ptr_eq(&owner,&client.publication_owner(name,Some(name),request,configs.clone()).unwrap()));
        assert!(client.publication_owner(name,Some(name),request,configs[..1].to_vec()).is_err(),"partial alias roster must not redefine context");
        let mut leases=vec![];let mut reference=None;
        for config in configs {
            let input=KvStatic::prepare_async(client.clone(),request,config,
                PageAllocationIntent {read_page_ids:vec![],cow_source_page_id:None,private_pages:1, cow_valid_bytes: None},4,true).await.unwrap()
                .with_publication_owner(owner.clone()).await.unwrap();
            let lease=input.finish_alloc_async(0).await.unwrap();
            let context=owner.context().await.unwrap().unwrap();
            assert_eq!(context.declaration().lanes.len(),1,"direct engine native submission declares no fictional workers");
            assert_eq!(context.declaration().lanes[0].domains.len(),2);
            if let Some(previous)=reference {assert_eq!(previous,context.reference());}else{reference=Some(context.reference());}
            leases.push(lease);
        }
        // Both are private scratch allocations: no forward was submitted and
        // no canonical business range was declared. Allocation alone is not coverage.
        owner.finish_async(false,false).await.unwrap();
        for lease in leases {lease.close_async().await.unwrap();}
        retire(&client,name,false).await;empty(&client).await;
        assert!(client.existing_publication_owner(name,Some(name),request).unwrap().is_none());
    });
    client.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn resource_prepare_original_request_owner_unused_alias_has_empty_expectation() {
    use omni_flow_data_flow_v2::sdk::{kv_sequence::KvStatic,sequence::NativeKvConfig};
    use omni_flow_data_flow_v2::global_param::allocation_plan::PageAllocationIntent;
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);
    let mut second=c.resources[0].clone();second.name="cache_second".into();second.parameter="kv_second".into();c.resources.push(second);
    c.max_frame_bytes=65536;
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    block_on(async {
        let name="shared-original-publication-owner";
        let request=client.begin_named_request_async(name,Some(name)).await.unwrap();
        let configs=["cache","cache_second"].into_iter().map(|resource|
            serde_json::from_value::<NativeKvConfig>(json!({"resource":resource,"component":"kv","pool":"host",
                "rank":{"rank":0,"component":0}})).unwrap()).collect::<Vec<_>>();
        let owner=client.publication_owner(name,Some(name),request,configs.clone()).unwrap();
        assert!(Arc::ptr_eq(&owner,&client.publication_owner(name,Some(name),request,configs.clone()).unwrap()));
        assert!(client.publication_owner(name,Some(name),request,configs[..1].to_vec()).is_err(),"partial alias roster must not redefine context");
        let mut leases=vec![];let mut reference=None;
        for config in configs.into_iter().take(1) {
            let input=KvStatic::prepare_async(client.clone(),request,config,
                PageAllocationIntent {read_page_ids:vec![],cow_source_page_id:None,private_pages:1, cow_valid_bytes: None},4,true).await.unwrap()
                .with_publication_owner(owner.clone()).await.unwrap();
            let lease=input.finish_alloc_async(0).await.unwrap();
            let context=owner.context().await.unwrap().unwrap();
            assert_eq!(context.declaration().lanes.len(),1,"direct engine native submission declares no fictional workers");
            assert_eq!(context.declaration().lanes[0].domains.len(),2);
            if let Some(previous)=reference {assert_eq!(previous,context.reference());}else{reference=Some(context.reference());}
            leases.push(lease);
        }
        // One alias stays unused, the other is scratch only: no forward was submitted and
        // no canonical business range was declared. Allocation alone is not coverage.
        owner.finish_async(false,false).await.unwrap();
        for lease in leases {lease.close_async().await.unwrap();}
        retire(&client,name,false).await;empty(&client).await;
        assert!(client.existing_publication_owner(name,Some(name),request).unwrap().is_none());
    });
    client.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn checkpoint_probe_existing_prefix_reuses_original_match_and_replays_after_ack() {
    use omni_flow_data_flow_v2::{sdk::{checkpoint::{self,CheckpointStorageSchema,CheckpointColumn,CheckpointRestorePlan,
        CheckpointPublication,write_checkpoint},resource_prepare::{self,PrepareRequest},sequence::NativeKvConfig},
        service::resource_prepare::{ResourcePrepareSource,ResourcePrefixPolicy},
        core::layout::DType,global_param::{sequence::identity::IdentityRows,checkpoint::{restore::ComponentKey,
            retention::RetentionPolicy}},memory::{ExternalTensorRead,TensorReadPlan},tmp_param::TensorSpec,weight_share::Dtype};
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);
    c.metadata_domain=Some("checkpoint-materialization".into());
    c.max_frame_bytes=65536;c.pools[0].slots=32;c.transfers.max_records=256;
    c.registration=Some(omni_flow_data_flow_v2::service::registry::RegistrationLimits {
        max_resources:4,max_pools:5,max_slots:256,max_device_bytes:0,max_file_bytes:512});
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    let seed_request=client.begin_named_request("checkpoint-seed",Some("checkpoint-session")).unwrap();
    // One-time schema registration is intentionally synchronous. All request
    // checkpoint copy, publication, read and preparation below are native IO.
    let storage=checkpoint::register_storage(&client,seed_request,CheckpointStorageSchema {
        parameter:"checkpoint-state".into(),revision:"v1".into(),pages:16,
        fields:vec![CheckpointColumn {key:ComponentKey {field:"state".into(),rank:0},dtype:DType::U8,
            shape:vec![8],lookahead:0,contiguous_bytes:None,partition:None}],tiers:vec![],
        watermark_enabled:false,watermark_batch_pages:1,arena:None}).unwrap();
    let plan=CheckpointRestorePlan {parameter:storage["parameter"].as_str().unwrap().into(),
        chain:storage["chain"].as_str().unwrap().into(),fields:serde_json::from_value(storage["fields"].clone()).unwrap()};
    let socket=c.socket.clone();
    // Keep the idle owner connection alive through the readiness assertion.
    // Dropping the final Arc inside the IO task starts independent disconnect
    // cleanup; completion of that task does not join the disconnect RPC.
    let owner_connection = client.clone();
    block_on(omni_native_runtime::io::submit(async move {
      omni_native_runtime::io::timeout(Duration::from_secs(30),async move {
        let hashes:IdentityRows=(1i128..=8).collect::<Vec<_>>().into();
        let hash_strings=(1..=8).map(|id|id.to_string()).collect::<Vec<_>>();
        let (_,pages,_)=omni_flow_data_flow_v2::global_param::resource_prepare::kv_input_pages(&hashes,4,0,None).unwrap();
        seed(&client,&pages).await;
        let payload=vec![17u8;8];let mut source=unsafe {ExternalTensorRead::from_ready(
            TensorReadPlan::new(payload.as_ptr() as u64,TensorSpec::contiguous(Dtype::U8,vec![8])).unwrap(),None)}.unwrap();
        let written=write_checkpoint(client.clone(),seed_request,4,plan.fields.clone(),vec![&mut source]).await.unwrap();
        let publication=checkpoint::submit_publication(&client,seed_request,CheckpointPublication {
            parameter:plan.parameter.clone(),name:"checkpoint-session".into(),chain:plan.chain.clone(),
            policy:RetentionPolicy::interval(4,true).unwrap(),accepted_end:4,expected:None,predecessor:None,
            hash_ids:hash_strings[..4].to_vec(),boundary_macro_page_ids:Default::default(),writes:vec![serde_json::from_value(written).unwrap()]}).await.unwrap();
        checkpoint::wait_publication(&client,seed_request,publication["operation"].as_u64().unwrap()).await.unwrap();
        for mode in 0..5 {
            let name=format!("checkpoint-probe-{mode}");let request=client.begin_named_request_async(&name,Some(&name)).await.unwrap();
            let kv:NativeKvConfig=serde_json::from_value(json!({"resource":"cache","component":"kv","pool":"host","rank":{"rank":0,"component":0}})).unwrap();
            let probe=resource_prepare::prepare_async(client.clone(),request,PrepareRequest {
                kv_options:None,existing_allocations:vec![],publication_context:None,session:None,demand_policy:None,serving:None,
                source:ResourcePrepareSource::NewInput {page_ids:pages.clone(),total_len:8,kv_end:8},kv:Some(kv.clone()),allocate_kv:false,
                page_size:4,allocation_budget:4,prefix:ResourcePrefixPolicy::MaxAvailable {limit:None,min_forward_rows:0},demands:vec![],
            }).await.unwrap();
            assert_eq!(probe.prefix_len,8);
            if mode==3 {
                let failed=resource_prepare::prepare_async(client.clone(),request,PrepareRequest {
                    kv_options:None,existing_allocations:vec![],publication_context:None,session:None,demand_policy:None,serving:None,
                    source:ResourcePrepareSource::ExistingPrefix {match_operation:probe.source_operation,page_ids:pages.clone(),total_len:8,kv_end:8},
                    kv:Some(kv.clone()),allocate_kv:true,page_size:4,allocation_budget:4,
                    prefix:ResourcePrefixPolicy::Exact {rows:9},demands:vec![],
                }).await;
                assert!(failed.is_err(),"invalid policy prefix must reject final preparation");
                probe.close_readonly_async().await.unwrap();
                let poll=client.call_async(json!({"method":"transfer","request":{"operation":"poll_request","owner":client.owner().unwrap(),"request":request}})).await.unwrap();
                assert!(!poll["operations"].as_array().unwrap().iter().any(|row|row["operation"]==probe.source_operation || row["operation"]==probe.receipt_operation));
                let continued=resource_prepare::prepare_async(client.clone(),request,PrepareRequest {
                    kv_options:None,existing_allocations:vec![],publication_context:None,session:None,demand_policy:None,serving:None,
                    source:ResourcePrepareSource::NewInput {page_ids:pages.clone(),total_len:8,kv_end:8},kv:Some(kv),allocate_kv:false,
                    page_size:4,allocation_budget:0,prefix:ResourcePrefixPolicy::Exact {rows:0},demands:vec![],
                }).await.unwrap();
                continued.close_readonly_async().await.unwrap();retire(&client,&name,true).await;continue;
            }
            let selected=plan.prepare_declared(&client,request,if mode==2 {"absent-checkpoint"}else{"checkpoint-session"},
                if mode==1 {2}else{8},hash_strings.clone(),
                omni_flow_data_flow_v2::global_param::resource_prepare::CheckpointEndpointConstraints {
                    total_rows:8,atomic_ranges:if mode==4 {vec![[0,5]]}else{vec![]},chunk_rows:0,
                }).await.unwrap();
            let prefix=selected.receipt()["end"].as_u64().unwrap();assert_eq!(prefix,if mode==0 {4}else{0});
            let checkpoint_operation=selected.preparation_operation(&client,request,usize::try_from(prefix).unwrap()).unwrap();
            let mut materialization_replay=None;
            if mode==0 {
                let read_operation=checkpoint_operation.unwrap();
                let owner=client.owner().unwrap();
                // Materialization returns original request-owned reader grants,
                // not metadata-ready flags. Inspect actual shared Host bytes.
                let field=&selected.receipt()["fields"][0];
                let cap=&field["capability"];
                let mut grant=unsafe {omni_flow_data_flow_v2::sdk::host::attach_async(&socket,
                    &omni_flow_data_flow_v2::service::protocol::HostAttach {host:true,owner,request,
                        operation:cap["operation"].as_u64().unwrap(),
                        participant:serde_json::from_value(cap["participant"].clone()).unwrap()},Duration::from_secs(2)).await}.unwrap();
                assert!(grant.read_only());
                unsafe {
                    let views=grant.views().unwrap();let segment=&field["segments"][0];
                    let view=&views[usize::try_from(segment["index"].as_u64().unwrap()).unwrap()];
                    let offset=usize::try_from(segment["offset"].as_u64().unwrap()).unwrap();
                    let bytes=usize::try_from(segment["bytes"].as_u64().unwrap()).unwrap();
                    assert!(offset.checked_add(bytes).unwrap()<=view.bytes);
                    assert_eq!(std::slice::from_raw_parts((view.address as usize+offset) as *const u8,bytes),payload.as_slice());
                }
                let prefix_id=client.next_operation_id(request).unwrap();
                let reader_id=client.next_operation_id(request).unwrap();
                let materialized_id=client.next_operation_id(request).unwrap();
                let wire=json!({"method":"transfer","request":{"operation":"submit_checkpoint_materialization",
                    "owner":owner,"request":request,"read_operation":read_operation,"receipt_operation":materialized_id,
                    "operations":[prefix_id,reader_id],"fields":plan.fields}});
                client.call_async(wire.clone()).await.unwrap();
                let ready=client.observe_operations_async(owner,request,&[materialized_id]).await.unwrap();
                assert_eq!(ready["operations"][0]["status"]["receipt"]["kind"],"checkpoint_restore");
                client.call_async(wire.clone()).await.unwrap();
                let replay=client.observe_operations_async(owner,request,&[materialized_id]).await.unwrap();
                assert_eq!(ready,replay,"same IDs preserve original materialization receipt");
                // Field/layout edits cannot replay the original IDs or mint
                // readers for descriptors absent from the acquired read.
                for change in 0..3 {
                    let mut invalid=wire.clone();
                    match change {
                        0=>invalid["request"]["fields"][0]["key"]["field"]=json!("unacquired"),
                        1=>invalid["request"]["fields"][0]["bytes"]=json!(9),
                        _=>invalid["request"]["fields"][0]["component"]=json!("unregistered"),
                    }
                    assert!(client.call_async(invalid).await.is_err());
                }
                materialization_replay=Some((wire,ready,read_operation));
                unsafe {grant.close_async().await.unwrap();}
            }
            let allocation=client.next_operation_id(request).unwrap();let receipt_id=client.next_operation_id(request).unwrap();
            let mut wire=declaration(pages.clone(),8,4);
            wire["source_operation"]=json!(probe.source_operation);wire["allocation_operation"]=json!(allocation);wire["receipt_operation"]=json!(receipt_id);
            wire["source"]=json!({"kind":"existing_prefix","match_operation":probe.source_operation,"page_ids":pages,"total_len":8,"kv_end":8});
            wire["prefix"]=json!({"kind":"exact","rows":prefix});
            wire["kv_options"]=json!({"checkpoint_operation":checkpoint_operation,
                "checkpoint_hash_ids":checkpoint_operation.map(|_|hashes.clone())});
            let before=client.call_async(json!({"method":"transfer","request":{"operation":"poll_request","owner":client.owner().unwrap(),"request":request}})).await.unwrap();
            let prefix_ids=|reply:&Value|reply["operations"].as_array().unwrap().iter()
                .filter(|row|row["status"]["state"]=="prefix_matched").map(|row|row["operation"].as_u64().unwrap())
                .collect::<std::collections::BTreeSet<_>>();
            let first=prepare(&client,request,wire.clone()).await.unwrap();
            let poll=client.call_async(json!({"method":"transfer","request":{"operation":"poll_request","owner":client.owner().unwrap(),"request":request}})).await.unwrap();
            assert_eq!(prefix_ids(&before),prefix_ids(&poll),"final allocation cannot create a second match");
            let matches=poll["operations"].as_array().unwrap().iter().filter(|row|row["status"]["state"]=="prefix_matched").collect::<Vec<_>>();
            // A warm checkpoint load may itself create a native field-reader
            // prefix; count the original KV source by its exact ID instead.
            assert_eq!(matches.iter().filter(|row|row["operation"]==probe.source_operation).count(),1);
            probe.close_readonly_async().await.unwrap();
            let poll=client.call_async(json!({"method":"transfer","request":{"operation":"poll_request","owner":client.owner().unwrap(),"request":request}})).await.unwrap();
            assert!(!poll["operations"].as_array().unwrap().iter().any(|row|row["operation"]==probe.source_operation || row["operation"]==probe.receipt_operation));
            let replay=prepare(&client,request,wire).await.unwrap();assert_eq!(first,replay,"exact admitted replay must precede source liveness validation");
            client.call_async(json!({"method":"transfer","request":{"operation":"release_prepared_allocation",
                "owner":client.owner().unwrap(),"request":request,"allocation_operation":allocation,"retire_receipt":true}})).await.unwrap();
            if let Some((wire,ready,read_operation))=materialization_replay {
                let owner=client.owner().unwrap();
                let before=client.call_async(json!({"method":"transfer","request":{"operation":"poll_request",
                    "owner":owner,"request":request}})).await.unwrap();
                // R and prefix consumed their read edges. ACK removes only
                // the successful read Job; its original request cleanup still
                // owns the checkpoint metadata lease until request drain.
                client.call_async(json!({"method":"transfer","request":{"operation":"retire_native_operations",
                    "owner":owner,"request":request,"operations":[read_operation]}})).await.unwrap();
                let after=client.call_async(json!({"method":"transfer","request":{"operation":"poll_request",
                    "owner":owner,"request":request}})).await.unwrap();
                let ids=|value:&Value|value["operations"].as_array().unwrap().iter()
                    .map(|row|row["operation"].as_u64().unwrap()).collect::<std::collections::BTreeSet<_>>();
                let mut expected=ids(&before);assert!(expected.remove(&read_operation));
                assert_eq!(ids(&after),expected,"ACK must preserve original cleanup and reader owners");
                client.call_async(wire.clone()).await.unwrap();
                let receipt_id=wire["request"]["receipt_operation"].as_u64().unwrap();
                assert_eq!(client.observe_operations_async(owner,request,&[receipt_id]).await.unwrap(),ready,
                    "exact replay after original read ACK must use original admitted digest");
                let mut changed=wire;changed["request"]["fields"][0]["bytes"]=json!(9);
                assert!(client.call_async(changed).await.is_err());
            }
            retire(&client,&name,true).await;
        }
        client.finish_named_request_async("checkpoint-seed",Some("checkpoint-session"),true).await.unwrap();
        // Remove physical content after a real metadata read acquired its
        // immutable descriptor. Metadata authority alone cannot create a grant.
        let missing_request=client.begin_named_request_async("checkpoint-missing",Some("checkpoint-missing")).await.unwrap();
        let selected=checkpoint::read_checkpoint(&client,missing_request,&plan.parameter,"checkpoint-session",&plan.chain,4,
            vec![omni_flow_data_flow_v2::global_param::checkpoint::restore::RestoreMember {
                key:plan.fields[0].key.clone(),kind:omni_flow_data_flow_v2::global_param::checkpoint::restore::RestoreKind::Checkpoint,optional:false}],
            vec![],&hash_strings).await.unwrap();
        assert_eq!(selected["end"],4);
        let page_id=selected["fields"][0]["pages"][0]["page"]["page_id"].as_u64().unwrap();
        let eviction=json!({"method":"evict","resource":plan.fields[0].resource,
            "component":plan.fields[0].component,"page_id":page_id,"pool":plan.fields[0].pool});
        assert!(matches!(client.call_async(eviction.clone()).await,Err(omni_flow_data_flow_v2::DataFlowError::Busy(_))),
            "the original acquired snapshot must protect its physical content");
        // Await the original request retirement, not merely release admission.
        // The original cleanup releases the actual metadata lease. Only now may
        // normal eviction remove content; the persistent manifest is a soft index.
        client.finish_named_request_async("checkpoint-missing",Some("checkpoint-missing"),true).await.unwrap();
        client.call_async(eviction).await.unwrap();
        let missing_request=client.begin_named_request_async("checkpoint-evicted",Some("checkpoint-evicted")).await.unwrap();
        let absent=checkpoint::read_checkpoint(&client,missing_request,&plan.parameter,"checkpoint-session",&plan.chain,4,
            vec![omni_flow_data_flow_v2::global_param::checkpoint::restore::RestoreMember {
                key:plan.fields[0].key.clone(),kind:omni_flow_data_flow_v2::global_param::checkpoint::restore::RestoreKind::Checkpoint,optional:false}],
            vec![],&hash_strings).await.unwrap();
        assert_eq!(absent["end"],0,"metadata alone cannot restore evicted physical checkpoint content");
        assert_eq!(absent["fields"],json!([]));
        let prefix_id=client.next_operation_id(missing_request).unwrap();
        let reader_id=client.next_operation_id(missing_request).unwrap();
        let receipt_id=client.next_operation_id(missing_request).unwrap();
        let owner=client.owner().unwrap();
        // A caller cannot turn a confirmed miss into the old one-field load plan.
        assert!(client.call_async(json!({"method":"transfer","request":{"operation":"submit_checkpoint_materialization",
            "owner":owner,"request":missing_request,"read_operation":absent["read_operation"],"receipt_operation":receipt_id,
            "operations":[prefix_id,reader_id],"fields":plan.fields}})).await.is_err());
        let grant=unsafe {omni_flow_data_flow_v2::sdk::host::attach_async(&socket,
            &omni_flow_data_flow_v2::service::protocol::HostAttach {host:true,owner,request:missing_request,
                operation:reader_id,participant:omni_flow_data_flow_v2::global_param::request_refs::RankComponent{rank:0,component:0}},Duration::from_secs(2)).await};
        assert!(grant.is_err(),"missing checkpoint must not expose a reader grant");
        client.finish_named_request_async("checkpoint-evicted",Some("checkpoint-evicted"),true).await.unwrap();

      }).await.expect("checkpoint probe service timeout")
    }).unwrap()).unwrap();
    let shutdown = request(&c.socket,json!({"method":"shutdown"})).unwrap();
    assert_eq!(shutdown["status"],"ok","checkpoint readiness rejected: {shutdown}");
    assert!(exit_status(&mut daemon).success());
    owner_connection.close();
}

#[test]
fn resource_prepare_declared_roster_rejects_unknown_alias_and_worker_rank() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);c.max_frame_bytes=65536;
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    block_on(async {
        for (index,resource,workers) in [(0,"unregistered_cache",vec![]),(1,"cache",vec![1u32]),(2,"cache",vec![0u32,0])] {
            let name=format!("invalid-declared-roster-{index}");
            let request=client.begin_named_request_async(&name,Some(&name)).await.unwrap();
            let mut plan=declaration(vec![11],4,0);
            plan["publication_context"]=json!({"kind":"create_declared","operation":4,"kv":[{
                "resource":resource,"component":"kv","pool":"host","rank":{"rank":0,"component":0}}],
                "worker_ranks":workers});
            assert!(prepare(&client,request,plan).await.is_err(),"invalid registry/participant roster admitted");
            retire(&client,&name,true).await;empty(&client).await;
        }
    });
    client.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn resource_prepare_declared_roster_cannot_expand_from_first_allocation() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);
    let mut second=c.resources[0].clone();second.name="second".into();second.parameter="second_parameter".into();c.resources.push(second);c.max_frame_bytes=65536;
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    block_on(async {
        let name="declared-first-subset";let request=client.begin_named_request_async(name,Some(name)).await.unwrap();
        let mut plan=declaration(vec![11],4,0);let declared=plan["kv"].clone();plan["kv"]["resource"]=json!("second");
        plan["publication_context"]=json!({"kind":"create_declared","operation":4,"kv":[declared],"worker_ranks":[]});
        assert!(prepare(&client,request,plan).await.is_err(),"first allocation silently expanded explicit roster");
        retire(&client,name,true).await;empty(&client).await;
    });
    client.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

#[test]
fn resource_prepare_original_owner_host_publication_and_missing_business_range() {
    use omni_flow_data_flow_v2::sdk::{kv_sequence::{KvStatic,ForwardPurpose},sequence::NativeKvConfig,kv_receipt::KvReceipt};
    use omni_flow_data_flow_v2::global_param::{allocation_plan::PageAllocationIntent,transfers::PublicationRange};
    use omni_flow_data_flow_v2::service::protocol::HostAttach;
    for publish in [true,false] {
        let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);
        c.max_frame_bytes=65536;
        let mut second=c.resources[0].clone();second.name="unused_cache".into();second.parameter="unused_kv".into();c.resources.push(second);
        let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
        let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
        let socket=c.socket.clone();let rpc=client.clone();
        block_on(omni_native_runtime::io::submit(async move {
            omni_native_runtime::io::timeout(Duration::from_secs(20),async move {
                let name="owner-host-publication";let request=rpc.begin_named_request_async(name,Some(name)).await.unwrap();
                let configs=["cache","unused_cache"].into_iter().map(|resource|
                    serde_json::from_value::<NativeKvConfig>(json!({"resource":resource,"component":"kv","pool":"host",
                        "rank":{"rank":0,"component":0}})).unwrap()).collect::<Vec<_>>();
                let owner=rpc.publication_owner(name,Some(name),request,configs.clone()).unwrap();
                let input=KvStatic::prepare_async(rpc.clone(),request,configs[0].clone(),
                    PageAllocationIntent {read_page_ids:vec![],cow_source_page_id:None,private_pages:1, cow_valid_bytes: None},4,true).await.unwrap()
                    .with_publication_owner(owner.clone()).await.unwrap();
                let lease=input.finish_alloc_async(0).await.unwrap();
                let context=owner.context().await.unwrap().unwrap();let lane=context.lane(0).unwrap();
                let domain=context.declaration().lanes[0].domains.iter().find(|domain|domain.resource=="kv").unwrap().clone();
                // Intent precedes any forward/publication, including the missing-work arm.
                owner.declare_expected(context.reference(),vec![PublicationRange {domain,start:0,end:4}]).await.unwrap();
                if publish {
                    let slots:Vec<u32>=serde_json::from_value(lease.receipt["branches"][0]["assignment"]["private_slots"].clone()).unwrap();
                    let producer=lease.begin_forward_for_pools_async(slots.clone(),&[],ForwardPurpose::Bounded).await.unwrap();
                    let participant=serde_json::from_value(producer.capabilities[0]["participant"].clone()).unwrap();
                    let mut grant=unsafe {omni_flow_data_flow_v2::sdk::host::attach_async(&socket,&HostAttach {
                        host:true,owner:lane.owner,request,operation:producer.operation,participant},Duration::from_secs(2)).await}.unwrap();
                    unsafe {for view in grant.views().unwrap() {std::ptr::write_bytes(view.address as *mut u8,19,view.bytes);}}
                    let publication=lease.publish_token_context_async(lane,slots,vec![92001],0,4).await.unwrap();
                    let receipt=KvReceipt::from_publication(lease.clone(),publication,false);
                    assert!(omni_native_runtime::io::timeout(Duration::from_millis(30),receipt.confirm()).await.is_err(),
                        "publication must wait for the actual outstanding Host grant");
                    unsafe {grant.close_async().await}.unwrap();
                    receipt.confirm().await.unwrap();
                }
                let result=owner.finish_async(false,false).await;
                assert_eq!(result.is_ok(),publish,"missing forward cannot reduce independently declared expected coverage");
                lease.close_async().await.unwrap();retire(&rpc,name,false).await;empty(&rpc).await;
            }).await.expect("owner Host lifecycle timeout")
        }).unwrap());
        client.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
        assert!(exit_status(&mut daemon).success());
    }
}

#[test]
fn checkpoint_materialization_waits_on_original_host_reader_byte_admission() {
    use omni_flow_data_flow_v2::{sdk::{checkpoint::{self,CheckpointStorageSchema,CheckpointColumn,CheckpointRestorePlan,
        CheckpointPublication,write_checkpoint},resource_prepare::{self,PrepareRequest},sequence::NativeKvConfig},
        service::resource_prepare::{ResourcePrepareSource,ResourcePrefixPolicy},
        core::layout::DType,global_param::{sequence::identity::IdentityRows,checkpoint::{restore::ComponentKey,
            retention::RetentionPolicy}},memory::{ExternalTensorRead,TensorReadPlan},tmp_param::TensorSpec,weight_share::Dtype};
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);
    c.metadata_domain=Some("checkpoint-capacity".into());
    c.max_frame_bytes=65536;c.pools[0].slots=32;c.transfers.max_records=256;c.transfers.max_active_bytes=8;
    c.registration=Some(omni_flow_data_flow_v2::service::registry::RegistrationLimits {
        max_resources:4,max_pools:5,max_slots:256,max_device_bytes:0,max_file_bytes:512});
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    let seed_request=client.begin_named_request("checkpoint-seed",Some("checkpoint-session")).unwrap();
    // One-time schema registration is intentionally synchronous. All request
    // checkpoint copy, publication, read and preparation below are native IO.
    let storage=checkpoint::register_storage(&client,seed_request,CheckpointStorageSchema {
        parameter:"checkpoint-state".into(),revision:"v1".into(),pages:16,
        fields:vec![CheckpointColumn {key:ComponentKey {field:"state".into(),rank:0},dtype:DType::U8,
            shape:vec![8],lookahead:0,contiguous_bytes:None,partition:None}],tiers:vec![],
        watermark_enabled:false,watermark_batch_pages:1,arena:None}).unwrap();
    let plan=CheckpointRestorePlan {parameter:storage["parameter"].as_str().unwrap().into(),
        chain:storage["chain"].as_str().unwrap().into(),fields:serde_json::from_value(storage["fields"].clone()).unwrap()};
    let socket=c.socket.clone();
    // Keep the idle owner connection alive through the readiness assertion.
    // Dropping the final Arc inside the IO task starts independent disconnect
    // cleanup; completion of that task does not join the disconnect RPC.
    let owner_connection = client.clone();
    block_on(omni_native_runtime::io::submit(async move {
      omni_native_runtime::io::timeout(Duration::from_secs(30),async move {
        let hashes:IdentityRows=(1i128..=8).collect::<Vec<_>>().into();
        let hash_strings=(1..=8).map(|id|id.to_string()).collect::<Vec<_>>();
        let (_,pages,_)=omni_flow_data_flow_v2::global_param::resource_prepare::kv_input_pages(&hashes,4,0,None).unwrap();
        seed(&client,&pages).await;
        let payload=vec![17u8;8];let mut source=unsafe {ExternalTensorRead::from_ready(
            TensorReadPlan::new(payload.as_ptr() as u64,TensorSpec::contiguous(Dtype::U8,vec![8])).unwrap(),None)}.unwrap();
        let written=write_checkpoint(client.clone(),seed_request,4,plan.fields.clone(),vec![&mut source]).await.unwrap();
        let publication=checkpoint::submit_publication(&client,seed_request,CheckpointPublication {
            parameter:plan.parameter.clone(),name:"checkpoint-session".into(),chain:plan.chain.clone(),
            policy:RetentionPolicy::interval(4,true).unwrap(),accepted_end:4,expected:None,predecessor:None,
            hash_ids:hash_strings[..4].to_vec(),boundary_macro_page_ids:Default::default(),writes:vec![serde_json::from_value(written).unwrap()]}).await.unwrap();
        checkpoint::wait_publication(&client,seed_request,publication["operation"].as_u64().unwrap()).await.unwrap();
        let request=client.begin_named_request_async("capacity-reader",Some("capacity-reader")).await.unwrap();
        let acquired=plan.prepare_declared(&client,request,"checkpoint-session",4,hash_strings.clone(),
            omni_flow_data_flow_v2::global_param::resource_prepare::CheckpointEndpointConstraints{
                total_rows:4,atomic_ranges:vec![],chunk_rows:0}).await.unwrap();
        assert_eq!(acquired.receipt()["end"],4);
        let owner=client.owner().unwrap();
        let participant=omni_flow_data_flow_v2::global_param::request_refs::RankComponent{rank:0,component:0};
        let first=acquired.receipt()["fields"][0]["capability"]["operation"].as_u64().unwrap();
        let mut blocking=unsafe {omni_flow_data_flow_v2::sdk::host::attach_async(&socket,
            &omni_flow_data_flow_v2::service::protocol::HostAttach {host:true,owner,request,operation:first,participant},Duration::from_secs(2)).await}.unwrap();
        let prefix=client.next_operation_id(request).unwrap();let reader=client.next_operation_id(request).unwrap();
        let receipt=client.next_operation_id(request).unwrap();
        client.call_async(json!({"method":"transfer","request":{"operation":"submit_checkpoint_materialization",
            "owner":owner,"request":request,"read_operation":acquired.receipt()["read_operation"],
            "receipt_operation":receipt,"operations":[prefix,reader],"fields":plan.fields}})).await.unwrap();
        loop {
            let status=client.call_async(json!({"method":"transfer","request":{"operation":"poll_request",
                "owner":owner,"request":request}})).await.unwrap();
            let operations=status["operations"].as_array().unwrap();
            // The admitted ReaderPreparation already has its exact eight-byte cost.
            // Await the actual prefix dependency, not the initial queued placeholder.
            // Byte-budget admission has no pool ticket and is publicly Queued.
            let prefix_ready=operations.iter().any(|row|row["operation"]==prefix
                && row["status"]["state"]=="prefix_matched");
            let byte_wait=operations.iter().any(|row|row["operation"]==receipt
                && matches!(row["status"]["state"].as_str(),Some("queued"|"waiting_capacity")));
            if prefix_ready && byte_wait {break;}
            omni_native_runtime::io::sleep(Duration::from_millis(1)).await.unwrap();
        }
        let unattached=unsafe {omni_flow_data_flow_v2::sdk::host::attach_async(&socket,
            &omni_flow_data_flow_v2::service::protocol::HostAttach {host:true,owner,request,operation:reader,participant},Duration::from_secs(2)).await};
        assert!(unattached.is_err(),"capacity blocked placeholder cannot grant a reader");
        let observed=[receipt];
        let mut pending=std::pin::pin!(client.observe_operations_async(owner,request,&observed));
        assert!(tokio::time::timeout(Duration::from_millis(50),pending.as_mut()).await.is_err(),
            "real open Host reader must retain the original eight-byte admission");
        unsafe {blocking.close_async().await.unwrap();}
        let completed=pending.await.unwrap();
        assert_eq!(completed["operations"][0]["status"]["receipt"]["kind"],"checkpoint_restore");
        let mut restored=unsafe {omni_flow_data_flow_v2::sdk::host::attach_async(&socket,
            &omni_flow_data_flow_v2::service::protocol::HostAttach {host:true,owner,request,operation:reader,participant},Duration::from_secs(2)).await}.unwrap();
        unsafe {
            assert!(restored.read_only());let views=restored.views().unwrap();
            assert_eq!(std::slice::from_raw_parts(views[0].address as *const u8,8),payload.as_slice());
            restored.close_async().await.unwrap();
        }
        client.finish_named_request_async("capacity-reader",Some("capacity-reader"),true).await.unwrap();
        client.finish_named_request_async("checkpoint-seed",Some("checkpoint-session"),true).await.unwrap();
      }).await.expect("checkpoint real reader capacity timeout")
    }).unwrap()).unwrap();
    let shutdown = request(&c.socket,json!({"method":"shutdown"})).unwrap();
    assert_eq!(shutdown["status"],"ok","checkpoint readiness rejected: {shutdown}");
    assert!(exit_status(&mut daemon).success());
    owner_connection.close();
}


#[test]
fn resource_prepare_owner_submission_close_and_cancel_keep_real_host_fence() {
    use omni_flow_data_flow_v2::sdk::{kv_sequence::{KvStatic,ForwardPurpose},sequence::NativeKvConfig,kv_receipt::KvReceipt};
    use omni_flow_data_flow_v2::global_param::{allocation_plan::PageAllocationIntent,transfers::PublicationRange};
    use omni_flow_data_flow_v2::service::protocol::HostAttach;
    for _ in [()] {
        let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);
        c.max_frame_bytes=65536;
        let mut second=c.resources[0].clone();second.name="unused_cache".into();second.parameter="unused_kv".into();c.resources.push(second);
        let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
        let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
        let socket=c.socket.clone();let rpc=client.clone();
        block_on(omni_native_runtime::io::submit(async move {
            omni_native_runtime::io::timeout(Duration::from_secs(20),async move {
                let name="owner-host-publication";let request=rpc.begin_named_request_async(name,Some(name)).await.unwrap();
                let configs=["cache","unused_cache"].into_iter().map(|resource|
                    serde_json::from_value::<NativeKvConfig>(json!({"resource":resource,"component":"kv","pool":"host",
                        "rank":{"rank":0,"component":0}})).unwrap()).collect::<Vec<_>>();
                let owner=rpc.publication_owner(name,Some(name),request,configs.clone()).unwrap();
                let accepted=owner.enter_submission_async().await.unwrap();
                // Multiple original branches are admitted concurrently.
                let concurrent=owner.enter_submission_async().await.unwrap();drop(concurrent);
                let input=KvStatic::prepare_async(rpc.clone(),request,configs[0].clone(),
                    PageAllocationIntent {read_page_ids:vec![],cow_source_page_id:None,private_pages:1, cow_valid_bytes: None},4,true).await.unwrap()
                    .with_publication_owner(owner.clone()).await.unwrap();
                let lease=input.finish_alloc_async(0).await.unwrap();
                let context=owner.context().await.unwrap().unwrap();let lane=context.lane(0).unwrap();
                let domain=context.declaration().lanes[0].domains.iter().find(|domain|domain.resource=="kv").unwrap().clone();
                // Intent precedes any forward/publication, including the missing-work arm.
                owner.declare_expected(context.reference(),vec![PublicationRange {domain,start:0,end:4}]).await.unwrap();
                {
                    let slots:Vec<u32>=serde_json::from_value(lease.receipt["branches"][0]["assignment"]["private_slots"].clone()).unwrap();
                    let producer=lease.begin_forward_for_pools_async(slots.clone(),&[],ForwardPurpose::Bounded).await.unwrap();
                    let participant=serde_json::from_value(producer.capabilities[0]["participant"].clone()).unwrap();
                    let mut grant=unsafe {omni_flow_data_flow_v2::sdk::host::attach_async(&socket,&HostAttach {
                        host:true,owner:lane.owner,request,operation:producer.operation,participant},Duration::from_secs(2)).await}.unwrap();
                    unsafe {for view in grant.views().unwrap() {std::ptr::write_bytes(view.address as *mut u8,19,view.bytes);}}
                    let publication=lease.publish_token_context_async(lane,slots,vec![92001],0,4).await.unwrap();
                    let receipt=KvReceipt::from_publication(lease.clone(),publication,false);
    let cancel_rpc=rpc.clone();
    let cancelled=omni_native_runtime::io::submit(async move {
        cancel_rpc.cancel_named_request_async(name,Some(name)).await
    }).unwrap();
    let mut finish=Box::pin(owner.finish_async(false,true));
    assert!(omni_native_runtime::io::timeout(Duration::from_millis(30),finish.as_mut()).await.is_err(),
        "accepted preparation remains owned during cancellation");
    drop(accepted);
    assert!(omni_native_runtime::io::timeout(Duration::from_millis(30),finish.as_mut()).await.is_err(),
        "cancellation must retain the actual outstanding Host grant");
    unsafe {grant.close_async().await}.unwrap();
    cancelled.await.unwrap().unwrap();
    let _=receipt.confirm().await;
    let terminal=finish.await;
    assert!(terminal.is_err(),"cancelled context cannot become successful coverage");
}
                lease.close_async().await.unwrap();retire(&rpc,name,true).await;empty(&rpc).await;
            }).await.expect("owner Host lifecycle timeout")
        }).unwrap());
        client.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
        assert!(exit_status(&mut daemon).success());
    }
}
#[test]
fn checkpoint_single_prepare_conflict_and_lost_reply_after_read_ack() {
    use omni_flow_data_flow_v2::{sdk::{checkpoint::{self,CheckpointStorageSchema,CheckpointColumn,CheckpointRestorePlan,
        CheckpointPublication,write_checkpoint},resource_prepare::{self,PrepareRequest},sequence::NativeKvConfig},
        service::resource_prepare::{ResourcePrepareSource,ResourcePrefixPolicy},
        core::layout::DType,global_param::{sequence::identity::IdentityRows,checkpoint::{restore::ComponentKey,
            retention::RetentionPolicy}},memory::{ExternalTensorRead,TensorReadPlan},tmp_param::TensorSpec,weight_share::Dtype};
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);
    c.metadata_domain=Some("checkpoint-capacity".into());
    c.max_frame_bytes=65536;c.pools[0].slots=32;c.transfers.max_records=256;c.transfers.max_active_bytes=8;
    c.registration=Some(omni_flow_data_flow_v2::service::registry::RegistrationLimits {
        max_resources:4,max_pools:5,max_slots:256,max_device_bytes:0,max_file_bytes:512});
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    let seed_request=client.begin_named_request("checkpoint-seed",Some("checkpoint-session")).unwrap();
    // One-time schema registration is intentionally synchronous. All request
    // checkpoint copy, publication, read and preparation below are native IO.
    let storage=checkpoint::register_storage(&client,seed_request,CheckpointStorageSchema {
        parameter:"checkpoint-state".into(),revision:"v1".into(),pages:16,
        fields:vec![CheckpointColumn {key:ComponentKey {field:"state".into(),rank:0},dtype:DType::U8,
            shape:vec![8],lookahead:0,contiguous_bytes:None,partition:None}],tiers:vec![],
        watermark_enabled:false,watermark_batch_pages:1,arena:None}).unwrap();
    let plan=CheckpointRestorePlan {parameter:storage["parameter"].as_str().unwrap().into(),
        chain:storage["chain"].as_str().unwrap().into(),fields:serde_json::from_value(storage["fields"].clone()).unwrap()};
    let socket=c.socket.clone();
    // Keep the idle owner connection alive through the readiness assertion.
    // Dropping the final Arc inside the IO task starts independent disconnect
    // cleanup; completion of that task does not join the disconnect RPC.
    let owner_connection = client.clone();
    block_on(omni_native_runtime::io::submit(async move {
      omni_native_runtime::io::timeout(Duration::from_secs(30),async move {
        let hashes:IdentityRows=(1i128..=8).collect::<Vec<_>>().into();
        let hash_strings=(1..=8).map(|id|id.to_string()).collect::<Vec<_>>();
        let (_,pages,_)=omni_flow_data_flow_v2::global_param::resource_prepare::kv_input_pages(&hashes,4,0,None).unwrap();
        seed(&client,&pages).await;
        let payload=vec![17u8;8];let mut source=unsafe {ExternalTensorRead::from_ready(
            TensorReadPlan::new(payload.as_ptr() as u64,TensorSpec::contiguous(Dtype::U8,vec![8])).unwrap(),None)}.unwrap();
        let written=write_checkpoint(client.clone(),seed_request,4,plan.fields.clone(),vec![&mut source]).await.unwrap();
        let publication=checkpoint::submit_publication(&client,seed_request,CheckpointPublication {
            parameter:plan.parameter.clone(),name:"checkpoint-session".into(),chain:plan.chain.clone(),
            policy:RetentionPolicy::interval(4,true).unwrap(),accepted_end:4,expected:None,predecessor:None,
            hash_ids:hash_strings[..4].to_vec(),boundary_macro_page_ids:Default::default(),writes:vec![serde_json::from_value(written).unwrap()]}).await.unwrap();
        checkpoint::wait_publication(&client,seed_request,publication["operation"].as_u64().unwrap()).await.unwrap();
        let blocker=client.begin_named_request_async("pipeline-blocker",Some("pipeline-blocker")).await.unwrap();
        let acquired=plan.prepare_declared(&client,blocker,"checkpoint-session",4,hash_strings.clone(),
            omni_flow_data_flow_v2::global_param::resource_prepare::CheckpointEndpointConstraints {
                total_rows:8,atomic_ranges:vec![],chunk_rows:0}).await.unwrap();
        let owner=client.owner().unwrap();
        let participant=omni_flow_data_flow_v2::global_param::request_refs::RankComponent{rank:0,component:0};
        let first=acquired.receipt()["fields"][0]["capability"]["operation"].as_u64().unwrap();
        let mut blocking=unsafe {omni_flow_data_flow_v2::sdk::host::attach_async(&socket,
            &omni_flow_data_flow_v2::service::protocol::HostAttach {host:true,owner,request:blocker,operation:first,participant},Duration::from_secs(2)).await}.unwrap();
        let request=client.begin_named_request_async("checkpoint-pipeline",Some("checkpoint-pipeline")).await.unwrap();
        let source_id=client.next_operation_id(request).unwrap();
        let final_id=client.next_operation_id(request).unwrap();
        let checkpoint=plan.preparation_declaration(&client,request,"checkpoint-session",8,hash_strings.clone(),
            omni_flow_data_flow_v2::global_param::resource_prepare::CheckpointEndpointConstraints {
                total_rows:8,atomic_ranges:vec![],chunk_rows:0}).unwrap();
        let mut prepared=declaration(pages.clone(),8,0);
        prepared["source_operation"]=json!(source_id);prepared["receipt_operation"]=json!(final_id);
        prepared["allocation_operation"]=Value::Null;
        let wire=json!({"method":"transfer","request":{"operation":"prepare_checkpoint_resources",
            "owner":owner,"request":request,"prepare":prepared,"checkpoint":checkpoint}});
        let rpc=client.clone();let first_wire=wire.clone();
        let pending=omni_native_runtime::io::submit(async move {rpc.call_async(first_wire).await}).unwrap();
        loop {
            let status=client.call_async(json!({"method":"transfer","request":{"operation":"poll_request",
                "owner":owner,"request":request}})).await.unwrap();
            if status["operations"].as_array().unwrap().iter().any(|row|
                row["operation"]==checkpoint.materialization_receipt_operation &&
                matches!(row["status"]["state"].as_str(),Some("queued"|"waiting_capacity"))) &&
                status["operations"].as_array().unwrap().iter().any(|row|
                    row["operation"].as_u64().is_some_and(|id|checkpoint.materialization_operations.contains(&id)) &&
                    row["status"]["state"]=="prefix_matched") {break;}
            omni_native_runtime::io::sleep(Duration::from_millis(1)).await.unwrap();
        }
        let mut conflict=wire.clone();conflict["request"]["checkpoint"]["fields"][0]["bytes"]=json!(9);
        assert!(omni_native_runtime::io::timeout(Duration::from_secs(2),client.call_async(conflict)).await.unwrap().is_err(),
            "changed immutable wire must reject without cancelling the accepted source/read batch");
        let status=client.call_async(json!({"method":"transfer","request":{"operation":"poll_request",
            "owner":owner,"request":request}})).await.unwrap();
        assert!(status["operations"].as_array().unwrap().iter().any(|row|
            row["operation"]==checkpoint.materialization_receipt_operation &&
                matches!(row["status"]["state"].as_str(),Some("queued"|"waiting_capacity"))) &&
                status["operations"].as_array().unwrap().iter().any(|row|
                    row["operation"].as_u64().is_some_and(|id|checkpoint.materialization_operations.contains(&id)) &&
                    row["status"]["state"]=="prefix_matched"),"{status}");
        unsafe {blocking.close_async().await.unwrap();}
        let first_reply=pending.await.unwrap().unwrap();
        let original=first_reply["operations"].as_array().unwrap().iter().find(|row|row["operation"]==final_id).unwrap()["status"]["receipt"].clone();
        assert_eq!(original["prefix_len"],4);
        let field=&original["checkpoint_restore"]["fields"][0];let capability=&field["capability"];
        let reader=capability["operation"].as_u64().unwrap();
        let mut grant=unsafe {omni_flow_data_flow_v2::sdk::host::attach_async(&socket,
            &omni_flow_data_flow_v2::service::protocol::HostAttach {host:true,owner,request,operation:reader,participant},Duration::from_secs(2)).await}.unwrap();
        unsafe {
            assert!(grant.read_only());let views=grant.views().unwrap();
            assert_eq!(std::slice::from_raw_parts(views[0].address as *const u8,8),payload.as_slice());
            grant.close_async().await.unwrap();
        }
        // Discard the delivered reply to emulate application-level reply loss.
        // Replay must work from the original final R even after read ACK; no
        // fresh metadata selection, read, materialization or allocation occurs.
        drop(first_reply);
        client.call_async(json!({"method":"transfer","request":{"operation":"retire_native_operations",
            "owner":owner,"request":request,"operations":[checkpoint.read_operation]}})).await.unwrap();
        let before=client.call_async(json!({"method":"transfer","request":{"operation":"poll_request",
            "owner":owner,"request":request}})).await.unwrap();
        assert!(!before["operations"].as_array().unwrap().iter().any(|row|row["operation"]==checkpoint.read_operation));
        let replay=client.call_async(wire.clone()).await.unwrap();
        assert_eq!(replay["operations"].as_array().unwrap().iter().find(|row|row["operation"]==final_id).unwrap()["status"]["receipt"],original);
        let after=client.call_async(json!({"method":"transfer","request":{"operation":"poll_request",
            "owner":owner,"request":request}})).await.unwrap();
        let ids=|reply:&Value|reply["operations"].as_array().unwrap().iter().map(|row|row["operation"].as_u64().unwrap()).collect::<std::collections::BTreeSet<_>>();
        assert_eq!(ids(&before),ids(&after),"lost reply replay cannot create fresh IO jobs");
        let mut conflict=wire;conflict["request"]["checkpoint"]["fields"][0]["bytes"]=json!(9);
        assert!(client.call_async(conflict).await.is_err());
        // Failure only in the FINAL allocation resolver, after source/read and
        // materialization have accepted real jobs. The coordinator must inspect
        // Failed reports and drain all descendants before returning the error.
        let failed_request=client.begin_named_request_async("checkpoint-final-failure",Some("checkpoint-final-failure")).await.unwrap();
        // Schema-valid declaration, but at least 33 private pages cannot fit the original
        // 32-slot pool. Unlike usize::MAX, this reaches the deferred FINAL
        // allocation after real checkpoint readers have been admitted.
        let mut failing=declaration(pages.clone(),8,33*4);
        failing["source_operation"]=json!(client.next_operation_id(failed_request).unwrap());
        failing["allocation_operation"]=json!(client.next_operation_id(failed_request).unwrap());
        failing["receipt_operation"]=json!(client.next_operation_id(failed_request).unwrap());
        let failed_checkpoint=plan.preparation_declaration(&client,failed_request,"checkpoint-session",8,hash_strings.clone(),
            omni_flow_data_flow_v2::global_param::resource_prepare::CheckpointEndpointConstraints {
                total_rows:8,atomic_ranges:vec![],chunk_rows:0}).unwrap();
        let failure=client.call_async(json!({"method":"transfer","request":{"operation":"prepare_checkpoint_resources",
            "owner":owner,"request":failed_request,"prepare":failing,"checkpoint":failed_checkpoint}})).await.unwrap_err();
        assert!(matches!(failure,omni_flow_data_flow_v2::DataFlowError::OperationFailed(_)),"{failure}");
        let drained=client.call_async(json!({"method":"transfer","request":{"operation":"poll_request",
            "owner":owner,"request":failed_request}})).await.unwrap();
        assert!(drained["operations"].as_array().unwrap().is_empty(),"final failure leaked original source/read/reader jobs: {drained}");
        retire(&client,"checkpoint-final-failure",false).await;
        client.finish_named_request_async("checkpoint-pipeline",Some("checkpoint-pipeline"),true).await.unwrap();

        client.finish_named_request_async("pipeline-blocker",Some("pipeline-blocker"),true).await.unwrap();
        client.finish_named_request_async("checkpoint-seed",Some("checkpoint-session"),true).await.unwrap();
        empty(&client).await;
      }).await.expect("single checkpoint preparation original ledger timeout")
    }).unwrap()).expect("checkpoint fixture native task panicked or was cancelled");
    let shutdown = request(&c.socket,json!({"method":"shutdown"})).unwrap();
    assert_eq!(shutdown["status"],"ok","checkpoint readiness rejected: {shutdown}");
    assert!(exit_status(&mut daemon).success());
    owner_connection.close();
}
#[test]
fn checkpoint_single_prepare_socket_reply_loss_replays_after_read_ack() {
    use omni_flow_data_flow_v2::{sdk::{checkpoint::{self,CheckpointStorageSchema,CheckpointColumn,CheckpointRestorePlan,
        CheckpointPublication,write_checkpoint},resource_prepare::{self,PrepareRequest},sequence::NativeKvConfig},
        service::resource_prepare::{ResourcePrepareSource,ResourcePrefixPolicy},
        core::layout::DType,global_param::{sequence::identity::IdentityRows,checkpoint::{restore::ComponentKey,
            retention::RetentionPolicy}},memory::{ExternalTensorRead,TensorReadPlan},tmp_param::TensorSpec,weight_share::Dtype};
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);
    c.metadata_domain=Some("checkpoint-capacity".into());
    c.max_frame_bytes=65536;c.pools[0].slots=32;c.transfers.max_records=256;c.transfers.max_active_bytes=8;
    c.registration=Some(omni_flow_data_flow_v2::service::registry::RegistrationLimits {
        max_resources:4,max_pools:5,max_slots:256,max_device_bytes:0,max_file_bytes:512});
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    let seed_request=client.begin_named_request("checkpoint-seed",Some("checkpoint-session")).unwrap();
    // One-time schema registration is intentionally synchronous. All request
    // checkpoint copy, publication, read and preparation below are native IO.
    let storage=checkpoint::register_storage(&client,seed_request,CheckpointStorageSchema {
        parameter:"checkpoint-state".into(),revision:"v1".into(),pages:16,
        fields:vec![CheckpointColumn {key:ComponentKey {field:"state".into(),rank:0},dtype:DType::U8,
            shape:vec![8],lookahead:0,contiguous_bytes:None,partition:None}],tiers:vec![],
        watermark_enabled:false,watermark_batch_pages:1,arena:None}).unwrap();
    let plan=CheckpointRestorePlan {parameter:storage["parameter"].as_str().unwrap().into(),
        chain:storage["chain"].as_str().unwrap().into(),fields:serde_json::from_value(storage["fields"].clone()).unwrap()};
    let socket=c.socket.clone();let observation=omni_flow_data_flow_v2::service::protocol::observation_socket(&c.socket);let proxy_path=dir.path().join("checkpoint-reply-loss.sock");
    // Keep the idle owner connection alive through the readiness assertion.
    // Dropping the final Arc inside the IO task starts independent disconnect
    // cleanup; completion of that task does not join the disconnect RPC.
    let owner_connection = client.clone();
    block_on(omni_native_runtime::io::submit(async move {
      omni_native_runtime::io::timeout(Duration::from_secs(30),async move {
        let hashes:IdentityRows=(1i128..=8).collect::<Vec<_>>().into();
        let hash_strings=(1..=8).map(|id|id.to_string()).collect::<Vec<_>>();
        let (_,pages,_)=omni_flow_data_flow_v2::global_param::resource_prepare::kv_input_pages(&hashes,4,0,None).unwrap();
        seed(&client,&pages).await;
        let payload=vec![17u8;8];let mut source=unsafe {ExternalTensorRead::from_ready(
            TensorReadPlan::new(payload.as_ptr() as u64,TensorSpec::contiguous(Dtype::U8,vec![8])).unwrap(),None)}.unwrap();
        let written=write_checkpoint(client.clone(),seed_request,4,plan.fields.clone(),vec![&mut source]).await.unwrap();
        let publication=checkpoint::submit_publication(&client,seed_request,CheckpointPublication {
            parameter:plan.parameter.clone(),name:"checkpoint-session".into(),chain:plan.chain.clone(),
            policy:RetentionPolicy::interval(4,true).unwrap(),accepted_end:4,expected:None,predecessor:None,
            hash_ids:hash_strings[..4].to_vec(),boundary_macro_page_ids:Default::default(),writes:vec![serde_json::from_value(written).unwrap()]}).await.unwrap();
        checkpoint::wait_publication(&client,seed_request,publication["operation"].as_u64().unwrap()).await.unwrap();
        let request=client.begin_named_request_async("socket-replay",Some("socket-replay")).await.unwrap();
        let owner=client.owner().unwrap();let source_id=client.next_operation_id(request).unwrap();let final_id=client.next_operation_id(request).unwrap();
        let checkpoint=plan.preparation_declaration(&client,request,"checkpoint-session",8,hash_strings.clone(),
            omni_flow_data_flow_v2::global_param::resource_prepare::CheckpointEndpointConstraints {total_rows:8,atomic_ranges:vec![],chunk_rows:0}).unwrap();
        let mut prepared=declaration(pages.clone(),8,0);prepared["source_operation"]=json!(source_id);
        prepared["receipt_operation"]=json!(final_id);prepared["allocation_operation"]=Value::Null;
        let wire=json!({"method":"transfer","request":{"operation":"prepare_checkpoint_resources",
            "owner":owner,"request":request,"prepare":prepared,"checkpoint":checkpoint}});
        // Same bounded OMUX framing as native_sdk's observation fault proxy.
        // The proxy reads the daemon's SUCCESS frame, then closes the real
        // consumer socket without forwarding even its header. The RPC caller
        // never receives or discards an application reply.
        let listener=std::os::unix::net::UnixListener::bind(&proxy_path).unwrap();
        let (sent,received)=omni_native_runtime::promise::promise();
        let relay=thread::spawn(move || {
            fn frame(socket:&mut UnixStream)->Vec<u8> {
                let mut header=[0u8;20];socket.read_exact(&mut header).unwrap();assert_eq!(&header[..4],b"OMUX");
                let size=u32::from_be_bytes(header[16..20].try_into().unwrap()) as usize;assert!(size<=65536);
                let mut body=vec![0;size];socket.read_exact(&mut body).unwrap();[header.as_slice(),body.as_slice()].concat()
            }
            let (mut incoming,_)=listener.accept().unwrap();incoming.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
            let mut daemon=UnixStream::connect(observation).unwrap();daemon.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
            let request=frame(&mut incoming);daemon.write_all(&request).unwrap();
            let reply=frame(&mut daemon);let reply:Value=serde_json::from_slice(&reply[20..]).unwrap();
            assert_eq!(reply["status"],"ok","fault must occur AFTER server success: {reply}");
            assert!(reply["data"]["operations"].as_array().expect("successful OMUX response data.operations").iter().any(|row|row["operation"]==final_id && row["status"]["state"]=="native_operation"),"{reply}");
            incoming.shutdown(std::net::Shutdown::Both).unwrap();drop(incoming);drop(daemon);drop(listener);
            assert!(sent.resolve(()));
        });
        let mux=omni_native_runtime::io::multiplex::Client::connect(proxy_path.clone(),omni_native_runtime::io::multiplex::Limits {
            max_in_flight:1,max_frame_bytes:65536,framing_timeout:Duration::from_secs(2)}).await.unwrap();
        let failed=omni_native_runtime::io::observe(mux.exchange(serde_json::to_vec(&wire).unwrap()).unwrap(),Some(Duration::from_secs(15)))
            .await.unwrap().expect("socket loss must resolve the original correlation");
        assert!(failed.is_none() || failed.is_some_and(|result|result.is_err()),"caller cannot receive the intercepted success frame");
        assert_eq!(received.await,Some(()));relay.join().unwrap();mux.close();
        let poll=client.call_async(json!({"method":"transfer","request":{"operation":"poll_request","owner":owner,"request":request}})).await.unwrap();
        let original=poll["operations"].as_array().unwrap().iter().find(|row|row["operation"]==final_id).unwrap()["status"]["receipt"].clone();
        assert_eq!(original["prefix_len"],4);
        let field=&original["checkpoint_restore"]["fields"][0];let cap=&field["capability"];
        let mut grant=unsafe {omni_flow_data_flow_v2::sdk::host::attach_async(&socket,&omni_flow_data_flow_v2::service::protocol::HostAttach {
            host:true,owner,request,operation:cap["operation"].as_u64().unwrap(),participant:serde_json::from_value(cap["participant"].clone()).unwrap()},Duration::from_secs(2)).await}.unwrap();
        unsafe {assert!(grant.read_only());let views=grant.views().unwrap();assert_eq!(std::slice::from_raw_parts(views[0].address as *const u8,8),payload.as_slice());grant.close_async().await.unwrap();}
        client.call_async(json!({"method":"transfer","request":{"operation":"retire_native_operations","owner":owner,"request":request,
            "operations":[checkpoint.read_operation]}})).await.unwrap();
        let before=client.call_async(json!({"method":"transfer","request":{"operation":"poll_request","owner":owner,"request":request}})).await.unwrap();
        assert!(!before["operations"].as_array().unwrap().iter().any(|row|row["operation"]==checkpoint.read_operation));
        let replay=client.call_async(wire.clone()).await.unwrap();
        assert_eq!(replay["operations"].as_array().unwrap().iter().find(|row|row["operation"]==final_id).unwrap()["status"]["receipt"],original);
        let after=client.call_async(json!({"method":"transfer","request":{"operation":"poll_request","owner":owner,"request":request}})).await.unwrap();
        let ids=|reply:&Value|reply["operations"].as_array().unwrap().iter().map(|row|row["operation"].as_u64().unwrap()).collect::<std::collections::BTreeSet<_>>();
        assert_eq!(ids(&before),ids(&after),"socket-loss replay must reuse original accepted jobs");
        let mut changed=wire;changed["request"]["checkpoint"]["fields"][0]["bytes"]=json!(9);
        assert!(client.call_async(changed).await.is_err());
        retire(&client,"socket-replay",true).await;
        client.finish_named_request_async("checkpoint-seed",Some("checkpoint-session"),true).await.unwrap();empty(&client).await;
      }).await.expect("real socket checkpoint reply-loss timeout")
    }).unwrap()).unwrap();
    let shutdown = request(&c.socket,json!({"method":"shutdown"})).unwrap();
    assert_eq!(shutdown["status"],"ok","checkpoint readiness rejected: {shutdown}");
    assert!(exit_status(&mut daemon).success());
    owner_connection.close();
}

#[test]
#[ignore="D11 real daemon owner Join queue measurement; exclusive performance window"]
fn publication_owner_join_real_io_queue_benchmark() {
    use omni_flow_data_flow_v2::sdk::{kv_sequence::KvStatic,sequence::NativeKvConfig};
    use omni_flow_data_flow_v2::global_param::allocation_plan::PageAllocationIntent;
    use std::time::Instant;
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);
    let mut second=c.resources[0].clone();second.name="cache_second".into();second.parameter="kv_second".into();c.resources.push(second);
    c.max_frame_bytes=1<<20;c.pools[0].slots=128;
    c.transfers.capacity=512;c.transfers.reserved_demand=16;c.transfers.max_records=4096;c.transfers.max_active_bytes=1<<24;
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    block_on(async {
        let configs=["cache","cache_second"].into_iter().map(|resource|
            serde_json::from_value::<NativeKvConfig>(json!({"resource":resource,"component":"kv","pool":"host",
                "rank":{"rank":0,"component":0}})).unwrap()).collect::<Vec<_>>();
        for branches in [1usize,2,8] { for round in 0..7 { for concurrent in if round%2==0 {[false,true]}else{[true,false]} {
            let name=format!("d11-{branches}-{round}-{concurrent}");
            let request_id=client.begin_named_request_async(&name,Some(&name)).await.unwrap();
            let owner=client.publication_owner(&name,Some(&name),request_id,configs.clone()).unwrap();
            // Establish Create outside timing: every measured operation is Join
            // against the SAME original owner and fixed full registered roster.
            let seed=KvStatic::prepare_async(client.clone(),request_id,configs[0].clone(),
                PageAllocationIntent {read_page_ids:vec![],cow_source_page_id:None,private_pages:1, cow_valid_bytes: None},4,true).await.unwrap()
                .with_publication_owner(owner.clone()).await.unwrap().finish_alloc_async(0).await.unwrap();
            let reference=owner.context().await.unwrap().unwrap().reference();
            let mut inputs=Vec::new();
            for branch in 0..branches {
                inputs.push(KvStatic::prepare_async(client.clone(),request_id,configs[branch%configs.len()].clone(),
                    PageAllocationIntent {read_page_ids:vec![],cow_source_page_id:None,private_pages:1, cow_valid_bytes: None},4,true).await.unwrap()
                    .with_publication_owner(owner.clone()).await.unwrap());
            }
            let started=Instant::now();
            let mut results=Vec::new();
            if concurrent {
                results=omni_native_runtime::task::collect_bounded(inputs.into_iter().enumerate().map(|(branch,input)|async move {
                    let begin=Instant::now();let lease=input.finish_alloc_async(0).await.unwrap();
                    (branch,begin.elapsed().as_nanos(),lease)
                }),std::num::NonZeroUsize::new(branches).unwrap()).await;
            } else {
                for (branch,input) in inputs.into_iter().enumerate() {
                    let begin=Instant::now();let lease=input.finish_alloc_async(0).await.unwrap();
                    results.push((branch,begin.elapsed().as_nanos(),lease));
                }
            }
            let wall=started.elapsed().as_nanos();
            assert_eq!(owner.context().await.unwrap().unwrap().reference(),reference);
            let samples=results.iter().map(|(branch,elapsed,_)|(*branch,*elapsed)).collect::<Vec<_>>();
            // Scratch has no independent publish obligation. Full owner final
            // closure and actual allocation/request retirement remain mandatory.
            owner.finish_async(false,false).await.unwrap();
            for (_,_,lease) in results {lease.close_async().await.unwrap();}
            seed.close_async().await.unwrap();retire(&client,&name,false).await;empty(&client).await;
            if round>0 {println!("d11_join branches={branches} round={round} concurrent={concurrent} wall_ns={wall} branch_latency_ns={samples:?}");}
        }}}
    });
    client.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}

// An existing private allocation is authoritative; binding a new publication
// context does not require re-acquiring the same logical rows from global cache.
#[test]
fn resident_context_empty_cache_range_preserves_authority_and_reference_bounds() {
    use omni_flow_data_flow_v2::{sdk::resource_prepare::{prepare_async,PrepareRequest},
        service::resource_prepare::{ResourcePrepareSource,ResourcePrefixPolicy,ResourcePublicationContext}};
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();
    let mut c=config(dir.path(),true);c.max_frame_bytes=1<<20;c.io_timeout_ms=5000;
    c.transfers.max_records=256;c.transfers.capacity=128;
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    block_on(async {
        seed(&client,&(101..117).collect::<Vec<_>>()).await;
        for cancelled in [false,true] {
            let name=format!("resident-empty-{cancelled}");
            let request=client.begin_named_request_async(&name,Some(&name)).await.unwrap();
            let kv=serde_json::from_value(declaration(vec![],0,0)["kv"].clone()).unwrap();
            let mut initial=prepare_async(client.clone(),request,PrepareRequest {
                kv_options:None,existing_allocations:vec![],publication_context:None,
                session:None,demand_policy:None,serving:None,
                source:ResourcePrepareSource::NewInput {page_ids:vec![],total_len:0,kv_end:0},
                kv:Some(kv),allocate_kv:true,page_size:4,allocation_budget:64,
                prefix:ResourcePrefixPolicy::Exact {rows:0},demands:vec![],
            }).await.unwrap();
            let lease=initial.kv.take().unwrap();let allocation=lease.preparation_allocation().unwrap();
            for rows in [4,16,64] {
                let context=client.next_operation_id(request).unwrap();
                let declaration=|allocation|PrepareRequest {
                    kv_options:None,existing_allocations:vec![allocation],
                    publication_context:Some(ResourcePublicationContext::Create {operation:context}),
                    session:None,demand_policy:None,serving:None,
                    source:ResourcePrepareSource::NewInput {page_ids:vec![],total_len:rows,kv_end:0},
                    kv:Some(serde_json::from_value(super::resource_prepare::declaration(vec![],0,0)["kv"].clone()).unwrap()),
                    allocate_kv:false,page_size:4,allocation_budget:0,
                    prefix:ResourcePrefixPolicy::Exact {rows:0},demands:vec![],
                };
                let mut foreign=allocation;foreign.request=request+1;
                assert!(prepare_async(client.clone(),request,declaration(foreign)).await.is_err(),
                    "an empty cache range must not bypass original allocation ownership");
                let prepared=prepare_async(client.clone(),request,declaration(allocation)).await.unwrap();
                assert_eq!(prepared.raw["total_len"],rows);
                assert_eq!(prepared.raw["kv_hit_len"],0);
                assert!(prepared.kv.is_none());
                let context=prepared.publication_context.as_ref().unwrap();
                for lane in &context.declaration().lanes {
                    if lane.lane!=0 {context.seal_async(lane.lane,false).await.unwrap();}
                }
                let expected=context.declaration().lanes[0].domains.iter().map(|domain|
                    omni_flow_data_flow_v2::global_param::transfers::PublicationRange {
                        domain:domain.clone(),start:0,end:0,
                    }).collect();
                context.finish_async(expected,false).await.unwrap();
                prepared.close_readonly_async().await.unwrap();
                let health=client.call_async(json!({"method":"health"})).await.unwrap();
                assert_eq!(health["global_held_references"],0,
                    "resident rebinding must not accumulate global cache readers: {health}");
            }
            if !cancelled {lease.close_async().await.unwrap();}
            retire(&client,&name,cancelled).await;empty(&client).await;
        }
    });
    client.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}
