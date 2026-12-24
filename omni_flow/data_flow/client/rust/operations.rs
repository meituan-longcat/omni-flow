//! Operation observation is a domain protocol; no Python callbacks or models.
use super::RpcClient;
use crate::{lifecycle::OwnerToken,types::{DataFlowError,Result}};
use serde_json::Value;
use std::task::Poll;

pub(crate) fn operation_status(result:&mut Value,operation:u64)->Result<Poll<Value>> {
    let status=result.get_mut("operations").and_then(Value::as_array_mut)
        .and_then(|ops|ops.iter_mut().find(|op|op["operation"].as_u64()==Some(operation)))
        .and_then(|op|op.get_mut("status")).ok_or_else(||DataFlowError::Stale("native operation absent".into()))?;
    // The reply owns this receipt. Move it only after the original terminal
    // classifier proves completion; pending/error and sibling entries stay intact.
    Ok(operation_result(status)?.map(|()|status.take()))
}
pub(crate) fn operation_result(status:&Value)->Result<Poll<()>> {
    match status["state"].as_str() {
        Some("queued"|"running"|"waiting_dependencies"|"waiting_capacity"|"cancel_requested")=>Ok(Poll::Pending),
        Some("failed") if status["quarantined"]==true=>Err(DataFlowError::Quarantined(status.to_string())),
        Some("failed") if status["quarantined"]==false=>Err(DataFlowError::OperationFailed(status.to_string())),
        Some("failed"|"expired")=>Err(DataFlowError::Transfer(status.to_string())),
        Some("cancelled")=>Err(DataFlowError::Cancelled),
        Some("quarantined")=>Err(DataFlowError::Quarantined(status.to_string())),
        // Only daemon-declared terminal receipts prove completion. Unknown
        // states (including newer pending phases) must not release resources.
        Some("native_operation"|"complete"|"prepared"|"prepared_group"|"history_published"|"history_finalized"
            |"joint_published"|"native_produced"|"native_producer_group"|"native_ranges_frozen"|"native_read"
            |"pool_closed"|"resources_released"|"history_frozen"|"tensor_ready"
            |"resharded"|"sequence_matched"|"prefix_matched")=>Ok(Poll::Ready(())),
        _=>Err(DataFlowError::Invalid("native operation status schema".into())),
    }
}
pub async fn wait_async(client:&RpcClient,owner:OwnerToken,request:u64,operation:u64)->Result<Value> {
    wait_projection_async(client,owner,request,operation,false).await
}
/// Observe the same physical terminal result without exporting native pages.
/// Callers requiring page descriptors must keep using wait_async.
pub async fn wait_native_completion_async(client:&RpcClient,owner:OwnerToken,request:u64,operation:u64)->Result<Value> {
    wait_projection_async(client,owner,request,operation,true).await
}
async fn wait_projection_async(client:&RpcClient,owner:OwnerToken,request:u64,operation:u64,native_completion:bool)->Result<Value> {
    use crate::service::observability::{OperationIdentity,OperationOutcome,OperationSpan};
    let mut timing=OperationSpan::sdk(OperationIdentity {owner,request,operation},"terminal_receipt_wait");
    loop {
        let mut result=match client.observe_operations_projection_async(owner,request,&[operation],native_completion).await {
            Ok(value)=>value,
            Err(error)=>{if let Some(span)=&mut timing {span.finish(OperationOutcome::ObservationError);}return Err(error);}
        };
        match operation_status(&mut result,operation) {
            Ok(Poll::Pending)=>{},
            Ok(Poll::Ready(value))=>{if let Some(span)=&mut timing {span.finish(OperationOutcome::Completed);}return Ok(value);},
            Err(error)=>{if let Some(span)=&mut timing {span.finish(OperationOutcome::from_terminal_error(&error));}return Err(error);},
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn allocation_receipt(components:usize,pages:usize)->Value {
        use crate::global_param::{allocation_group::AllocationSummary,
            allocation_plan::PageSlotAssignment,transfers::TransferStatus};
        serde_json::to_value(TransferStatus::PreparedGroup {
            branches:(0..components).map(|index|AllocationSummary {
                branch:index as u64,read_pages:pages,pages:2,page_bytes:4096,
                assignment:Some(PageSlotAssignment {read_slots:(0..pages as u32).collect(),
                    cow_slot:Some(pages as u32),private_slots:vec![pages as u32+1]}),
            }).collect(),cancel_requested:false,
        }).unwrap()
    }
    #[test]
    fn terminal_receipt_moves_only_its_correlated_payload() {
        let status=allocation_receipt(96,16);
        let mut response=serde_json::json!({"operations":[
            {"operation":7,"status":{"state":"running"}},
            {"operation":9,"status":status},
            {"operation":11,"status":{"state":"native_read","cancel_requested":true}}]});
        let pointer=response["operations"][1]["status"]["branches"].as_array().unwrap().as_ptr();
        let original=response.clone();
        assert!(operation_status(&mut response,7).unwrap().is_pending());
        assert_eq!(response,original);
        let Poll::Ready(receipt)=operation_status(&mut response,9).unwrap() else {panic!("terminal receipt pending")};
        assert_eq!(receipt,original["operations"][1]["status"]);
        assert_eq!(receipt["branches"].as_array().unwrap().as_ptr(),pointer);
        assert_eq!(response["operations"][1]["operation"],9);
        assert!(response["operations"][1]["status"].is_null());
        assert_eq!(response["operations"][0],original["operations"][0]);
        assert_eq!(response["operations"][2],original["operations"][2]);
        assert!(operation_status(&mut response,11).unwrap().is_ready());
        assert!(matches!(operation_status(&mut response,9),Err(DataFlowError::Invalid(_))));
    }
    #[test]
    fn pending_and_failure_observation_do_not_consume_receipts() {
        for state in ["cancel_requested","failed","expired","cancelled","quarantined","waiting_remote_fence"] {
            let mut response=serde_json::json!({"operations":[{"operation":1,"status":{
                "state":state,"quarantined":false,"detail":{"ids":[1,2,3]}}}]});
            let original=response.clone();
            let _=operation_status(&mut response,1);
            assert_eq!(response,original);
        }
    }
    #[test]
    #[ignore="explicit owned terminal receipt local ABBA benchmark"]
    fn owned_receipt_local_cost() {
        use std::{hint::black_box,time::Instant};
        for (components,pages) in [(1,1),(96,1),(96,16),(256,32)] {
            let reply=serde_json::json!({"operations":[{"operation":1,"status":allocation_receipt(components,pages)}]});
            let mut samples=[Vec::new(),Vec::new()];
            for mode in [0,1,1,0,0,1,1,0] {
                // Both paths own the same decoded replies. Fixture creation is
                // outside timing; extraction and destruction are inside it.
                let replies=vec![reply.clone();128];
                let began=Instant::now();
                for mut response in replies {
                    let receipt=if mode==0 {response["operations"][0]["status"].clone()}
                        else {let Poll::Ready(value)=operation_status(&mut response,1).unwrap() else {panic!()};value};
                    black_box(receipt);
                }
                samples[mode].push(began.elapsed().as_secs_f64()*1e6/128.0);
            }
            for values in &mut samples {values.sort_by(f64::total_cmp);}
            eprintln!("owned_receipt components={components} pages={pages} clone_us={:.3} move_us={:.3}",
                (samples[0][1]+samples[0][2])/2.0,(samples[1][1]+samples[1][2])/2.0);
        }
    }
    #[test]
    fn unknown_status_never_proves_completion() {
        for status in [serde_json::json!({"state":"waiting_remote_fence"}),
            serde_json::json!({"state":"preloaded"}),serde_json::json!({"state":""}),
            serde_json::json!({"state":true}),serde_json::json!({})] {
            assert!(matches!(operation_result(&status),Err(DataFlowError::Invalid(_))));
        }
    }
    #[test]
    fn daemon_pending_and_terminal_receipts_keep_their_boundary() {
        use crate::global_param::transfers::TransferStatus;
        for status in [TransferStatus::Queued,TransferStatus::Running,
            TransferStatus::WaitingDependencies,TransferStatus::WaitingCapacity,
            TransferStatus::CancelRequested] {
            assert!(operation_result(&serde_json::to_value(status).unwrap()).unwrap().is_pending());
        }
        for status in [TransferStatus::NativeOperation {receipt:serde_json::json!({"kind":"checkpoint_read"}).into(),cancel_requested:false},
            TransferStatus::NativeOperation {receipt:serde_json::json!({"kind":"checkpoint_published"}).into(),cancel_requested:true},
            TransferStatus::NativeRead {cancel_requested:false},
            TransferStatus::ResourcesReleased,
            TransferStatus::NativeProducerGroup {allocation_operation:1,producer_operations:vec![3],page_count:0,cancel_requested:false},
            TransferStatus::NativeProducedSummary {page_count:0,cancel_requested:false}] {
            assert!(operation_result(&serde_json::to_value(status).unwrap()).unwrap().is_ready());
        }
    }
    #[test]
    fn only_explicit_confirmed_failure_proves_physical_completion() {
        for (state,quarantined,confirmed) in [("failed",Some(false),true),("failed",Some(true),false),
                ("failed",None,false),("expired",Some(false),false),("quarantined",Some(false),false)] {
            let status=serde_json::json!({"state":state,"quarantined":quarantined});
            let result=operation_status(&mut serde_json::json!({"operations":[{"operation":1,"status":status}]}),1);
            assert_eq!(matches!(result,Err(DataFlowError::OperationFailed(_))),confirmed);
        }
        assert!(matches!(operation_status(&mut serde_json::json!({"operations":[]}),1),Err(DataFlowError::Stale(_))));
    }
}
