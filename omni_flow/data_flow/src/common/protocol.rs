//! Daemon reply envelope and typed error conversion.
use crate::types::*;
use serde::{Serialize, Deserialize};

/// Static SDK/daemon schema pairing, checked by the existing owner handshake.
/// Revision 1 adds interned allocation page-ID sets; older peers have no value.
pub const SERVICE_WIRE_REVISION:u32=1;

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Response<T=serde_json::Value> {
    Ok { data: T },
    Error { kind: String, message: String },
}
impl<T> Response<T> {
    // Keep the owned payload until wire encoding; Value callers must not
    // recursively serialize an already constructed reply into another tree.
    pub fn ok(data:T)->Self {Self::Ok {data}}
}
impl Response {
    pub fn error(error: &DataFlowError) -> Self {
        let kind = match error {
            DataFlowError::Capacity(_) | DataFlowError::DeviceCapacity(_) => "capacity",
            DataFlowError::Invalid(_) => "invalid", DataFlowError::Exhausted(_) => "exhausted",
            DataFlowError::Busy(_) => "busy", DataFlowError::Stale(_) => "stale",
            DataFlowError::RemoteBusy(_) => "remote_busy",
            DataFlowError::NotFound(_) => "not_found", DataFlowError::Stopping => "stopping",
            DataFlowError::Cancelled => "cancelled",
            DataFlowError::MissingReplica => "missing_replica",
            DataFlowError::Transfer(_) => "transfer",
            DataFlowError::OperationFailed(_) => "operation_failed", DataFlowError::Io(_) => "io",
            DataFlowError::Protocol(_) => "protocol",
            DataFlowError::Quarantined(_) => "quarantined",
            DataFlowError::Metadata(_) => "metadata",
        };
        Self::Error { kind: kind.into(), message: error.to_string() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn owned_response_keeps_payload_storage_and_exact_wire_bytes() {
        let data=serde_json::json!({"operations":[{"operation":u64::MAX,"status":{
            "state":"native_operation","receipt":{"negative":i64::MIN,
                "identity":i128::MAX,"text":"中文\n\"\\","values":[null,true,0.1,-0.0]}}}]});
        let expected=serde_json::to_vec(&Response::Ok {data:serde_json::to_value(&data).unwrap()}).unwrap();
        let pointer=data["operations"].as_array().unwrap().as_ptr();
        let response=Response::ok(data);
        let Response::Ok {data}=&response else {panic!("owned success response")};
        assert_eq!(data["operations"].as_array().unwrap().as_ptr(),pointer);
        assert_eq!(serde_json::to_vec(&response).unwrap(),expected);
    }

    #[test]
    #[ignore="explicit owned daemon response encoding local ABBA benchmark"]
    fn owned_response_local_cost() {
        use crate::global_param::{allocation_group::AllocationSummary,
            allocation_plan::PageSlotAssignment,transfers::TransferStatus};
        use std::{hint::black_box,time::Instant};
        for components in [1,96,256] {
            let receipt=TransferStatus::PreparedGroup {branches:(0..components).map(|index|
                AllocationSummary {branch:index,read_pages:4,pages:2,page_bytes:4096,
                    assignment:Some(PageSlotAssignment {read_slots:vec![0,1,2,3],cow_slot:Some(4),private_slots:vec![5]})}
            ).collect::<Vec<_>>().into(),cancel_requested:false};
            let reply=serde_json::json!({"operations":[{"operation":7,"status":receipt}]});
            let mut samples=[Vec::new(),Vec::new()];
            for mode in [0,1,1,0,0,1,1,0] {
                let replies=vec![reply.clone();128];let began=Instant::now();
                for data in replies {
                    let response=if mode==0 {Response::Ok {data:serde_json::to_value(data).unwrap()}}
                        else {Response::ok(data)};
                    black_box(serde_json::to_vec(&response).unwrap());
                }
                samples[mode].push(began.elapsed().as_secs_f64()*1e6/128.0);
            }
            for values in &mut samples {values.sort_by(f64::total_cmp);}
            eprintln!("owned_response components={components} rebuild_us={:.3} owned_us={:.3} samples={samples:?}",
                (samples[0][1]+samples[0][2])/2.0,(samples[1][1]+samples[1][2])/2.0);
        }
    }
    #[test]
    fn typed_response_preserves_wire_envelope_and_numeric_boundaries() {
        #[derive(serde::Serialize)]
        struct Payload {operations:Vec<u64>,minimum:i64,text:String,optional:Option<u64>}
        let data=Payload {operations:vec![0,1,u64::MAX],minimum:i64::MIN,text:"回执\n\"\\".into(),optional:None};
        let expected=serde_json::to_value(Response::Ok {data:serde_json::to_value(&data).unwrap()}).unwrap();
        let bytes=serde_json::to_vec(&Response::Ok {data}).unwrap();
        let actual:serde_json::Value=serde_json::from_slice(&bytes).unwrap();
        assert_eq!(actual,expected);
        let Response::Ok {data}=serde_json::from_slice::<Response>(&bytes).unwrap() else {panic!("success envelope")};
        assert_eq!(data["operations"][2].as_u64(),Some(u64::MAX));
        assert_eq!(data["minimum"].as_i64(),Some(i64::MIN));
    }

    #[test]
    fn missing_replica_remains_distinct_from_missing_session_over_rpc() {
        let Response::Error {kind,message}=Response::error(&DataFlowError::MissingReplica) else {panic!("expected error")};
        assert_eq!(kind,"missing_replica");
        assert!(matches!(DataFlowError::from_wire(&kind,message),DataFlowError::MissingReplica));
    }
}
