//! One native RPC coordinator over original source/read, materialization, and
//! allocation batches. It never runs inside a scheduler worker or owns IO state.
use super::*;
use crate::{lifecycle::OwnerToken,service::resource_prepare::{ResourceCheckpointPreparation,ResourcePrepareRequest,ResourcePrepareSource},
    global_param::transfers::TransferStatus};

#[derive(Default)]
pub(super) struct PreparationStage {
    pub parent:Option<u64>,pub identity:Option<String>,pub read:Option<ResourceCheckpointPreparation>,pub restored:Option<Value>,
    pub restored_operation:Option<u64>}
impl PreparationStage {
    pub fn identity(&self)->Value {
        match self.restored_operation {
            Some(op)=>json!({"parent":self.parent,"pipeline":self.identity,"read":self.read,"restored":self.restored,"restored_operation":op}),
            None=>json!({"parent":self.parent,"pipeline":self.identity,"read":self.read,"restored":self.restored})}
    }
}
fn invalid(message:&str)->DataFlowError {DataFlowError::Invalid(message.into())}
pub(super) fn receipt(mut reply:Value,operation:u64)->Result<Value> {
    let rows=reply["operations"].as_array_mut().ok_or_else(||invalid("preparation stage operations"))?;
    let row=rows.iter_mut().find(|row|row["operation"].as_u64()==Some(operation)).ok_or_else(||invalid("preparation stage receipt absent"))?;
    let status=if row["status"].is_object() {&mut row["status"]}else{row};
    if status["state"]=="native_operation" && status["cancel_requested"]!=true {return Ok(status["receipt"].take());}
    if status["state"]=="failed" {
        let message=status["error"].as_str().unwrap_or("checkpoint stage failed").to_owned();
        return Err(if status["quarantined"]==true {DataFlowError::Quarantined(message)}else{DataFlowError::OperationFailed(message)});
    }
    if status["state"]=="cancelled" || status["cancel_requested"]==true {return Err(DataFlowError::Cancelled);}
    Err(invalid("preparation stage did not successfully commit"))

}
/// Match the original runtime source construction rule. Zero matched rows is
/// insufficient evidence: a cold real Prefix job still needs its exact proof.
fn reused_source(declared:&ResourcePrepareRequest)->Result<ResourcePrepareSource> {
    Ok(match &declared.source {
        ResourcePrepareSource::NewInput {page_ids,total_len,kv_end}=>{
            let no_tokens=match &declared.kv {
                Some(kv)=>kv.token_component_indices()?.is_empty(),None=>true};
            if page_ids.is_empty() || no_tokens {declared.source.clone()}else{ResourcePrepareSource::ExistingPrefix {
                match_operation:declared.source_operation,page_ids:page_ids.clone(),total_len:*total_len,kv_end:*kv_end}}
        },
        ResourcePrepareSource::ExistingPrefix {..}=>declared.source.clone(),
        ResourcePrepareSource::StaticIntent {..}=>return Err(invalid("checkpoint static source is unsupported"))})
}
fn validate_final_reply(reply:&Value,operation:u64)->Result<()> {
    let rows=reply["operations"].as_array().ok_or_else(||invalid("final preparation operations"))?;
    let mut found=false;
    for row in rows {
        let status=if row["status"].is_object() {&row["status"]}else{row};
        if status["state"]=="failed" {
            let message=status["error"].as_str().unwrap_or("final preparation failed").to_owned();
            return Err(if status["quarantined"]==true {DataFlowError::Quarantined(message)}else{DataFlowError::OperationFailed(message)});
        }
        if status["state"]=="cancelled" || status["cancel_requested"]==true {return Err(DataFlowError::Cancelled);}
        if row["operation"].as_u64()==Some(operation) {found=status["state"]=="native_operation";}
    }
    if !found {return Err(invalid("final preparation receipt did not commit"));}
    Ok(())
}
struct Blake3Writer(blake3::Hasher);
impl std::io::Write for Blake3Writer {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn checkpoint_pipeline_digest(prepare: &Value, checkpoint: &ResourceCheckpointPreparation) -> Result<String> {
    #[derive(serde::Serialize)]
    struct Envelope<'a> {
        prepare: &'a Value,
        checkpoint: &'a ResourceCheckpointPreparation,
    }
    let mut writer = Blake3Writer(blake3::Hasher::new());
    serde_json::to_writer(&mut writer, &Envelope { prepare, checkpoint })?;
    Ok(writer.0.finalize().to_hex().to_string())
}

impl ServiceRuntime {
    pub(super) async fn prepare_checkpoint_resources(&self,owner:OwnerToken,request:u64,prepare:Value,
        checkpoint:ResourceCheckpointPreparation)->Result<Value> {
        let digest=checkpoint_pipeline_digest(&prepare,&checkpoint)?;
        let mut declared:ResourcePrepareRequest=serde_json::from_value(prepare)?;
        let final_receipt=declared.receipt_operation;
        let source_receipt=checkpoint.source_receipt_operation;
        // A lost terminal reply is replayed from its original receipt before
        // inspecting an acquired read which the caller may already have ACKed.
        let existing=self.transfers.poll_request_operation(owner,request,Some(final_receipt));
        if let Ok(rows)=existing {
            if let Some(row)=rows.iter().find(|row|row.operation==final_receipt) {
                if let TransferStatus::NativeOperation {receipt,cancel_requested:false}=&row.status {
                    if receipt["checkpoint_pipeline"].as_str()!=Some(digest.as_str()) {return Err(invalid("checkpoint preparation replay declaration changed"));}
                    let operations=vec![final_receipt];
                    let result=self.transfers.wait_request_selected(owner,request,&operations).await.and_then(|reports| {
                        let reply=json!({"operations":reports});validate_final_reply(&reply,final_receipt)?;Ok(reply)
                    });
                    return self.finish_checkpoint_pipeline(owner,request,source_receipt,&digest,result).await;

                }
            }
        }
        let mut ids=std::collections::HashSet::new();
        for operation in [source_receipt,checkpoint.read_operation,checkpoint.cleanup_operation,checkpoint.materialization_receipt_operation]
            .into_iter().chain(checkpoint.materialization_operations.iter().copied()) {
            if operation==0 || operation==declared.source_operation || operation==final_receipt
                || Some(operation)==declared.allocation_operation || !ids.insert(operation) {return Err(invalid("checkpoint preparation stage identities"));}
        }
        if checkpoint.fields.is_empty() || checkpoint.fields.len()>4095 || checkpoint.materialization_operations.is_empty()
            || checkpoint.materialization_operations.len()>255 || checkpoint.hash_ids.len()>1_048_576 {
            return Err(invalid("checkpoint preparation declaration bounds"));
        }
        if !matches!(&declared.source,ResourcePrepareSource::NewInput {..}|ResourcePrepareSource::ExistingPrefix {..}) {
            return Err(invalid("checkpoint preparation requires original token input source"));
        }
        if declared.kv_options.as_ref().is_some_and(|options|options.checkpoint_operation.is_some() || options.extension.is_some()) {
            return Err(invalid("checkpoint pipeline cannot reinterpret an existing checkpoint or extension"));
        }
        // Keep Stage-1's committed `Prefix` slot footprint accounted in the
        // scheduler's `active_prepare` admission gate across checkpoint
        // materialization until Stage-2 `Allocation` commits or this RPC drains.
        let _multistage_guard = self.transfers.begin_multistage_prepare(owner, request);
        let result=async {
            let probe = ResourcePrepareRequest {
                kv_options: None,
                existing_allocations: Vec::new(),
                publication_context: None,
                session_activation: None,
                demand_policy: None,
                existing_serving: Vec::new(),
                serving: Vec::new(),
                source_operation: declared.source_operation,
                receipt_operation: source_receipt,
                allocation_operation: None,
                source: declared.source.clone(),
                kv: declared.kv.clone(),
                page_size: declared.page_size,
                allocation_budget: 0,
                prefix: declared.prefix.clone(),
                demands: Vec::new(),
                compact_aligned_assignments: declared.compact_aligned_assignments,
                compact_publication_context: false,
                allocation_wait_ms: None,
            };
            let root=self.prepare_resources_stage(owner,request,probe,PreparationStage {
                identity:Some(digest.clone()),read:Some(checkpoint.clone()),..Default::default()}).await?;
            let root=receipt(root,source_receipt)?;
            let mut selected=root["checkpoint_read"]["receipt"].clone();
            if selected["kind"]!="checkpoint_read" {return Err(invalid("checkpoint preparation read did not commit"));}
            let end=selected["end"].as_u64().ok_or_else(||invalid("checkpoint selected endpoint absent"))?;
            if end>root["prefix_len"].as_u64().ok_or_else(||invalid("checkpoint source bound absent"))? {
                return Err(invalid("checkpoint selected endpoint exceeds declared source policy"));
            }
            let required_rows=match &declared.prefix {
                crate::service::resource_prepare::ResourcePrefixPolicy::Declared {constraints}=>constraints.required_available_rows as u64,
                // Exact prefix in prepare_checkpoint bounds the maximum KV/history
                // prefix for both recomputable (strided tail-recompute) and strict
                // callers; strict exact-checkpoint enforcement lives in Declared
                // constraints and the SDK policy (require_exact_checkpoint).
                crate::service::resource_prepare::ResourcePrefixPolicy::Exact {..}
                | crate::service::resource_prepare::ResourcePrefixPolicy::MaxAvailable {..}=>0};
            if required_rows>0 && end<required_rows {
                return Err(invalid(&format!(
                    "required sparse checkpoint prefix is unavailable: restored={end}, required={required_rows}"
                )));
            }
            selected["read_operation"]=json!(checkpoint.read_operation);
            let (restored,restored_operation)=if end==0 {(Some(selected),None)} else {
                let mut ids=checkpoint.materialization_operations.iter().copied();
                let plan=crate::global_param::checkpoint::geometry::checkpoint_load_plan(owner,request,selected,checkpoint.fields.clone(),
                    ||ids.next().ok_or_else(||invalid("checkpoint materialization ID envelope too small")))?;
                let operations=plan.prefixes.iter().map(|(id,_,_)|*id).chain(plan.readers.iter().map(|(id,_,_)|*id)).collect();
                self.submit_checkpoint_materialization_stage(owner,request,checkpoint.read_operation,checkpoint.materialization_receipt_operation,
                    operations,checkpoint.fields.clone(),Some(source_receipt))?;
                (None,Some(checkpoint.materialization_receipt_operation))
            };
            let original_source_is_input = matches!(&declared.source,ResourcePrepareSource::NewInput {..}|ResourcePrepareSource::ExistingPrefix {..});
            declared.source = reused_source(&declared)?;
            declared.prefix = crate::service::resource_prepare::ResourcePrefixPolicy::Exact {
                rows: usize::try_from(end).map_err(|_| invalid("checkpoint endpoint exceeds usize"))?,
            };
            if end>0 {
                let kv_options = declared.kv_options.get_or_insert_with(Default::default);
                kv_options.checkpoint_operation = Some(checkpoint.read_operation);
                if original_source_is_input {
                    let hashes=checkpoint.hash_ids.iter().map(|hash|hash.parse::<i128>().map_err(|_|invalid("checkpoint input hash declaration"))).collect::<Result<Vec<_>>>()?;
                    kv_options.checkpoint_hash_ids = Some(crate::global_param::sequence::identity::IdentityRows::from(hashes));
                }
            }
            let reply=self.prepare_resources_stage(owner,request,declared,PreparationStage {
                parent:Some(source_receipt),identity:Some(digest.clone()),read:None,restored,restored_operation}).await?;
            validate_final_reply(&reply,final_receipt)?;
            Ok(reply)

        }.await;
        self.finish_checkpoint_pipeline(owner,request,source_receipt,&digest,result).await
    }
    // Exact replay and first execution share the same terminal projection and
    // original-owner drain; neither consults an already ACKed acquired read.
    async fn finish_checkpoint_pipeline(&self,owner:OwnerToken,request:u64,source_receipt:u64,digest:&str,result:Result<Value>)->Result<Value> {
        match result {
            Ok(reply)=>Ok(reply),

            Err(error)=>match self.transfers.cancel_preparation_identity_and_wait(owner,request,source_receipt,digest,&self.global_refs).await {
                Ok(crate::global_param::transfers::PreparationCancellation::Drained|crate::global_param::transfers::PreparationCancellation::DeclarationConflict)=>Err(error),Err(drain)=>Err(DataFlowError::Quarantined(format!("checkpoint preparation failed ({error}); original stage drain unconfirmed: {drain}")))}}
    }
}

#[cfg(test)]
mod pipeline_projection_tests {
    use super::*;
    #[test]
    fn streaming_pipeline_digest_matches_serialized_envelope() {
        let prepare = json!({"source_operation":1,"receipt_operation":2,"page_size":64,"allocation_budget":8,
            "source":{"kind":"new_input","page_ids":[11,22],"total_len":128,"kv_end":128},"prefix":{"kind":"exact","rows":0}});
        let checkpoint = ResourceCheckpointPreparation {
            source_receipt_operation: 3,
            read_operation: 4,
            cleanup_operation: 5,
            materialization_receipt_operation: 6,
            materialization_operations: vec![7],
            parameter: "kv_cache".into(),
            name: "sess-a".into(),
            chain: "linear".into(),
            max_end: 128,
            members: vec![],
            other: vec![],
            hash_ids: vec!["1".into(), "2".into()],
            endpoint: crate::global_param::resource_prepare::CheckpointEndpointConstraints {
                total_rows: 128,
                atomic_ranges: vec![],
                chunk_rows: 0,
            },
            fields: vec![],
        };
        let expected = blake3::hash(&serde_json::to_vec(&json!({"prepare":&prepare,"checkpoint":&checkpoint})).unwrap()).to_hex().to_string();
        let actual = checkpoint_pipeline_digest(&prepare, &checkpoint).unwrap();
        assert_eq!(actual, expected);
    }
    #[test]
    fn completed_failure_is_not_validation_or_cancellation() {
        let reply=|status|json!({"operations":[{"operation":7,"status":status}]});
        assert!(matches!(receipt(reply(json!({"state":"failed","error":"physical read failed","quarantined":false})),7),Err(DataFlowError::OperationFailed(_))));
        assert!(matches!(receipt(reply(json!({"state":"failed","error":"physical read unknown","quarantined":true})),7),Err(DataFlowError::Quarantined(_))));
        assert!(matches!(receipt(reply(json!({"state":"cancelled"})),7),Err(DataFlowError::Cancelled)));
    }
    #[test]
    fn final_failed_report_and_failed_continuation_enter_pipeline_drain() {
        let success=json!({"operation":7,"status":{"state":"native_operation","receipt":{},"cancel_requested":false}});
        assert!(validate_final_reply(&json!({"operations":[success.clone()]}),7).is_ok());
        assert!(matches!(validate_final_reply(&json!({"operations":[{"operation":7,"status":{"state":"failed","error":"allocation failed","quarantined":false}}]}),7),Err(DataFlowError::OperationFailed(_))));
        assert!(matches!(validate_final_reply(&json!({"operations":[success,{"operation":8,"status":{"state":"failed","error":"logical continuation failed","quarantined":true}}]}),7),Err(DataFlowError::Quarantined(_))));
    }
    #[test]
    fn first_empty_and_no_token_sources_reuse_the_original_empty_job() {
        let mut value=json!({"source_operation":1,"receipt_operation":2,"page_size":4,"allocation_budget":0,
            "source":{"kind":"new_input","page_ids":[11],"total_len":4,"kv_end":4},"prefix":{"kind":"exact","rows":0}});
        let decode=|value:Value|serde_json::from_value::<ResourcePrepareRequest>(value).unwrap();
        assert!(matches!(reused_source(&decode(value.clone())).unwrap(),ResourcePrepareSource::NewInput {..}),"no token layout creates an Empty job even with declared IDs");
        value["kv"]=json!({"resource":"cache","component":"kv","pool":"host","rank":{"rank":0,"component":0}});
        assert!(matches!(reused_source(&decode(value.clone())).unwrap(),ResourcePrepareSource::ExistingPrefix {match_operation:1,..}),"cold match is still an original Prefix proof");
        value["source"]["page_ids"]=json!([]);value["source"]["kv_end"]=json!(0);
        assert!(matches!(reused_source(&decode(value.clone())).unwrap(),ResourcePrepareSource::NewInput {..}));
        let mut malformed=value.clone();malformed["kv"]["independent_groups"]=json!(true);
        assert!(reused_source(&decode(malformed)).is_err(),"empty pages cannot bypass registered token schema validation");
    }
}
