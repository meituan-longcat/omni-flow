//! Materialize only descriptors held by the original checkpoint read Job.
use super::*;
use crate::{lifecycle::OwnerToken,global_param::transfers::TransferStatus};
impl ServiceRuntime {
    pub(super) fn submit_checkpoint_materialization(&self,owner:OwnerToken,request:u64,read_operation:u64,receipt_operation:u64,
        operations:Vec<u64>,fields:Vec<crate::global_param::checkpoint::geometry::CheckpointWriteField>)->Result<Value> {
        self.submit_checkpoint_materialization_stage(owner,request,read_operation,receipt_operation,operations,fields,None)
    }
    pub(super) fn submit_checkpoint_materialization_stage(&self,owner:OwnerToken,request:u64,read_operation:u64,receipt_operation:u64,
        operations:Vec<u64>,fields:Vec<crate::global_param::checkpoint::geometry::CheckpointWriteField>,parent:Option<u64>)->Result<Value> {
        if operations.is_empty() || operations.len()>255 || fields.is_empty() || fields.len()>4095 {
            return Err(DataFlowError::Invalid("checkpoint materialization operation bounds".into()));
        }
        let identity=json!({"kind":"checkpoint_materialization","read":read_operation,"receipt":receipt_operation,
            "operations":operations,"fields":fields});
        let batch=operations.iter().copied().chain(std::iter::once(receipt_operation)).collect();
        let reader_count=crate::global_param::checkpoint::geometry::checkpoint_reader_batch_count(&fields)?;
        let reports=self.transfers.submit_materialized_readers_staged(owner,request,read_operation,receipt_operation,batch,reader_count,identity,parent,|| {
        let mut reports=self.transfers.poll_request_operation(owner,request,Some(read_operation))?;
        let mut selected=match reports.pop().map(|report|report.status) {
            Some(TransferStatus::NativeOperation {receipt,cancel_requested:false}) if receipt["kind"]=="checkpoint_read"=>receipt.into_value(),
            _=>return Err(DataFlowError::Stale("checkpoint original read is not available".into())),
        };
        selected["read_operation"]=json!(read_operation);
        let mut authorized=std::collections::HashSet::new();
        for field in selected["fields"].as_array().ok_or_else(||DataFlowError::Stale("checkpoint read fields".into()))? {
            for descriptor in field["pages"].as_array().ok_or_else(||DataFlowError::Stale("checkpoint read descriptors".into()))? {
                authorized.insert(serde_json::from_value::<PageIdentity>(descriptor["page"].clone())?);
            }
        }
        let mut ids=operations.into_iter();
        let plan=crate::global_param::checkpoint::geometry::checkpoint_load_plan(owner,request,selected,fields,||ids.next()
            .ok_or_else(||DataFlowError::Invalid("checkpoint materialization IDs missing".into())))?;
        if ids.next().is_some() {return Err(DataFlowError::Invalid("checkpoint materialization IDs exceed plan".into()));}
        let mut prefixes=Vec::new();
        for (operation,components,ids) in plan.prefixes {
            let components=components.into_iter().map(serde_json::from_value).collect::<std::result::Result<Vec<_>,_>>()?;
            let templates=self.prefix_templates(&components,ids.len())?;
            for (template,_) in &templates {for id in &ids {
                let mut page=template.clone();page.page_id=*id;
                if !authorized.contains(&page) {return Err(DataFlowError::Stale("materialization differs from acquired checkpoint identity".into()));}
            }}
            prefixes.push((operation,templates,ids));
        }
        let mut readers=Vec::new();
        for (operation,pages,bytes) in plan.readers {
            let pages=pages.into_iter().map(|value| {
                let item:crate::service::global::PageItem=serde_json::from_value(value)?;
                let (page,layout)=self.page(&item.resource,&item.component,item.page_id)?;
                if !authorized.contains(&page) {return Err(DataFlowError::Stale("reader differs from acquired checkpoint identity".into()));}
                Ok((page,self.replica(&item.pool,&layout)?))
            }).collect::<Result<Vec<_>>>()?;
            readers.push((operation,pages,bytes));
        }
        Ok((prefixes,readers,plan.output))
        },self.global_refs.clone(),self.metadata.clone(),self.materializer.clone())?;
        Ok(json!({"operations":reports}))

    }
}
