//! Controller serving registrations live under the original resource owner.
//! Their request IDs are projections, not Python-owned lifecycle records.
use super::*;
use omni_flow_data_flow_v2::global_param::transfers::ServingDeclaration;

impl NativeResources {
    pub(super) async fn create_serving_request_owned(&self,declaration:ServingDeclaration)->Result<u64> {
        let _gate=self.close_gate.lock_async().await;
        self.check()?;
        if declaration.revision!=self.revision {return Err(invalid("serving declaration differs from resource revision"));}
        let request=self.client.next_request_id()?;
        self.state.lock().serving_requests.insert(request,false);
        if let Err(failure)=self.client.register_serving_async(request,declaration).await {
            // Keep uncertain registration in the original owner for retry.
            // Its identity has not escaped, so no activation can borrow it.
            self.state.lock().serving_requests.insert(request,true);
            match self.client.release_request_and_wait_async(request).await {
                Ok(_)=>{self.state.lock().serving_requests.remove(&request);},
                Err(cleanup)=>return Err(DataFlowError::Transfer(format!("{failure}; serving registration rollback: {cleanup}"))),
            }
            return Err(failure);
        }
        Ok(request)
    }

    pub(super) async fn close_serving_requests_owned(&self)->Result<()> {
        let requests=self.state.lock().serving_requests.iter().map(|(request,ready)|(*request,*ready)).collect::<Vec<_>>();
        for (request,release_ready) in requests {
            if !release_ready {
            let status=self.client.serving_status_async(request).await?;
            let epoch=status["epoch"].as_u64().ok_or_else(||invalid("serving epoch receipt"))?;
            let operation=match status["closing_operation"].as_u64() {
                Some(operation)=>operation,
                None=>self.client.next_operation_id(request)?,
            };
            let stopped=self.client.begin_serving_drain_async(request,epoch,operation).await?;
            if stopped["drained"]!=true {return Err(DataFlowError::Busy("serving computation still owns physical operations".into()));}
            self.state.lock().serving_requests.insert(request,true);
            }
            self.client.release_request_and_wait_async(request).await?;
            self.state.lock().serving_requests.remove(&request);
        }
        Ok(())
    }
}
