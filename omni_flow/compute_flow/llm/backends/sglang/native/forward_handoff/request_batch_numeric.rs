//! Numerical materialization paired with the original copy receipt. Neither
//! Tensor conversion nor window/base copies may outlive an untracked fence.
use super::*;

impl NativeForwardBatch {
    pub(super) fn materialize_numerical<T>(&mut self,py:Python<'_>,index:usize,
        operation:impl FnOnce(&Arc<CopyReceipt>)->PyResult<T>)->PyResult<T> {
        self.materialize_numerical_checked(py,index,|receipt|(operation(receipt),Vec::new()))
    }

    /// Same physical pairing for a numerical source whose declared device or
    /// stream may itself be unconfirmed after the actual model invocation.
    pub(super) fn materialize_numerical_checked<T>(&mut self,py:Python<'_>,index:usize,
        operation:impl FnOnce(&Arc<CopyReceipt>)->(PyResult<T>,Vec<Failure>))->PyResult<T> {
        let mut admitted=self.preinstall_projection_batch(vec![index])?;
        let receipt=admitted.rows[0].2.clone();
        admitted.numerical_submission_started();
        let (value,return_failures)=operation(&receipt);
        let (value,failures)=self.finish_numerical_operation(py,index,admitted,value,return_failures)?;
        Failure::combine("numerical materialization failed",failures.into_iter().map(|(_,failure)|failure).collect(),false)
            .map_err(Failure::into_python)?;
        value.map_err(Failure::into_python)
    }

    /// Finish the EXACT receipt installed before a synchronous numerical call.
    /// The call may fail after enqueuing work; only this original stream fence
    /// can make its diagnostic settled. `return_failures` mean actual work may
    /// remain outside that stream and therefore cannot be classified settled,
    /// even when the known stream's fence itself subsequently succeeds.
    pub(super) fn finish_numerical_operation<T>(&mut self,py:Python<'_>,index:usize,
        admitted:ProjectionBatchAdmission,value:PyResult<T>,return_failures:Vec<Failure>)
        ->PyResult<(Result<T,Failure>,Vec<(usize,Failure)>)> {
        let context=self.rows.get(index).ok_or_else(authority_changed)?.context;
        let fence=if context.host {None}else {Some(py.without_gil(||
            omni_flow_data_flow_v2::memory::record_compute_wait(context.ordinal,context.stream)))};
        // Python exceptions are captured at this explicit numerical ABI. The
        // owned receipt retains only native diagnostics and physical truth.
        let value=value.map_err(|error|Failure::from(DataFlowError::OperationFailed(error.to_string())));
        let diagnostic=value.as_ref().err().cloned();
        let mut pending=Some((fence,diagnostic,return_failures));
        let failures=self.join_preinstalled_projection_outcomes(py,admitted,|_,moved| {
            let (fence,diagnostic,mut failures)=pending.take().expect("one original numerical row");
            Box::pin(async move {
                let returned=failures.is_empty();
                let fence=match fence {Some(Ok(fence))=>fence.await.map(|_|()),Some(Err(error))=>Err(error),None=>Ok(())};
                let confirmed=returned && fence.is_ok();
                if let Err(error)=fence {failures.push(Failure::from(error));}
                if let Some(error)=diagnostic {failures.push(error);}
                (CopyOutcome{result:Failure::combine("numerical operation and physical fence failed",failures,false).map(|()|Value::Null),
                    physical:if confirmed {CopyPhysical::Confirmed}else{CopyPhysical::Unconfirmed}},moved)
            })
        })?;
        Ok((value,failures))
    }

    /// Release a preinstalled receipt when a synchronous input hook succeeded
    /// on the exact bound compute stream without error or stream switch.
    /// Kernel ordering on that stream plus sampler-side `record_stream` keeps
    /// every written buffer safe without a per-row synchronous CUDA callback.
    pub(super) fn release_unblocked_numerical_admission(
        &self,
        py: Python<'_>,
        mut admitted: ProjectionBatchAdmission,
        stream_owner: Option<&Py<PyAny>>,
    ) -> PyResult<()> {
        let tensor_type = if stream_owner.is_some() {
            Some(py.import("torch")?.getattr("Tensor")?)
        } else {
            None
        };
        for (_, state, receipt) in &admitted.rows {
            let sources = std::mem::take(&mut receipt.payload.lock().numerical_sources);
            if let (Some(owner), Some(tensor_type)) = (stream_owner, tensor_type.as_ref()) {
                let owner_bound = owner.bind(py);
                let record_res = (|| -> PyResult<()> {
                    for source in &sources {
                        let bound = source.bind(py);
                        if bound.is_instance(tensor_type)?
                            && matches!(bound.getattr("device")?.getattr("type")?.extract::<String>()?.as_str(), "cuda" | "npu")
                        {
                            bound.call_method1("record_stream", (owner_bound,))?;
                        } else if let Ok(dict) = bound.downcast::<pyo3::types::PyDict>() {
                            for (_, item) in dict.iter() {
                                if item.is_instance(tensor_type)?
                                    && matches!(item.getattr("device")?.getattr("type")?.extract::<String>()?.as_str(), "cuda" | "npu")
                                {
                                    item.call_method1("record_stream", (owner_bound,))?;
                                }
                            }
                        }
                    }
                    Ok(())
                })();
                if let Err(err) = record_res {
                    receipt.payload.lock().numerical_sources.extend(sources);
                    return Err(err);
                }
            }
            let removed = {
                let mut resources = state.resources.lock();
                if resources
                    .forward
                    .copy_receipt
                    .as_ref()
                    .is_some_and(|current| Arc::ptr_eq(current, receipt))
                {
                    resources.forward.copy_receipt.take()
                } else {
                    None
                }
            };
            drop(sources);
            drop(removed);
        }
        admitted.observation.observed();
        admitted.completed = true;
        Ok(())
    }
}
