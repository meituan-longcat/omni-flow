//! Input failure cleanup stays inside the original resource owner's future.
use super::*;

pub(super) struct InputFailure {
    pub(super) primary: DataFlowError,
    pub(super) cleanup: Vec<DataFlowError>,
}

impl InputFailure {
    // Python exception adaptation happens only at the SDK completion boundary.
    // No Python callable, exception or dispatcher is held by the native future.
    pub(super) fn into_python(self) -> PyErr {
        let primary = error(self.primary);
        if !self.cleanup.is_empty() {
            omni_native_runtime::bindings::python::with_python(|py| {
                for failure in self.cleanup {
                    let _ = primary.value(py).call_method1(
                        "add_note",
                        (format!("native receive cleanup failed: {failure}"),),
                    );
                }
            });
        }
        primary
    }
}

impl NativeResources {
    pub(super) async fn receive_inputs_owned(
        &self,
        request: u64,
        parameters_json: String,
        targets_json: String,
        streams: HashMap<u32, u64>,
        managed_cleanup: bool,
    ) -> std::result::Result<String, InputFailure> {
        let prepared = async {
            let parameters = serde_json::from_str(&parameters_json)?;
            let targets = serde_json::from_str(&targets_json)?;
            let value = self
                .prepare_inputs_owned(request, parameters, targets)
                .await?;
            Ok(serde_json::to_string(&value)?)
        }
        .await;
        match prepared {
            Ok(value) => Ok(value),
            Err(primary) => {
                let mut cleanup = Vec::new();
                if !managed_cleanup {
                    let cancelled = async {
                        self.client
                            .call_async(json!({"method":"transfer", "request":{
                            "operation":"cancel_request", "owner":self.client.owner()?,
                            "request":request}}))
                            .await?;
                        Ok(())
                    }
                    .await;
                    if let Err(failure) = cancelled {
                        cleanup.push(failure);
                    }
                    // Cancellation transport failure is not permission to skip
                    // the original owner's physical release/fence attempt.
                    if let Err(failure) = self.release_tmp_owned(request, streams).await {
                        cleanup.push(failure);
                    }
                }
                Err(InputFailure { primary, cleanup })
            }
        }
    }
}
