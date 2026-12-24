//! Typed consumer of the shared versioned native compute service ABI.
use omni_flow_control::{Error, Result};
use omni_native_runtime::service_abi::NativeService;
use serde_json::{json, Value};
use std::sync::Arc;
#[derive(Clone)]
pub struct Compute {
    service: Arc<NativeService>,
    owner: String,
}
impl Compute {
    pub fn new(service: Arc<NativeService>) -> Result<Self> {
        Ok(Self {
            service:service.native_only("Entry realtime compute",false).map_err(Error::Protocol)?,
            owner: omni_flow_compute_entry::http_request::identifier().map_err(crate::entry_err)?,
        })
    }
    pub async fn call(&self, operation: &str, options: Value, bytes: &[u8]) -> Result<Value> {
        let header = serde_json::to_vec(
            &json!({"owner":self.owner,"operation":operation,"options":options}),
        )
        .map_err(|e| Error::Protocol(e.to_string()))?;
        let size = u32::try_from(header.len())
            .map_err(|_| Error::Protocol("compute header exceeds ABI limit".into()))?;
        let mut frame = Vec::with_capacity(4 + header.len() + bytes.len());
        frame.extend(size.to_le_bytes());
        frame.extend(header);
        frame.extend(bytes);
        let result = self
            .service
            .call(&frame)
            .await
            .ok_or_else(|| Error::Runtime("compute service stopped".into()))?
            .map_err(Error::Runtime)?;
        let result: Value =
            serde_json::from_slice(&result).map_err(|e| Error::Protocol(e.to_string()))?;
        if let Some(error) = result.get("error") {
            return Err(Error::Runtime(
                error.as_str().unwrap_or("compute failed").into(),
            ));
        }
        result
            .get("value")
            .cloned()
            .ok_or_else(|| Error::Protocol("compute service omitted its result".into()))
    }
    pub async fn close(&self) -> Result<()> {
        self.call("close", Value::Null, &[]).await.map(|_| ())
    }
}
