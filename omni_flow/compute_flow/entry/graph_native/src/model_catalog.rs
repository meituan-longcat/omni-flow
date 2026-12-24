//! Declarative OpenAI model catalog; rendering and HTTP response stay native.
use omni_flow_control::{
    extensions::{Implementation, Registry},
    Error, Result,
};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::{
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    models: Map<String, Value>,
    instance_id: String,
}
fn entries(models: Map<String, Value>) -> Result<Vec<Value>> {
    models.into_iter().map(|(id,config)| {
        let config=config.as_object().ok_or_else(||Error::Protocol("model metadata must be an object".into()))?;
        let get=|key:&str,default:Value|config.get(key).cloned().unwrap_or(default);
        Ok(json!({"id":id,"object":"model","owned_by":"omni-flow",
            "family":get("family",json!(id)),"family_label":get("family_label",json!(id)),
            "task":get("task",json!("dialog")),"task_label":get("task_label",json!("Dialog")),
            "mode":get("mode",json!("default")),"mode_label":get("mode_label",json!("Default")),
            "parameters":get("parameters",json!([])),"capabilities":{
                "input_modalities":get("input_modalities",json!(["text"])),
                "output_modalities":get("output_modalities",json!(["text"])),"streaming":true,"interrupt":true}}))
    }).collect()
}
pub fn register(registry: &Registry) -> Result<()> {
    registry.register(
        "entry.models",
        Arc::new(|value| {
            let config: Config =
                serde_json::from_value(value).map_err(|e| Error::Protocol(e.to_string()))?;
            let data = Arc::new(entries(config.models)?);
            let instance = Arc::new(config.instance_id);
            Ok(Implementation::Http(omni_flow_control::extensions::HttpImplementation::new(Arc::new(move |_request, exchange| {
                let data = data.clone();
                let instance = instance.clone();
                Box::pin(async move {
                    let created = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_secs();
                    let mut data = (*data).clone();
                    for model in &mut data {
                        model["created"] = json!(created);
                    }
                    let bytes = serde_json::to_vec(
                        &json!({"object":"list","instance_id":*instance,"data":data}),
                    )
                    .map_err(std::io::Error::other)?;
                    exchange.start(
                        200,
                        vec![("content-type".into(), "application/json".into())],
                    )?;
                    exchange.write(bytes.into()).await?;
                    exchange.finish().await
                })
            }),omni_flow_control::extensions::ExecutionContract::NATIVE)))
        }),
    )
}
