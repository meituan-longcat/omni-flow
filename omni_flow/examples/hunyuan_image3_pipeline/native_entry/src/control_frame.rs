//! Structured compiler output projected into the existing graph contract.
use super::{invalid, Result};
use serde_json::{json, Value};
fn project(value: Value) -> Result<Value> {
    let request = value["request"]
        .as_object()
        .ok_or_else(|| invalid("compiled request must be an object"))?;
    let kinds = value["modalities"]
        .as_array()
        .ok_or_else(|| invalid("modalities must be an array"))?;
    let mut vit = 0;
    let mut vae = 0;
    for kind in kinds {
        let kind = kind
            .as_str()
            .ok_or_else(|| invalid("modality must be a string"))?;
        vit += usize::from(matches!(
            kind,
            "cond_vit_image" | "image" | "cond_joint_image"
        ));
        vae += usize::from(matches!(kind, "cond_vae_image" | "cond_joint_image"));
    }
    let uncond = request
        .get("_omni_flow_uncond_ids")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty());
    let mut out =
        json!({"vit_count":vit,"vae_count":vae,"uncond_count":usize::from(uncond.is_some())});
    if let Some(rows) = request
        .get("_omni_flow_full_ids_rows")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
    {
        out["full_text_ids"] = rows[0].clone();
    }
    if let Some(rows) = request
        .get("_omni_flow_dynamic_ids_rows")
        .filter(|v| v.as_array().is_some_and(|a| !a.is_empty()))
    {
        out["dynamic_input_ids"] = json!(omni_flow_compute_entry::prompt_json(rows));
    }
    if let Some(ids) = uncond {
        out["prompt_uncond_input_ids"] = json!(ids);
    }
    Ok(out)
}
struct Projection;
impl omni_flow_control::extensions::Transform for Projection {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn transform(&self, v: Value) -> omni_flow_control::Result<Value> {
        project(v).map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))
    }
}
pub(crate) fn register(
    r: &omni_flow_control::extensions::Registry,
) -> omni_flow_control::Result<()> {
    r.register(
        "hunyuan.control_frame",
        std::sync::Arc::new(|_| {
            Ok(omni_flow_control::extensions::Implementation::Transform(
                std::sync::Arc::new(Projection),
            ))
        }),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cfg_rows_and_encoder_activation_counts() {
        let out=project(json!({"request":{"_omni_flow_full_ids_rows":[[1,2],[3,4]],"_omni_flow_dynamic_ids_rows":[[2],[4]],"_omni_flow_uncond_ids":[3,4]},"modalities":["text","cond_joint_image","cond_vae_image","image"]})).unwrap();
        assert_eq!(out["vit_count"], 2);
        assert_eq!(out["vae_count"], 2);
        assert_eq!(out["uncond_count"], 1);
        assert_eq!(out["full_text_ids"], json!([1, 2]));
        assert_eq!(out["dynamic_input_ids"], "[[2], [4]]");
        let empty = project(json!({"request":{},"modalities":[]})).unwrap();
        assert_eq!(empty, json!({"vit_count":0,"vae_count":0,"uncond_count":0}));
    }
}
