//! Composite encoder framing; physical image ownership remains with graph IO.
use super::{invalid, Result};
use serde_json::{json, Value};
struct Joint;
fn frame(v: Value) -> Result<Value> {
    let start = v["start"]
        .as_u64()
        .ok_or_else(|| invalid("invalid joint start"))?;
    let ids = v["ids"]
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or_else(|| invalid("empty joint tokens"))?;
    let p = v["payload"]
        .as_object()
        .ok_or_else(|| invalid("joint payload must be an object"))?;
    let end = p
        .get("vae_end")
        .and_then(Value::as_u64)
        .and_then(|n| n.checked_sub(start))
        .ok_or_else(|| invalid("invalid VAE end"))? as usize;
    let vit = p
        .get("vit_start")
        .and_then(Value::as_u64)
        .and_then(|n| n.checked_sub(start))
        .ok_or_else(|| invalid("invalid ViT start"))? as usize;
    if end == 0
        || end >= ids.len()
        || vit != end + 1
        || vit >= ids.len()
        || ids[end] != v["separator"]
    {
        return Err(invalid(
            "joint image middle tokens are not the fixed separator",
        ));
    }
    let pad = ids[0]
        .as_u64()
        .filter(|n| *n <= u32::MAX as u64)
        .ok_or_else(|| invalid("invalid image pad"))?;
    if ids[..end]
        .iter()
        .chain(ids[vit..].iter())
        .any(|n| n.as_u64() != Some(pad))
    {
        return Err(invalid("joint image contains non-placeholder tokens"));
    }
    let mut layout = serde_json::Map::new();
    for key in ["vae_token_h", "vae_token_w", "vit_token_h", "vit_token_w"] {
        let n = p
            .get(key)
            .and_then(Value::as_u64)
            .filter(|n| *n > 0)
            .ok_or_else(|| invalid("invalid joint grid"))?;
        layout.insert(key.into(), json!(n));
    }
    layout.insert("mid_len".into(), json!(1));
    let url = p.get("url").cloned().unwrap_or(Value::Null);
    let identity = omni_flow_compute_entry_graph::multimodal::identity(&url)?;
    let hash = md5::compute(omni_flow_compute_entry::sorted_identity_json(&identity));
    Ok(
        json!({"pad_token_id":pad,"hash_id":u64::from_be_bytes(hash.0[..8].try_into().unwrap()),
        "modality_offset":start,"modality_source_length":ids.len(),"vae_image":url,"vit_image":url,
        "joint_layout":Value::Object(layout).to_string()}),
    )
}
impl omni_flow_control::extensions::Transform for Joint {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn transform(&self, v: Value) -> omni_flow_control::Result<Value> {
        frame(v).map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))
    }
}
pub(crate) fn register(
    r: &omni_flow_control::extensions::Registry,
) -> omni_flow_control::Result<()> {
    r.register(
        "hunyuan.joint_frame",
        std::sync::Arc::new(|_| {
            Ok(omni_flow_control::extensions::Implementation::Transform(
                std::sync::Arc::new(Joint),
            ))
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn malformed_joint_offsets_are_errors_not_panics() {
        let valid = json!({"start":0,"ids":[7,9,7],"separator":9,"payload":{
            "vae_end":1,"vit_start":2,"vae_token_h":1,"vae_token_w":1,
            "vit_token_h":1,"vit_token_w":1,"url":"file:///image.png"}});
        assert!(frame(valid.clone()).is_ok());
        for end in [0, 3, u64::MAX] {
            let mut bad = valid.clone();
            bad["payload"]["vae_end"] = json!(end);
            assert!(frame(bad).is_err());
        }
        let mut bad = valid;
        bad["start"] = json!(2);
        assert!(frame(bad).is_err());
    }
}
