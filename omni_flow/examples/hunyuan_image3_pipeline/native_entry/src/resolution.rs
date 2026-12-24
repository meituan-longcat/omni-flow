//! Immutable checkpoint resolution tables; no request or resource ownership.
use super::{invalid, Result};
use serde_json::Value;

/// Match the checkpoint's first-argmin selection, including tied ratios.
pub(crate) fn nearest(table: &[(u32, u32)], height: u32, width: u32) -> Result<usize> {
    if table.is_empty()
        || height == 0
        || width == 0
        || table.iter().any(|(h, w)| *h == 0 || *w == 0)
    {
        return Err(invalid("resolution dimensions and table must be nonempty"));
    }
    let ratio = f64::from(height) / f64::from(width);
    let mut best = 0;
    let mut distance = f64::INFINITY;
    for (index, (h, w)) in table.iter().enumerate() {
        let candidate = (f64::from(*h) / f64::from(*w) - ratio).abs();
        if candidate < distance {
            best = index;
            distance = candidate;
        }
    }
    Ok(best)
}
/// Ratio IDs are checkpoint metadata, not necessarily a contiguous token range.
pub(crate) fn from_tokens(
    table: &[(u32, u32)],
    ratio_ids: &[u32],
    tokens: &Value,
) -> Result<(u32, u32)> {
    let tokens = tokens
        .as_array()
        .ok_or_else(|| invalid("cot_tokens must be an array"))?;
    for token in tokens.iter().rev() {
        let token = token
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| invalid("cot token must be uint32"))?;
        if let Some(index) = ratio_ids.iter().position(|id| *id == token) {
            if let Some(&(h, w)) = table.get(index) {
                if h > 0 && w > 0 {
                    return Ok((h, w));
                }
            }
        }
    }
    Err(invalid("auto_dit cot_tokens contain no valid ratio token"))
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn checkpoint_order_and_noncontiguous_ids_are_preserved() {
        let table = [(512, 1024), (1024, 1024), (1024, 512)];
        assert_eq!(nearest(&table, 768, 1024).unwrap(), 0);
        assert_eq!(nearest(&table, 1000, 1000).unwrap(), 1);
        assert_eq!(
            from_tokens(&table, &[7, 500, 9], &json!([7, 9, 42])).unwrap(),
            (1024, 512)
        );
        assert!(from_tokens(&table, &[7, 500, 9], &json!([8])).is_err());
        assert!(nearest(&[], 1, 1).is_err());
        assert!(nearest(&table, 1, 0).is_err());
    }
}

struct Policy {
    table: Vec<(u32, u32)>,
    factors: Option<(u32, u32)>,
}
impl omni_flow_control::extensions::Transform for Policy {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn transform(&self, value: Value) -> omni_flow_control::Result<Value> {
        let run = || -> Result<Value> {
            if let Some(tokens) = value.get("tokens") {
                let ids: Vec<u32> = serde_json::from_value(value["ratio_ids"].clone())
                    .map_err(|_| invalid("invalid ratio token table"))?;
                let (h, w) = from_tokens(&self.table, &ids, tokens)?;
                Ok(serde_json::json!([h, w]))
            } else {
                let size: (u32, u32) = serde_json::from_value(value["size"].clone())
                    .map_err(|_| invalid("invalid image size"))?;
                let index = nearest(&self.table, size.0, size.1)?;
                let (h, w) = self.table[index];
                let mut result = serde_json::json!({"index":index,"height":h,"width":w});
                if let Some((fh, fw)) = self.factors {
                    result["token_height"] = serde_json::json!(h / fh);
                    result["token_width"] = serde_json::json!(w / fw);
                }
                Ok(result)
            }
        };
        run().map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))
    }
}
pub(crate) fn register(
    registry: &omni_flow_control::extensions::Registry,
) -> omni_flow_control::Result<()> {
    registry.register(
        "hunyuan.resolution",
        std::sync::Arc::new(|value| {
            let table: Vec<(u32, u32)> = serde_json::from_value(value["table"].clone())
                .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))?;
            nearest(&table, 1, 1).map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))?;
            let factors: Option<(u32, u32)> = value
                .get("factors")
                .map(|v| serde_json::from_value(v.clone()))
                .transpose()
                .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))?;
            if factors.is_some_and(|(h, w)| {
                h == 0 || w == 0 || table.iter().any(|(th, tw)| th % h != 0 || tw % w != 0)
            }) {
                return Err(omni_flow_control::Error::Protocol(
                    "resolution table must align to downsample factors".into(),
                ));
            }
            Ok(omni_flow_control::extensions::Implementation::Transform(
                std::sync::Arc::new(Policy { table, factors }),
            ))
        }),
    )
}
