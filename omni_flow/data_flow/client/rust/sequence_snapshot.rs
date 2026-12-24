//! Atomic-group prefix policy shared by KV sequence preparation.
use crate::types::{DataFlowError, Result};
use serde_json::Value;

/// Validate all ranges, including those after the selected hit. A malformed
/// later range cannot silently authorize an earlier prefix.
pub use crate::global_param::resource_prepare::constrain_atomic_prefix;

pub fn constrain_atomic_prefix_metadata(
    hit: usize,
    metadata: &serde_json::Map<String, Value>,
) -> Result<usize> {
    let Some(groups) = metadata
        .get("atomic_groups")
        .filter(|groups| !groups.is_null())
    else {
        return Ok(hit);
    };
    // Preserve the existing metadata contract: an absent or false/empty
    // declaration means no atomic ranges. Nonempty declarations must be arrays.
    let empty = match groups {
        Value::Bool(false) => true,
        Value::Number(number) => number.as_f64() == Some(0.0),
        Value::String(value) => value.is_empty(),
        Value::Array(value) => value.is_empty(),
        Value::Object(value) => value.is_empty(),
        _ => false,
    };
    if empty {
        return Ok(hit);
    }
    let groups = groups
        .as_array()
        .ok_or_else(|| DataFlowError::Invalid("atomic groups must be an array".into()))?;
    let ranges = groups
        .iter()
        .map(|group| {
            let read = |key| {
                group
                    .get(key)
                    .and_then(Value::as_u64)
                    .and_then(|value| usize::try_from(value).ok())
                    .ok_or_else(|| {
                        DataFlowError::Invalid(
                            "atomic groups must be ordered, disjoint token ranges".into(),
                        )
                    })
            };
            Ok((read("start")?, read("end")?))
        })
        .collect::<Result<Vec<_>>>()?;
    constrain_atomic_prefix(hit, ranges)
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn atomic_prefix_preserves_boundaries_and_rewinds_partial_groups() {
        let metadata = json!({"atomic_groups":[{"start":2,"end":5},{"start":8,"end":12}]});
        for (hit, expected) in [
            (0, 0),
            (2, 2),
            (3, 2),
            (5, 5),
            (7, 7),
            (8, 8),
            (11, 8),
            (12, 12),
            (15, 15),
        ] {
            assert_eq!(
                constrain_atomic_prefix_metadata(hit, metadata.as_object().unwrap()).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn invalid_later_groups_cannot_authorize_an_earlier_hit() {
        for groups in [
            json!([{"start":2,"end":5},{"start":4,"end":9}]),
            json!([{"start":2,"end":5},{"start":7,"end":7}]),
            json!([{"start":true,"end":5}]),
            json!([{"start":2.0,"end":5}]),
            json!([{"start":-1,"end":5}]),
            json!([{"start":2}]),
            json!(["range"]),
        ] {
            let metadata = json!({"atomic_groups":groups});
            assert!(constrain_atomic_prefix_metadata(0, metadata.as_object().unwrap()).is_err());
        }
    }

    #[test]
    fn empty_declarations_keep_existing_metadata_semantics() {
        for groups in [
            Value::Null,
            json!([]),
            json!({}),
            json!(false),
            json!(0),
            json!(0.0),
            json!(""),
        ] {
            let metadata = json!({"atomic_groups":groups});
            assert_eq!(
                constrain_atomic_prefix_metadata(7, metadata.as_object().unwrap()).unwrap(),
                7
            );
        }
    }
}
