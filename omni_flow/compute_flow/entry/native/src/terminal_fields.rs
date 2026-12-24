//! Declared terminal payload decoding. Values are copied out of their original
//! graph borrow before ACK; this owns no tensor lease or graph lifecycle.
use crate::{Error, Result};
use serde::Deserialize;
use serde_json::{Map, Value};
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Field {
    pub name: String,
    #[serde(default)]
    pub json_prefix: Option<String>,
    #[serde(default)]
    pub allow_unprefixed: bool,
    #[serde(default)]
    pub constants: Map<String, Value>,
}
#[derive(Clone, Default)]
pub struct Policy {
    pub fields: Vec<Field>,
}
impl Policy {
    pub fn new(fields: Vec<Field>) -> Result<Self> {
        let mut names = std::collections::HashSet::new();
        for field in &fields {
            if field.name.is_empty()
                || (field.name.starts_with("_omni_") || field.name.starts_with("__"))
                || !names.insert(field.name.clone())
            {
                return Err(Error::Protocol(
                    "terminal fields require unique non-reserved names".into(),
                ));
            }
            if field.json_prefix.as_ref().is_some_and(String::is_empty) {
                return Err(Error::Protocol(
                    "terminal JSON prefix must not be empty".into(),
                ));
            }
        }
        for field in &fields {
            for key in field.constants.keys() {
                if key.is_empty()
                    || key.starts_with("_omni_")
                    || key.starts_with("__")
                    || !names.insert(key.clone())
                {
                    return Err(Error::Protocol(
                        "terminal constants require unique non-reserved names".into(),
                    ));
                }
            }
        }
        Ok(Self { fields })
    }
    pub fn decode(&self, fields: Map<String, Value>) -> Result<Map<String, Value>> {
        let mut result = Map::new();
        for rule in &self.fields {
            let Some(mut value) = fields.get(&rule.name).filter(|v| !v.is_null()).cloned() else {
                continue;
            };
            if let Some(prefix) = &rule.json_prefix {
                if let Some(text) = value.as_str().and_then(|v| v.strip_prefix(prefix)) {
                    value =
                        serde_json::from_str(text).map_err(|e| Error::Protocol(e.to_string()))?;
                    if !value
                        .as_array()
                        .is_some_and(|items| items.iter().all(Value::is_object))
                    {
                        return Err(Error::Protocol(
                            "terminal JSON must be an array of objects".into(),
                        ));
                    }
                } else if !rule.allow_unprefixed {
                    return Err(Error::Protocol(format!(
                        "invalid terminal payload for {}",
                        rule.name
                    )));
                }
            }
            result.insert(rule.name.clone(), value);
            result.extend(rule.constants.clone());
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn policy() -> Policy {
        Policy::new(
            serde_json::from_value(json!([
                {"name":"timestamps","json_prefix":"wire:","constants":{"timestamp_unit":"ms"}}
            ]))
            .unwrap(),
        )
        .unwrap()
    }
    #[test]
    fn optional_and_empty_are_distinct() {
        for fields in [json!({}), json!({"timestamps":null})] {
            assert!(policy()
                .decode(fields.as_object().unwrap().clone())
                .unwrap()
                .is_empty());
        }
        assert_eq!(
            policy()
                .decode(json!({"timestamps":"wire:[]"}).as_object().unwrap().clone())
                .unwrap(),
            json!({"timestamps":[],"timestamp_unit":"ms"})
                .as_object()
                .unwrap()
                .clone()
        );
    }
    #[test]
    fn invalid_wire_values_fail_closed() {
        for value in [
            json!("bad:[]"),
            json!("wire:invalid"),
            json!("wire:{}"),
            json!("wire:[1]"),
            json!(4),
        ] {
            assert!(policy()
                .decode(json!({"timestamps":value}).as_object().unwrap().clone())
                .is_err());
        }
    }
    #[test]
    fn declarations_cannot_overwrite_owned_fields() {
        for declaration in [
            json!([{"name":"__system_finish__"}]),
            json!([{"name":"timestamps","constants":{"_omni_result_tail":{}}}]),
            json!([{"name":"timestamps","constants":{"timestamps":[]}}]),
            json!([{"name":"timestamps","constants":{"unit":"ms"}},{"name":"unit"}]),
        ] {
            assert!(Policy::new(serde_json::from_value(declaration).unwrap()).is_err());
        }
    }
    #[test]
    fn explicit_unprefixed_transport_is_preserved() {
        let policy = Policy::new(
            serde_json::from_value(json!([
                {"name":"timestamps","json_prefix":"wire:","allow_unprefixed":true}
            ]))
            .unwrap(),
        )
        .unwrap();
        let fields = json!({"timestamps":[{"content":"hello"}]})
            .as_object()
            .unwrap()
            .clone();
        assert_eq!(policy.decode(fields.clone()).unwrap(), fields);
    }
}
