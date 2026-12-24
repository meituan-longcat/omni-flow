//! Lossless internal representation of non-finite statistics.
//! The private tag is removed at the native SDK boundary; public dictionaries
//! keep ordinary Python floats, including overflowed totals and timestamps.
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{json, Value};
const TAG: &str = crate::protocol::constants::TIMELINE_FLOAT_KEY;
pub fn value(x: f64) -> Value {
    if x.is_finite() {
        json!(x)
    } else {
        json!({TAG: if x.is_nan() { "nan" } else if x.is_sign_positive() { "inf" } else { "-inf" }})
    }
}
pub fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64().or_else(|| n.to_string().parse().ok()),
        Value::Object(m) if m.len() == 1 => match m.get(TAG)?.as_str()? {
            "nan" => Some(f64::NAN),
            "inf" => Some(f64::INFINITY),
            "-inf" => Some(f64::NEG_INFINITY),
            _ => None,
        },
        _ => None,
    }
}
pub fn serialize<S: Serializer>(x: &f64, s: S) -> Result<S::Ok, S::Error> {
    value(*x).serialize(s)
}
pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
    number(&Value::deserialize(d)?)
        .ok_or_else(|| serde::de::Error::custom("expected timeline float"))
}
pub mod optional {
    use super::*;
    pub fn serialize<S: Serializer>(x: &Option<f64>, s: S) -> Result<S::Ok, S::Error> {
        x.map(value).serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<f64>, D::Error> {
        let v = Value::deserialize(d)?;
        if v.is_null() {
            Ok(None)
        } else {
            number(&v)
                .map(Some)
                .ok_or_else(|| serde::de::Error::custom("expected optional timeline float"))
        }
    }
}
pub mod named_values {
    use super::*;
    pub fn serialize<S: Serializer>(xs: &[(String, f64)], s: S) -> Result<S::Ok, S::Error> {
        xs.iter()
            .map(|(name, x)| (name, value(*x)))
            .collect::<Vec<_>>()
            .serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<(String, f64)>, D::Error> {
        let xs = Vec::<(String, Value)>::deserialize(d)?;
        xs.into_iter()
            .map(|(name, v)| {
                number(&v)
                    .map(|x| (name, x))
                    .ok_or_else(|| serde::de::Error::custom("expected named timeline float"))
            })
            .collect()
    }
}
