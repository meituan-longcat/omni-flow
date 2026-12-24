//! Borrow strings and bytes while validating MessagePack, then own the final JSON.
//! No borrowed input escapes decode; full-frame parse and error precedence stay
//! with the upstream parser and the existing JSON-compatible conversion policy.
use super::{io_error, Result, Value};
pub(super) fn decode(bytes: &[u8]) -> Result<Option<Value>> {
    let mut reader = bytes;
    let value = match rmpv::decode::read_value_ref(&mut reader) {
        Ok(value) => value,
        // The borrowed reader's truncated-string wording differs from the
        // owned reader. Preserve the established structural error contract.
        Err(_) => return Ok(None),
    };
    if !reader.is_empty() {
        return Err(io_error("trailing MessagePack bytes"));
    }
    from_borrowed(value).map(Some)
}
pub(super) fn from_borrowed(value: rmpv::ValueRef<'_>) -> Result<Value> {
    Ok(match value {
        rmpv::ValueRef::Nil => Value::Null,
        rmpv::ValueRef::Boolean(v) => v.into(),
        rmpv::ValueRef::Integer(v) => {
            if let Some(n) = v.as_i64() {
                n.into()
            } else {
                v.as_u64().unwrap().into()
            }
        }
        rmpv::ValueRef::F32(v) => serde_json::Number::from_f64(v as f64)
            .ok_or_else(|| io_error("non-finite float"))?
            .into(),
        rmpv::ValueRef::F64(v) => serde_json::Number::from_f64(v)
            .ok_or_else(|| io_error("non-finite float"))?
            .into(),
        rmpv::ValueRef::String(v) => v
            .as_str()
            .ok_or_else(|| io_error("non-UTF8 string"))?
            .to_owned()
            .into(),
        rmpv::ValueRef::Array(v) => {
            Value::Array(v.into_iter().map(from_borrowed).collect::<Result<_>>()?)
        }
        rmpv::ValueRef::Map(v) => Value::Object(
            v.into_iter()
                .map(|(k, v)| {
                    Ok((
                        match k {
                            rmpv::ValueRef::String(key) => key.as_str().map(str::to_owned),
                            _ => None,
                        }
                        .ok_or_else(|| io_error("non-string map key"))?,
                        from_borrowed(v)?,
                    ))
                })
                .collect::<Result<_>>()?,
        ),
        rmpv::ValueRef::Binary(_) | rmpv::ValueRef::Ext(_, _) => {
            return Err(io_error(
                "binary/extension value requires an explicit payload adapter",
            ))
        }
    })
}
