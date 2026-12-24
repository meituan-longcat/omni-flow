//! Declared wire metadata bindings. Immutable binary body templates may contain
//! little-endian u64 Unix-millisecond slots. Bind them immediately before native
//! send; primary latency clocks remain CLOCK_MONOTONIC and never use this value.
use crate::{Error, Record};
use bytes::Bytes;
use std::time::{SystemTime, UNIX_EPOCH};

pub fn validate(body: &[u8], offsets: &[usize]) -> Result<(), Error> {
    let mut ranges = offsets.to_vec();
    ranges.sort_unstable();
    for (index, &offset) in ranges.iter().enumerate() {
        if offset.checked_add(8).is_none_or(|end| end > body.len())
            || index > 0 && ranges[index - 1] + 8 > offset
        {
            return Err("invalid/overlapping send-time wire slot".into());
        }
    }
    Ok(())
}
pub fn bind(body: &Bytes, offsets: &[usize]) -> Result<(Bytes, Option<u64>), Error> {
    if offsets.is_empty() {
        return Ok((body.clone(), None));
    }
    validate(body, offsets)?;
    let mut output = body.to_vec();
    let value = u64::try_from(SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis())?;
    for &offset in offsets {
        output[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }
    Ok((Bytes::from(output), Some(value)))
}
pub fn record(row: &mut Record, value: Option<u64>) {
    if let Some(value) = value {
        row.protocol_metadata
            .insert("bound_send_time_unix_ms".into(), value.to_string());
    }
}
pub fn validate_json_ns(body: &[u8], pointers: &[String]) -> Result<(), Error> {
    if pointers.is_empty() {
        return Ok(());
    }
    let value: serde_json::Value = serde_json::from_slice(body)?;
    let mut seen = std::collections::HashSet::new();
    for pointer in pointers {
        if !pointer.starts_with('/')
            || !seen.insert(pointer)
            || !value.pointer(pointer).is_some_and(|v| v.is_u64())
        {
            return Err(
                "send-time JSON binding requires unique existing unsigned integer pointers".into(),
            );
        }
    }
    Ok(())
}
pub fn bind_json_ns(body: &Bytes, pointers: &[String]) -> Result<(Bytes, Option<u64>), Error> {
    if pointers.is_empty() {
        return Ok((body.clone(), None));
    }
    validate_json_ns(body, pointers)?;
    let mut value: serde_json::Value = serde_json::from_slice(body)?;
    let bound = u64::try_from(SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos())?;
    for pointer in pointers {
        *value.pointer_mut(pointer).unwrap() = serde_json::Value::from(bound);
    }
    Ok((Bytes::from(serde_json::to_vec(&value)?), Some(bound)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn body_template_is_immutable_and_slots_are_bounded() {
        let body = Bytes::from_static(&[0; 16]);
        let (out, value) = bind(&body, &[0, 8]).unwrap();
        assert_eq!(body.as_ref(), &[0; 16]);
        assert_eq!(&out[..8], &value.unwrap().to_le_bytes());
        assert_eq!(&out[8..], &out[..8]);
        assert!(validate(&body, &[9]).is_err());
        assert!(validate(&body, &[0, 4]).is_err());
    }
}
