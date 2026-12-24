//! Python-compatible compact Redis list element encoding.
use super::{DiscoveryError, Result};
use num_bigint::BigInt;
use std::str::FromStr;

const ALPHABET: &[u8; 85] =
    b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#$%&()*+-;<=>?@^_`{|}~";
#[derive(Clone, Debug, PartialEq)]
pub enum ListElement {
    String(String),
    Integer(BigInt),
    Float(f64),
    Bool(bool),
}
#[derive(Clone, Copy, Debug)]
pub enum ListValueType {
    String,
    Integer,
    Float,
}
impl From<i64> for ListElement {
    fn from(value: i64) -> Self {
        Self::Integer(value.into())
    }
}
impl From<String> for ListElement {
    fn from(value: String) -> Self {
        Self::String(value)
    }
}
impl From<&str> for ListElement {
    fn from(value: &str) -> Self {
        Self::String(value.into())
    }
}

fn encode85(bytes: &[u8]) -> String {
    let mut result = String::with_capacity((bytes.len() * 5 + 3) / 4);
    for chunk in bytes.chunks(4) {
        let mut block = [0u8; 4];
        block[..chunk.len()].copy_from_slice(chunk);
        let mut value = u32::from_be_bytes(block);
        let mut encoded = [0u8; 5];
        for index in (0..5).rev() {
            encoded[index] = ALPHABET[(value % 85) as usize];
            value /= 85;
        }
        result.push_str(std::str::from_utf8(&encoded[..chunk.len() + 1]).unwrap());
    }
    result
}
fn decode85(value: &str) -> Result<Vec<u8>> {
    let mut result = Vec::new();
    for chunk in value.as_bytes().chunks(5) {
        let mut block = 0u64;
        for byte in chunk
            .iter()
            .copied()
            .chain(std::iter::repeat_n(b'~', 5 - chunk.len()))
        {
            let digit = ALPHABET
                .iter()
                .position(|candidate| *candidate == byte)
                .ok_or_else(|| DiscoveryError::Invalid("invalid base85 character".into()))?;
            block = block * 85 + digit as u64;
        }
        if block > u32::MAX as u64 {
            return Err(DiscoveryError::Invalid("base85 overflow".into()));
        }
        result.extend_from_slice(&(block as u32).to_be_bytes()[..chunk.len().saturating_sub(1)]);
    }
    Ok(result)
}
pub fn encode_element(value: &ListElement) -> Result<String> {
    match value {
        ListElement::String(value) => Ok(value.clone()),
        ListElement::Bool(value) => Ok(format!("s{}", if *value { "True" } else { "False" })),
        ListElement::Float(value) => Ok(format!("f{}", encode85(&value.to_be_bytes()))),
        ListElement::Integer(value) => {
            // Preserve the existing 63-bit shift, including its behavior for
            // arbitrary precision inputs, rather than silently fixing the wire.
            let mut unsigned: BigInt = (value << 1) ^ (value >> 63);
            let mut bytes = Vec::new();
            while unsigned >= BigInt::from(0x80) {
                let byte = u8::try_from(&(&unsigned & BigInt::from(0x7f)))
                    .map_err(|_| DiscoveryError::Invalid("integer varint overflow".into()))?;
                bytes.push(byte | 0x80);
                unsigned >>= 7;
            }
            bytes.push(
                u8::try_from(&unsigned)
                    .map_err(|_| DiscoveryError::Invalid("negative varint".into()))?,
            );
            Ok(format!("i{}", encode85(&bytes)))
        }
    }
}
pub fn decode_element(value: &str, value_type: ListValueType) -> Result<ListElement> {
    match value_type {
        ListValueType::String => Ok(ListElement::String(
            value.strip_prefix('s').unwrap_or(value).into(),
        )),
        ListValueType::Integer => {
            let decoded = if let Some(encoded) = value.strip_prefix('i') {
                let mut unsigned = BigInt::from(0);
                let mut shift = 0;
                for byte in decode85(encoded)? {
                    unsigned |= BigInt::from(byte & 0x7f) << shift;
                    shift += 7;
                    if byte & 0x80 == 0 {
                        break;
                    }
                }
                (&unsigned >> 1) ^ -(&unsigned & BigInt::from(1))
            } else {
                BigInt::from_str(value.trim()).map_err(|_| {
                    DiscoveryError::Invalid(format!("invalid integer list element {value:?}"))
                })?
            };
            Ok(ListElement::Integer(decoded))
        }
        ListValueType::Float => {
            let number = if let Some(encoded) = value.strip_prefix('f') {
                let bytes: [u8; 8] = decode85(encoded)?.try_into().map_err(|_| {
                    DiscoveryError::Invalid("float list element must have 8 bytes".into())
                })?;
                f64::from_be_bytes(bytes)
            } else {
                value.trim().parse().map_err(|_| {
                    DiscoveryError::Invalid(format!("invalid float list element {value:?}"))
                })?
            };
            Ok(ListElement::Float(number))
        }
    }
}
