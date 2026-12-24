//! Direct Serde serializer into rmpv-compatible MessagePack bytes.
//! Produces byte-for-byte identical output to `Encoding::MessagePack.encode(&serde_json::to_value(v)?)`
//! without constructing an intermediate `serde_json::Value` tree.
use super::{io_error, Result};
use rmp::encode;
use serde::ser::{
    self, Impossible, Serialize, SerializeMap, SerializeSeq, SerializeStruct,
    SerializeStructVariant, SerializeTuple, SerializeTupleStruct, SerializeTupleVariant,
};
use std::fmt;

#[derive(Debug)]
pub(super) struct MsgpackSerError(String);
impl fmt::Display for MsgpackSerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for MsgpackSerError {}
impl ser::Error for MsgpackSerError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

pub(super) fn encode_direct<T: Serialize + ?Sized>(bytes: &mut Vec<u8>, value: &T) -> Result<()> {
    value
        .serialize(MsgpackSerializer { bytes })
        .map_err(|e| io_error(e.0))
}

struct MsgpackSerializer<'a> {
    bytes: &'a mut Vec<u8>,
}

fn rmp_err(e: impl fmt::Display) -> MsgpackSerError {
    MsgpackSerError(e.to_string())
}

#[inline]
fn push_str(out: &mut Vec<u8>, s: &str) -> std::result::Result<(), MsgpackSerError> {
    let bytes = s.as_bytes();
    let len = bytes.len();
    if len <= 31 {
        out.reserve(1 + len);
        out.push(0xa0 | (len as u8));
    } else if len <= u8::MAX as usize {
        out.reserve(2 + len);
        out.push(0xd9);
        out.push(len as u8);
    } else if len <= u16::MAX as usize {
        out.reserve(3 + len);
        out.push(0xda);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else if len <= u32::MAX as usize {
        out.reserve(5 + len);
        out.push(0xdb);
        out.extend_from_slice(&(len as u32).to_be_bytes());
    } else {
        return Err(MsgpackSerError("string length exceeds u32".into()));
    }
    out.extend_from_slice(bytes);
    Ok(())
}

#[inline]
fn push_map_len(out: &mut Vec<u8>, len: usize) -> std::result::Result<(), MsgpackSerError> {
    if len <= 15 {
        out.push(0x80 | (len as u8));
    } else if len <= u16::MAX as usize {
        out.push(0xde);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else if len <= u32::MAX as usize {
        out.push(0xdf);
        out.extend_from_slice(&(len as u32).to_be_bytes());
    } else {
        return Err(MsgpackSerError("map length exceeds u32".into()));
    }
    Ok(())
}

#[inline]
fn push_array_len(out: &mut Vec<u8>, len: usize) -> std::result::Result<(), MsgpackSerError> {
    if len <= 15 {
        out.push(0x90 | (len as u8));
    } else if len <= u16::MAX as usize {
        out.push(0xdc);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else if len <= u32::MAX as usize {
        out.push(0xdd);
        out.extend_from_slice(&(len as u32).to_be_bytes());
    } else {
        return Err(MsgpackSerError("array length exceeds u32".into()));
    }
    Ok(())
}

#[inline]
fn push_uint(out: &mut Vec<u8>, val: u64) {
    if val <= 0x7f {
        out.push(val as u8);
    } else if val <= u8::MAX as u64 {
        out.push(0xcc);
        out.push(val as u8);
    } else if val <= u16::MAX as u64 {
        out.push(0xcd);
        out.extend_from_slice(&(val as u16).to_be_bytes());
    } else if val <= u32::MAX as u64 {
        out.push(0xce);
        out.extend_from_slice(&(val as u32).to_be_bytes());
    } else {
        out.push(0xcf);
        out.extend_from_slice(&val.to_be_bytes());
    }
}

#[inline]
fn push_sint(out: &mut Vec<u8>, val: i64) {
    if val >= 0 {
        push_uint(out, val as u64);
    } else if val >= -32 {
        out.push(val as i8 as u8);
    } else if val >= i8::MIN as i64 {
        out.push(0xd0);
        out.push(val as i8 as u8);
    } else if val >= i16::MIN as i64 {
        out.push(0xd1);
        out.extend_from_slice(&(val as i16).to_be_bytes());
    } else if val >= i32::MIN as i64 {
        out.push(0xd2);
        out.extend_from_slice(&(val as i32).to_be_bytes());
    } else {
        out.push(0xd3);
        out.extend_from_slice(&val.to_be_bytes());
    }
}

// `serde_json::Number` with `arbitrary_precision` serializes via a special
// struct `$serde_json::private::Number` containing its decimal string.
const SERDE_JSON_NUMBER_TOKEN: &str = "$serde_json::private::Number";

struct ArbitraryPrecisionNumber<'a> {
    bytes: &'a mut Vec<u8>,
}
impl<'a> SerializeStruct for ArbitraryPrecisionNumber<'a> {
    type Ok = ();
    type Error = MsgpackSerError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        _key: &'static str,
        value: &T,
    ) -> std::result::Result<(), MsgpackSerError> {
        value.serialize(DirectNumberWriter(self.bytes))
    }
    fn end(self) -> std::result::Result<(), MsgpackSerError> {
        Ok(())
    }
}

struct DirectNumberWriter<'a>(&'a mut Vec<u8>);
impl<'a> ser::Serializer for DirectNumberWriter<'a> {
    type Ok = ();
    type Error = MsgpackSerError;
    type SerializeSeq = Impossible<(), MsgpackSerError>;
    type SerializeTuple = Impossible<(), MsgpackSerError>;
    type SerializeTupleStruct = Impossible<(), MsgpackSerError>;
    type SerializeTupleVariant = Impossible<(), MsgpackSerError>;
    type SerializeMap = Impossible<(), MsgpackSerError>;
    type SerializeStruct = Impossible<(), MsgpackSerError>;
    type SerializeStructVariant = Impossible<(), MsgpackSerError>;
    fn serialize_str(self, v: &str) -> std::result::Result<(), MsgpackSerError> {
        let bytes = v.as_bytes();
        if !bytes.is_empty() && bytes.len() <= 18 && bytes[0].is_ascii_digit() {
            let mut val: u64 = 0;
            let mut all_digits = true;
            for &b in bytes {
                if !b.is_ascii_digit() {
                    all_digits = false;
                    break;
                }
                val = val * 10 + (b - b'0') as u64;
            }
            if all_digits {
                push_uint(self.0, val);
                return Ok(());
            }
        }
        if let Ok(integer) = v.parse::<i64>() {
            push_sint(self.0, integer);
            return Ok(());
        }
        if let Ok(integer) = v.parse::<u64>() {
            push_uint(self.0, integer);
            return Ok(());
        }
        if v.bytes().any(|b| matches!(b, b'.' | b'e' | b'E')) {
            if let Ok(float) = v.parse::<f64>() {
                if float.is_finite() {
                    encode::write_f64(self.0, float).map_err(rmp_err)?;
                    return Ok(());
                }
                return Err(MsgpackSerError("invalid float".into()));
            }
        }
        Err(MsgpackSerError("MessagePack integer out of range".into()))
    }
    fn serialize_bool(self, _: bool) -> std::result::Result<(), MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_i8(self, _: i8) -> std::result::Result<(), MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_i16(self, _: i16) -> std::result::Result<(), MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_i32(self, _: i32) -> std::result::Result<(), MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_i64(self, _: i64) -> std::result::Result<(), MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_u8(self, _: u8) -> std::result::Result<(), MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_u16(self, _: u16) -> std::result::Result<(), MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_u32(self, _: u32) -> std::result::Result<(), MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_u64(self, _: u64) -> std::result::Result<(), MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_f32(self, _: f32) -> std::result::Result<(), MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_f64(self, _: f64) -> std::result::Result<(), MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_char(self, _: char) -> std::result::Result<(), MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_bytes(self, _: &[u8]) -> std::result::Result<(), MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_none(self) -> std::result::Result<(), MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_some<T: ?Sized + Serialize>(self, _: &T) -> std::result::Result<(), MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_unit(self) -> std::result::Result<(), MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_unit_struct(self, _: &'static str) -> std::result::Result<(), MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_unit_variant(self, _: &'static str, _: u32, _: &'static str) -> std::result::Result<(), MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(self, _: &'static str, _: &T) -> std::result::Result<(), MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(self, _: &'static str, _: u32, _: &'static str, _: &T) -> std::result::Result<(), MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_seq(self, _: Option<usize>) -> std::result::Result<Self::SerializeSeq, MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_tuple(self, _: usize) -> std::result::Result<Self::SerializeTuple, MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_tuple_struct(self, _: &'static str, _: usize) -> std::result::Result<Self::SerializeTupleStruct, MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_tuple_variant(self, _: &'static str, _: u32, _: &'static str, _: usize) -> std::result::Result<Self::SerializeTupleVariant, MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_map(self, _: Option<usize>) -> std::result::Result<Self::SerializeMap, MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_struct(self, _: &'static str, _: usize) -> std::result::Result<Self::SerializeStruct, MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
    fn serialize_struct_variant(self, _: &'static str, _: u32, _: &'static str, _: usize) -> std::result::Result<Self::SerializeStructVariant, MsgpackSerError> { Err(MsgpackSerError("expected number string".into())) }
}

enum SeqWriter<'a> {
    Direct(&'a mut Vec<u8>),
    Buffered {
        out: &'a mut Vec<u8>,
        buf: Vec<u8>,
        count: usize,
    },
}
impl<'a> SerializeSeq for SeqWriter<'a> {
    type Ok = ();
    type Error = MsgpackSerError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> std::result::Result<(), MsgpackSerError> {
        match self {
            Self::Direct(out) => value.serialize(MsgpackSerializer { bytes: out }),
            Self::Buffered { buf, count, .. } => {
                *count += 1;
                value.serialize(MsgpackSerializer { bytes: buf })
            }
        }
    }
    fn end(self) -> std::result::Result<(), MsgpackSerError> {
        if let Self::Buffered { out, buf, count } = self {
            push_array_len(out, count)?;
            out.extend_from_slice(&buf);
        }
        Ok(())
    }
}
impl<'a> SerializeTuple for SeqWriter<'a> {
    type Ok = ();
    type Error = MsgpackSerError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> std::result::Result<(), MsgpackSerError> {
        SerializeSeq::serialize_element(self, value)
    }
    fn end(self) -> std::result::Result<(), MsgpackSerError> {
        SerializeSeq::end(self)
    }
}
impl<'a> SerializeTupleStruct for SeqWriter<'a> {
    type Ok = ();
    type Error = MsgpackSerError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> std::result::Result<(), MsgpackSerError> {
        SerializeSeq::serialize_element(self, value)
    }
    fn end(self) -> std::result::Result<(), MsgpackSerError> {
        SerializeSeq::end(self)
    }
}

enum MapWriter<'a> {
    Direct(&'a mut Vec<u8>),
    Buffered {
        out: &'a mut Vec<u8>,
        buf: Vec<u8>,
        count: usize,
    },
}
impl<'a> SerializeMap for MapWriter<'a> {
    type Ok = ();
    type Error = MsgpackSerError;
    fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> std::result::Result<(), MsgpackSerError> {
        match self {
            Self::Direct(out) => key.serialize(MsgpackSerializer { bytes: out }),
            Self::Buffered { buf, count, .. } => {
                *count += 1;
                key.serialize(MsgpackSerializer { bytes: buf })
            }
        }
    }
    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> std::result::Result<(), MsgpackSerError> {
        match self {
            Self::Direct(out) => value.serialize(MsgpackSerializer { bytes: out }),
            Self::Buffered { buf, .. } => value.serialize(MsgpackSerializer { bytes: buf }),
        }
    }
    fn end(self) -> std::result::Result<(), MsgpackSerError> {
        if let Self::Buffered { out, buf, count } = self {
            push_map_len(out, count)?;
            out.extend_from_slice(&buf);
        }
        Ok(())
    }
}

enum StructWriter<'a> {
    Number(ArbitraryPrecisionNumber<'a>),
    Direct {
        out: &'a mut Vec<u8>,
        header_pos: usize,
        header_len: usize,
        declared: usize,
        emitted: usize,
    },
}
impl<'a> SerializeStruct for StructWriter<'a> {
    type Ok = ();
    type Error = MsgpackSerError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> std::result::Result<(), MsgpackSerError> {
        match self {
            Self::Number(num) => num.serialize_field(key, value),
            Self::Direct { out, emitted, .. } => {
                *emitted += 1;
                push_str(*out, key)?;
                value.serialize(MsgpackSerializer { bytes: *out })
            }
        }
    }
    fn end(self) -> std::result::Result<(), MsgpackSerError> {
        match self {
            Self::Number(num) => num.end(),
            Self::Direct {
                out,
                header_pos,
                header_len,
                declared,
                emitted,
            } => {
                if emitted != declared {
                    let mut new_header = Vec::with_capacity(5);
                    let len = u32::try_from(emitted).map_err(rmp_err)?;
                    encode::write_map_len(&mut new_header, len).map_err(rmp_err)?;
                    if new_header.len() == header_len {
                        out[header_pos..header_pos + header_len].copy_from_slice(&new_header);
                    } else {
                        out.splice(header_pos..header_pos + header_len, new_header);
                    }
                }
                Ok(())
            }
        }
    }
}

struct TupleVariantWriter<'a> {
    out: &'a mut Vec<u8>,
}
impl<'a> SerializeTupleVariant for TupleVariantWriter<'a> {
    type Ok = ();
    type Error = MsgpackSerError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> std::result::Result<(), MsgpackSerError> {
        value.serialize(MsgpackSerializer { bytes: self.out })
    }
    fn end(self) -> std::result::Result<(), MsgpackSerError> {
        Ok(())
    }
}

struct StructVariantWriter<'a> {
    out: &'a mut Vec<u8>,
    header_pos: usize,
    header_len: usize,
    declared: usize,
    emitted: usize,
}
impl<'a> SerializeStructVariant for StructVariantWriter<'a> {
    type Ok = ();
    type Error = MsgpackSerError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> std::result::Result<(), MsgpackSerError> {
        self.emitted += 1;
        encode::write_str(self.out, key).map_err(rmp_err)?;
        value.serialize(MsgpackSerializer { bytes: self.out })
    }
    fn end(self) -> std::result::Result<(), MsgpackSerError> {
        if self.emitted != self.declared {
            let mut new_header = Vec::with_capacity(5);
            let len = u32::try_from(self.emitted).map_err(rmp_err)?;
            encode::write_map_len(&mut new_header, len).map_err(rmp_err)?;
            if new_header.len() == self.header_len {
                self.out[self.header_pos..self.header_pos + self.header_len]
                    .copy_from_slice(&new_header);
            } else {
                self.out
                    .splice(self.header_pos..self.header_pos + self.header_len, new_header);
            }
        }
        Ok(())
    }
}

impl<'a> ser::Serializer for MsgpackSerializer<'a> {
    type Ok = ();
    type Error = MsgpackSerError;
    type SerializeSeq = SeqWriter<'a>;
    type SerializeTuple = SeqWriter<'a>;
    type SerializeTupleStruct = SeqWriter<'a>;
    type SerializeTupleVariant = TupleVariantWriter<'a>;
    type SerializeMap = MapWriter<'a>;
    type SerializeStruct = StructWriter<'a>;
    type SerializeStructVariant = StructVariantWriter<'a>;

    fn serialize_bool(self, v: bool) -> std::result::Result<(), MsgpackSerError> {
        self.bytes.push(if v { 0xc3 } else { 0xc2 });
        Ok(())
    }
    fn serialize_i8(self, v: i8) -> std::result::Result<(), MsgpackSerError> {
        push_sint(self.bytes, i64::from(v));
        Ok(())
    }
    fn serialize_i16(self, v: i16) -> std::result::Result<(), MsgpackSerError> {
        push_sint(self.bytes, i64::from(v));
        Ok(())
    }
    fn serialize_i32(self, v: i32) -> std::result::Result<(), MsgpackSerError> {
        push_sint(self.bytes, i64::from(v));
        Ok(())
    }
    fn serialize_i64(self, v: i64) -> std::result::Result<(), MsgpackSerError> {
        push_sint(self.bytes, v);
        Ok(())
    }
    fn serialize_u8(self, v: u8) -> std::result::Result<(), MsgpackSerError> {
        push_uint(self.bytes, u64::from(v));
        Ok(())
    }
    fn serialize_u16(self, v: u16) -> std::result::Result<(), MsgpackSerError> {
        push_uint(self.bytes, u64::from(v));
        Ok(())
    }
    fn serialize_u32(self, v: u32) -> std::result::Result<(), MsgpackSerError> {
        push_uint(self.bytes, u64::from(v));
        Ok(())
    }
    fn serialize_u64(self, v: u64) -> std::result::Result<(), MsgpackSerError> {
        push_uint(self.bytes, v);
        Ok(())
    }
    fn serialize_f32(self, v: f32) -> std::result::Result<(), MsgpackSerError> {
        self.serialize_f64(f64::from(v))
    }
    fn serialize_f64(self, v: f64) -> std::result::Result<(), MsgpackSerError> {
        if !v.is_finite() {
            return Err(MsgpackSerError("invalid float".into()));
        }
        self.bytes.push(0xcb);
        self.bytes.extend_from_slice(&v.to_bits().to_be_bytes());
        Ok(())
    }
    fn serialize_char(self, v: char) -> std::result::Result<(), MsgpackSerError> {
        let mut buf = [0u8; 4];
        self.serialize_str(v.encode_utf8(&mut buf))
    }
    fn serialize_str(self, v: &str) -> std::result::Result<(), MsgpackSerError> {
        push_str(self.bytes, v)
    }
    fn serialize_bytes(self, v: &[u8]) -> std::result::Result<(), MsgpackSerError> {
        push_array_len(self.bytes, v.len())?;
        for &byte in v {
            push_uint(self.bytes, u64::from(byte));
        }
        Ok(())
    }
    fn serialize_none(self) -> std::result::Result<(), MsgpackSerError> {
        self.bytes.push(0xc0);
        Ok(())
    }
    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> std::result::Result<(), MsgpackSerError> {
        value.serialize(self)
    }
    fn serialize_unit(self) -> std::result::Result<(), MsgpackSerError> {
        self.bytes.push(0xc0);
        Ok(())
    }
    fn serialize_unit_struct(self, _name: &'static str) -> std::result::Result<(), MsgpackSerError> {
        self.bytes.push(0xc0);
        Ok(())
    }
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> std::result::Result<(), MsgpackSerError> {
        push_str(self.bytes, variant)
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> std::result::Result<(), MsgpackSerError> {
        value.serialize(self)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        value: &T,
    ) -> std::result::Result<(), MsgpackSerError> {
        encode::write_map_len(self.bytes, 1).map_err(rmp_err)?;
        encode::write_str(self.bytes, variant).map_err(rmp_err)?;
        value.serialize(self)
    }
    fn serialize_seq(self, len: Option<usize>) -> std::result::Result<Self::SerializeSeq, MsgpackSerError> {
        if let Some(len) = len {
            push_array_len(self.bytes, len)?;
            Ok(SeqWriter::Direct(self.bytes))
        } else {
            Ok(SeqWriter::Buffered {
                out: self.bytes,
                buf: Vec::new(),
                count: 0,
            })
        }
    }
    fn serialize_tuple(self, len: usize) -> std::result::Result<Self::SerializeTuple, MsgpackSerError> {
        push_array_len(self.bytes, len)?;
        Ok(SeqWriter::Direct(self.bytes))
    }
    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> std::result::Result<Self::SerializeTupleStruct, MsgpackSerError> {
        self.serialize_tuple(len)
    }
    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> std::result::Result<Self::SerializeTupleVariant, MsgpackSerError> {
        encode::write_map_len(self.bytes, 1).map_err(rmp_err)?;
        encode::write_str(self.bytes, variant).map_err(rmp_err)?;
        let len = u32::try_from(len).map_err(rmp_err)?;
        encode::write_array_len(self.bytes, len).map_err(rmp_err)?;
        Ok(TupleVariantWriter { out: self.bytes })
    }
    fn serialize_map(self, len: Option<usize>) -> std::result::Result<Self::SerializeMap, MsgpackSerError> {
        if let Some(len) = len {
            push_map_len(self.bytes, len)?;
            Ok(MapWriter::Direct(self.bytes))
        } else {
            Ok(MapWriter::Buffered {
                out: self.bytes,
                buf: Vec::new(),
                count: 0,
            })
        }
    }
    fn serialize_struct(
        self,
        name: &'static str,
        len: usize,
    ) -> std::result::Result<Self::SerializeStruct, MsgpackSerError> {
        if name == SERDE_JSON_NUMBER_TOKEN {
            return Ok(StructWriter::Number(ArbitraryPrecisionNumber {
                bytes: self.bytes,
            }));
        }
        let header_pos = self.bytes.len();
        push_map_len(self.bytes, len)?;
        let header_len = self.bytes.len() - header_pos;
        Ok(StructWriter::Direct {
            out: self.bytes,
            header_pos,
            header_len,
            declared: len,
            emitted: 0,
        })
    }
    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> std::result::Result<Self::SerializeStructVariant, MsgpackSerError> {
        encode::write_map_len(self.bytes, 1).map_err(rmp_err)?;
        encode::write_str(self.bytes, variant).map_err(rmp_err)?;
        let header_pos = self.bytes.len();
        let u32_len = u32::try_from(len).map_err(rmp_err)?;
        encode::write_map_len(self.bytes, u32_len).map_err(rmp_err)?;
        let header_len = self.bytes.len() - header_pos;
        Ok(StructVariantWriter {
            out: self.bytes,
            header_pos,
            header_len,
            declared: len,
            emitted: 0,
        })
    }
}
