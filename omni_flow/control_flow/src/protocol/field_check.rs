//! Validate the serialized top-level struct shape without visiting field values.
//! The derived serializer remains the schema authority, including optional fields.
use serde::ser::{self, Impossible, Serialize, SerializeStruct};
use serde_json::{Map, Value};
type Error = serde_json::Error;
type Result<T> = std::result::Result<T, Error>;
fn invalid() -> Error { ser::Error::custom("event fields conflict") }
pub(super) struct FieldCheck<'a> {
    incoming: &'a Map<String, Value>,
    visited: usize,
}
impl<'a> FieldCheck<'a> {
    pub(super) fn new(incoming: &'a Map<String, Value>) -> Self {
        Self { incoming, visited: 0 }
    }
}
macro_rules! unsupported {
    ($($method:ident($($arg:ident: $ty:ty),*);)*) => {$(
        fn $method(self, $(_: $ty),*) -> Result<Self::Ok> { Err(invalid()) }
    )*};
}
impl<'a> ser::Serializer for FieldCheck<'a> {
    type Ok = ();
    type Error = Error;
    type SerializeSeq = Impossible<(), Error>;
    type SerializeTuple = Impossible<(), Error>;
    type SerializeTupleStruct = Impossible<(), Error>;
    type SerializeTupleVariant = Impossible<(), Error>;
    type SerializeMap = Impossible<(), Error>;
    type SerializeStruct = Self;
    type SerializeStructVariant = Impossible<(), Error>;
    unsupported! {
        serialize_bool(v: bool); serialize_i8(v: i8); serialize_i16(v: i16);
        serialize_i32(v: i32); serialize_i64(v: i64); serialize_i128(v: i128);
        serialize_u8(v: u8); serialize_u16(v: u16); serialize_u32(v: u32);
        serialize_u64(v: u64); serialize_u128(v: u128); serialize_f32(v: f32);
        serialize_f64(v: f64); serialize_char(v: char); serialize_str(v: &str);
        serialize_bytes(v: &[u8]); serialize_none(); serialize_unit();
        serialize_unit_struct(name: &'static str);
        serialize_unit_variant(name: &'static str, index: u32, variant: &'static str);
    }
    fn serialize_some<T: ?Sized + Serialize>(self, _: &T) -> Result<()> { Err(invalid()) }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(self, _: &'static str, value: &T) -> Result<()> { value.serialize(self) }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(self, _: &'static str, _: u32, _: &'static str, _: &T) -> Result<()> { Err(invalid()) }
    fn serialize_seq(self, _: Option<usize>) -> Result<Self::SerializeSeq> { Err(invalid()) }
    fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple> { Err(invalid()) }
    fn serialize_tuple_struct(self, _: &'static str, _: usize) -> Result<Self::SerializeTupleStruct> { Err(invalid()) }
    fn serialize_tuple_variant(self, _: &'static str, _: u32, _: &'static str, _: usize) -> Result<Self::SerializeTupleVariant> { Err(invalid()) }
    fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap> { Err(invalid()) }
    fn serialize_struct(self, _: &'static str, len: usize) -> Result<Self> {
        // The wire adapter adds the mandatory version outside the derived struct.
        if self.incoming.len() != len + 1 || !self.incoming.contains_key("version") { return Err(invalid()); }
        Ok(self)
    }
    fn serialize_struct_variant(self, _: &'static str, _: u32, _: &'static str, _: usize) -> Result<Self::SerializeStructVariant> { Err(invalid()) }
}
impl SerializeStruct for FieldCheck<'_> {
    type Ok = ();
    type Error = Error;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, key: &'static str, _: &T) -> Result<()> {
        if !self.incoming.contains_key(key) { return Err(invalid()); }
        self.visited += 1;
        Ok(())
    }
    fn end(self) -> Result<()> {
        if self.visited + 1 != self.incoming.len() { return Err(invalid()); }
        Ok(())
    }
}
