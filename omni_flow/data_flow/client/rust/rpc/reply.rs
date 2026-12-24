use super::Reply;
use serde::{de::{self, MapAccess, SeqAccess, Visitor}, Deserialize, Deserializer};
use serde_json::Value;
use std::fmt;

#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "snake_case")]
enum Status { Ok, Error }

#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "snake_case")]
enum Field { Status, Data, Kind, Message }

impl<'de> Deserialize<'de> for Reply {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Envelope;
        impl<'de> Visitor<'de> for Envelope {
            type Value = Reply;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an internally tagged RPC reply")
            }
            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Reply, M::Error> {
                let (mut status, mut data, mut kind, mut message) = (None, None, None, None);
                while let Some(field) = map.next_key::<Field>()? {
                    // Preserve arbitrary field order and distinguish a present
                    // null payload from a missing data field. Strict envelopes
                    // reject duplicates and fields of the other variant too.
                    match field {
                        Field::Status => {
                            if status.is_some() { return Err(de::Error::duplicate_field("status")); }
                            status = Some(map.next_value::<Status>()?);
                        }
                        Field::Data => {
                            if data.is_some() { return Err(de::Error::duplicate_field("data")); }
                            data = Some(map.next_value::<Value>()?);
                        }
                        Field::Kind => {
                            if kind.is_some() { return Err(de::Error::duplicate_field("kind")); }
                            kind = Some(map.next_value::<String>()?);
                        }
                        Field::Message => {
                            if message.is_some() { return Err(de::Error::duplicate_field("message")); }
                            message = Some(map.next_value::<String>()?);
                        }
                    }
                }
                match status.ok_or_else(|| de::Error::missing_field("status"))? {
                    Status::Ok => {
                        if kind.is_some() { return Err(de::Error::unknown_field("kind", &["data"])); }
                        if message.is_some() { return Err(de::Error::unknown_field("message", &["data"])); }
                        Ok(Reply::Ok { data: data.ok_or_else(|| de::Error::missing_field("data"))? })
                    }
                    Status::Error => {
                        if data.is_some() { return Err(de::Error::unknown_field("data", &["kind", "message"])); }
                        Ok(Reply::Error {
                            kind: kind.ok_or_else(|| de::Error::missing_field("kind"))?,
                            message: message.ok_or_else(|| de::Error::missing_field("message"))?,
                        })
                    }
                }
            }
            // serde's internally-tagged enum also accepts sequence input.
            // Retain that contract rather than silently narrowing the decoder.
            fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<Reply, S::Error> {
                let status = seq.next_element::<Status>()?.ok_or_else(|| de::Error::missing_field("status"))?;
                let (reply, length) = match status {
                    Status::Ok => (Reply::Ok {data: seq.next_element()?.ok_or_else(|| de::Error::invalid_length(0, &self))?}, 1),
                    Status::Error => (Reply::Error {
                        kind: seq.next_element()?.ok_or_else(|| de::Error::invalid_length(0, &self))?,
                        message: seq.next_element()?.ok_or_else(|| de::Error::invalid_length(1, &self))?,
                    }, 2),
                };
                if seq.next_element::<de::IgnoredAny>()?.is_some() {return Err(de::Error::invalid_length(length + 1, &self));}
                Ok(reply)
            }
        }
        deserializer.deserialize_any(Envelope)
    }
}

#[cfg(test)]
mod tests;
