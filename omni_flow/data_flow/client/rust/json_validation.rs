//! Strict validation with the acceptance and errors of serde_json::Value.
//! Ordinary inputs are traversed without retaining a tree. Private map tokens
//! and all scan failures use the original Value deserializer as the authority.
//! Keep differential coverage when updating serde_json's private token protocol.

use serde::de::{DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use std::{cell::Cell, fmt};

/// Validate one complete JSON text with the acceptance and error behavior of
/// serde_json::from_str::<serde_json::Value>, without retaining its ordinary
/// containers, map keys, strings or number values.
///
/// The parser may still allocate its string scratch space and numeric buffers.
/// Special private maps, arbitrary-precision number adapters and all failures
/// use the original Value deserializer as the authoritative fallback.
pub fn validate_value_json_str(input: &str) -> serde_json::Result<()> {
    let fallback = Cell::new(false);
    let mut deserializer = serde_json::Deserializer::from_str(input);
    let scanned = ValueSeed(&fallback)
        .deserialize(&mut deserializer)
        .and_then(|()| deserializer.end());
    // Release decoded-string scratch before a fallback builds its Value tree.
    drop(deserializer);

    if fallback.get() || scanned.is_err() {
        // Even an error from the strict scan cannot replace the Value error:
        // a prior private map can change which error Value encounters first.
        // Preserve the exact original error object, including its position.
        drop(scanned);
        serde_json::from_str::<serde_json::Value>(input).map(drop)
    } else {
        scanned
    }
}

#[derive(Clone, Copy)]
struct ValueSeed<'a>(&'a Cell<bool>);

impl<'de> DeserializeSeed<'de> for ValueSeed<'_> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<(), D::Error>
    where
        D: Deserializer<'de>,
    {
        // Do not use deserialize_ignored_any: it takes ignore_value/ignore_str,
        // which do not reproduce Value's string and recursion validation.
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for ValueSeed<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("any valid JSON value")
    }

    fn visit_bool<E>(self, _: bool) -> Result<(), E> {
        Ok(())
    }
    fn visit_i64<E>(self, _: i64) -> Result<(), E> {
        Ok(())
    }
    fn visit_u64<E>(self, _: u64) -> Result<(), E> {
        Ok(())
    }
    fn visit_f64<E>(self, _: f64) -> Result<(), E> {
        Ok(())
    }
    fn visit_unit<E>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_borrowed_str<E>(self, _: &'de str) -> Result<(), E> {
        Ok(())
    }
    fn visit_str<E>(self, _: &str) -> Result<(), E> {
        Ok(())
    }
    fn visit_string<E>(self, _: String) -> Result<(), E> {
        Ok(())
    }

    fn visit_seq<A>(self, mut sequence: A) -> Result<(), A::Error>
    where
        A: SeqAccess<'de>,
    {
        while sequence.next_element_seed(self)?.is_some() {}
        Ok(())
    }

    fn visit_map<A>(self, mut map: A) -> Result<(), A::Error>
    where
        A: MapAccess<'de>,
    {
        while map.next_key_seed(KeySeed(self.0))?.is_some() {
            map.next_value_seed(self)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct KeySeed<'a>(&'a Cell<bool>);

impl KeySeed<'_> {
    fn classify(&self, key: &str) {
        // Always recognize both tokens, independently of dependency features.
        // This is deliberately conservative for later map keys: Value treats
        // only the first key specially, but an extra fallback remains exact.
        // Arbitrary-precision numbers also present the Number token through
        // serde_json's internal NumberDeserializer, not a lexical JSON map.
        if matches!(
            key,
            "$serde_json::private::Number" | "$serde_json::private::RawValue"
        ) {
            self.0.set(true);
        }
    }
}

impl<'de> DeserializeSeed<'de> for KeySeed<'_> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<(), D::Error>
    where
        D: Deserializer<'de>,
    {
        // Match Value's KeyClassifier path and validate all key escapes.
        deserializer.deserialize_str(self)
    }
}

impl<'de> Visitor<'de> for KeySeed<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("a string key")
    }

    fn visit_borrowed_str<E>(self, key: &'de str) -> Result<(), E> {
        self.classify(key);
        Ok(())
    }

    fn visit_str<E>(self, key: &str) -> Result<(), E> {
        self.classify(key);
        Ok(())
    }

    fn visit_string<E>(self, key: String) -> Result<(), E> {
        self.classify(&key);
        Ok(())
    }
}

#[cfg(test)]
#[path = "json_validation_tests.rs"]
mod tests;
