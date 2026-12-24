//! Non-negative protocol indices retain Python's unbounded integer semantics.
//! Normal requests use the inline u64 representation without allocation.
use crate::{Error, Result};
use num_bigint::BigUint;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Number;
use std::{
    fmt,
    str::FromStr,
    sync::{
        atomic::{AtomicU64, Ordering},
        Mutex,
    },
};

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
enum Repr {
    Small(u64),
    Big(Box<BigUint>),
}

/// Construction always normalizes small values, so equality, hashing and
/// ordering have the same result regardless of their input representation.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Index(Repr);

impl Index {
    pub const ZERO: Self = Self(Repr::Small(0));
    pub fn increment(&mut self) {
        match &mut self.0 {
            Repr::Small(value) if *value < u64::MAX => *value += 1,
            Repr::Small(value) => self.0 = Repr::Big(Box::new(BigUint::from(*value) + 1u32)),
            Repr::Big(value) => **value += 1u32,
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        match self.0 {
            Repr::Small(value) => Some(value),
            Repr::Big(_) => None,
        }
    }
}
impl Default for Index {
    fn default() -> Self {
        Self::ZERO
    }
}
impl From<u64> for Index {
    fn from(value: u64) -> Self {
        Self(Repr::Small(value))
    }
}
impl From<u32> for Index {
    fn from(value: u32) -> Self {
        Self::from(u64::from(value))
    }
}
impl From<usize> for Index {
    fn from(value: usize) -> Self {
        Self::from(value as u64)
    }
}
impl From<BigUint> for Index {
    fn from(value: BigUint) -> Self {
        match u64::try_from(&value) {
            Ok(value) => Self::from(value),
            Err(_) => Self(Repr::Big(Box::new(value))),
        }
    }
}
impl From<&Index> for Index {
    fn from(value: &Index) -> Self {
        value.clone()
    }
}
impl TryFrom<i32> for Index {
    type Error = Error;
    fn try_from(value: i32) -> Result<Self> {
        u64::try_from(value)
            .map(Self::from)
            .map_err(|_| Error::Protocol("index must be non-negative".into()))
    }
}
impl FromStr for Index {
    type Err = Error;
    fn from_str(value: &str) -> Result<Self> {
        if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(Error::Protocol(
                "index must be a non-negative integer".into(),
            ));
        }
        value
            .parse::<BigUint>()
            .map(Self::from)
            .map_err(|_| Error::Protocol("index must be a non-negative integer".into()))
    }
}
impl fmt::Display for Index {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Repr::Small(value) => value.fmt(f),
            Repr::Big(value) => value.fmt(f),
        }
    }
}
impl Serialize for Index {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        match &self.0 {
            Repr::Small(value) => serializer.serialize_u64(*value),
            Repr::Big(value) => Number::from_str(&value.to_string())
                .map_err(serde::ser::Error::custom)?
                .serialize(serializer),
        }
    }
}
impl<'de> Deserialize<'de> for Index {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let number = Number::deserialize(deserializer)?;
        match number.as_u64() {
            Some(value) => Ok(Self::from(value)),
            None => number.to_string().parse().map_err(serde::de::Error::custom),
        }
    }
}
impl PartialEq<u64> for Index {
    fn eq(&self, other: &u64) -> bool {
        self.as_u64() == Some(*other)
    }
}
impl PartialEq<u64> for &Index {
    fn eq(&self, other: &u64) -> bool {
        self.as_u64() == Some(*other)
    }
}
impl PartialEq<Index> for u64 {
    fn eq(&self, other: &Index) -> bool {
        other == self
    }
}

/// Per-forward indices remain atomic and allocation-free in normal requests.
/// Saturation switches only the exceptional large-index path to a BigUint
/// owner; u64::MAX remains the sentinel and is itself returned exactly once.
pub(crate) struct IndexCounter {
    small: AtomicU64,
    big: Mutex<Option<Index>>,
}
impl IndexCounter {
    pub fn new(start: Index) -> Self {
        match start.as_u64() {
            Some(small) => Self {
                small: AtomicU64::new(small),
                big: Mutex::new(None),
            },
            None => Self {
                small: AtomicU64::new(u64::MAX),
                big: Mutex::new(Some(start)),
            },
        }
    }
    pub fn fetch_increment(&self) -> Index {
        match self
            .small
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                value.checked_add(1)
            }) {
            Ok(value) => Index::from(value),
            Err(_) => {
                let mut big = self.big.lock().unwrap();
                let value = big.get_or_insert_with(|| Index::from(u64::MAX));
                let result = value.clone();
                value.increment();
                result
            }
        }
    }
    pub fn load(&self) -> Index {
        let value = self.small.load(Ordering::Relaxed);
        if value < u64::MAX {
            Index::from(value)
        } else {
            self.big
                .lock()
                .unwrap()
                .clone()
                .unwrap_or_else(|| Index::from(u64::MAX))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    #[test]
    fn normalization_order_increment_and_json_keep_full_precision() {
        let maximum = Index::from(u64::MAX);
        let mut next = maximum.clone();
        next.increment();
        assert!(maximum < next);
        assert_eq!(next.to_string(), "18446744073709551616");
        let enormous: Index = "340282366920938463463374607431768211457".parse().unwrap();
        assert!(next < enormous);
        assert_eq!(
            serde_json::to_string(&enormous).unwrap(),
            enormous.to_string()
        );
        assert_eq!(
            serde_json::from_str::<Index>(&enormous.to_string()).unwrap(),
            enormous
        );
        assert_eq!(
            HashSet::from([Index::from(1u64), Index::from(BigUint::from(1u64))]).len(),
            1
        );
        for invalid in ["-1", "true", "1.0", "1e3", "\"1\""] {
            assert!(serde_json::from_str::<Index>(invalid).is_err(), "{invalid}");
        }
    }
    #[test]
    fn concurrent_emission_counter_crosses_u64_without_duplicates_or_wraparound() {
        let counter = std::sync::Arc::new(IndexCounter::new(Index::from(u64::MAX - 3)));
        let results = std::sync::Arc::new(Mutex::new(vec![]));
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let counter = counter.clone();
                let results = results.clone();
                scope.spawn(move || {
                    let values = (0..32)
                        .map(|_| counter.fetch_increment())
                        .collect::<Vec<_>>();
                    results.lock().unwrap().extend(values);
                });
            }
        });
        let mut values = results.lock().unwrap().clone();
        values.sort();
        assert_eq!(values.len(), 256);
        let mut expected = Index::from(u64::MAX - 3);
        for value in values {
            assert_eq!(value, expected);
            expected.increment();
        }
        assert_eq!(counter.load(), expected);
        assert!(counter.load() > Index::from(u64::MAX));
    }
}
