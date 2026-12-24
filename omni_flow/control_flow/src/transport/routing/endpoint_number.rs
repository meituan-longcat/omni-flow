//! Endpoint DTO numbers keep ordinary integers inline. Exceptional integer
//! ranges and float representations retain serde_json::Number verbatim, while
//! equality and hashing follow Python's numeric Endpoint fields.
use num_bigint::BigInt;
use serde::{
    de::{self, value::MapAccessDeserializer, MapAccess, Visitor},
    Deserialize, Deserializer, Serialize, Serializer,
};
use serde_json::Number;
use std::{
    fmt,
    hash::{Hash, Hasher},
    str::FromStr,
};

#[derive(Clone)]
enum Repr {
    Small(i64),
    Bool(bool),
    Other(Box<Number>),
}

/// Unlike Number with arbitrary_precision enabled, a normal endpoint port or
/// DP index does not allocate a decimal string when constructed or cloned.
/// The boxed fallback also keeps the inline representation compact.
#[derive(Clone)]
pub struct EndpointNumber(Repr);

// Canonicalize only when comparing or hashing exceptional representations;
// serialization retains the original JSON integer, float or boolean. Integral
// floats must become their exact IEEE-754 integer, not a rounded JSON integer.
#[derive(PartialEq, Eq, Hash)]
enum NumericKey<'a> {
    Small(i64),
    Big(BigInt),
    Float(u64),
    // Number::from_string_unchecked can construct non-JSON text. Preserve its
    // identity without panicking; the normal JSON parser rejects such input.
    Unchecked(&'a str),
}
impl NumericKey<'_> {
    fn from_big(value: BigInt) -> Self {
        i64::try_from(&value)
            .map(Self::Small)
            .unwrap_or_else(|_| Self::Big(value))
    }
    fn from_float(value: f64) -> Self {
        if !value.is_finite() || value.fract() != 0.0 {
            return Self::Float(value.to_bits());
        }
        // The upper bound is exclusive: i64::MAX rounds to 2**63 as f64.
        // This branch also normalizes negative zero without allocating.
        if value >= i64::MIN as f64 && value < (1u64 << 63) as f64 {
            return Self::Small(value as i64);
        }
        let bits = value.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as i32;
        let fraction = bits & ((1u64 << 52) - 1);
        let (significand, shift) = if exponent == 0 {
            (fraction, -1074)
        } else {
            (fraction | (1u64 << 52), exponent - 1075)
        };
        let mut integer = BigInt::from(significand);
        if shift >= 0 {
            integer <<= shift as usize;
        } else {
            integer >>= (-shift) as usize;
        }
        if value.is_sign_negative() {
            integer = -integer;
        }
        Self::from_big(integer)
    }
}

impl EndpointNumber {
    fn numeric_key(&self) -> NumericKey<'_> {
        match &self.0 {
            Repr::Small(value) => NumericKey::Small(*value),
            Repr::Bool(value) => NumericKey::Small(i64::from(*value)),
            Repr::Other(value) => {
                if let Some(integer) = value.as_i64() {
                    return NumericKey::Small(integer);
                }
                let text = value.as_str();
                if text.bytes().any(|byte| matches!(byte, b'.' | b'e' | b'E')) {
                    if let Ok(float) = text.parse::<f64>() {
                        if !float.is_nan() {
                            return NumericKey::from_float(float);
                        }
                    }
                } else if let Ok(integer) = text.parse::<BigInt>() {
                    return NumericKey::from_big(integer);
                }
                NumericKey::Unchecked(text)
            }
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match &self.0 {
            Repr::Small(value) => Some(*value),
            Repr::Bool(value) => Some(i64::from(*value)),
            Repr::Other(value) => value.as_i64(),
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        match &self.0 {
            Repr::Small(value) => u64::try_from(*value).ok(),
            Repr::Bool(value) => Some(u64::from(*value)),
            Repr::Other(value) => value.as_u64(),
        }
    }
}

impl PartialEq for EndpointNumber {
    fn eq(&self, other: &Self) -> bool {
        if let (Repr::Small(left), Repr::Small(right)) = (&self.0, &other.0) {
            return left == right;
        }
        self.numeric_key() == other.numeric_key()
    }
}
impl Eq for EndpointNumber {}
impl Hash for EndpointNumber {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.numeric_key().hash(state);
    }
}

impl From<Number> for EndpointNumber {
    fn from(value: Number) -> Self {
        if let Some(integer) = value.as_i64() {
            // Preserve noncanonical text (including "-0") for Display and
            // serialization. Recognize canonical integers without formatting
            // a second temporary decimal String on the ordinary path.
            let text = value.as_str().as_bytes();
            let digits = text.strip_prefix(b"-").unwrap_or(text);
            if !digits.is_empty()
                && digits.iter().all(u8::is_ascii_digit)
                && (digits.len() == 1 || digits[0] != b'0')
                && text != b"-0"
            {
                return Self(Repr::Small(integer));
            }
        }
        Self(Repr::Other(Box::new(value)))
    }
}

impl From<bool> for EndpointNumber {
    fn from(value: bool) -> Self {
        Self(Repr::Bool(value))
    }
}

macro_rules! from_integer {
    ($($ty:ty),* $(,)?) => {
        $(impl From<$ty> for EndpointNumber {
            fn from(value: $ty) -> Self {
                match i64::try_from(value) {
                    Ok(value) => Self(Repr::Small(value)),
                    Err(_) => Self(Repr::Other(Box::new(Number::from(value)))),
                }
            }
        })*
    };
}
from_integer!(i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize);

impl FromStr for EndpointNumber {
    type Err = serde_json::Error;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        serde_json::from_str(value)
    }
}

impl fmt::Display for EndpointNumber {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Repr::Small(value) => fmt::Display::fmt(value, formatter),
            Repr::Bool(value) => fmt::Display::fmt(value, formatter),
            Repr::Other(value) => fmt::Display::fmt(value, formatter),
        }
    }
}
impl fmt::Debug for EndpointNumber {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Repr::Small(value) => write!(formatter, "Number({value})"),
            Repr::Bool(value) => fmt::Debug::fmt(value, formatter),
            Repr::Other(value) => fmt::Debug::fmt(value, formatter),
        }
    }
}

impl Serialize for EndpointNumber {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match &self.0 {
            Repr::Small(value) => serializer.serialize_i64(*value),
            Repr::Bool(value) => serializer.serialize_bool(*value),
            Repr::Other(value) => value.serialize(serializer),
        }
    }
}
impl<'de> Deserialize<'de> for EndpointNumber {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct NumberVisitor;
        impl<'de> Visitor<'de> for NumberVisitor {
            type Value = EndpointNumber;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON number or boolean")
            }
            fn visit_bool<E>(self, value: bool) -> Result<Self::Value, E> {
                Ok(value.into())
            }
            fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E> {
                Ok(value.into())
            }
            fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E> {
                Ok(value.into())
            }
            fn visit_i128<E>(self, value: i128) -> Result<Self::Value, E> {
                Ok(value.into())
            }
            fn visit_u128<E>(self, value: u128) -> Result<Self::Value, E> {
                Ok(value.into())
            }
            fn visit_f64<E: de::Error>(self, value: f64) -> Result<Self::Value, E> {
                Number::from_f64(value)
                    .map(EndpointNumber::from)
                    .ok_or_else(|| de::Error::custom("not a JSON number"))
            }
            fn visit_map<M: MapAccess<'de>>(self, map: M) -> Result<Self::Value, M::Error> {
                // Reuse serde_json's private arbitrary-precision number
                // representation and validation for the exceptional path.
                Number::deserialize(MapAccessDeserializer::new(map)).map(EndpointNumber::from)
            }
        }
        // Direct integer visits avoid creating a temporary decimal string
        // while decoding normal endpoints from either JSON or a Value.
        deserializer.deserialize_any(NumberVisitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{hash_map::DefaultHasher, HashSet};

    fn hash(value: &EndpointNumber) -> u64 {
        let mut state = DefaultHasher::new();
        value.hash(&mut state);
        state.finish()
    }

    #[test]
    fn normal_endpoint_integers_are_compact_and_clone_inline() {
        assert!(std::mem::size_of::<EndpointNumber>() <= 2 * std::mem::size_of::<i64>());
        for integer in [i64::MIN, -1, 0, 8000, i64::MAX] {
            let expected = EndpointNumber::from(integer);
            let decoded: EndpointNumber = serde_json::from_str(&integer.to_string()).unwrap();
            let from_value: EndpointNumber =
                serde_json::from_value(serde_json::json!(integer)).unwrap();
            for value in [expected.clone(), decoded, from_value] {
                assert!(matches!(&value.0, Repr::Small(actual) if *actual == integer));
                assert_eq!(value, expected);
                assert_eq!(value.as_i64(), Some(integer));
                assert_eq!(value.as_u64(), u64::try_from(integer).ok());
                assert_eq!(serde_json::to_string(&value).unwrap(), integer.to_string());
            }
        }
        let equivalent: HashSet<_> = [
            EndpointNumber::from(8000i64),
            EndpointNumber::from(8000u16),
            EndpointNumber::from(Number::from(8000)),
            "8000".parse().unwrap(),
        ]
        .into_iter()
        .collect();
        assert_eq!(equivalent.len(), 1);
    }

    #[test]
    fn exceptional_numbers_preserve_number_wire_and_accessors() {
        let forms = [
            "0",
            "-0",
            "1",
            "1.0",
            "-0.0",
            "1e+0",
            "1e300",
            "1e-300",
            "9223372036854775807",
            "9223372036854775808",
            "18446744073709551615",
            "18446744073709551616",
            "-9223372036854775809",
            "1208925819614629174706176",
            "-1208925819614629174706176",
            "0.0123456789000000012345678900000123456789",
        ];
        for raw in forms {
            let expected: Number = serde_json::from_str(raw).unwrap();
            let actual: EndpointNumber = serde_json::from_str(raw).unwrap();
            assert_eq!(actual.to_string(), expected.to_string(), "{raw}");
            assert_eq!(actual.as_i64(), expected.as_i64(), "{raw}");
            assert_eq!(actual.as_u64(), expected.as_u64(), "{raw}");
            assert_eq!(
                serde_json::to_string(&actual).unwrap(),
                serde_json::to_string(&expected).unwrap()
            );
            assert_eq!(
                serde_json::to_value(&actual).unwrap(),
                serde_json::to_value(&expected).unwrap()
            );
            let value = serde_json::Value::Number(expected.clone());
            let normalized: Number = serde_json::from_value(value.clone()).unwrap();
            let normalized_actual: EndpointNumber = serde_json::from_value(value).unwrap();
            assert_eq!(normalized_actual, EndpointNumber::from(normalized));
        }
        for (actual, expected) in [
            (EndpointNumber::from(u64::MAX), Number::from(u64::MAX)),
            (EndpointNumber::from(u128::MAX), Number::from(u128::MAX)),
            (EndpointNumber::from(i128::MIN), Number::from(i128::MIN)),
        ] {
            assert!(matches!(&actual.0, Repr::Other(_)));
            assert_eq!(actual.to_string(), expected.to_string());
            assert_eq!(
                serde_json::to_string(&actual).unwrap(),
                serde_json::to_string(&expected).unwrap()
            );
        }
        // Preserve even explicitly retained noncanonical Number text on From.
        let negative_zero = Number::from_string_unchecked("-0".into());
        let exact = EndpointNumber::from(negative_zero.clone());
        assert!(matches!(&exact.0, Repr::Other(_)));
        assert_eq!(exact.to_string(), negative_zero.to_string());
        assert_eq!(exact.as_i64(), negative_zero.as_i64());
        assert_eq!(exact.as_u64(), negative_zero.as_u64());
        assert_eq!(exact, EndpointNumber::from(0));
        for invalid in ["null", "\"1\"", "[]", "{}"] {
            assert!(serde_json::from_str::<EndpointNumber>(invalid).is_err());
        }
    }

    #[test]
    fn endpoint_numeric_identity_matches_python_integers_floats_and_booleans() {
        // CPython float parsing rounds the decimal float before comparing it
        // to an integer. The integer input itself must retain all its bits.
        let groups: &[&[&str]] = &[
            &["0", "-0", "0.0", "-0.0", "0e300", "1e-400", "false"],
            &["1", "1.0", "1e0", "1.0000000000000001", "true"],
            &["-1", "-1.0", "-1e0"],
            &["0.1", "1e-1", "0.100000000000000005"],
            &["0.5", "5e-1"],
            &["-0.5", "-5e-1"],
            &[
                "9007199254740992",
                "9007199254740992.0",
                "9007199254740993.0",
                "9.007199254740992e15",
            ],
            &["9007199254740993"],
            &["9223372036854775807"],
            &[
                "9223372036854775808",
                "9223372036854775807.0",
                "9223372036854775808.0",
            ],
            &["-9223372036854775808", "-9223372036854775808.0"],
            &["-9223372036854775809"],
            &[
                "1208925819614629174706176",
                "1208925819614629174706176.0",
                "1.2089258196146292e24",
            ],
            &["1208925819614629174706177"],
            &[
                "-1208925819614629174706176",
                "-1208925819614629174706176.0",
                "-1.2089258196146292e24",
            ],
        ];
        let values: Vec<_> = groups
            .iter()
            .enumerate()
            .flat_map(|(group, forms)| {
                forms
                    .iter()
                    .map(move |raw| (group, *raw, raw.parse::<EndpointNumber>().unwrap()))
            })
            .collect();
        for (group, raw, value) in &values {
            for (other_group, other_raw, other) in &values {
                let equal = group == other_group;
                assert_eq!(value == other, equal, "{raw} vs {other_raw}");
                if equal {
                    assert_eq!(hash(value), hash(other), "{raw} vs {other_raw}");
                }
            }
        }
        assert_eq!(
            values
                .into_iter()
                .map(|(_, _, value)| value)
                .collect::<HashSet<_>>()
                .len(),
            groups.len()
        );
        for value in [false, true] {
            let actual = EndpointNumber::from(value);
            assert!(matches!(&actual.0, Repr::Bool(stored) if *stored == value));
            assert_eq!(actual.as_i64(), Some(i64::from(value)));
            assert_eq!(actual.as_u64(), Some(u64::from(value)));
            let wire = serde_json::to_value(&actual).unwrap();
            assert_eq!(wire, serde_json::Value::Bool(value));
            assert_eq!(
                serde_json::from_value::<EndpointNumber>(wire).unwrap(),
                actual
            );
        }
    }

    #[test]
    fn large_integral_floats_compare_to_their_exact_binary_integer() {
        for bits in [
            1.0e300f64.to_bits(),
            (-1.0e300f64).to_bits(),
            f64::MAX.to_bits(),
            f64::MIN.to_bits(),
        ] {
            let float = f64::from_bits(bits);
            let number = Number::from_f64(float).unwrap();
            let actual = EndpointNumber::from(number);
            // Separate reconstruction: outside the small range these floats
            // have nonnegative shifts, so their unsigned magnitude is exact.
            let magnitude = BigInt::from((bits & ((1u64 << 52) - 1)) | (1u64 << 52))
                << (((bits >> 52) & 0x7ff) as usize - 1075);
            let exact = if float.is_sign_negative() {
                -magnitude
            } else {
                magnitude
            };
            let integer: EndpointNumber = exact.to_string().parse().unwrap();
            assert_eq!(actual, integer);
            assert_eq!(hash(&actual), hash(&integer));
            for neighbor in [&exact - 1u8, &exact + 1u8] {
                assert_ne!(
                    actual,
                    neighbor.to_string().parse::<EndpointNumber>().unwrap()
                );
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn immutable_result_owner_accepts_equal_numeric_endpoint_fields() {
        use crate::protocol::RequestKey;
        use crate::transport::{
            network::NativeTransport, registry::HandlerRegistry, Endpoint,
        };
        use std::{sync::Arc, time::Duration};

        let owner = |port: &str, dp: &str| {
            serde_json::from_str::<Endpoint>(&format!(
                r#"{{"role":"worker","instance_id":"instance","boot_id":"boot","ip":"","port":{port},"ipc_path":"","dp_idx":{dp}}}"#
            ))
            .unwrap()
        };
        let network = NativeTransport::new(
            owner("8000", "0"),
            Arc::new(
                HandlerRegistry::new(Duration::from_secs(300)).unwrap(),
            ),
            Arc::new(|_, _| Err(crate::Error::Runtime("unused test resolver".into()))),
            Duration::from_secs(1),
        )
        .unwrap();
        for (gc, forms) in [
            ("zero", &["0", "0.0", "-0.0", "false"][..]),
            ("one", &["1", "1.0", "1e0", "true"][..]),
        ] {
            let request = RequestKey::new("session", gc).unwrap();
            network
                .bind_result_owner(&request, owner("8000", forms[0]))
                .unwrap();
            for dp in forms {
                let equal_owner = owner("8000.0", dp);
                network
                    .bind_result_owner(&request, equal_owner.clone())
                    .unwrap();
                network
                    .bind_request(&request, "graph", equal_owner)
                    .unwrap();
            }
            let endpoints: HashSet<_> = forms.iter().map(|dp| owner("8000", dp)).collect();
            assert_eq!(endpoints.len(), 1);
            assert!(network
                .bind_result_owner(&request, owner("8000", "2"))
                .is_err());
        }
        let request = RequestKey::new("session", "precise").unwrap();
        network
            .bind_result_owner(&request, owner("8000", "9007199254740993"))
            .unwrap();
        assert!(network
            .bind_result_owner(&request, owner("8000", "9007199254740993.0"))
            .is_err());
    }
}
