//! Additional protocol edges beyond the core RPC codec regression suite.
use super::{io_error, to_msgpack, Encoding};
use crate::Result;
use serde_json::{json, Value};

fn original_encode(value: &Value) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, &to_msgpack(value)?).map_err(io_error)?;
    Ok(bytes)
}

fn assert_wire(value: &Value) {
    let actual = Encoding::MessagePack.encode(value).unwrap();
    assert_eq!(actual, original_encode(value).unwrap());
    let decoded = Encoding::MessagePack.decode(&actual).unwrap();
    assert_eq!(original_encode(&decoded).unwrap(), actual);
}

#[test]
fn msgpack_large_map_order_nested_and_subnormal_edges() {
    for len in [65535, 65536] {
        let object = (0..len).map(|i| (format!("key-{i}"), Value::Null)).collect();
        assert_wire(&Value::Object(object));
    }
    let value: Value = serde_json::from_str(r#"{"z":1,"a":[{},[],null,{"é":"中"}],"m":false}"#).unwrap();
    assert_wire(&value);
    assert_eq!(&Encoding::MessagePack.encode(&value).unwrap()[..4], &[0x83, 0xa1, b'z', 1]);
    let mut nested = json!({"leaf": "value"});
    for _ in 0..64 {
        nested = Value::Array(vec![nested]);
    }
    assert_wire(&nested);
    for number in [f64::from_bits(1), f64::MIN] {
        let value = Value::from(number);
        assert_wire(&value);
        assert_eq!(Encoding::MessagePack.encode(&value).unwrap()[0], 0xcb);
    }
}

#[test]
fn msgpack_arbitrary_precision_float_and_nested_error_policy() {
    for literal in ["1.0", "1e20", "-0.0", "1e-300", "9007199254740993.0"] {
        let value: Value = serde_json::from_str(literal).unwrap();
        assert_wire(&value);
    }
    // serde_json with arbitrary_precision accepts all these Number strings;
    // the wire encoder must retain the original error, including when nested.
    for literal in ["18446744073709551616", "-9223372036854775809", "1e9999"] {
        let invalid: Value = serde_json::from_str(literal).unwrap();
        for value in [invalid.clone(), json!([0, invalid.clone()]),
                      json!({"before":"ok", "invalid": invalid})] {
            let expected = original_encode(&value).unwrap_err().to_string();
            assert_eq!(Encoding::MessagePack.encode(&value).unwrap_err().to_string(), expected);
        }
    }
}

#[test]
fn msgpack_decoder_truncation_and_nested_rejection_details() {
    for (bytes, message) in [
        (vec![0xa1, 0xff], "non-UTF8 string"),
        (vec![0x81, 1, 0xc0], "non-string map key"),
        (vec![0x81, 0xa1, 0xff, 0xc0], "non-string map key"),
        (vec![0xc0, 0xc0], "trailing MessagePack bytes"),
        (vec![0xca, 0x7f, 0xc0, 0, 0], "non-finite float"),
        (vec![0x91, 0xc4, 1, 0], "binary/extension"),
        (vec![0x91, 0xd4, 1, 0], "binary/extension"),
    ] {
        let error = Encoding::MessagePack.decode(&bytes).unwrap_err().to_string();
        assert!(error.contains(message), "{bytes:?}: {error}");
    }
    for bytes in [&[][..], &[0xd9, 3, b'a'][..], &[0x91][..], &[0x81, 0xa1, b'a'][..]] {
        assert!(Encoding::MessagePack.decode(bytes).is_err());
    }
}
