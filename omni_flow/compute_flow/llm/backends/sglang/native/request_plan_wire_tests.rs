use super::*;

fn original(value: &Value, context: &str) -> Result<String> {
    let wire = value
        .as_str()
        .filter(|wire| !wire.is_empty())
        .ok_or_else(|| invalid(format!("{context} must be a nonempty SDK export")))?;
    let _: Value = serde_json::from_str(wire)?;
    Ok(wire.to_owned())
}

#[test]
fn original_wire_preserves_bytes_guards_and_value_error_semantics() {
    for value in [
        Value::Null,
        serde_json::json!(0),
        serde_json::json!({}),
        serde_json::json!([]),
        serde_json::json!(""),
        serde_json::json!(" "),
        serde_json::json!(" \n {\"x\":[1,2],\"x\":3} \t"),
        serde_json::json!("null"),
        serde_json::json!(r#""valid scalar""#),
        serde_json::json!(r#"{"$serde_json::private::Number":"1"}"#),
        serde_json::json!(r#"{"$serde_json::private::Number":1,"later":}"#),
        serde_json::json!(r#"{"x":"\uD800"}"#),
        serde_json::json!("[] trailing"),
    ] {
        match (
            original(&value, "producer authority"),
            original_wire(&value, "producer authority"),
        ) {
            (Ok(expected), Ok(actual)) => {
                assert_eq!(actual, expected);
                assert_eq!(actual, value.as_str().unwrap());
            }
            (Err(expected), Err(actual)) => {
                assert_eq!(format!("{actual:?}"), format!("{expected:?}"))
            }
            _ => panic!("original SDK wire acceptance changed: {value:?}"),
        }
    }
}
