fn assert_value_validation_matches(input: &str) {
    let expected = serde_json::from_str::<serde_json::Value>(input).map(drop);
    let actual = super::validate_value_json_str(input);
    match (expected, actual) {
        (Ok(()), Ok(())) => {}
        (Err(expected), Err(actual)) => {
            assert_eq!(actual.to_string(), expected.to_string(), "{input:?}");
            assert_eq!(format!("{actual:?}"), format!("{expected:?}"), "{input:?}");
            assert_eq!(actual.classify(), expected.classify(), "{input:?}");
            assert_eq!(
                (actual.line(), actual.column()),
                (expected.line(), expected.column()),
                "{input:?}"
            );
            assert_eq!(actual.is_eof(), expected.is_eof(), "{input:?}");
            assert_eq!(actual.is_syntax(), expected.is_syntax(), "{input:?}");
            assert_eq!(actual.is_data(), expected.is_data(), "{input:?}");
        }
        (expected, actual) => panic!(
            "Value acceptance changed for {input:?}: expected={expected:?}, actual={actual:?}"
        ),
    }
}

#[test]
fn strict_value_validation_matches_scalars_structures_and_error_positions() {
    for input in [
        "",
        " ",
        "\r\n\t",
        "null",
        "true",
        "false",
        "0",
        "-0",
        "1",
        "-1",
        "9223372036854775807",
        "9223372036854775808",
        "-9223372036854775808",
        "-9223372036854775809",
        "18446744073709551615",
        "18446744073709551616",
        "340282366920938463463374607431768211455",
        "1.0",
        "-0.0",
        "1e0",
        "1e+0",
        "1E-0",
        "1e400",
        "1e-400",
        "+1",
        "01",
        "-01",
        ".1",
        "1.",
        "1e",
        "1e+",
        "--1",
        "NaN",
        "Infinity",
        r#""""#,
        r#""text🙂""#,
        r#""\"\\\/\b\f\n\r\t""#,
        r#""\u0000\uFFFF\uD83D\uDE00""#,
        r#""\uD800""#,
        r#""\uDC00""#,
        r#""\uD800\uD800""#,
        r#""\uD800\u0041""#,
        r#""\uD800x""#,
        r#""\uD800\n""#,
        r#""\uD800\u"#,
        r#""\u12G4""#,
        r#""\u123"#,
        r#""\x""#,
        "\"\u{0001}\"",
        "\"unterminated",
        "\"\\",
        "\"\\u",
        "[]",
        "{}",
        "[null,true,false,0,\"str\",{},[]]",
        r#"{"key":"value","key":null,"":0}"#,
        r#"{"\uD800":0}"#,
        r#"{"\uDC00":0}"#,
        r#"{"\uD83D\uDE00":"ok"}"#,
        "[",
        "{",
        "[0",
        "{\"x\"",
        "{\"x\":",
        "{\"x\":0",
        "[,]",
        "[0,]",
        "[0 1]",
        "{0:1}",
        "{,\"x\":0}",
        "{\"x\":0,}",
        "{\"x\" 0}",
        "{\"x\":}",
        "{\"x\":0 \"y\":1}",
        "null null",
        "null,",
        "null\0",
        "0/*comment*/",
        "\u{FEFF}null",
        "\u{00A0}null",
        "null\u{00A0}",
        "\n{\n \"x\": [1,\n2,]\n}\n",
    ] {
        assert_value_validation_matches(input);
    }
    for depth in 124..=132 {
        assert_value_validation_matches(&format!("{}0{}", "[".repeat(depth), "]".repeat(depth)));
        assert_value_validation_matches(&format!(
            "{}0{}",
            "{\"x\":".repeat(depth),
            "}".repeat(depth)
        ));
        assert_value_validation_matches(&format!(
            "{}\"\\uD800\"{}",
            "[".repeat(depth),
            "]".repeat(depth)
        ));
    }
    assert_value_validation_matches(&"9".repeat(512));
    assert_value_validation_matches(&format!("[{}0]", "0,".repeat(8192)));
}

#[test]
fn strict_value_validation_preserves_private_map_and_internal_number_semantics() {
    // The oracle decides acceptance under the selected dependency features.
    // A valid JSON object can fail Value parsing with arbitrary_precision/raw_value.
    for input in [
        r#"{"$serde_json::private::Number":"1"}"#,
        r#"{"\u0024serde_json::private::Number":"1"}"#,
        r#"{"$serde_json::private::Number":"01"}"#,
        r#"{"$serde_json::private::Number":"1e0"}"#,
        r#"{"$serde_json::private::Number":""}"#,
        r#"{"$serde_json::private::Number":"not-number"}"#,
        r#"{"$serde_json::private::Number":1}"#,
        r#"{"$serde_json::private::Number":null}"#,
        r#"{"$serde_json::private::Number":[]}"#,
        r#"{"$serde_json::private::Number":{}}"#,
        r#"{"x":0,"$serde_json::private::Number":1}"#,
        r#"{"$serde_json::private::Number":"1","extra":0}"#,
        r#"{"$serde_json::private::Number":"1","$serde_json::private::Number":"2"}"#,
        r#"[{"$serde_json::private::Number":"1"}]"#,
        r#"{"x":"$serde_json::private::Number"}"#,
        r#"{"$serde_json::private::Number":1,"later":"\uD800"}"#,
        r#"{"$serde_json::private::Number":"invalid","later":}"#,
        r#"{"$serde_json::private::Number":"1"} trailing"#,
        r#"{"$serde_json::private::RawValue":"null"}"#,
        r#"{"$serde_json::private::RawValue":"{}"}"#,
        r#"{"$serde_json::private::RawValue":"[]"}"#,
        r#"{"$serde_json::private::RawValue":"\"\\uD800\""}"#,
        r#"{"$serde_json::private::RawValue":"null junk"}"#,
        r#"{"$serde_json::private::RawValue":""}"#,
        r#"{"$serde_json::private::RawValue":1}"#,
        r#"{"\u0024serde_json::private::RawValue":"null"}"#,
        r#"{"x":0,"$serde_json::private::RawValue":1}"#,
        r#"{"$serde_json::private::RawValue":"null","extra":0}"#,
        r#"{"$serde_json::private::RawValue":"[","later":}"#,
        r#"{"outer":[{"$serde_json::private::RawValue":"\"\\uD800\""}]}"#,
    ] {
        assert_value_validation_matches(input);
    }
    // Large/decimal numbers enter NumberDeserializer on arbitrary_precision.
    for number in ["18446744073709551616", "1.0", "1e400", "-1e-400"] {
        assert_value_validation_matches(number);
        assert_value_validation_matches(&format!("[{number}]"));
        assert_value_validation_matches(&format!("{{\"x\":{number}}}"));
    }
    for depth in [127, 128, 129] {
        let inner = format!("{}0{}", "[".repeat(depth), "]".repeat(depth));
        let raw_object = format!(
            "{{\"$serde_json::private::RawValue\":{}}}",
            serde_json::to_string(&inner).unwrap(),
        );
        assert_value_validation_matches(&raw_object);
    }
}

#[test]
fn strict_value_validation_matches_bounded_truncation_and_punctuation_mutations() {
    // Small deterministic differential coverage; production 27-component
    // captured inputs belong in root's independent local performance harness.
    let input = r#"{"receipt":{"branches":[{"rank":0,"slots":[0,1,2,3],"pool":"keys"},{"rank":1,"slots":[],"pool":"values"}]},"request":9}"#;
    assert!(input.is_ascii());
    for end in 0..=input.len() {
        assert_value_validation_matches(&input[..end]);
    }
    for offset in 0..input.len() {
        for replacement in [
            "{", "}", "[", "]", ":", ",", "\"", "\\", "0", " ", "\n", "\0",
        ] {
            let mutated = [&input[..offset], replacement, &input[offset + 1..]].concat();
            assert_value_validation_matches(&mutated);
        }
    }
}

// The typed representative corpus and ignored local A/B share the production
// implementation and allocator. No daemon, resource mutation or model runs.
include!("json_validation_local_ab.rs");
