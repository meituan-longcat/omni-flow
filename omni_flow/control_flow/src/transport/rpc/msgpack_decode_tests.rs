use super::*;
fn reference(bytes: &[u8]) -> Result<Value> {
    let mut reader = bytes;
    let value = rmpv::decode::read_value(&mut reader).map_err(io_error)?;
    if !reader.is_empty() {
        return Err(io_error("trailing MessagePack bytes"));
    }
    from_msgpack(value)
}
fn candidate(bytes: &[u8]) -> Result<Value> {
    Encoding::MessagePack.decode(bytes)
}
fn equivalent(bytes: &[u8]) {
    let expected = reference(bytes).map_err(|e| e.to_string());
    let actual = candidate(bytes).map_err(|e| e.to_string());
    assert_eq!(actual, expected, "wire={bytes:?}");
    if let (Ok(actual), Ok(expected)) = (actual, expected) {
        assert_eq!(
            actual.to_string(),
            expected.to_string(),
            "JSON number/order representation"
        );
        assert_eq!(
            Encoding::MessagePack.encode(&actual).unwrap(),
            Encoding::MessagePack.encode(&expected).unwrap()
        );
    }
}
fn frames() -> Vec<Value> {
    let fixtures: Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/protocol.json")).unwrap();
    fixtures["events"].as_array().unwrap().iter().map(|event|json!({"__path__":"/_control_flow_data_","data":{
        "transport_version":"v1","protocol_version":"token-path/v1","family":"data","capabilities":[],
        "graph_id":"graph","target_node":"output","sender_boot_id":"sender","target_boot_id":"target","origin":null,"body":event,
    },"__timeout_ms__":30000,"__observer_timeout_ms__":30000})).collect()
}
#[test]
fn decoder_matches_all_short_wires_and_deterministic_malformed_inputs() {
    equivalent(&[]);
    for a in 0..=255u8 {
        equivalent(&[a]);
        for b in 0..=255u8 {
            equivalent(&[a, b]);
        }
    }
    let mut random = 0x8bed_42a5_c72e_9301u64;
    for index in 0..20000usize {
        let mut bytes = vec![0; index % 96];
        for byte in &mut bytes {
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            *byte = random as u8;
        }
        equivalent(&bytes);
    }
}
#[test]
fn decoder_keeps_container_depth_duplicates_utf8_and_truncation_contracts() {
    // This differential test includes the recursive rmpv/JSON oracle at the
    // wire depth limit. Its unoptimized frames exceed libtest's default stack;
    // reserve space only for this test, keeping all depths and assertions.
    std::thread::Builder::new()
        .name("msgpack-depth-oracle".into())
        .stack_size(16 * 1024 * 1024)
        .spawn(check_container_depth_duplicates_utf8_and_truncation_contracts)
        .unwrap()
        .join()
        .unwrap();
}
fn check_container_depth_duplicates_utf8_and_truncation_contracts() {
    let mut values = frames();
    for len in [0, 1, 15, 16, 31, 32, 255, 256, 65535, 65536] {
        values.push(json!("雪".repeat(len)));
        values.push(json!(vec![Value::Null; len]));
    }
    for len in [0, 1, 15, 16, 127, 128, 255, 256, 65535, 65536] {
        values.push(Value::Object(
            (0..len)
                .map(|i| (format!("key-{i}"), json!([i, "é雪"])))
                .collect(),
        ));
    }
    values.extend([
        json!(-0.0),
        json!(f64::from_bits(1)),
        json!(f64::MAX),
        json!(i64::MIN),
        json!(u64::MAX),
    ]);
    for value in values {
        let bytes = Encoding::MessagePack.encode(&value).unwrap();
        equivalent(&bytes);
        for length in [0, 1, bytes.len() / 2, bytes.len().saturating_sub(1)] {
            equivalent(&bytes[..length.min(bytes.len())]);
        }
    }
    for depth in [0, 1, 64, 510, 511, 512, 513, 1024] {
        for leaf in [vec![0xc0], vec![0xa1, b'a'], vec![0x90], vec![0x80]] {
            let mut bytes = vec![0x91; depth];
            bytes.extend(leaf);
            equivalent(&bytes);
        }
    }
    for bytes in [
        vec![0x83, 0xa1, b'a', 1, 0xa1, b'b', 2, 0xa1, b'a', 3],
        vec![0xca, 0x80, 0, 0, 0],
        vec![0xcb, 0x80, 0, 0, 0, 0, 0, 0, 0],
        vec![0xdd, 255, 255, 255, 255],
        vec![0xdf, 255, 255, 255, 255],
        vec![0xdb, 255, 255, 255, 255],
    ] {
        equivalent(&bytes);
    }
}
#[test]
#[ignore = "manual local decoder timing; not a machine-specific performance gate"]
fn msgpack_decode_cost() {
    use std::hint::black_box;
    for width in [0, 32, 256] {
        let mut values = frames();
        for frame in &mut values {
            let fields = frame["data"].as_object_mut().unwrap();
            for i in 0..width {
                fields.insert(
                    format!("payload-{i}"),
                    json!({"text":"unicode 雪".repeat(8),"nested":[1,2,true,null,3.5]}),
                );
            }
        }
        let frames: Vec<_> = values
            .iter()
            .map(|v| Encoding::MessagePack.encode(v).unwrap())
            .collect();
        for frame in &frames {
            equivalent(frame);
        }
        for round in 0..4 {
            for mode in if round % 2 == 0 { [0, 1] } else { [1, 0] } {
                let started = Instant::now();
                let count = 3000;
                for i in 0..count {
                    let bytes = black_box(&frames[i % frames.len()]);
                    black_box(
                        if mode == 0 {
                            reference(bytes)
                        } else {
                            candidate(bytes)
                        }
                        .unwrap(),
                    );
                }
                println!(
                    "width={width} round={round} mode={mode} ns_per_frame={:.2}",
                    started.elapsed().as_nanos() as f64 / count as f64
                );
            }
        }
    }
    let mut invalid = Encoding::MessagePack
        .encode(&json!((0..256)
            .map(|i| (format!("k{i}"), json!("payload".repeat(8))))
            .collect::<serde_json::Map<_, _>>()))
        .unwrap();
    invalid.pop();
    for mode in [0, 1] {
        let started = Instant::now();
        let count = 1000;
        for _ in 0..count {
            black_box(if mode == 0 {
                reference(black_box(&invalid))
            } else {
                candidate(black_box(&invalid))
            })
            .unwrap_err();
        }
        println!(
            "invalid_truncated mode={mode} ns_per_frame={:.2}",
            started.elapsed().as_nanos() as f64 / count as f64
        );
    }
}

fn invalid_frames() -> Vec<(&'static str, Vec<u8>)> {
    let valid = Encoding::MessagePack
        .encode(&Value::Object(
            (0..256)
                .map(|i| (format!("k{i}"), json!("payload".repeat(8))))
                .collect(),
        ))
        .unwrap();
    assert_eq!(&valid[..3], &[0xde, 1, 0]);
    let mut cases = vec![("truncated", valid[..valid.len() - 1].to_vec())];
    let mut trailing = valid.clone();
    trailing.push(0xc0);
    cases.push(("trailing", trailing));
    let mut prefix = valid;
    prefix[2] = 1; // one additional map member
    let mut nonstring = prefix.clone();
    nonstring.extend([1, 0xc0]);
    cases.push(("nonstring_last_key", nonstring));
    for (name, tail) in [
        ("utf8_last_value", vec![0xa1, 0xff]),
        ("binary_last_value", vec![0xc4, 0]),
        ("ext_last_value", vec![0xd4, 0, 0]),
        (
            "nan_last_value",
            [vec![0xcb], f64::NAN.to_be_bytes().to_vec()].concat(),
        ),
    ] {
        let mut frame = prefix.clone();
        frame.extend([0xa4, b't', b'a', b'i', b'l']);
        frame.extend(tail);
        cases.push((name, frame));
    }
    cases
}
#[test]
fn decoder_keeps_error_precedence_after_a_large_valid_prefix() {
    for (_, frame) in invalid_frames() {
        equivalent(&frame);
        equivalent(&frame[..frame.len() - 1]);
        let mut trailing = frame;
        trailing.push(0xc0);
        equivalent(&trailing);
    }
}
#[test]
#[ignore = "manual malformed-frame cost; not a machine-specific performance gate"]
fn msgpack_decode_error_cost() {
    use std::hint::black_box;
    for (name, frame) in invalid_frames() {
        equivalent(&frame);
        for round in 0..4 {
            for mode in if round % 2 == 0 { [0, 1] } else { [1, 0] } {
                let count = 400;
                let started = Instant::now();
                for _ in 0..count {
                    black_box(if mode == 0 {
                        reference(black_box(&frame))
                    } else {
                        candidate(black_box(&frame))
                    })
                    .unwrap_err();
                }
                println!(
                    "error={name} round={round} mode={mode} ns_per_frame={:.2}",
                    started.elapsed().as_nanos() as f64 / count as f64
                );
            }
        }
    }
}
