use super::*;
use crate::weight_share::Dtype;

// Exact former projection: retain an oracle for the serde round trip that the
// owned-payload implementation removes, including its encoding/error behavior.
fn original(fields: Map<String, Value>, types: &[(&str, Dtype)]) -> Result<DenseFields> {
    let mut controls = Map::new();
    let mut tensors = std::collections::BTreeMap::new();
    for (name, mut field) in typed_fields(fields, types)? {
        if field[0]["value"]["is_tensor"] == true {
            let mut wrapper = field.as_array_mut().unwrap().remove(0);
            let metadata = wrapper.as_object_mut().unwrap().remove("value").unwrap();
            let allocation = serde_json::from_value(metadata)?;
            let (spec, bytes) = super::super::input::encode_inline(&allocation)?;
            tensors.insert(name, super::super::output::DenseTensor { spec, bytes });
        } else {
            controls.insert(name, field);
        }
    }
    Ok(DenseFields { fields: controls, tensors })
}

fn compare(input: Value, types: &[(&str, Dtype)]) {
    let Value::Object(fields) = input else { panic!("object fixture") };
    match (original(fields.clone(), types), dense_fields(fields, types)) {
        (Ok(old), Ok(new)) => {
            assert_eq!(old.fields, new.fields);
            assert_eq!(old.tensors.len(), new.tensors.len());
            for (name, old) in old.tensors {
                let new = &new.tensors[&name];
                assert_eq!(serde_json::to_value(old.spec).unwrap(), serde_json::to_value(&new.spec).unwrap());
                assert_eq!(old.bytes, new.bytes, "tensor {name}");
            }
        }
        (Err(old), Err(new)) => assert_eq!(old.to_string(), new.to_string()),
        _ => panic!("dense projection changed success/error semantics"),
    }
}

#[test]
fn dense_owned_payload_keeps_exact_bytes_controls_and_validation() {
    for value in [json!([]), json!([true, false]), json!([true, 7]),
        json!([i64::MIN, i64::MAX]), json!([0, u64::MAX]), json!([-1, u64::MAX]),
        serde_json::from_str("[-0.0,1.2345678901234567,1e-40,3.4028234663852886e38]").unwrap(),
        json!([[1, 2], [3, 4]]), json!([[1], [2, 3]]), json!([{"source":"fake"}]),
        json!({TAG:"omni.tensor-meta/v1","value":{"source":{"name":"fake"}}})] {
        let mut fields = Map::new();
        fields.insert("data".into(), value);
        fields.insert("text".into(), json!("你🙂"));
        fields.insert("step".into(), json!(17));
        fields.insert("finish".into(), json!(false));
        compare(Value::Object(fields), &[]);
    }
    for dtype in [Dtype::I32, Dtype::I64, Dtype::F32, Dtype::F64, Dtype::Bool] {
        for value in [json!([]), json!([[1, 2], [3, 4]]), json!([[1], [2, 3]]),
            json!([true, false]), json!([2147483648u64]), json!([u64::MAX]),
            json!([0.5, -0.0]), json!(17), json!([null])] {
            compare(json!({"data":value}), &[("data", dtype)]);
        }
    }
}

#[test]
#[ignore = "64K dense output CPU A/B; no MM IO or whole TTFT claim"]
fn dense_owned_payload_local_cost() {
    use std::{hint::black_box, sync::Arc, time::Instant};
    fn cpu_ns() -> u64 {
        let mut time = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        assert_eq!(unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut time) }, 0);
        time.tv_sec as u64 * 1_000_000_000 + time.tv_nsec as u64
    }
    let concurrency = std::env::var("DENSE_OUTPUT_BENCH_CONCURRENCY")
        .map(|v| v.parse::<usize>().unwrap()).unwrap_or(1);
    assert!([1, 128].contains(&concurrency));
    omni_native_runtime::task::block_on(omni_native_runtime::task::submit_cpu(|| ()).unwrap()).unwrap();
    for repeated in [false, true] {
        let fixture: Map<String, Value> = [("data".into(), Value::Array((0..65536u64)
            .map(|i| Value::from(if repeated { 12345 } else { (i * 1103515245 + 12345) % 131072 })).collect()))].into_iter().collect();
        let fixture = Arc::new(fixture);
        for pair in 0..6 { for direct in if pair % 2 == 0 { [false, true] } else { [true, false] } {
            // Build all owned request values before timing or queue submission.
            let inputs = (0..concurrency).map(|_| (*fixture).clone()).collect::<Vec<_>>();
            let start = Instant::now();
            let jobs = inputs.into_iter().map(|fields| omni_native_runtime::task::submit_cpu(move || {
                let start = Instant::now(); let cpu = cpu_ns();
                let output = if direct { dense_fields(fields, &[]) } else { original(fields, &[]) }.unwrap();
                drop(black_box(output));
                (cpu_ns() - cpu, start.elapsed().as_nanos() as u64)
            }).unwrap()).collect::<Vec<_>>();
            let rows = jobs.into_iter().map(|job| omni_native_runtime::task::block_on(job).unwrap()).collect::<Vec<_>>();
            eprintln!("dense_output_ab rows=65536 repeated={repeated} c={concurrency} pair={pair} direct={direct} calls={concurrency} cpu_ns={} worker_wall_ns={} total_wall_ns={}",
                rows.iter().map(|v| v.0).sum::<u64>(), rows.iter().map(|v| v.1).sum::<u64>(), start.elapsed().as_nanos());
        }}
    }
}
