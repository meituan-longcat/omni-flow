//! CPU-only diagnostic of the removed internal descriptor JSON round trip.
//! No MM admission, tensor access, IO, lifecycle or end-to-end benefit is measured.
use omni_flow_data_flow_v2::{memory::{Location,StorageMedium},tmp_param::{TensorSpec,TmpBinding},weight_share::Dtype};
use serde_json::{json,Value};
use std::{hint::black_box,time::Instant};

fn descriptors(count:usize)->Vec<Value> {
    let owner=serde_json::from_value(json!({"epoch":17,"id":23})).unwrap();
    let location=Location {endpoint:"unix:///run/omni-flow/mm.sock".into(),epoch:17,
        pool:"cpu".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
    (0..count).map(|index| {
        let name=format!("input-{index}#1048576");
        let binding=TmpBinding {owner,name:format!("\0{}:{name}",41),generation:index as u64+1};
        let spec=TensorSpec::contiguous(Dtype::F32,vec![2,8,64]);
        let mut view=spec.clone();view.shape=vec![1,8,64];view.offset=2048;
        json!({"owner":owner,"request":41,"name":name,"binding":binding,
            "allocation":{"location":location,"slot":index,"generation":index+1,"bytes":4096},
            "spec":spec,"view":view,"endpoint":"unix:///run/omni-flow/mm.sock","remote_address":null})
    }).collect()
}

// Both paths transfer an owned Vec to the exact same final metadata consumer.
// Consume useful descriptor fields without reintroducing JSON serialization.
fn consume(values:Vec<Value>)->u64 {
    values.iter().fold(0u64,|sum,value|sum.wrapping_add(
        value["binding"]["generation"].as_u64().unwrap()
        + value["allocation"]["bytes"].as_u64().unwrap()
        + value["view"]["offset"].as_u64().unwrap()
        + value["name"].as_str().unwrap().len() as u64))
}
fn thread_cpu_ns()->u64 {
    let mut time=libc::timespec {tv_sec:0,tv_nsec:0};
    assert_eq!(unsafe {libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID,&mut time)},0);
    time.tv_sec as u64*1_000_000_000+time.tv_nsec as u64
}
fn measure(inputs:Vec<Vec<Value>>,old:bool)->(u64,u128,u64) {
    let begin_wall=Instant::now();let begin_cpu=thread_cpu_ns();let mut checksum=0u64;
    for input in inputs {
        let output=if old {
            // Previous export_known_outputs_owned -> prepare_inputs_owned.
            let wire=serde_json::to_string(black_box(&input)).unwrap();
            serde_json::from_str::<Vec<Value>>(black_box(&wire)).unwrap()
        } else {input};
        checksum=checksum.wrapping_add(black_box(consume(black_box(output))));
    }
    (thread_cpu_ns()-begin_cpu,begin_wall.elapsed().as_nanos(),black_box(checksum))
}

#[test]
#[ignore = "manual CPU diagnostic; use release and execute serially"]
fn input_descriptor_serialization_cost() {
    let iterations=std::env::var("OMNI_DESCRIPTOR_ITERATIONS").ok()
        .map(|value|value.parse::<usize>().unwrap()).unwrap_or(128);
    assert!(iterations>0);
    for count in [1,64,256] {
        let values=descriptors(count);
        let decoded:Vec<Value>=serde_json::from_str(&serde_json::to_string(&values).unwrap()).unwrap();
        assert_eq!(decoded,values);
        let expected=consume(values.clone()).wrapping_mul(iterations as u64);
        // Small warmup; fixture construction and all input cloning stay outside
        // the measured regions. Reversing order limits systematic warmup bias.
        black_box(measure(vec![values.clone()],true));
        black_box(measure(vec![values.clone()],false));
        for round in 0..5 {
            let old_inputs=(0..iterations).map(|_|values.clone()).collect::<Vec<_>>();
            let typed_inputs=(0..iterations).map(|_|values.clone()).collect::<Vec<_>>();
            let (old,typed)=if round%2==0 {
                (measure(old_inputs,true),measure(typed_inputs,false))
            } else {
                let typed=measure(typed_inputs,false);(measure(old_inputs,true),typed)
            };
            assert_eq!(old.2,expected);assert_eq!(typed.2,expected);
            println!("descriptor_serialization_only count={count} round={round} iterations={iterations} old_cpu_ns_per_batch={:.1} typed_cpu_ns_per_batch={:.1} saved_cpu_ns_per_batch={:.1} old_wall_ns_per_batch={:.1} typed_wall_ns_per_batch={:.1}",
                old.0 as f64/iterations as f64,typed.0 as f64/iterations as f64,
                (old.0 as f64-typed.0 as f64)/iterations as f64,
                old.1 as f64/iterations as f64,typed.1 as f64/iterations as f64);
        }
    }
}
