//! Move already serialized local values into their existing wire positions.
use serde_json::Value;
pub(super) fn finish(mut envelope:Value,kv:Option<Value>,context:Option<Value>)->Value {
    let fields=envelope.as_object_mut().expect("internal preparation receipt object");
    for (name,value) in [("kv",kv),("publication_context",context)] {
        *fields.get_mut(name).expect("internal preparation receipt field")=value.unwrap_or(Value::Null);
    }
    envelope
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::{hint::black_box,time::Instant};
    // Same envelope in both arms; only ownership of existing local Values differs.
    fn envelope(kv:Option<&Value>,context:Option<&Value>)->Value {
        json!({"checkpoint_read":null,"publication_context":context,"kind":"resource_prepared",
            "prefix_len":64,"content_page_ids":[0,18446744073709551615u64],"kv":kv,
            "resource_demands":null})
    }
    fn legacy(kv:Option<Value>,context:Option<Value>)->Value {
        envelope(kv.as_ref(),context.as_ref())
    }
    fn moved(kv:Option<Value>,context:Option<Value>)->Value {
        finish(envelope(None,None),kv,context)
    }
    fn prepared(slots:usize)->Value {json!({"state":"prepared","read_pages":0,"pages":slots,"page_bytes":32,
        "assignment":{"read_slots":[],"cow_slot":null,"private_slots":(0..slots).map(|v|v as u32).collect::<Vec<_>>()},"cancel_requested":false})}
    #[test]
    fn owned_receipt_values_keep_exact_serde_bytes_and_field_positions() {
        let shapes=[None,Some(Value::Null),Some(json!({"z":"\u{0000}雪\\\"","a":[null,true,18446744073709551615u64,{"n":-7}]})),Some(prepared(1028))];
        for kv in &shapes {for context in &shapes {
            let old=legacy(kv.clone(),context.clone());let new=moved(kv.clone(),context.clone());
            assert_eq!(serde_json::to_vec(&new).unwrap(),serde_json::to_vec(&old).unwrap());
        }}
    }
    #[test]
    #[ignore="exclusive local CPU window: owned Value envelope assembly only, not MM IO"]
    fn preparation_receipt_owned_values_local_matrix() {
        fn cpu()->u128 {unsafe {let mut t=std::mem::zeroed::<libc::timespec>();assert_eq!(libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID,&mut t),0);t.tv_sec as u128*1_000_000_000+t.tv_nsec as u128}}
        for slots in [0usize,4,68,1028] {for context in [false,true] {for round in 0..=6 {
            let kv=Some(prepared(slots));
            let c=context.then(||json!({"reference":{"request":7,"context":9},"declaration":{"lanes":[{"lane":0,"domains":[{"resource":"kv","component":"k","rank":0}]}]},"worker_lanes":[]}));
            let expected=serde_json::to_vec(&legacy(kv.clone(),c.clone())).unwrap();
            for moving in if round%2==0 {[false,true]}else{[true,false]} {
                // Fresh owned inputs are built before timing in both arms.
                let inputs=(0..256).map(|_|(kv.clone(),c.clone())).collect::<Vec<_>>();
                let begin=Instant::now();let started=cpu();
                let outputs=inputs.into_iter().map(|(kv,c)|if moving {moved(black_box(kv),black_box(c))}else{legacy(black_box(kv),black_box(c))}).collect::<Vec<_>>();
                let cpu_ns=cpu()-started;let wall_ns=begin.elapsed().as_nanos();
                for output in &outputs {assert_eq!(serde_json::to_vec(output).unwrap(),expected);}
                black_box(outputs);
                println!("preparation_receipt_values slots={slots} context={context} round={round} moving={moving} warmup={} calls=256 output_bytes={} wall_ns={wall_ns} cpu_ns={cpu_ns}",round==0,expected.len());
            }
        }}}
    }
}
