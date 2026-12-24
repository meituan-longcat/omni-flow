use omni_flow_llm_engine::sampling;
use serde::Deserialize;
use serde_json::{Map, Value};
use std::io::{self, BufRead};
#[derive(Deserialize)]
struct Input {
    metadata: Map<String, Value>,
    sampling: Map<String, Value>,
    budget: i64,
    declared: bool,
    inherit: bool,
}
fn main() {
    for line in io::stdin().lock().lines() {
        let mut input: Input = serde_json::from_str(&line.unwrap()).unwrap();
        if input.inherit {
            sampling::inherit(&input.metadata, &mut input.sampling).unwrap();
        }
        let generation = sampling::publication_generation(
            &input.metadata,
            &input.sampling,
            input.budget,
            input.declared,
        )
        .unwrap();
        println!(
            "{}",
            serde_json::json!({"sampling":input.sampling,"generation":generation})
        );
    }
}
