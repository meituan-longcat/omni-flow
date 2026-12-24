use omni_flow_llm_engine::planning::HeldCapacity;
use std::io::{self, BufRead};
fn main() {
    for line in io::stdin().lock().lines() {
        let input: HeldCapacity = serde_json::from_str(&line.unwrap()).unwrap();
        println!("{}", input.additional_tokens().unwrap());
    }
}
