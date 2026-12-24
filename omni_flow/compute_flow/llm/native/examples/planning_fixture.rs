use omni_flow_llm_engine::planning::BudgetInput;
use std::io::{self, BufRead};
fn main() {
    for line in io::stdin().lock().lines() {
        let input: BudgetInput = serde_json::from_str(&line.unwrap()).unwrap();
        println!(
            "{}",
            serde_json::to_string(&input.resolve().unwrap()).unwrap()
        );
    }
}
