use omni_flow_llm_engine::accounting::{Boundaries, GenerationAccounting};
use serde::Deserialize;
use std::io::{self, BufRead};
#[derive(Deserialize)]
struct Case {
    plan: Boundaries,
    completions: Vec<usize>,
}
fn main() {
    for line in io::stdin().lock().lines() {
        let case: Case = serde_json::from_str(&line.unwrap()).unwrap();
        let mut state = GenerationAccounting::new(case.plan).unwrap();
        let values = case
            .completions
            .into_iter()
            .map(|n| state.observe(n, Some(n)).unwrap())
            .collect::<Vec<_>>();
        println!("{}", serde_json::to_string(&values).unwrap());
    }
}
