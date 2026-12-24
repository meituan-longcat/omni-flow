use omni_flow_llm_engine::{wire, TokenRequest};
use std::io::Write;
fn main() {
    let request = TokenRequest { sampling_state:None,input_token_domain: Default::default(),
        rid: "fixture".into(),
        input_ids: vec![1, 2, 3],
        max_new_tokens: 4,
        sampling_params: serde_json::from_value(serde_json::json!({"temperature": 0.0})).unwrap(),
        vocab_size: 100,
        context_len: 64,
        routed_dp_rank: Some(1),
        routing_key: Some("affinity".into()),
        options: None,
    };
    std::io::stdout()
        .write_all(&wire::request(&request, None).unwrap())
        .unwrap();
}
