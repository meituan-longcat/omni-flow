//! The frontend policy crosses the real SGLang adapter without a second grammar channel.
use omni_flow_compute_entry::chat_request;
use omni_flow_llm_engine::{wire, TokenRequest};
use serde_json::json;
#[test]
fn grammar_and_sampling_reach_scheduler_wire_through_one_policy() {
    for (name, index, input) in [
        ("json_schema", 14, json!({"type":"object"})),
        ("regex", 15, json!("[a-z]+")),
        ("ebnf", 16, json!("root ::= \"ok\"")),
        (
            "structural_tag",
            17,
            json!({"type":"structural_tag","format":{}}),
        ),
    ] {
        let mut body = json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":8,"temperature":0.5,"seed":123});
        body["sampling_params"] = json!({name:input});
        let normalized = chat_request::normalize(body.as_object().unwrap()).unwrap();
        let policy = normalized["sampling_params"].as_object().unwrap().clone();
        let request = TokenRequest { sampling_state:None,input_token_domain: Default::default(),
            rid: "request".into(),
            input_ids: vec![1, 2],
            max_new_tokens: 8,
            sampling_params: policy.clone(),
            vocab_size: 100,
            context_len: 128,
            routed_dp_rank: None,
            routing_key: None,
            options: None,
        };
        let bytes = wire::request(&request, None).unwrap();
        let value = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
        let fields = value.as_array().unwrap();
        // TokenizedGenerateReqInput.sampling_params is column 8 in the pinned SGLang ABI.
        let sampling = fields[8].as_array().unwrap();
        assert_eq!(sampling[index].as_str(), policy[name].as_str());
        assert_eq!(sampling[4].as_f64(), Some(0.5));
        assert_eq!(sampling[24].as_i64(), Some(123));
        assert_eq!(sampling[0].as_u64(), Some(8));
    }
}

#[test]
fn literal_stop_policy_is_owned_before_tokenizer_free_scheduler_and_shared_with_entry() {
    use std::sync::Arc;
    use omni_flow_compute_entry::detokenize::{CodecConfigs,Codecs};
    use omni_flow_llm_engine::{sampling,text_stop};
    let vocab:tokenizers::models::bpe::Vocab=[("x".into(),0),("E".into(),1),("ND".into(),2)].into_iter().collect();
    let mut tokenizer=tokenizers::Tokenizer::new(tokenizers::models::bpe::BPE::builder().vocab_and_merges(vocab,vec![]).build().unwrap());
    tokenizer.with_decoder(Some(tokenizers::decoders::byte_fallback::ByteFallback::default()));
    let normalized=chat_request::normalize(json!({"messages":[{"role":"user","content":"hello"}],"stop":["END"],"max_tokens":8}).as_object().unwrap()).unwrap();
    let declared=normalized["sampling_params"].as_object().unwrap().clone();
    sampling::validate_token_stops(&declared).unwrap();
    let mut projection=declared.clone();
    let mut stop=omni_native_runtime::task::block_on(text_stop::prepare(
        Some(Arc::new(text_stop::Asset::from_json(tokenizer.to_string(false).unwrap(),vec![]))),&mut projection,vec![])).unwrap().unwrap();
    assert_eq!(declared["stop"],json!(["END"]));
    let request=TokenRequest {sampling_state:None,input_token_domain:Default::default(),rid:"request".into(),input_ids:vec![0],max_new_tokens:8,
        sampling_params:projection,vocab_size:3,context_len:32,routed_dp_rank:None,routing_key:None,options:None};
    let bytes=wire::request(&request,None).unwrap();
    let value=rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
    assert!(value.as_array().unwrap()[8].as_array().unwrap()[1].is_nil());
    let configs:CodecConfigs=serde_json::from_value(json!({"tokenizer_json":tokenizer.to_string(false).unwrap()})).unwrap();
    let mut output=Codecs::new(configs.into_vec()).unwrap().stream(false);output.configure(&declared,false).unwrap();
    let mut visible=String::new();
    for ids in [vec![0,1],vec![2]] {
        stop.append(&ids,false).unwrap();
        let mut fields=json!({"output_tokens":ids}).as_object().unwrap().clone();
        output.consume(&mut fields,false).unwrap();visible.push_str(fields["output_text"].as_str().unwrap());
    }
    assert!(stop.matched());assert_eq!(visible,"x");assert_eq!(stop.text,visible);
}

#[test]
fn literal_and_token_stops_share_text_policy_for_special_tokens_and_eos() {
    use std::sync::Arc;
    use omni_flow_compute_entry::detokenize::{CodecConfigs,Codecs};
    use omni_flow_llm_engine::text_stop;
    omni_native_runtime::task::block_on(async {
        for special in [false,true] {
            let vocab:tokenizers::models::bpe::Vocab=[("E".into(),0),("N".into(),1),("D".into(),2),("x".into(),3)].into_iter().collect();
            let mut tokenizer=tokenizers::Tokenizer::new(tokenizers::models::bpe::BPE::builder().vocab_and_merges(vocab,vec![]).build().unwrap());
            tokenizer.with_decoder(Some(tokenizers::decoders::byte_fallback::ByteFallback::default()));
            if special {tokenizer.add_special_tokens([tokenizers::AddedToken::from("D",true)]);}
            let exported=tokenizer.to_string(false).unwrap();
            for eos in [false,true] {
            let eos_ids=if eos {vec![2]}else{vec![]};
            let asset=Arc::new(text_stop::Asset::from_json(exported.clone(),eos_ids.clone()));
            for skip in [false,true] {for ignore_eos in [false,true] {for token_stop in [false,true] {for no_trim in [false,true] {
                let mut declared=json!({"stop":"END","skip_special_tokens":skip,"ignore_eos":ignore_eos,"no_stop_trim":no_trim}).as_object().unwrap().clone();
                if token_stop {declared.insert("stop_token_ids".into(),json!([2]));}
                let mut projection=declared.clone();
                let mut native=text_stop::prepare(Some(asset.clone()),&mut projection,vec![]).await.unwrap().unwrap();
                let configs:CodecConfigs=serde_json::from_value(json!({"tokenizer_json":exported,"eos_token_ids":eos_ids})).unwrap();
                let mut entry=Codecs::new(configs.into_vec()).unwrap().stream(false);entry.configure(&declared,false).unwrap();
                let mut visible=String::new();
                for id in [3,0,1,2] {
                    native.append(&[id],false).unwrap();
                    let mut fields=json!({"output_tokens":[id]}).as_object().unwrap().clone();
                    entry.consume(&mut fields,false).unwrap();
                    assert_eq!(fields["output_tokens"],json!([id]),"trimming cannot alter actual accepted token rows");
                    visible.push_str(fields["output_text"].as_str().unwrap());
                }
                native.append(&[],true).unwrap();
                let mut terminal=serde_json::Map::new();entry.consume(&mut terminal,true).unwrap();
                visible.push_str(terminal.get("output_text").and_then(serde_json::Value::as_str).unwrap_or(""));
                let excluded=!no_trim && !ignore_eos && (token_stop || eos);
                let expected=if excluded || (skip && special) {"xEN"} else if no_trim {"xEND"} else {"x"};
                assert_eq!(native.text,expected,"special={special} skip={skip} ignore_eos={ignore_eos} token_stop={token_stop} no_trim={no_trim}");
                assert_eq!(visible,native.text);
            }}}}
            }
        }
    });
}

#[test]
fn production_default_special_token_mask_matches_the_native_stop_owner() {
    use std::sync::Arc;
    use omni_flow_compute_entry::detokenize::{CodecConfigs,Codecs};
    use omni_flow_llm_engine::text_stop;
    let vocab:tokenizers::models::bpe::Vocab=[("E".into(),0),("N".into(),1),("D".into(),2)].into_iter().collect();
    let mut tokenizer=tokenizers::Tokenizer::new(tokenizers::models::bpe::BPE::builder().vocab_and_merges(vocab,vec![]).build().unwrap());
    tokenizer.with_decoder(Some(tokenizers::decoders::byte_fallback::ByteFallback::default()));
    tokenizer.add_special_tokens([tokenizers::AddedToken::from("D",true)]);
    let exported=tokenizer.to_string(false).unwrap();
    let declared=json!({"stop":"END","ignore_eos":true}).as_object().unwrap().clone();
    let mut projection=declared.clone();
    let mut native=omni_native_runtime::task::block_on(text_stop::prepare(
        Some(Arc::new(text_stop::Asset::from_json(exported.clone(),vec![]))),&mut projection,vec![])).unwrap().unwrap();
    // bind_output_codecs injects this effective production default.
    let configs:CodecConfigs=serde_json::from_value(json!({"tokenizer_json":exported,"skip_special_tokens":true})).unwrap();
    let mut entry=Codecs::new(configs.into_vec()).unwrap().stream(false);entry.configure(&declared,false).unwrap();
    native.append(&[0,1,2],true).unwrap();
    let mut fields=json!({"output_tokens":[0,1,2]}).as_object().unwrap().clone();entry.consume(&mut fields,true).unwrap();
    assert_eq!(native.text,"EN");assert_eq!(fields["output_text"],native.text);assert!(!native.matched());
}

#[test]
fn ignored_token_stop_still_participates_in_literal_matching_regression() {
    use std::sync::Arc;
    use omni_flow_compute_entry::detokenize::{CodecConfigs,Codecs};
    use omni_flow_llm_engine::text_stop;
    let vocab:tokenizers::models::bpe::Vocab=[(" Paris".into(),0),("\n".into(),1),("Question".into(),2)].into_iter().collect();
    let mut tokenizer=tokenizers::Tokenizer::new(tokenizers::models::bpe::BPE::builder().vocab_and_merges(vocab,vec![]).build().unwrap());
    tokenizer.with_decoder(Some(tokenizers::decoders::byte_fallback::ByteFallback::default()));
    let exported=tokenizer.to_string(false).unwrap();
    let declared=json!({"stop":" Paris\n","stop_token_ids":[1],"ignore_eos":true,"skip_special_tokens":false}).as_object().unwrap().clone();
    let mut projection=declared.clone();
    let mut native=omni_native_runtime::task::block_on(text_stop::prepare(
        Some(Arc::new(text_stop::Asset::from_json(exported.clone(),vec![]))),&mut projection,vec![])).unwrap().unwrap();
    let configs:CodecConfigs=serde_json::from_value(json!({"tokenizer_json":exported,"skip_special_tokens":true})).unwrap();
    let mut entry=Codecs::new(configs.into_vec()).unwrap().stream(false);entry.configure(&declared,false).unwrap();
    let mut visible=String::new();
    for id in [0,1] {
        native.append(&[id],false).unwrap();
        let mut fields=json!({"output_tokens":[id]}).as_object().unwrap().clone();entry.consume(&mut fields,false).unwrap();
        visible.push_str(fields["output_text"].as_str().unwrap());
    }
    assert!(native.matched(),"the ignored newline token stop cannot erase the literal match");
    assert_eq!(native.text,"");assert_eq!(visible,"");
}
