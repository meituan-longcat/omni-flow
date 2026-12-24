//! Persisted sampling policy, separate from an activation's execution budget.
//! Metadata is supplied from the same canonical leased history snapshot.
use serde_json::{Map, Value};
use std::io;

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

/// Literal text termination is handled by the Rust generate owner. Regex stops
/// remain unsupported; the tokenizer-free scheduler must never see either.
/// Validate after policy inheritance, including rounds that never reach ZMQ.
pub fn validate_token_stops(sampling: &Map<String, Value>) -> io::Result<()> {
    for key in ["stop_regex", "stop_regex_strs"] {
        if let Some(value) = sampling.get(key) {
            if !value.is_null() && !value.as_array().is_some_and(Vec::is_empty) {
                return Err(invalid(&format!("{key} is not supported by native generate; use EOS or stop_token_ids")));
            }
        }
    }
    omni_native_runtime::text_codec::stops(sampling)?;
    Ok(())
}

fn generation(metadata: &Map<String, Value>) -> io::Result<Map<String, Value>> {
    match metadata.get("generation") {
        None => Ok(Map::new()),
        Some(Value::Object(value)) => Ok(value.clone()),
        _ => Err(invalid("history generation metadata must be an object")),
    }
}

/// Invoke only when the resolver inherits policy (no explicit request budget
/// and not only-prefill). Explicit sampling keys win, including JSON null.
pub fn inherit(metadata: &Map<String, Value>, sampling: &mut Map<String, Value>) -> io::Result<()> {
    let previous = generation(metadata)?;
    let persisted = match previous.get("sampling_params") {
        None => Value::Object(Map::new()),
        Some(Value::String(encoded)) => {
            serde_json::from_str(encoded).map_err(|_| invalid("invalid persisted sampling JSON"))?
        }
        Some(value) => value.clone(),
    };
    let persisted = persisted
        .as_object()
        .ok_or_else(|| invalid("persisted sampling parameters must be an object"))?;
    for (key, value) in persisted {
        sampling.entry(key.clone()).or_insert_with(|| value.clone());
    }
    Ok(())
}

/// Preserve the declared session budget instead of persisting the temporary
/// zero/one-token execution projection used for prefill or intermediate frames.
pub fn publication_generation(
    metadata: &Map<String, Value>,
    sampling: &Map<String, Value>,
    budget: i64,
    declared: bool,
) -> io::Result<Map<String, Value>> {
    let mut previous = generation(metadata)?;
    if declared || !previous.contains_key("max_new_tokens") {
        previous.insert("max_new_tokens".into(), budget.into());
    }
    let mut options = sampling.clone();
    options.insert("max_new_tokens".into(), previous["max_new_tokens"].clone());
    previous.insert("sampling_params".into(), Value::Object(options));
    Ok(previous)
}

/// One leased-snapshot policy decision. The caller supplies the snapshot's
/// remaining budget; MM remains its authority. Runtime projection and persisted
/// policy are produced together, so prefill's one-token demand cannot leak into
/// the next activation's declared sampling limit.
#[derive(Clone, Debug)]
pub struct Resolved {
    pub budget: crate::planning::ExecutionBudget,
    pub sampling: Map<String, Value>,
    pub generation: Map<String, Value>,
}
fn declared_budget(value: Option<&Value>) -> io::Result<i64> {
    match value {
        None => Ok(0),
        Some(Value::Bool(value)) => Ok(i64::from(*value)),
        Some(Value::String(value)) => value
            .trim()
            .parse()
            .map_err(|_| invalid("invalid persisted generation budget")),
        Some(Value::Number(value)) => {
            if let Some(value) = value.as_i64() {
                return Ok(value);
            }
            // Match int(float) at the old boundary, without accepting overflow.
            if value.is_f64() {
                let value = value.as_f64().unwrap().trunc();
                if value >= i64::MIN as f64 && value < -(i64::MIN as f64) {
                    return Ok(value as i64);
                }
            }
            Err(invalid(
                "persisted generation budget exceeds signed 64-bit range",
            ))
        }
        _ => Err(invalid("invalid persisted generation budget")),
    }
}
/// Request controls historically use int(value or 0). Keep this projection
/// shared with persisted policy conversion, without importing Python objects.
pub fn request_budget(value:&Value)->io::Result<i64> {
    let empty=match value {
        Value::Null=>true, Value::String(value)=>value.is_empty(),
        Value::Array(value)=>value.is_empty(), Value::Object(value)=>value.is_empty(),
        _=>false,
    };
    if empty {Ok(0)}else{declared_budget(Some(value))}
}
pub fn resolve(
    metadata: &Map<String, Value>,
    mut sampling: Map<String, Value>,
    mut input: crate::planning::BudgetInput,
) -> io::Result<Resolved> {
    let explicit = input.explicit;
    if explicit.is_none() && !input.only_prefill {
        input.declared = declared_budget(generation(metadata)?.get("max_new_tokens"))?;
        inherit(metadata, &mut sampling)?;
    }
    validate_token_stops(&sampling)?;
    let budget = input.resolve()?;
    sampling.insert("max_new_tokens".into(), budget.engine_samples.into());
    let generation = publication_generation(
        metadata,
        &sampling,
        explicit.unwrap_or(budget.logical),
        explicit.is_some(),
    )?;
    Ok(Resolved {
        budget,
        sampling,
        generation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn input() -> crate::planning::BudgetInput {
        crate::planning::BudgetInput {
            explicit: None,
            declared: 0,
            remaining: Some(3),
            session_hold: false,
            held_activation: false,
            prefill_stage: false,
            only_prefill: false,
            forward_only: false,
            allocation_chunk: 0,
        }
    }
    #[test]
    fn regex_stops_reject_explicit_and_inherited_policy() {
        for key in ["stop_regex", "stop_regex_strs"] {
            for value in [json!("END"), json!(["END"]), json!("")] {
                let sampling = Map::from_iter([(key.into(), value)]);
                assert!(validate_token_stops(&sampling).unwrap_err().to_string().contains("not supported"));
                let metadata = json!({"generation":{"sampling_params":sampling}}).as_object().unwrap().clone();
                assert!(resolve(&metadata, Map::new(), input()).unwrap_err().to_string().contains("not supported"));
            }
            for value in [Value::Null, json!([])] {
                validate_token_stops(&Map::from_iter([(key.into(), value)])).unwrap();
            }
        }
        validate_token_stops(json!({"stop_token_ids":[2],"ignore_eos":false}).as_object().unwrap()).unwrap();
    }

    #[test]
    fn literal_stops_survive_explicit_and_inherited_policy_resolution() {
        for stop in [json!("END"),json!(["END","你"]) ] {
            let sampling=json!({"stop":stop,"no_stop_trim":true}).as_object().unwrap().clone();
            let metadata=json!({"generation":{"max_new_tokens":9,"sampling_params":sampling}});
            let inherited=resolve(metadata.as_object().unwrap(),Map::new(),input()).unwrap();
            assert_eq!(inherited.sampling["stop"],stop);
            assert_eq!(inherited.generation["sampling_params"]["stop"],stop);
            let mut explicit=input();explicit.explicit=Some(5);
            assert_eq!(resolve(&Map::new(),sampling,explicit).unwrap().sampling["stop"],stop);
        }
    }
    #[test]
    fn request_budget_preserves_scalar_conversion_and_rejects_overflow() {
        for (value,expected) in [(json!(null),0),(json!(""),0),(json!([]),0),
            (json!(false),0),(json!(true),1),(json!(" 7 "),7),(json!(2.9),2),(json!(-2.9),-2)] {
            assert_eq!(request_budget(&value).unwrap(),expected);
        }
        for value in [json!("bad"),json!([1]),json!({"budget":1}),json!(u64::MAX)] {
            assert!(request_budget(&value).is_err());
        }
    }
    #[test]
    fn snapshot_policy_separates_remaining_declared_and_execution_budgets() {
        let metadata = json!({"generation":{"max_new_tokens":9,"other":"preserved",
            "sampling_params":"{\"temperature\":0.7,\"top_k\":20}"}});
        for (held, prefill, only, explicit, logical, samples, persisted) in [
            (false, false, false, None, 3, 3, 9),
            (true, false, false, None, 9, 9, 9),
            (false, true, false, None, 3, 1, 9),
            (false, false, true, None, 0, 0, 9),
            (true, false, true, None, 0, 1, 9),
            (false, false, false, Some(5), 5, 5, 5),
            (false, true, false, Some(0), 0, 1, 0),
            (false, false, true, Some(5), 0, 0, 5),
        ] {
            let mut config = input();
            config.session_hold = held;
            config.held_activation = held;
            config.prefill_stage = prefill;
            config.only_prefill = only;
            config.explicit = explicit;
            let sampling = json!({"temperature":null,"max_new_tokens":1})
                .as_object()
                .unwrap()
                .clone();
            let result = resolve(metadata.as_object().unwrap(), sampling, config).unwrap();
            assert_eq!(
                (result.budget.logical, result.budget.engine_samples),
                (logical, samples)
            );
            assert_eq!(result.sampling["max_new_tokens"], json!(samples));
            assert_eq!(result.sampling["temperature"], Value::Null);
            assert_eq!(
                result.sampling.contains_key("top_k"),
                explicit.is_none() && !only
            );
            assert_eq!(result.generation["max_new_tokens"], json!(persisted));
            assert_eq!(
                result.generation["sampling_params"]["max_new_tokens"],
                json!(persisted)
            );
            assert_eq!(result.generation["other"], json!("preserved"));
        }
        assert_eq!(metadata["generation"]["max_new_tokens"], json!(9));
    }
    #[test]
    fn explicit_budget_does_not_parse_unused_persisted_sampling() {
        let metadata = json!({"generation":{"max_new_tokens":9,"sampling_params":"not json"}});
        let mut config = input();
        config.explicit = Some(4);
        assert!(resolve(metadata.as_object().unwrap(), Map::new(), config.clone()).is_ok());
        config.explicit = None;
        assert!(resolve(metadata.as_object().unwrap(), Map::new(), config).is_err());
    }
    #[test]
    fn malformed_policy_does_not_partially_update_sampling() {
        for value in [json!(null), json!(3), json!([]), json!("[]"), json!("{")] {
            let metadata = json!({"generation": {"sampling_params": value}});
            let mut sampling = json!({"temperature": 0.3}).as_object().unwrap().clone();
            let original = sampling.clone();
            assert!(inherit(metadata.as_object().unwrap(), &mut sampling).is_err());
            assert_eq!(sampling, original);
        }
        assert!(publication_generation(
            json!({"generation": null}).as_object().unwrap(),
            &Map::new(),
            1,
            false
        )
        .is_err());
    }
}
