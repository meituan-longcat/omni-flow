//! Exact native scheduler control wire. No pickle, Python callbacks or owners.
use omni_flow_data_flow_v2::types::{DataFlowError, Result};
use rmpv::Value;
#[derive(Clone, Debug)]
pub struct Request {
    pub rid: Option<String>,
    pub http_worker_ipc: Option<String>,
    pub method: String,
    pub parameters: Option<serde_json::Map<String, serde_json::Value>>,
    pub correlation: Option<Vec<u8>>,
    pub stage_local: bool,
}
fn invalid(message: impl ToString) -> DataFlowError {
    DataFlowError::Invalid(message.to_string())
}
fn encode(value: Value) -> Result<Vec<u8>> {
    let mut out = vec![];
    rmpv::encode::write_value(&mut out, &value).map_err(invalid)?;
    Ok(out)
}
fn decode(bytes: &[u8]) -> Result<Value> {
    if bytes.len() > omni_native_runtime::DEFAULT_MAX_FRAME_BYTES {
        return Err(invalid("scheduler RPC frame bound"));
    }
    let mut cursor = std::io::Cursor::new(bytes);
    let value = rmpv::decode::read_value(&mut cursor).map_err(invalid)?;
    if cursor.position() != bytes.len() as u64 {
        return Err(invalid("trailing scheduler RPC frame"));
    }
    Ok(value)
}
fn optional_string(value: &Value) -> Result<Option<String>> {
    if value.is_nil() {
        Ok(None)
    } else {
        value
            .as_str()
            .map(|s| Some(s.to_owned()))
            .ok_or_else(|| invalid("scheduler RPC optional string differs"))
    }
}
pub fn request(frames: &[Vec<u8>]) -> Result<Request> {
    if !(1..=2).contains(&frames.len()) || (frames.len() == 2 && frames[0].len() != 8) {
        return Err(invalid("scheduler RPC multipart correlation differs"));
    }
    let value = decode(frames.last().unwrap())?;
    let fields = value
        .as_array()
        .filter(|f| (5..=7).contains(&f.len()) && f[0].as_str() == Some("RpcReqInput"))
        .ok_or_else(|| invalid("scheduler RPC request shape differs"))?;
    let method = fields[3]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| invalid("scheduler RPC method is empty or invalid"))?
        .to_owned();
    let parameters = if fields[4].is_nil() {
        None
    } else {
        Some(
            crate::wire::metadata_json(&fields[4])
                .map_err(invalid)?
                .as_object()
                .ok_or_else(|| invalid("scheduler RPC parameters must be an address-free object"))?
                .clone(),
        )
    };
    if fields.get(5).is_some_and(|v| !v.is_nil()) {
        return Err(invalid(
            "scheduler RPC correlation must originate in the transport frame",
        ));
    }
    let stage_local = match fields.get(6) {
        None => false,
        Some(value) => value
            .as_bool()
            .ok_or_else(|| invalid("scheduler RPC stage-local flag differs"))?,
    };
    Ok(Request {
        rid: optional_string(&fields[1])?,
        http_worker_ipc: optional_string(&fields[2])?,
        method,
        parameters,
        correlation: if frames.len() == 2 {
            Some(frames[0].clone())
        } else {
            None
        },
        stage_local,
    })
}
pub fn response(
    request: &Request,
    success: bool,
    message: String,
    stage_results: Option<Vec<Vec<u8>>>,
) -> Result<Vec<Vec<u8>>> {
    let frame = encode(Value::Array(vec![
        "RpcReqOutput".into(),
        request.rid.clone().map(Value::from).unwrap_or(Value::Nil),
        request
            .http_worker_ipc
            .clone()
            .map(Value::from)
            .unwrap_or(Value::Nil),
        success.into(),
        message.into(),
        stage_results
            .map(|rows| Value::Array(rows.into_iter().map(Value::Binary).collect()))
            .unwrap_or(Value::Nil),
    ]))?;
    Ok(match &request.correlation {
        Some(correlation) if correlation.len() == 8 => vec![correlation.clone(), frame],
        Some(_) => return Err(invalid("scheduler response correlation differs")),
        None => vec![frame],
    })
}
pub fn embedding_response(
    rid: String,
    http: Option<String>,
    output: serde_json::Value,
    error: String,
) -> Result<Vec<u8>> {
    if !output.is_object() {
        return Err(invalid(
            "embedding response output must be an address-free object",
        ));
    }
    encode(Value::Array(vec![
        "EmbeddingLookupReqOutput".into(),
        rid.into(),
        http.map(Value::from).unwrap_or(Value::Nil),
        crate::wire::json_value(output),
        error.into(),
    ]))
}
/// The embedded Rust frontend consumes a named map, while ZMQ keeps the
/// upstream msgspec positional envelope. Both carry the same typed fields.
pub fn embedding_reply_frames(
    kind: omni_native_runtime::io::scheduler_transport::Kind,
    rid: &str,
    http: Option<&str>,
    output: serde_json::Value,
    error: &str,
) -> Result<Vec<Vec<u8>>> {
    use omni_native_runtime::io::scheduler_transport::Kind;
    if rid.is_empty() || !output.is_object() {
        return Err(invalid("embedding response identity/output differs"));
    }
    match kind {
        Kind::Push => Ok(vec![embedding_response(
            rid.to_owned(),
            http.map(str::to_owned),
            output,
            error.to_owned(),
        )?]),
        Kind::Ring => Ok(vec![
            rid.as_bytes().to_vec(),
            encode(Value::Map(vec![
                ("rid".into(), rid.into()),
                (
                    "http_worker_ipc".into(),
                    http.map(Value::from).unwrap_or(Value::Nil),
                ),
                ("output_dict".into(), crate::wire::json_value(output)),
                ("error".into(), error.into()),
            ]))?,
        ]),
        Kind::Dealer | Kind::GenerationRing => Err(invalid(
            "embedding response requires original tokenizer PUSH or ring",
        )),
    }
}

/// Exact original AbortReq output. The ring consumes the same finish-reason
/// map in its existing decode-batch envelope; tokenizer PUSH retains all IPC
/// optional fields. This proves transport acceptance, never a resource fence.
pub fn generation_abort_frames(
    kind: omni_native_runtime::io::scheduler_transport::Kind,
    rid: &str,
    http: Option<&str>,
    reason: serde_json::Value,
    abort_message: Option<String>,
    weight_versions: serde_json::Value,
) -> Result<Vec<Vec<u8>>> {
    use omni_native_runtime::io::scheduler_transport::Kind;
    if rid.is_empty()
        || !(reason.is_null()
            || reason.as_object().is_some_and(|fields| {
                fields.get("type").and_then(serde_json::Value::as_str) == Some("abort")
                    && fields.get("status_code").is_none_or(|status| {
                        status.is_null()
                            || status.as_u64().is_some_and(|s| (400..=599).contains(&s))
                    })
            }))
    {
        return Err(invalid(
            "generation abort requires original rid and optional abort reason/failure status",
        ));
    }
    if !(weight_versions.is_null()
        || weight_versions.as_array().is_some_and(|spans| {
            spans.iter().all(|span| {
                span.as_array().is_some_and(|row| {
                    row.len() == 3
                        && row[0].is_string()
                        && (row[1].as_i64().is_some() || row[1].as_u64().is_some())
                        && (row[2].as_i64().is_some() || row[2].as_u64().is_some())
                })
            })
        }))
    {
        return Err(invalid(
            "generation abort weight-version spans differ from original wire",
        ));
    }
    match kind {
        Kind::Push => Ok(vec![encode(Value::Array(vec![
            "AbortReq".into(),
            rid.into(),
            http.map(Value::from).unwrap_or(Value::Nil),
            false.into(),
            crate::wire::json_value(reason),
            abort_message.map(Value::from).unwrap_or(Value::Nil),
            crate::wire::json_value(weight_versions),
        ]))?]),
        Kind::GenerationRing => {
            // An unqualified AbortReq is cancellation, never a successful
            // terminal decode frame (which could carry a success checkpoint).
            let mut fields = reason.as_object().cloned().unwrap_or_default();
            fields.insert("type".into(), serde_json::json!("abort"));
            if fields
                .get("status_code")
                .is_none_or(serde_json::Value::is_null)
            {
                fields.insert("status_code".into(), serde_json::json!(499));
            }
            if fields.get("message").is_none_or(serde_json::Value::is_null) {
                fields.insert(
                    "message".into(),
                    serde_json::json!(abort_message.unwrap_or_else(|| "request cancelled".into())),
                );
            }
            Ok(vec![
                rid.as_bytes().to_vec(),
                encode(crate::wire::json_value(serde_json::Value::Object(fields)))?,
            ])
        }
        Kind::Dealer | Kind::Ring => Err(invalid(
            "generation abort requires original tokenizer PUSH or generation ring",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn input(stage: bool) -> Vec<u8> {
        encode(Value::Array(vec![
            "RpcReqInput".into(),
            "rid".into(),
            "ipc".into(),
            "prepare".into(),
            Value::Map(vec![(
                "nested".into(),
                Value::Array(vec![1.into(), Value::Nil]),
            )]),
            Value::Nil,
            stage.into(),
        ]))
        .unwrap()
    }
    #[test]
    fn native_request_preserves_full_route_parameters_correlation_and_stage() {
        let original = input(true);
        let request = request(&[vec![3; 8], original]).unwrap();
        assert_eq!(request.rid.as_deref(), Some("rid"));
        assert_eq!(request.http_worker_ipc.as_deref(), Some("ipc"));
        assert_eq!(request.method, "prepare");
        assert_eq!(
            request.parameters.as_ref().unwrap()["nested"],
            serde_json::json!([1, null])
        );
        assert_eq!(request.correlation.as_deref(), Some([3u8; 8].as_slice()));
        assert!(request.stage_local);
        let frames = response(&request, true, "ok".into(), Some(vec![vec![0, 1]])).unwrap();
        assert_eq!(frames[0], vec![3; 8]);
        let value = decode(&frames[1]).unwrap();
        let fields = value.as_array().unwrap();
        assert_eq!(fields[0].as_str(), Some("RpcReqOutput"));
        assert_eq!(fields[1].as_str(), Some("rid"));
        assert_eq!(fields[2].as_str(), Some("ipc"));
        assert_eq!(fields[5], Value::Array(vec![Value::Binary(vec![0, 1])]));
    }
    #[test]
    fn invalid_transport_or_inline_correlation_never_becomes_a_request() {
        assert!(request(&[vec![0; 7], input(true)]).is_err());
        assert!(request(&[input(false), vec![], vec![]]).is_err());
        let mut value = decode(&input(true)).unwrap();
        if let Value::Array(fields) = &mut value {
            fields[5] = Value::Binary(vec![1; 8]);
        } else {
            panic!("request is not an array");
        }
        assert!(request(&[vec![0; 8], encode(value).unwrap()]).is_err());
        let mut trailing = input(false);
        trailing.push(0);
        assert!(request(&[trailing]).is_err());
    }
    #[test]
    fn embedding_original_push_and_ring_keep_distinct_wire_contracts() {
        use omni_native_runtime::io::scheduler_transport::Kind;
        let output = serde_json::json!({"names":["field"],"specs":[{"shape":[4,2]}]});
        let push =
            embedding_reply_frames(Kind::Push, "r", Some("ipc"), output.clone(), "").unwrap();
        let array = decode(&push[0]).unwrap();
        assert_eq!(
            array.as_array().unwrap()[0].as_str(),
            Some("EmbeddingLookupReqOutput")
        );
        let ring =
            embedding_reply_frames(Kind::Ring, "r", Some("ipc"), output.clone(), "failed").unwrap();
        assert_eq!(ring[0], b"r");
        let map = decode(&ring[1]).unwrap();
        assert_eq!(
            crate::wire::metadata_json(&map).unwrap(),
            serde_json::json!({"rid":"r","http_worker_ipc":"ipc","output_dict":output,"error":"failed"})
        );
        assert!(
            embedding_reply_frames(Kind::Dealer, "r", None, serde_json::json!({}), "").is_err()
        );
    }
    #[test]
    fn generation_abort_keeps_exact_original_msgspec_fields_and_ring_status() {
        use omni_native_runtime::io::scheduler_transport::Kind;
        let reason = serde_json::json!({"type":"abort","status_code":499,"message":"cancel","err_type":null});
        let weights = serde_json::json!([["v1", 0, 7], ["v2", 7, 9]]);
        let frames = generation_abort_frames(
            Kind::Push,
            "original",
            Some("ipc"),
            reason.clone(),
            Some("detail".into()),
            weights.clone(),
        )
        .unwrap();
        let value = decode(&frames[0]).unwrap();
        let fields = value.as_array().unwrap();
        assert_eq!(fields.len(), 7);
        assert_eq!(fields[0].as_str(), Some("AbortReq"));
        assert_eq!(fields[1].as_str(), Some("original"));
        assert_eq!(fields[2].as_str(), Some("ipc"));
        assert_eq!(fields[3].as_bool(), Some(false));
        assert_eq!(crate::wire::metadata_json(&fields[4]).unwrap(), reason);
        assert_eq!(fields[5].as_str(), Some("detail"));
        assert_eq!(crate::wire::metadata_json(&fields[6]).unwrap(), weights);
        let absent = generation_abort_frames(
            Kind::Push,
            "original",
            None,
            reason.clone(),
            None,
            serde_json::Value::Null,
        )
        .unwrap();
        let value = decode(&absent[0]).unwrap();
        let fields = value.as_array().unwrap();
        assert!(fields[2].is_nil() && fields[5].is_nil() && fields[6].is_nil());
        let ring = generation_abort_frames(
            Kind::GenerationRing,
            "original",
            None,
            reason.clone(),
            None,
            serde_json::Value::Null,
        )
        .unwrap();
        assert_eq!(ring[0], b"original");
        assert_eq!(
            crate::wire::metadata_json(&decode(&ring[1]).unwrap()).unwrap(),
            reason
        );
        for kind in [Kind::Ring, Kind::Dealer] {
            assert!(generation_abort_frames(
                kind,
                "original",
                None,
                reason.clone(),
                None,
                serde_json::Value::Null
            )
            .is_err());
        }
        for reason in [
            serde_json::json!({"type":"stop"}),
            serde_json::json!({"type":"abort","status_code":200}),
        ] {
            assert!(generation_abort_frames(
                Kind::Push,
                "original",
                None,
                reason,
                None,
                serde_json::Value::Null
            )
            .is_err());
        }
    }
}
