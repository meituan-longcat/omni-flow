//! msgspec array-like scheduler wire. All optional tails retain Python defaults.
use super::*;
fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
fn encode(value: Value) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, &value).map_err(io::Error::other)?;
    Ok(bytes)
}
/// Processor output in the existing SGLang array-like protocol. This adapter
/// owns encoding only; processing, padding and resource ownership stay with
/// their existing owners. Optional trailing processor fields use SGLang defaults.
#[derive(Clone, Debug)]
pub struct MultimodalInput {
    pub items: Vec<MultimodalItem>,
    pub input_ids: Option<Vec<i32>>,
    pub padded_input_ids: Option<Vec<i32>>,
}
#[derive(Clone, Debug)]
pub struct MultimodalItem {
    pub modality: Modality,
    pub feature: Option<Value>,
    pub precomputed_embeddings: Option<Value>,
    pub model_specific_data: serde_json::Map<String, serde_json::Value>,
}
#[derive(Clone, Copy, Debug, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality { Image = 1, Video = 2, Audio = 3 }
impl MultimodalInput {
    fn scheduler_value(&self, request_ids: &[i32]) -> Value {
        let ids = |ids: &Option<Vec<i32>>| ids.as_ref().map_or(Value::Nil,
            |ids| Value::Array(ids.iter().copied().map(Value::from).collect()));
        Value::Array(vec![Value::Array(self.items.iter().map(|item| Value::Array(vec![
            (item.modality as u8).into(), Value::Nil, Value::Nil, Value::Nil,
            if item.precomputed_embeddings.is_some() {3.into()}else{1.into()},
            item.feature.clone().unwrap_or(Value::Nil), item.precomputed_embeddings.clone().unwrap_or(Value::Nil),
            false.into(), json_value(serde_json::Value::Object(item.model_specific_data.clone())),
        ])).collect()), self.input_ids.as_ref().map_or_else(|| Value::Array(request_ids.iter().copied().map(Value::from).collect()), |_| ids(&self.input_ids)), ids(&self.padded_input_ids)])
    }
}
/// Encode a contiguous CPU tensor using SGLang's existing torch extension (2).
/// The caller must finish its native copy before handing over these owned bytes.
/// No device pointer, Python tensor, or independent transport lifetime is created.
pub fn cpu_tensor(shape: &[usize], dtype: &str, bytes: Vec<u8>) -> io::Result<Value> {
    let width = match dtype {
        "bool" | "uint8" | "int8" | "float8_e4m3fn" | "float8_e5m2" => 1,
        "uint16" | "int16" | "float16" | "bfloat16" => 2,
        "uint32" | "int32" | "float32" => 4,
        "uint64" | "int64" | "float64" | "complex64" => 8,
        "complex128" => 16,
        _ => return Err(invalid("unsupported scheduler tensor dtype")),
    };
    let expected = shape.iter().try_fold(width, |size: usize, dim| size.checked_mul(*dim))
        .ok_or_else(|| invalid("scheduler tensor size overflow"))?;
    if expected != bytes.len() { return Err(invalid("scheduler tensor byte length mismatch")); }
    let metadata = encode(Value::Array(vec![
        Value::Array(shape.iter().map(|dim| Value::from(*dim as u64)).collect()),
        dtype.into(), "cpu".into(),
    ]))?;
    let size = u32::try_from(metadata.len()).map_err(|_| invalid("tensor metadata too large"))?;
    let mut payload = size.to_be_bytes().to_vec();
    payload.extend(metadata);
    payload.extend(bytes);
    Ok(Value::Ext(2, payload))
}
pub fn shutdown() -> io::Result<Vec<u8>> {
    encode(Value::Array(vec![
        "ShutdownReq".into(),
        Value::Nil,
        Value::Nil,
    ]))
}
pub fn request(request: &TokenRequest, output: Option<&str>) -> io::Result<Vec<u8>> {
    request.input_token_domain.validate(request.vocab_size)?;
    if request.rid.is_empty()
        || output.is_some_and(|output| !output.starts_with("ipc://"))
        || request.input_ids.is_empty()
        || request.vocab_size == 0
        || request
            .input_ids
            .iter()
            .any(|id| !request.input_token_domain.contains(*id, request.vocab_size))
        || request
            .input_ids
            .len()
            .checked_add(request.max_new_tokens as usize)
            .is_none_or(|n| n > request.context_len)
    {
        return Err(invalid("invalid token request/routing/context contract"));
    }
    // SGLang token sequences use Python array('q') in native byte order; this IPC path is same-host only.
    let mut ids = vec![0, 0, 0, 2, 0xa1, b'q'];
    for id in &request.input_ids {
        ids.extend_from_slice(&i64::from(*id).to_ne_bytes());
    }
    // Reuse SGLang's normalization/validation; never silently replace request
    // policy with greedy sampling. Execution budget is separate from persisted
    // generation policy (prefill may execute zero/one sample).
    crate::sampling::validate_token_stops(&request.sampling_params)?;
    if !omni_native_runtime::text_codec::stops(&request.sampling_params)?.is_empty() {
        return Err(invalid("literal stop policy must be owned by native generate before scheduler submission"));
    }
    let mut options = request.sampling_params.clone();
    crate::sampling_state::inject(&mut options,request.sampling_state,&request.input_ids,request.vocab_size)?;
    options.insert("max_new_tokens".into(), request.max_new_tokens.into());
    let mut sampling: crate::sglang_sampling::SamplingParams =
        serde_json::from_value(serde_json::Value::Object(options)).map_err(io::Error::other)?;
    sampling
        .normalize(true, u64::from(request.vocab_size))
        .map_err(io::Error::other)?;
    let sampling = Value::Array(
        sampling
            .scheduler_fields()
            .map_err(io::Error::other)?
            .into_iter()
            .map(json_value)
            .collect(),
    );
    let mut fields = vec![Value::Nil; 33];
    fields[0] = "TokenizedGenerateReqInput".into();
    fields[1] = request.rid.clone().into();
    fields[2] = output.map(Value::from).unwrap_or(Value::Nil);
    fields[4] = Value::Ext(1, ids);
    fields[8] = sampling;
    fields[9] = false.into();
    fields[10] = (-1).into();
    fields[11] = 0.into();
    fields[13] = true.into();
    for i in [14, 15, 16, 17, 19] {
        fields[i] = false.into();
    }
    fields[18] = 0.into();
    fields[30] = request
        .routed_dp_rank
        .map(Value::from)
        .unwrap_or(Value::Nil);
    fields[32] = request
        .routing_key
        .clone()
        .map(Value::from)
        .unwrap_or(Value::Nil);
    if let Some(options) = &request.options {
        if options.logprob_start_len < -1
            || options.decode_tp_size == Some(0)
            || options
                .token_ids_logprob
                .as_ref()
                .is_some_and(|ids| ids.iter().any(|id| *id >= request.vocab_size))
        {
            return Err(invalid("invalid scheduler output or routing options"));
        }
        // Input logprobs index output logits. Encoded/conditioning IDs have no
        // probability in that vocabulary; never let SGLang silently clamp them.
        if options.return_logprob && options.logprob_start_len >= 0
            && request.input_ids.iter().skip(options.logprob_start_len as usize + 1)
                .any(|id| *id as u32 >= request.vocab_size)
        {
            return Err(invalid("input logprob requires tokens in the output vocabulary"));
        }
        fields.resize(55, Value::Nil);
        fields[6] = options.mm_inputs.as_ref().map_or(Value::Nil, |input| input.scheduler_value(&request.input_ids));
        fields[9] = options.return_logprob.into();
        fields[10] = options.logprob_start_len.into();
        fields[11] = options.top_logprobs_num.into();
        fields[12] =
            json_value(serde_json::to_value(&options.token_ids_logprob).map_err(io::Error::other)?);
        fields[14] = options.return_sampling_mask.into();
        fields[15] = options.return_flat_raw_top_logprobs.into();
        fields[16] = match options.return_hidden_states {
            crate::request::HiddenStates::None => false.into(),
            crate::request::HiddenStates::All => true.into(),
            crate::request::HiddenStates::Last => "last".into(),
        };
        fields[17] = options.return_routed_experts.into();
        fields[18] = options.routed_experts_start_len.into();
        fields[19] = options.return_indexer_topk.into();
        macro_rules! project {
            ($index:expr, $field:ident) => {
                fields[$index] =
                    json_value(serde_json::to_value(&options.$field).map_err(io::Error::other)?);
            };
        }
        project!(20, session_id);
        project!(22, lora_id);
        project!(23, custom_logit_processor);
        project!(25, bootstrap_host);
        project!(26, bootstrap_port);
        project!(27, bootstrap_room);
        project!(28, bootstrap_pair_key);
        project!(29, decode_tp_size);
        project!(31, disagg_prefill_dp_rank);
        project!(33, require_reasoning);
        project!(34, priority);
        project!(35, extra_key);
        project!(36, no_logs);
        project!(37, return_bytes);
        project!(38, return_entropy);
        project!(45, cache_salt);
        // Column 53 is reserved after removal of the unused slot protocol.
        // This field already owns typed JSON. Project its borrowed tree
        // directly instead of serializing it into another complete JSON tree.
        fields[54] = options
            .input_extra_infos
            .as_ref()
            .map_or(Value::Nil, json_object_ref);
        fields[47] = false.into();
        fields[48] = "selected".into();
    }
    encode(Value::Array(fields))
}
pub fn abort(rid: &str, output: Option<&str>) -> io::Result<Vec<u8>> {
    encode(Value::Array(vec![
        "AbortReq".into(),
        rid.into(),
        output.map(Value::from).unwrap_or(Value::Nil),
        false.into(),
        Value::Nil,
        Value::Nil,
    ]))
}
/// Existing tokenizer-free lookup envelope. Numerical embedding execution and
/// its producer fence stay in the installed SGLang request-cache adapter.
pub fn embedding_lookup(rid:&str,rows:Vec<Vec<i32>>,aux:serde_json::Map<String,serde_json::Value>)->io::Result<Vec<u8>> {
    if rid.is_empty() || rows.iter().flatten().any(|id|*id<0) {
        return Err(invalid("invalid embedding lookup identity or token IDs"));
    }
    encode(Value::Array(vec!["EmbeddingLookupReqInput".into(),rid.into(),Value::Nil,
        Value::Array(rows.into_iter().map(|row|Value::Array(row.into_iter().map(Value::from).collect())).collect()),
        json_value(serde_json::Value::Object(aux))]))
}
pub enum SchedulerResponse {
    Tokens(Value, Vec<(String, usize, bool)>),
    Rejected { rid: String, reason: Value },
    Embeddings { rid:String, output:serde_json::Value, error:String },
}
fn decode(bytes: &[u8]) -> io::Result<Value> {
    let mut cursor = std::io::Cursor::new(bytes);
    let value = rmpv::decode::read_value(&mut cursor).map_err(io::Error::other)?;
    if cursor.position() != bytes.len() as u64 {
        return Err(invalid("trailing scheduler bytes"));
    }
    Ok(value)
}
pub fn scheduler_response(bytes: &[u8]) -> io::Result<SchedulerResponse> {
    let value = decode(bytes)?;
    let fields = value
        .as_array()
        .ok_or_else(|| invalid("scheduler response is not array-like"))?;
    match fields.first().and_then(Value::as_str) {
        Some("BatchTokenIDOutput") => {
            let (value, rows) = batch_value(value)?;
            Ok(SchedulerResponse::Tokens(value, rows))
        }
        Some("EmbeddingLookupReqOutput") => {
            if !(4..=5).contains(&fields.len()) || (!fields[2].is_nil() && fields[2].as_str().is_none())
                || fields[3].as_map().is_none() || !portable_metadata(&fields[3]) {
                return Err(invalid("invalid embedding lookup reply"));
            }
            let rid=fields[1].as_str().filter(|rid|!rid.is_empty())
                .ok_or_else(||invalid("embedding lookup reply has no identity"))?.to_owned();
            let error=match fields.get(4) {None=>String::new(),Some(value)=>value.as_str()
                .ok_or_else(||invalid("invalid embedding lookup error"))?.to_owned()};
            Ok(SchedulerResponse::Embeddings {rid,output:metadata_json(&fields[3])?,error})
        }
        Some("AbortReq") => {
            if !(5..=8).contains(&fields.len())
                || fields[2].as_str().is_none() && !fields[2].is_nil()
                || fields[3].as_bool() != Some(false)
                || (!fields[4].is_nil()
                    && (!valid_finish(&fields[4])
                        || fields[4].as_map().is_none_or(|reason| {
                            !reason.iter().any(|(key, value)| {
                                key.as_str() == Some("type") && value.as_str() == Some("abort")
                            })
                        })))
                || fields
                    .get(5)
                    .is_some_and(|v| !v.is_nil() && v.as_str().is_none())
            {
                return Err(invalid("invalid per-request scheduler rejection"));
            }
            let rid = fields[1]
                .as_str()
                .filter(|v| !v.is_empty())
                .ok_or_else(|| invalid("rejection has no request identity"))?
                .to_owned();
            Ok(SchedulerResponse::Rejected {
                rid,
                // Queued cancellation echoes AbortReq with no finish reason.
                // Normalize that protocol ACK here. An explicit untyped error
                // must not become cancellation just because the caller cancels.
                reason: if fields[4].is_nil() {
                    json_value(serde_json::json!({"type":"abort","status_code":499,"message":"Aborted"}))
                } else { fields[4].clone() },
            })
        }
        _ => Err(invalid("unsupported scheduler response")),
    }
}
pub fn batch_response(bytes: &[u8]) -> io::Result<(Value, Vec<(String, usize, bool)>)> {
    batch_value(decode(bytes)?)
}
fn batch_value(value: Value) -> io::Result<(Value, Vec<(String, usize, bool)>)> {
    let fields = value
        .as_array()
        .ok_or_else(|| invalid("scheduler response is not array-like"))?;
    if fields.first().and_then(Value::as_str) != Some("BatchTokenIDOutput") {
        return Err(invalid("unsupported scheduler response"));
    }
    if !(29..=53).contains(&fields.len()) {
        return Err(invalid("incomplete or unsupported scheduler schema"));
    }
    let rids = fields
        .get(1)
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("missing response IDs"))?;
    let reasons = fields
        .get(3)
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("missing finish reasons"))?;
    // Attention-DP idle ranks emit a batch with zero rows. Validate its
    // columns normally; no row means no request output or completion receipt.
    if reasons.len() != rids.len() {
        return Err(invalid("finish reason cardinality mismatch"));
    }
    let count = rids.len();
    // SGLang 1.0.0 packs output_ids as one flat array('q') at column 4 with
    // prefix-sum offsets of length count + 1 at column 5.
    let flat_len = valid_token_buffer_len(
        fields
            .get(4)
            .ok_or_else(|| invalid("missing output_ids_flat"))?,
    )
    .ok_or_else(|| invalid("scheduler token buffer type"))?;
    let offsets = fields
        .get(5)
        .and_then(Value::as_array)
        .filter(|offsets| offsets.len() == count + 1)
        .ok_or_else(|| invalid("scheduler output_ids_offsets cardinality"))?;
    let mut prev_offset = 0usize;
    for (pos, entry) in offsets.iter().enumerate() {
        let offset = entry
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| invalid("scheduler output_ids_offsets type"))?;
        if (pos == 0 && offset != 0) || offset < prev_offset || offset > flat_len {
            return Err(invalid("scheduler output_ids_offsets monotonic bounds"));
        }
        prev_offset = offset;
    }
    if prev_offset != flat_len {
        return Err(invalid("scheduler output_ids_offsets tail mismatch"));
    }
    for (index, column) in fields.iter().enumerate().skip(2) {
        if index == 4 || index == 5 {
            continue;
        }
        // These explicitly opaque Python extensions are preserved in the batch,
        // never interpreted as a lifecycle acknowledgement.
        if [28, 32, 49].contains(&index) {
            continue;
        }
        if index == 50 && !column.is_nil() {
            return Err(invalid("removed slot protocol column must be null"));
        }
        let required = [3, 7, 8].contains(&index);
        if column.is_nil() && !required {
            continue;
        }
        // OutputStreamer leaves speculative counters/histograms empty when
        // speculative decoding is disabled. These are optional batch metrics,
        // never request completion or resource acknowledgements.
        if (40..=45).contains(&index) && column.as_array().is_some_and(Vec::is_empty) {
            continue;
        }
        let rows = column
            .as_array()
            .filter(|rows| rows.len() == count)
            .ok_or_else(|| invalid("scheduler column cardinality"))?;
        if [7, 8, 35, 36, 37, 38, 39].contains(&index)
            && rows.iter().any(|row| row.as_u64().is_none())
        {
            return Err(invalid("scheduler count type"));
        }
        if index == 34
            && rows.iter().any(|row| {
                !row.is_nil()
                    && row.as_array().is_none_or(|stats| {
                        stats.len() < 2
                            || stats[0].as_u64().is_none()
                            || stats[1].as_u64().is_none()
                    })
            })
        {
            return Err(invalid("scheduler request_stats schema"));
        }
        if [51, 52].contains(&index)
            && rows
                .iter()
                .any(|row| !row.is_nil() && (row.as_map().is_none() || !portable_metadata(row)))
        {
            return Err(invalid("native output metadata schema"));
        }
    }
    if let Some(Value::Array(rows)) = fields.get(52) {
        for row in rows.iter().filter(|row| !row.is_nil()) {
            let scopes = row
                .as_map()
                .ok_or_else(|| invalid("customized metadata scopes"))?;
            if scopes.len() != 2 {
                return Err(invalid("customized metadata scope count"));
            }
            let scope = |name| {
                scopes
                    .iter()
                    .find(|(key, _)| key.as_str() == Some(name))
                    .and_then(|(_, value)| value.as_map())
            };
            let tokens = scope("tokens").ok_or_else(|| invalid("missing token metadata scope"))?;
            let request =
                scope("request").ok_or_else(|| invalid("missing request metadata scope"))?;
            if tokens
                .iter()
                .any(|(key, _)| request.iter().any(|(other, _)| key == other))
            {
                return Err(invalid("customized metadata scope collision"));
            }
        }
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut rows = Vec::new();
    for (index, (rid, reason)) in rids.iter().zip(reasons).enumerate() {
        let rid = rid
            .as_str()
            .filter(|rid| !rid.is_empty())
            .ok_or_else(|| invalid("invalid response ID"))?;
        if !seen.insert(rid) {
            return Err(invalid("duplicate response ID"));
        }
        if !reason.is_nil() && !valid_finish(reason) {
            return Err(invalid("invalid finish reason"));
        }
        rows.push((rid.to_owned(), index, !reason.is_nil()));
    }
    Ok((value, rows))
}

/// The portable metadata contract excludes opaque Python extensions, binary
/// tensors, non-finite numbers and duplicate/non-string map keys. Resource
/// descriptors remain data; decoding them never constitutes a physical ACK.
pub fn metadata_json(value:&Value)->io::Result<serde_json::Value> {
    use rmpv::Value as V;
    Ok(match value {
        V::Nil=>serde_json::Value::Null,V::Boolean(v)=>(*v).into(),
        V::Integer(v)=>if let Some(v)=v.as_i64(){v.into()}else{v.as_u64().ok_or_else(||invalid("metadata integer"))?.into()},
        V::F32(v)=>serde_json::Number::from_f64(f64::from(*v)).ok_or_else(||invalid("metadata float"))?.into(),
        V::F64(v)=>serde_json::Number::from_f64(*v).ok_or_else(||invalid("metadata float"))?.into(),
        V::String(v)=>v.as_str().ok_or_else(||invalid("metadata string"))?.into(),
        V::Array(v)=>serde_json::Value::Array(v.iter().map(metadata_json).collect::<io::Result<_>>()?),
        V::Map(v)=>{let mut result=serde_json::Map::new();for (k,v) in v {
            let key=k.as_str().ok_or_else(||invalid("metadata map key"))?;
            if result.insert(key.into(),metadata_json(v)?).is_some(){return Err(invalid("duplicate metadata field"));}
        }serde_json::Value::Object(result)},
        _=>return Err(invalid("opaque scheduler metadata cannot enter native lifecycle")),
    })
}
fn portable_metadata(value: &Value) -> bool {
    match value {
        Value::Nil | Value::Boolean(_) | Value::Integer(_) => true,
        Value::String(value) => value.as_str().is_some(),
        Value::F32(value) => value.is_finite(),
        Value::F64(value) => value.is_finite(),
        Value::Array(values) => values.iter().all(portable_metadata),
        Value::Map(values) => {
            let mut seen = std::collections::BTreeSet::new();
            values.iter().all(|(key, value)| {
                key.as_str().is_some_and(|key| seen.insert(key)) && portable_metadata(value)
            })
        }
        Value::Binary(_) | Value::Ext(_, _) => false,
    }
}
pub fn response(bytes: &[u8], rid: &str) -> io::Result<(Value, bool)> {
    let (value, rows) = batch_response(bytes)?;
    if rows.len() != 1 || rows[0].0 != rid {
        return Err(invalid("response request identity mismatch"));
    }
    Ok((value, rows[0].2))
}

fn valid_token_buffer_len(value: &Value) -> Option<usize> {
    let Value::Ext(1, data) = value else {
        return None;
    };
    if data.len() < 6 {
        return None;
    }
    let metadata = u32::from_be_bytes(data[..4].try_into().unwrap()) as usize;
    if metadata != 2 || data[4] != 0xa1 {
        return None;
    }
    let width = match data[5] {
        b'i' | b'I' => 4,
        b'q' | b'Q' => 8,
        _ => return None,
    };
    let payload = data.len() - 6;
    (payload % width == 0).then_some(payload / width)
}
fn valid_finish(value: &Value) -> bool {
    let Some(fields) = value.as_map() else {
        return false;
    };
    let mut keys = std::collections::BTreeSet::new();
    if fields
        .iter()
        .any(|(key, _)| key.as_str().is_none_or(|key| !keys.insert(key)))
    {
        return false;
    }
    let get = |name: &str| {
        fields
            .iter()
            .find(|(key, _)| key.as_str() == Some(name))
            .map(|(_, value)| value)
    };
    match get("type").and_then(Value::as_str) {
        Some("length") => get("length").and_then(Value::as_u64).is_some(),
        Some("stop") => get("matched").is_some_and(|value| {
            value.as_str().is_some()
                || value.as_i64().is_some()
                || value
                    .as_array()
                    .is_some_and(|items| items.iter().all(|item| item.as_i64().is_some()))
        }),
        Some("abort") => {
            get("message").and_then(Value::as_str).is_some()
                && get("status_code").is_none_or(|value| value.is_nil() || value.as_u64().is_some())
                && get("err_type").is_none_or(|value| value.is_nil() || value.as_str().is_some())
        }
        _ => false,
    }
}

/// Typed JSON metadata is permitted on the scheduler boundary; Python pickle
/// objects are never reconstructed or executed by the native frontend.
pub fn json_value(value: serde_json::Value) -> Value {
    match value {
        serde_json::Value::Null => Value::Nil,
        serde_json::Value::Bool(value) => value.into(),
        serde_json::Value::Number(value) => {
            if let Some(value) = value.as_i64() {
                value.into()
            } else if let Some(value) = value.as_u64() {
                value.into()
            } else {
                value.as_f64().expect("JSON number").into()
            }
        }
        serde_json::Value::String(value) => value.into(),
        serde_json::Value::Array(values) => {
            Value::Array(values.into_iter().map(json_value).collect())
        }
        serde_json::Value::Object(values) => Value::Map(
            values
                .into_iter()
                .map(|(key, value)| (key.into(), json_value(value)))
                .collect(),
        ),
    }
}

fn json_object_ref(values: &serde_json::Map<String, serde_json::Value>) -> Value {
    Value::Map(
        values
            .iter()
            .map(|(key, value)| (key.as_str().into(), json_value_ref(value)))
            .collect(),
    )
}

/// The wire still owns every string and collection after projection. Borrowing
/// here only removes the intermediate JSON copy; it grants no new authority.
fn json_value_ref(value: &serde_json::Value) -> Value {
    match value {
        serde_json::Value::Null => Value::Nil,
        serde_json::Value::Bool(value) => (*value).into(),
        serde_json::Value::Number(value) => {
            if let Some(value) = value.as_i64() {
                value.into()
            } else if let Some(value) = value.as_u64() {
                value.into()
            } else {
                value.as_f64().expect("JSON number").into()
            }
        }
        serde_json::Value::String(value) => value.as_str().into(),
        serde_json::Value::Array(values) => {
            Value::Array(values.iter().map(json_value_ref).collect())
        }
        serde_json::Value::Object(values) => json_object_ref(values),
    }
}

#[cfg(test)]
mod projection_tests {
    use super::*;
    use serde_json::json;

    fn old_projection(values: &Option<serde_json::Map<String, serde_json::Value>>) -> Value {
        json_value(serde_json::to_value(values).unwrap())
    }

    #[test]
    fn borrowed_metadata_has_identical_messagepack_bytes_and_keeps_input_owned() {
        let mut values = json!({"unicode":"页🙂", "nested":[null,true,false,[],{},
            {"signed":i64::MIN,"unsigned":u64::MAX,"zero":-0.0,"float":1.25}],
            "capabilities":[{"owner":{"epoch":u64::MAX,"id":17},"request":19,"operation":23}],
            "null":null,
            "float_boundaries":[f64::MIN,f64::MAX,f64::MIN_POSITIVE,f64::from_bits(1)]})
        .as_object()
        .unwrap()
        .clone();
        for value in [None, Some(serde_json::Map::new()), Some(values.clone())] {
            assert_eq!(
                encode(old_projection(&value)).unwrap(),
                encode(value.as_ref().map_or(Value::Nil, json_object_ref)).unwrap()
            );
        }
        let wire = json_object_ref(&values);
        let original = encode(wire.clone()).unwrap();
        values.clear();
        assert_eq!(encode(wire).unwrap(), original);
    }

    #[test]
    fn entire_request_retains_original_metadata_column() {
        let mut request = crate::tests::request();
        for info in [
            None,
            Some(serde_json::Map::new()),
            Some(
                json!({
            "resources":{"slots_by_pool":{"a":[1,7,9],"b":[8,3,6]}},
            "native_activation_fences":[{"capabilities":"[{\"operation\":23}]"}],
            "mixed":[-1,0,u64::MAX,0.125,-0.0,true,null,"页"]})
                .as_object()
                .unwrap()
                .clone(),
            ),
        ] {
            request.options = Some(crate::request::SchedulerOptions {
                input_extra_infos: info.clone(),
                ..Default::default()
            });
            let actual = super::request(&request, None).unwrap();
            let mut expected = rmpv::decode::read_value(&mut actual.as_slice()).unwrap();
            let Value::Array(fields) = &mut expected else {
                panic!("request array absent")
            };
            fields[54] = old_projection(&info);
            assert_eq!(actual, encode(expected).unwrap());
        }
    }

    fn fixture(
        components: usize,
        pages: usize,
        spans: usize,
    ) -> serde_json::Map<String, serde_json::Value> {
        let slots = (0..components)
            .map(|index| {
                (
                    format!("pool-{index}"),
                    json!((0..pages).collect::<Vec<_>>()),
                )
            })
            .collect::<serde_json::Map<_, _>>();
        let caps = (0..components).map(|index|json!({"owner":{"epoch":u64::MAX,"id":17},"request":19,
            "operation":23+index,"participant":{"rank":0,"component":index},"pool":format!("pool-{index}")})).collect::<Vec<_>>();
        json!({"resources":{"slots_by_pool":slots},"native_forward_handoffs":(0..spans).map(|span|json!({
            "authority":serde_json::to_string(&json!({"branches":(0..components).map(|index|json!({"branch":index,
                "assignment":{"read_slots":[],"cow_slot":null,"private_slots":(0..16).collect::<Vec<_>>()}})).collect::<Vec<_>>()})).unwrap(),
            "first":span*16,"slots":(0..16).collect::<Vec<_>>()})).collect::<Vec<_>>(),
            "capabilities_by_consumer":[caps],"history":[null,true,false,-0.0,1.25]}).as_object().unwrap().clone()
    }

    #[test]
    #[ignore = "CPU-only production projection benchmark; run without model traffic"]
    fn borrowed_metadata_cpu_benchmark() {
        use std::{hint::black_box, time::Instant};
        for (components, pages, spans) in [
            (1, 8, 1),
            (16, 16, 1),
            (96, 16, 1),
            (96, 32, 2),
            (96, 51, 3),
        ] {
            let value = Some(fixture(components, pages, spans));
            let expected = encode(old_projection(&value)).unwrap();
            assert_eq!(
                expected,
                encode(json_object_ref(value.as_ref().unwrap())).unwrap()
            );
            let iterations = if components == 1 { 5000 } else { 500 };
            let mut samples = [Vec::new(), Vec::new()];
            for trial in 0..5 {
                for offset in 0..2 {
                    let which = (trial + offset) % 2;
                    let began = Instant::now();
                    for _ in 0..iterations {
                        let projected = if which == 0 {
                            old_projection(black_box(&value))
                        } else {
                            json_object_ref(black_box(value.as_ref().unwrap()))
                        };
                        black_box(encode(projected).unwrap());
                    }
                    samples[which]
                        .push(began.elapsed().as_secs_f64() * 1e6 / f64::from(iterations));
                }
            }
            samples
                .iter_mut()
                .for_each(|values| values.sort_by(f64::total_cmp));
            eprintln!(
                "WIRE_JSON_PROJECTION {}",
                json!({"components":components,"pages":pages,"spans":spans,
                "wire_bytes":expected.len(),"old_us":samples[0][2],"borrowed_us":samples[1][2],
                "reduction_pct":100.0*(1.0-samples[1][2]/samples[0][2])})
            );
        }
    }
}
