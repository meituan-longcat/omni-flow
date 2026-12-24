//! SGLang correlated control envelopes. Physical replies are validated without
//! Python; opaque per-worker business results remain owned bytes.
use omni_flow_data_flow_v2::types::{DataFlowError, Result};
use rmpv::Value;
use std::io::Cursor;

/// A local adapter uses the same control envelopes and original resource
/// owner as the remote transport. Its reply must follow actual physical drain.
pub trait LocalControl: Send + Sync + 'static {
    fn request(&self, payload: Vec<u8>, participants: Option<Vec<u64>>) ->
        std::pin::Pin<Box<dyn std::future::Future<Output = std::result::Result<Vec<(u64, Vec<u8>)>, String>> + Send>>;
}
#[derive(Clone)]
pub enum ControlTransport {
    Remote(omni_native_runtime::io::correlated_rpc::RpcHandle),
    Local(std::sync::Arc<dyn LocalControl>),
}
impl From<omni_native_runtime::io::correlated_rpc::RpcHandle> for ControlTransport {
    fn from(value: omni_native_runtime::io::correlated_rpc::RpcHandle) -> Self { Self::Remote(value) }
}
impl ControlTransport {
    pub fn same_owner(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Remote(a), Self::Remote(b)) => a.same_owner(b),
            (Self::Local(a), Self::Local(b)) => std::sync::Arc::ptr_eq(a, b),
            _ => false,
        }
    }
    pub async fn request(&self, payload: Vec<u8>) -> std::result::Result<Vec<u8>, String> {
        match self {
            Self::Remote(rpc) => rpc.request(payload).await,
            Self::Local(owner) => {
                let mut replies = owner.request(payload, None).await?;
                if replies.len() != 1 || replies[0].0 != 0 { return Err("local control reply coverage differs".into()); }
                Ok(replies.remove(0).1)
            }
        }
    }
    pub async fn request_group(&self, payload: Vec<u8>, participants: Vec<u64>) -> std::result::Result<Vec<(u64,Vec<u8>)>,String> {
        match self {
            Self::Remote(rpc) => rpc.request_group(payload, participants).await,
            Self::Local(owner) => {
                let replies = owner.request(payload, Some(participants.clone())).await?;
                let expected = participants.iter().copied().collect::<std::collections::BTreeSet<_>>();
                let actual = replies.iter().map(|(id,_)|*id).collect::<std::collections::BTreeSet<_>>();
                if expected.len()!=participants.len() || replies.len()!=participants.len() || expected!=actual {
                    return Err("local control reply participants differ".into());
                }
                Ok(replies)
            }
        }
    }
}

pub struct Reply {
    pub success: bool,
    pub message: String,
    pub stage_results: Option<Vec<Vec<u8>>>,
}

pub fn decode_reply(bytes: &[u8]) -> Result<Reply> {
    let invalid = || DataFlowError::Quarantined("invalid SGLang control reply envelope".into());
    let mut cursor = Cursor::new(bytes);
    let value = rmpv::decode::read_value(&mut cursor).map_err(|_| invalid())?;
    if cursor.position() != bytes.len() as u64 {
        return Err(invalid());
    }
    let fields = value.as_array().ok_or_else(invalid)?;
    if !(5..=6).contains(&fields.len())
        || fields[0].as_str() != Some("RpcReqOutput")
        || !fields[1..3]
            .iter()
            .all(|v| v.is_nil() || v.as_str().is_some())
    {
        return Err(invalid());
    }
    let success = fields[3].as_bool().ok_or_else(invalid)?;
    let message = fields[4].as_str().ok_or_else(invalid)?.to_owned();
    let stage_results = match fields.get(5) {
        None | Some(Value::Nil) => None,
        Some(Value::Array(values)) => Some(
            values
                .iter()
                .map(|v| match v {
                    Value::Binary(bytes) => Ok(bytes.clone()),
                    _ => Err(invalid()),
                })
                .collect::<Result<Vec<_>>>()?,
        ),
        _ => return Err(invalid()),
    };
    Ok(Reply {
        success,
        message,
        stage_results,
    })
}

/// Decode every participant before reporting a settled worker failure. An
/// invalid later reply must never be hidden by an earlier business error.
pub fn confirm_replies(replies: &[Vec<u8>]) -> Result<()> {
    if replies.is_empty() {
        return Err(DataFlowError::Quarantined(
            "missing SGLang control replies".into(),
        ));
    }
    let mut failures = Vec::new();
    for bytes in replies {
        let reply = decode_reply(bytes)?;
        if !reply.success {
            failures.push(reply.message);
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(DataFlowError::OperationFailed(failures.join("; ")))
    }
}

/// SGLang direct-forward numerical contract. The prepared-layout form borrows
/// an already declared layout and must not override any of its fields. This is
/// adapter validation only; capabilities retain their original MM authority.
pub fn validate_external_forward(parameters:&serde_json::Map<String,serde_json::Value>)->Result<()> {
    use serde_json::Value as Json;
    let invalid=|message:&str|DataFlowError::Invalid(format!("external forward: {message}"));
    let spec=parameters.get("spec").and_then(Json::as_object)
        .ok_or_else(||invalid("spec must be an object"))?;
    for name in ["input_ids_meta","slot_ids_meta","output_meta"] {
        if !spec.get(name).is_some_and(Json::is_object) {
            return Err(invalid("input, slot and output tensor metadata must be objects"));
        }
    }
    if spec.get("output_rank").is_some_and(|value|value.as_u64().is_none()) {
        return Err(invalid("output rank must be a nonnegative integer"));
    }
    let retained=match spec.get("native_kv_retained") {
        None=>false,Some(value)=>value.as_bool().ok_or_else(||invalid("native KV retention must be a boolean"))?,
    };
    let capabilities=spec.get("native_kv_capabilities").filter(|value|!value.is_null());
    let capabilities=match capabilities {
        None=>false,Some(value)=>!value.as_array().ok_or_else(||invalid("KV capabilities must be an array"))?.is_empty(),
    };
    let workspaces=spec.get("native_kv_workspaces").filter(|value|!value.is_null());
    if let Some(value)=workspaces {
        if value.as_array().is_none_or(Vec::is_empty) || !retained || capabilities {
            return Err(invalid("prepared KV requires exclusive retained workspace references"));
        }
    }
    if retained && !capabilities && workspaces.is_none() {
        return Err(invalid("retained KV requires original capabilities"));
    }
    if capabilities && spec.get("native_kv_slot_bindings").is_none_or(Json::is_null) {
        return Err(invalid("native KV requires per-rank slot bindings"));
    }
    const LAYOUT: &[&str] = crate::hyperparams::FORWARD_LAYOUT_FIELDS;
    if let Some(index)=spec.get("prepared_layout_index").filter(|value|!value.is_null()) {
        if index.as_u64().is_none() || workspaces.is_none() {
            return Err(invalid("prepared layout requires a nonnegative index and original workspace"));
        }
        if LAYOUT.iter().any(|name|spec.contains_key(*name)) || spec.contains_key("native_kv_slot_bindings") {
            return Err(invalid("prepared forward cannot override its declared layout"));
        }
        return Ok(());
    }
    let mode=spec.get("forward_mode").and_then(Json::as_str)
        .filter(|mode|matches!(*mode,"extend"|"decode"))
        .ok_or_else(||invalid("forward mode must be extend or decode"))?;
    if spec.get("capture_hidden_mode").is_some_and(|value|!matches!(value.as_str(),Some("all"|"last"))) {
        return Err(invalid("capture hidden mode must be all or last"));
    }
    let batch=spec.get("batch_size").and_then(Json::as_u64).filter(|count|*count>0)
        .ok_or_else(||invalid("batch size must be a positive integer"))?;
    let rows=|name:&str|->Result<Vec<u64>> {
        let values=spec.get(name).and_then(Json::as_array)
            .filter(|values|values.len() as u64==batch).ok_or_else(||invalid("row count differs from batch size"))?;
        values.iter().map(|value|value.as_u64().ok_or_else(||invalid("row lengths and indices must be nonnegative integers"))).collect()
    };
    let lengths=rows("seq_lens")?;let prefixes=rows("extend_prefix_lens")?;
    let extends=rows("extend_seq_lens")?;let indices=rows("req_pool_indices")?;
    if indices.iter().collect::<std::collections::BTreeSet<_>>().len()!=indices.len() {
        return Err(invalid("request pool indices must be unique within a batch"));
    }
    for ((length,prefix),extend) in lengths.iter().zip(&prefixes).zip(&extends) {
        if *length==0 || *extend==0 || prefix.checked_add(*extend)!=Some(*length)
            || (mode=="decode" && *extend!=1) {
            return Err(invalid("sequence/prefix/extend lengths disagree with forward mode"));
        }
    }
    let has_prefix=prefixes.iter().any(|prefix|*prefix!=0);
    if has_prefix!=spec.get("prefix_slot_ids_meta").is_some_and(|value|!value.is_null()) {
        return Err(invalid("prefix lengths and prefix slot metadata disagree"));
    }
    Ok(())
}

/// Construct the scheduler packet from already packed tensor descriptors.
/// This consumes metadata only: the original workspace retains all grants and
/// the control owner still joins every worker before its caller can reuse it.
fn assemble_external_forward(parameters: &mut serde_json::Map<String, serde_json::Value>) -> Result<()> {
    use serde_json::{Map, Value as Json};
    let Some(packed) = parameters.remove("packed_inputs") else { return Ok(()); };
    let invalid = |message: &str| DataFlowError::Invalid(format!("external forward: {message}"));
    if parameters.contains_key("spec") {
        return Err(invalid("packed inputs and a scheduler spec are mutually exclusive"));
    }
    let Json::Object(mut packed) = packed else { return Err(invalid("packed inputs must be an object")); };
    let mut spec = Map::new();
    for (source, target) in [("input_ids", "input_ids_meta"), ("slot_ids", "slot_ids_meta"),
        ("extras", "model_extras"), ("input_embeds", "input_embeds_meta"),
        ("prefix_slot_ids", "prefix_slot_ids_meta")] {
        spec.insert(target.into(), packed.remove(source).ok_or_else(|| invalid("packed tensor field is absent"))?);
    }
    if !packed.is_empty() { return Err(invalid("unexpected packed tensor fields")); }
    for field in ["output_meta", "forward_mode", "seq_lens", "extend_seq_lens",
        "extend_prefix_lens", "req_pool_indices", "capture_hidden_mode", "rid",
        "output_rank", "native_kv_workspaces", "native_kv_retained", "native_kv_slot_bindings"] {
        spec.insert(field.into(), parameters.remove(field).ok_or_else(|| invalid("forward argument is absent"))?);
    }
    let batch = spec["seq_lens"].as_array().ok_or_else(|| invalid("sequence lengths must be an array"))?.len();
    spec.insert("batch_size".into(), Json::from(batch));
    spec.insert("native_kv_capabilities".into(), Json::Array(Vec::new()));
    spec.insert("prepared_layout_index".into(), Json::Null);
    if parameters.keys().any(|key| !matches!(key.as_str(), "declared_layouts" | "declared_slot_bindings")) {
        return Err(invalid("unexpected forward arguments"));
    }
    parameters.insert("spec".into(), Json::Object(spec));
    Ok(())
}

/// Lower a prepared forward against its startup declarations before encoding.
/// These adapter-only fields never reach SGLang and do not own MM resources.
fn lower_external_forward(parameters: &mut serde_json::Map<String, serde_json::Value>) -> Result<()> {
    use serde_json::Value as Json;
    let layouts = parameters.remove("declared_layouts");
    let bindings = parameters.remove("declared_slot_bindings");
    let Some(layouts) = layouts else { return Ok(()); };
    let invalid = |message: &str| DataFlowError::Invalid(format!("external forward: {message}"));
    let layouts = layouts.as_array().ok_or_else(|| invalid("declared layouts must be an array"))?;
    // Validate the full call before dropping its layout fields. Otherwise a
    // malformed caller could bypass numerical validation using a valid index.
    validate_external_forward(parameters)?;
    if layouts.is_empty() { return Ok(()); }
    let spec = parameters.get_mut("spec").and_then(Json::as_object_mut)
        .ok_or_else(|| invalid("spec must be an object"))?;
    const FIELDS: &[&str] = crate::hyperparams::FORWARD_LAYOUT_FIELDS;
    if spec.get("prepared_layout_index").is_some_and(|v| !v.is_null()) {
        return Err(invalid("caller cannot select a prepared layout index"));
    }
    let index = layouts.iter().position(|layout| layout.as_object().is_some_and(|layout|
        FIELDS.iter().all(|field| layout.get(*field).is_some() && layout.get(*field) == spec.get(*field))))
        .ok_or_else(|| invalid("forward layout was not declared before execution"))?;
    if spec.get("native_kv_slot_bindings").unwrap_or(&Json::Null) != bindings.as_ref().unwrap_or(&Json::Null) {
        return Err(invalid("prepared forward slot bindings changed"));
    }
    for field in FIELDS { spec.remove(*field); }
    spec.remove("native_kv_slot_bindings");
    spec.insert("prepared_layout_index".into(), Json::from(index));
    Ok(())
}

/// Both scheduler-backed and independent resident workers consume the same
/// prepared-forward declaration. Only their transport envelopes differ.
fn prepared_forward(mut parameters: serde_json::Map<String, serde_json::Value>)
    -> Result<serde_json::Map<String, serde_json::Value>> {
    assemble_external_forward(&mut parameters)?;
    lower_external_forward(&mut parameters)?;
    validate_external_forward(&parameters)?;
    Ok(parameters)
}
pub fn resident_forward_command(parameters: serde_json::Map<String, serde_json::Value>) -> Result<Vec<u8>> {
    Ok(serde_json::to_vec(&serde_json::json!({"version":1,"command":"forward",
        "arguments":prepared_forward(parameters)?}))?)
}

/// Address-free JSON parameters mirror RpcReqInput, including nested native
/// grants/layouts. Python objects and executable serialization are not accepted.
pub fn encode_request(
    method: &str,
    mut parameters: serde_json::Map<String, serde_json::Value>,
    stage_local: bool,
) -> Result<Vec<u8>> {
    if method.is_empty() {
        return Err(DataFlowError::Invalid("empty control method".into()));
    }
    if method=="external_forward" {
        parameters=prepared_forward(parameters)?;
    }
    let params = parameters.into_iter().map(|(key,value)|
        (key.into(), crate::wire::json_value(value))).collect();
    let wire = Value::Array(vec![
        "RpcReqInput".into(),
        Value::Nil,
        Value::Nil,
        method.into(),
        Value::Map(params),
        Value::Nil,
        stage_local.into(),
    ]);
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, &wire)
        .map_err(|e| DataFlowError::Invalid(e.to_string()))?;
    Ok(bytes)
}

/// All physical envelopes are validated before opaque business values are
/// decoded by the caller. Keep settled failures alongside successful payloads:
/// a failure must not hide a malformed business payload from another worker.
pub struct Outcome {
    pub results: Vec<(u64, Option<Vec<Vec<u8>>>)>,
    pub failure: Option<String>,
}
#[derive(Clone)]
pub struct ControlClient {
    rpc: ControlTransport,
    participants: Option<Vec<u64>>,
    tp_size: usize,
}
impl ControlClient {
    pub fn new(
        rpc: impl Into<ControlTransport>,
        participants: Option<Vec<u64>>,
        tp_size: usize,
    ) -> Result<Self> {
        if tp_size == 0
            || participants.as_ref().is_some_and(|ids| {
                ids.is_empty()
                    || ids.len() > 256
                    || ids.iter().any(|id| *id > u32::MAX as u64)
                    || ids.iter().collect::<std::collections::BTreeSet<_>>().len() != ids.len()
            })
        {
            return Err(DataFlowError::Invalid(
                "invalid control participant geometry".into(),
            ));
        }
        Ok(Self {
            rpc: rpc.into(),
            participants,
            tp_size,
        })
    }
    /// Bind writer cleanup to this same startup roster and TP reply contract.
    /// The producer remains the sole authority for its physical resource fence.
    pub fn writer_retirement(
        &self, guard: omni_flow_data_flow_v2::sdk::forward_owner::ProducerGuard,
    ) -> Result<crate::retirement::Retirement> {
        crate::retirement::Retirement::for_writer_with_tp_size(
            self.rpc.clone(), self.participants.clone(), self.tp_size, guard)
    }
    /// Actor validates the original participant roster before any decoding.
    /// Returned bytes are business results, never a substitute for an IO fence.
    pub async fn exchange(
        &self,
        method: &str,
        parameters: serde_json::Map<String, serde_json::Value>,
    ) -> Result<Vec<(u64, Option<Vec<Vec<u8>>>)>> {
        let outcome=self.exchange_outcome(method,parameters).await?;
        match outcome.failure {
            Some(message)=>Err(DataFlowError::OperationFailed(message)),
            None=>Ok(outcome.results),
        }
    }
    /// Prepare every worker against the original workspace capabilities. A
    /// settled worker failure must release successful peers before returning;
    /// lost/invalid replies never authorize retiring parent allocations.
    pub async fn prepare_external_workspace(
        &self, parameters:serde_json::Map<String,serde_json::Value>,
    )->Result<()> {
        let capabilities=parameters.get("capabilities_by_consumer")
            .filter(|value|value.as_array().is_some_and(|rows|!rows.is_empty()
                && rows.len()<=256 && rows.iter().all(|row|row.as_array().is_some_and(|caps|!caps.is_empty()))))
            .ok_or_else(||DataFlowError::Invalid("external workspace requires original consumer capabilities".into()))?.clone();
        match self.exchange("external_workspace_prepare",parameters).await {
            Ok(_)=>Ok(()),
            Err(DataFlowError::OperationFailed(failure))=>{
                let rollback=serde_json::Map::from_iter([("capabilities_by_consumer".into(),capabilities)]);
                match self.exchange("external_workspace_release",rollback).await {
                    Ok(_)=>Err(DataFlowError::OperationFailed(failure)),
                    Err(cleanup)=>Err(DataFlowError::Quarantined(format!("{failure}; external workspace rollback unconfirmed: {cleanup}"))),
                }
            },
            Err(error)=>Err(error),
        }
    }
    pub async fn exchange_outcome(
        &self,
        method: &str,
        parameters: serde_json::Map<String, serde_json::Value>,
    ) -> Result<Outcome> {
        let payload = encode_request(method, parameters, self.participants.is_some())?;
        self.exchange_payload_outcome(payload).await
    }
    /// Shared physical reply validation for startup-bound control envelopes.
    pub(crate) async fn exchange_payload_outcome(&self, payload: Vec<u8>) -> Result<Outcome> {
        let responses = match &self.participants {
            Some(ids) => self.rpc.request_group(payload, ids.clone()).await,
            None => self
                .rpc
                .request(payload)
                .await
                .map(|bytes| vec![(0, bytes)]),
        }
        .map_err(DataFlowError::Quarantined)?;
        let mut results = Vec::new();
        let mut failures = Vec::new();
        for (participant, bytes) in responses {
            let reply = decode_reply(&bytes)?;
            if !reply.success {
                failures.push(format!("stage {participant}: {}", reply.message));
                continue;
            }
            if self.participants.is_some()
                && reply
                    .stage_results
                    .as_ref()
                    .is_none_or(|v| v.len() != self.tp_size)
            {
                return Err(DataFlowError::Quarantined(
                    "control reply TP coverage differs from engine".into(),
                ));
            }
            results.push((participant, reply.stage_results));
        }
        results.sort_by_key(|(participant,_)|*participant);
        Ok(Outcome {results, failure:(!failures.is_empty()).then(||failures.join("; "))})
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn reply(success: bool) -> Vec<u8> {
        let mut bytes = Vec::new();
        rmpv::encode::write_value(
            &mut bytes,
            &Value::Array(vec![
                "RpcReqOutput".into(),
                Value::Nil,
                Value::Nil,
                success.into(),
                "worker result".into(),
                Value::Nil,
            ]),
        )
        .unwrap();
        bytes
    }
    #[test]
    fn external_forward_lengths_and_prepared_layout_match_worker_contract() {
        let valid=serde_json::json!({"spec":{"input_ids_meta":{},"slot_ids_meta":{},"output_meta":{},
            "forward_mode":"extend","batch_size":2,"seq_lens":[3,5],"extend_seq_lens":[3,2],
            "extend_prefix_lens":[0,3],"req_pool_indices":[0,1],"prefix_slot_ids_meta":{}}});
        let encode=|value:&serde_json::Value|encode_request("external_forward",value.as_object().unwrap().clone(),false);
        assert!(encode(&valid).is_ok());
        for (field,value) in [("batch_size",serde_json::json!(true)),("seq_lens",serde_json::json!([3])),
            ("extend_seq_lens",serde_json::json!([3,1])),("req_pool_indices",serde_json::json!([0,0])),
            ("forward_mode",serde_json::json!("decode")),("prefix_slot_ids_meta",serde_json::Value::Null),
            ("native_kv_retained",serde_json::json!(true)),("output_rank",serde_json::json!(false))] {
            let mut bad=valid.clone();bad["spec"][field]=value;assert!(encode(&bad).is_err(),"{field}");
        }
        let mut decode=valid.clone();decode["spec"]["forward_mode"]="decode".into();
        decode["spec"]["extend_seq_lens"]=serde_json::json!([1,1]);
        decode["spec"]["extend_prefix_lens"]=serde_json::json!([2,4]);
        assert!(encode(&decode).is_ok());
        let mut prepared=serde_json::json!({"spec":{"input_ids_meta":{},"slot_ids_meta":{},"output_meta":{},
            "prepared_layout_index":0,"native_kv_retained":true,"native_kv_workspaces":[{}]}});
        assert!(encode(&prepared).is_ok());
        prepared["spec"]["seq_lens"]=serde_json::json!([3]);assert!(encode(&prepared).is_err());
        prepared["spec"].as_object_mut().unwrap().remove("seq_lens");
        prepared["spec"]["prepared_layout_index"]=true.into();assert!(encode(&prepared).is_err());
        let mut overflow=valid;overflow["spec"]["seq_lens"]=serde_json::json!([3,u64::MAX]);
        overflow["spec"]["extend_prefix_lens"]=serde_json::json!([0,u64::MAX]);
        assert!(encode(&overflow).is_err());
    }
    #[test]
    fn prepared_forward_lowering_consumes_only_adapter_declarations() {
        let layout = serde_json::json!({"forward_mode":"extend","batch_size":1,
            "seq_lens":[3],"extend_seq_lens":[3],"extend_prefix_lens":[0],
            "req_pool_indices":[0],"capture_hidden_mode":"all"});
        let mut spec = layout.as_object().unwrap().clone();
        spec.extend(serde_json::json!({"input_ids_meta":{},"slot_ids_meta":{},"output_meta":{},
            "native_kv_retained":true,"native_kv_workspaces":[{}],"native_kv_slot_bindings":null})
            .as_object().unwrap().clone());
        let source = serde_json::json!({"spec":spec,"declared_layouts":[layout],"declared_slot_bindings":null});
        let mut params = source.as_object().unwrap().clone();
        lower_external_forward(&mut params).unwrap();
        validate_external_forward(&params).unwrap();
        assert_eq!(params.len(), 1);
        assert_eq!(params["spec"]["prepared_layout_index"], 0);
        assert!(params["spec"].get("seq_lens").is_none());
        assert!(params["spec"].get("native_kv_slot_bindings").is_none());
        let resident:serde_json::Value=serde_json::from_slice(&resident_forward_command(
            source.as_object().unwrap().clone()).unwrap()).unwrap();
        assert_eq!(resident["version"],1);
        assert_eq!(resident["command"],"forward");
        assert_eq!(resident["arguments"],serde_json::Value::Object(params.clone()));
        for (field, value) in [("seq_lens",serde_json::json!([4])),
            ("native_kv_slot_bindings",serde_json::json!({"page_size":16})),
            ("prepared_layout_index",serde_json::json!(0))] {
            let mut bad = source.clone();
            bad["spec"][field] = value;
            assert!(resident_forward_command(bad.as_object().unwrap().clone()).is_err(), "{field}");
            assert!(lower_external_forward(bad.as_object_mut().unwrap()).is_err(), "{field}");
        }
        let mut undeclared = source.clone();
        undeclared["declared_layouts"][0]["capture_hidden_mode"] = "last".into();
        assert!(lower_external_forward(undeclared.as_object_mut().unwrap()).is_err());
    }
    #[test]
    fn malformed_later_participant_overrides_settled_failure() {
        assert!(matches!(
            confirm_replies(&[reply(false), vec![0xc0]]),
            Err(DataFlowError::Quarantined(_))
        ));
        assert!(matches!(
            confirm_replies(&[reply(false), reply(true)]),
            Err(DataFlowError::OperationFailed(_))
        ));
    }
    #[test]
    fn trailing_data_cannot_confirm_physical_reply() {
        let mut bytes = reply(true);
        bytes.push(0xc0);
        assert!(matches!(
            decode_reply(&bytes),
            Err(DataFlowError::Quarantined(_))
        ));
    }
    #[test]
    fn native_request_preserves_scalar_policy_and_transport_owned_correlation() {
        let parameters =
            serde_json::json!({"ticket":"original","count":3,"enabled":true,"limit":null})
                .as_object()
                .unwrap()
                .clone();
        let bytes = encode_request("prepare", parameters, true).unwrap();
        let value = rmpv::decode::read_value(&mut Cursor::new(&bytes)).unwrap();
        let fields = value.as_array().unwrap();
        assert_eq!(fields.len(), 7);
        assert_eq!(fields[0].as_str(), Some("RpcReqInput"));
        assert!(fields[5].is_nil());
        assert_eq!(fields[6].as_bool(), Some(true));
        let nested=serde_json::json!({"spec":{"input_ids_meta":{},"slot_ids_meta":{},"output_meta":{},"forward_mode":"extend","batch_size":1,
            "seq_lens":[3],"extend_seq_lens":[3],"extend_prefix_lens":[0],"req_pool_indices":[0],"extras":{"flag":true,
            "absent":null,"label":"原始","slot":18446744073709551615u64}}});
        let bytes=encode_request("external_forward",nested.as_object().unwrap().clone(),false).unwrap();
        let decoded=rmpv::decode::read_value(&mut Cursor::new(bytes)).unwrap();
        assert_eq!(decoded.as_array().unwrap()[4],crate::wire::json_value(nested));
        assert!(encode_request("",Default::default(),false).is_err());
    }
}
