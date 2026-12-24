//! Scheduler options with an explicit positional wire contract. Model tensor
//! payloads use native capabilities; no Python object is serialized here.
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Model-owned input namespace, independent of the output sampling vocabulary.
/// Empty ranges retain ordinary vocabulary validation for native SDK callers.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct InputTokenDomain {
    pub ranges: Vec<(u32, u32)>,
}
impl InputTokenDomain {
    pub fn validate(&self, vocab_size: u32) -> std::io::Result<()> {
        let mut previous = 0;
        if vocab_size == 0 || vocab_size > (1u32 << 31) || self.ranges.len() > 64 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid input token domain"));
        }
        for &(start, end) in &self.ranges {
            if start < previous || start >= end || end > (1u32 << 31) {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid input token range"));
            }
            previous = end;
        }
        if self.ranges.first().is_some_and(|&(start, end)| start != 0 || end < vocab_size) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "input domain excludes output vocabulary"));
        }
        Ok(())
    }
    pub fn contains(&self, id: i32, vocab_size: u32) -> bool {
        id >= 0 && if self.ranges.is_empty() { (id as u32) < vocab_size }
        else { self.ranges.iter().any(|&(start, end)| start <= id as u32 && (id as u32) < end) }
    }
}

/// Byte-only native embedding service request. Resources, serving revision and
/// replica roster are bound at startup, never supplied by business metadata.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingInput {
    pub version:u32,
    pub request:String,
    #[serde(default)] pub session:Option<String>,
    pub rows:Vec<Vec<i32>>,
    #[serde(default)] pub aux:Map<String,Value>,
    #[serde(default)] pub declaration:Option<EmbeddingDeclaration>,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingDeclaration {
    pub names:Vec<String>,
    pub specs:Vec<omni_flow_data_flow_v2::tmp_param::TensorSpec>,
}

impl EmbeddingInput {
    /// Await the original resource transaction over the shared native ABI.
    /// Structured MM failures (including quarantine) retain their error kind.
    pub async fn execute(&self,service:&std::sync::Arc<omni_native_runtime::service_abi::NativeService>)
        ->omni_flow_data_flow_v2::Result<Value> {
        use omni_flow_data_flow_v2::DataFlowError;
        #[derive(Deserialize)]
        #[serde(tag="status",rename_all="snake_case")]
        enum Reply {Ok {data:Value},Error {kind:String,message:String}}
        let bytes=serde_json::to_vec(self)?;
        let reply=service.call(&bytes).await.ok_or(DataFlowError::Stopping)?
            .map_err(DataFlowError::Transfer)?;
        match serde_json::from_slice(&reply)? {
            Reply::Ok {data}=>Ok(data),
            Reply::Error {kind,message}=>Err(DataFlowError::from_wire(&kind,message)),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SchedulerOptions {
    #[serde(default)]
    pub return_logprob: bool,
    #[serde(default = "logprob_start")]
    pub logprob_start_len: i64,
    #[serde(default)]
    pub top_logprobs_num: u32,
    pub token_ids_logprob: Option<Vec<u32>>,
    #[serde(default)]
    pub return_sampling_mask: bool,
    #[serde(default)]
    pub return_flat_raw_top_logprobs: bool,
    #[serde(default)]
    pub return_hidden_states: HiddenStates,
    #[serde(default)]
    pub return_routed_experts: bool,
    #[serde(default)]
    pub routed_experts_start_len: u32,
    #[serde(default)]
    pub return_indexer_topk: bool,
    pub session_id: Option<String>,
    pub lora_id: Option<String>,
    pub custom_logit_processor: Option<String>,
    pub bootstrap_host: Option<String>,
    pub bootstrap_port: Option<u16>,
    pub bootstrap_room: Option<u64>,
    pub bootstrap_pair_key: Option<String>,
    pub decode_tp_size: Option<u32>,
    pub disagg_prefill_dp_rank: Option<u32>,
    #[serde(default)]
    pub require_reasoning: bool,
    pub priority: Option<i64>,
    pub extra_key: Option<String>,
    #[serde(default)]
    pub no_logs: bool,
    #[serde(default)]
    pub return_bytes: bool,
    #[serde(default)]
    pub return_entropy: bool,
    pub cache_salt: Option<String>,
    /// Already processed multimodal input, owned by the native adapter. Tensor
    /// bytes never pass through JSON configuration or Python serialization.
    #[serde(skip)]
    pub mm_inputs: Option<crate::wire::MultimodalInput>,
    /// Address-free metadata for the registered native resource adapter.
    pub input_extra_infos: Option<Map<String, Value>>,
}
fn logprob_start() -> i64 {
    -1
}
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum HiddenStates {
    #[default]
    None,
    All,
    Last,
}

impl Default for SchedulerOptions {
    fn default() -> Self {
        Self {
            return_logprob: false,
            logprob_start_len: -1,
            top_logprobs_num: 0,
            token_ids_logprob: None,
            return_sampling_mask: false,
            return_flat_raw_top_logprobs: false,
            return_hidden_states: HiddenStates::None,
            return_routed_experts: false,
            routed_experts_start_len: 0,
            return_indexer_topk: false,
            session_id: None,
            lora_id: None,
            custom_logit_processor: None,
            bootstrap_host: None,
            bootstrap_port: None,
            bootstrap_room: None,
            bootstrap_pair_key: None,
            decode_tp_size: None,
            disagg_prefill_dp_rank: None,
            require_reasoning: false,
            priority: None,
            extra_key: None,
            no_logs: false,
            return_bytes: false,
            return_entropy: false,
            cache_salt: None,
            mm_inputs: None,
            input_extra_infos: None,
        }
    }
}

#[cfg(test)]
mod metadata_tests {
    use super::*;
    #[test]
    fn completion_metadata_is_required_and_captured_per_activation() {
        let fields=std::collections::BTreeMap::from([("sequence".into(),"done".into())]);
        assert!(completion_metadata(&fields,None).is_err());
        assert!(completion_metadata(&fields,Some(&Map::new())).is_err());
        assert!(completion_metadata(&Default::default(),None).unwrap().is_empty());
        let mut input=Map::from_iter([("sequence".into(),Value::from(17)),("private".into(),Value::from(99))]);
        let first=completion_metadata(&fields,Some(&input)).unwrap();
        input.insert("sequence".into(),Value::from(18));
        let second=completion_metadata(&fields,Some(&input)).unwrap();
        assert_eq!(first,Map::from_iter([("done".into(),Value::from(17))]));
        assert_eq!(second,Map::from_iter([("done".into(),Value::from(18))]));
    }
}

/// Capture scalar/JSON completion metadata before admitting scheduler work.
/// The lifecycle emits it only after its original physical completion fences.
pub fn completion_metadata(fields: &std::collections::BTreeMap<String, String>,
    input: Option<&Map<String, Value>>) -> std::io::Result<Map<String, Value>> {
    fields.iter().map(|(source, target)| {
        let value=input.and_then(|input| {
            if let Some(pointer)=source.strip_prefix('/') {
                let (root,rest)=pointer.split_once('/').map_or((pointer,None),|(root,rest)|(root,Some(rest)));
                let root=root.replace("~1","/").replace("~0","~");
                let value=input.get(&root)?;
                match rest {Some(rest)=>value.pointer(&format!("/{rest}")),None=>Some(value)}
            }else{input.get(source)}
        }).ok_or_else(||
            std::io::Error::new(std::io::ErrorKind::InvalidInput,
                format!("completion metadata source absent: {source}")))?;
        Ok((target.clone(),value.clone()))
    }).collect()
}

#[cfg(test)]
mod embedding_tests {
    use super::*;
    use std::sync::Arc;
    use omni_native_runtime::service_abi::{Service,ServiceFuture,NativeService,ExportedService};
    struct Reply(Value);
    impl Service for Reply {
        fn call(&self,bytes:Vec<u8>)->ServiceFuture {
            let request:EmbeddingInput=serde_json::from_slice(&bytes).unwrap();
            assert_eq!(request.version,1);assert_eq!(request.rows,vec![vec![1,2]]);
            let reply=serde_json::to_vec(&self.0).unwrap();Box::pin(async move {reply})
        }
    }
    #[test]
    fn embedding_abi_keeps_quarantine_and_cancellation_typed() {
        for (kind,message) in [("quarantined","unconfirmed write"),("cancelled","cancelled")] {
            let exported=Arc::new(ExportedService::new(Arc::new(Reply(serde_json::json!({
                "status":"error","kind":kind,"message":message})))));
            let service=unsafe {NativeService::import(exported.table(),exported.clone())}.unwrap();
            let input=EmbeddingInput {version:1,request:"r".into(),session:None,
                rows:vec![vec![1,2]],aux:Default::default(),declaration:None};
            let error=omni_native_runtime::task::block_on(input.execute(&service)).unwrap_err();
            match kind {
                "quarantined"=>assert!(matches!(error,omni_flow_data_flow_v2::DataFlowError::Quarantined(_))),
                _=>assert!(matches!(error,omni_flow_data_flow_v2::DataFlowError::Cancelled)),
            }
        }
    }
}

#[cfg(test)]
mod input_domain_tests {
    use super::*;
    #[test]
    fn domain_preserves_ordinary_bounds_and_rejects_malformed_ranges() {
        let ordinary = InputTokenDomain::default();
        ordinary.validate(10).unwrap();
        assert!(ordinary.contains(9, 10));
        assert!(!ordinary.contains(10, 10));
        assert!(!ordinary.contains(-1, 10));
        for ranges in [vec![(1, 10)], vec![(0, 9)], vec![(0, 10), (9, 11)],
            vec![(0, 10), (20, 20)], vec![(0, 10), (20, u32::MAX)]] {
            assert!(InputTokenDomain { ranges }.validate(10).is_err());
        }
    }
    #[test]
    fn encoded_input_does_not_expand_sampling_vocabulary() {
        let mut req = crate::tests::request();
        req.input_token_domain = InputTokenDomain { ranges: vec![(0, 10), (11, 100), (2_000_000_001, 2_000_000_002)] };
        req.input_ids = vec![1, 99, 2_000_000_001];
        assert!(crate::wire::request(&req, None).is_ok());
        for invalid in [-1, 10, 100, 2_000_000_002] {
            req.input_ids = vec![invalid];
            assert!(crate::wire::request(&req, None).is_err());
        }
        req.input_ids = vec![1, 99];
        let mut options = SchedulerOptions::default();
        options.return_logprob = true;
        req.options = Some(options);
        assert!(crate::wire::request(&req, None).is_ok()); // output-only
        req.options.as_mut().unwrap().logprob_start_len = 0;
        assert!(crate::wire::request(&req, None).is_err()); // encoded input has no logprob
        req.options.as_mut().unwrap().logprob_start_len = -1;
        req.options.as_mut().unwrap().token_ids_logprob = Some(vec![99]);
        assert!(crate::wire::request(&req, None).is_err()); // output domain stays 10
    }
}
