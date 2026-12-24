//! Optional dense text-input facet, using the original embedding transaction.
//! No history cursor, cache, allocator, request or publication authority lives
//! here. Only the current parsed token rows are looked up. The existing facet
//! assembler preserves their model/hash identity and owns the history write.
//!
//! Ordering is the existing GenerateOwner contract: an admitted Prepare is
//! never dropped; Finish follows its physical return. Before admission failure,
//! Cancel/Finish may run without Prepare, and no later Prepare is delivered.
//! This service observes accepted IO and uncertainty; it is not an alternative
//! activation scheduler and does not support fabricated callbacks after Finish.
use std::{collections::BTreeMap, sync::{Arc, Mutex}};
use omni_flow_data_flow_v2::{DataFlowError, Result, sdk::{graph_output, output::OutputBridge},
    tmp_param::TensorSpec, weight_share::Dtype};
use omni_flow_llm_engine::{assembly_fields::{BusinessCall, BusinessReply, BusinessRequest, BusinessResponse},
    request::{EmbeddingDeclaration, EmbeddingInput}};
use omni_native_runtime::{io::StateMutex, service_abi::{NativeService, Service, ServiceFuture}};
use serde_json::{json, Map, Value};

fn invalid(message: impl ToString) -> DataFlowError { DataFlowError::Invalid(message.to_string()) }
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Config {
    pub dtype: Dtype, pub width: usize, pub max_rows: usize,
    pub identity_fields: [String; 3],
    #[serde(default)] pub verify: bool,
}
#[derive(Clone)]
struct Expected { start: usize, tokens: Vec<i32>, digest: String, nonzero: usize }
#[derive(Default)]
struct Status {
    cancelled: bool,
    prepared: bool,
    finished: bool,
    identity: Option<(String, String)>,
    // A string error reply cannot authorize physical retirement. Repeat the
    // failure at Finish, whose original caller classifies failure as uncertain.
    uncertain: Option<String>,
    expected: Option<Expected>,
}
#[derive(Default)]
struct Activation { io: StateMutex<()>, status: Mutex<Status> }
#[derive(Clone)]
pub(crate) struct InputEmbeddings {
    config: Arc<Config>, output: OutputBridge, embedding: Arc<NativeService>,
    // Cancellation/Finish coordination for the existing Control Flow activation;
    // these entries do not own any MM resource or define a history position.
    activations: Arc<Mutex<BTreeMap<String, Arc<Activation>>>>,
}
const FACETS: [&str; 13] = ["modality_emb", "ext_emb", "visual_emb", "image_emb", "audio_emb", "video_emb",
    "modality_count", "modality_offset", "modality_source_length", "pad_token_id", "hash_id",
    "modality_token_ids", "modality_source_context"];

fn fields(input: Value, identity_fields: &[String; 3]) -> Result<Map<String, Value>> {
    let groups: Vec<&Value> = match input["kind"].as_str() {
        Some("mapping") => vec![&input["value"]],
        Some("grouped") => input["value"]["groups"].as_array().ok_or_else(|| invalid("invalid input groups"))?
            .iter().chain(input["value"].get("extras")).collect(),
        _ => return Err(invalid("dense input embeddings require an assembled mapping or grouped input")),
    };
    let mut fields = Map::new();
    for group in groups {
        for (name, value) in group.as_object().ok_or_else(|| invalid("invalid input fields"))? {
            if FACETS.contains(&name.as_str()) || identity_fields.contains(name) {
                return Err(invalid(format!("input_embedding_lookup conflicts with supplied facet/assembled identity: {name}")));
            }
            if fields.insert(name.clone(), value.clone()).is_some() {
                return Err(invalid(format!("input_embedding_lookup requires unique input field: {name}")));
            }
        }
    }
    Ok(fields)
}
fn identity(context: &Value) -> Result<(String, String)> {
    let get = |name| context["request"][name].as_str().filter(|s| !s.is_empty()).map(str::to_owned)
        .ok_or_else(|| invalid("missing original request/session identity"));
    Ok((get("gc_id")?, get("session_id")?))
}
fn ids(value: &Value) -> Result<Vec<i32>> {
    fn append(value: &Value, out: &mut Vec<i32>) -> Result<()> {
        if let Some(items) = value.as_array() { for item in items { append(item, out)?; } }
        else {
            let id = value.as_i64().and_then(|id| i32::try_from(id).ok()).filter(|id| *id >= 0)
                .ok_or_else(|| invalid("input embeddings require nonnegative int32 token IDs"))?;
            out.push(id);
        }
        Ok(())
    }
    let mut out = vec![]; append(value, &mut out)?; Ok(out)
}
fn descriptor(result: &Value, name: &str) -> Result<(TensorSpec, Value)> {
    let names = result["logical_names"].as_array().ok_or_else(|| invalid("embedding names missing"))?;
    let sources = result["sources"].as_array().ok_or_else(|| invalid("embedding sources missing"))?;
    if names.len() != sources.len() || names.iter().filter(|n| n.as_str() == Some(name)).count() != 1 {
        return Err(invalid(format!("missing/duplicate embedding output: {name}")));
    }
    let source = sources[names.iter().position(|n| n.as_str() == Some(name)).unwrap()].clone();
    let spec: TensorSpec = serde_json::from_value(source["view"].clone())?;
    spec.byte_len()?;
    // Only completed-output descriptors from the bound embedding service reach
    // this function. Source authority is still validated by original MM input
    // resolution; a JSON object supplied by HTTP never reaches this boundary.
    Ok((spec.clone(), graph_output::tensor(spec.shape, spec.dtype, source)))
}

impl InputEmbeddings {
    pub(crate) fn new(config: Config, output: Arc<NativeService>, embedding: Arc<NativeService>) -> Result<Self> {
        if config.width == 0 || config.max_rows == 0 || !matches!(config.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32 | Dtype::F64)
            || config.identity_fields.iter().any(String::is_empty)
            || config.identity_fields.iter().collect::<std::collections::BTreeSet<_>>().len() != 3 {
            return Err(invalid("input_embedding_lookup requires a positive row/width bound and floating schema dtype"));
        }
        if config.verify {
            return Err(invalid("history_info verification has been removed along with history_info"));
        }
        Ok(Self { config: Arc::new(config), output: OutputBridge::new(output, "cpu".into()), embedding,
            activations: Default::default() })
    }
    fn activation(&self, id: &str) -> Result<Arc<Activation>> {
        if id.is_empty() { return Err(invalid("missing original activation identity")); }
        Ok(self.activations.lock().unwrap().entry(id.into()).or_default().clone())
    }
    fn check(entry: &Activation) -> Result<()> {
        let status = entry.status.lock().unwrap();
        if status.cancelled || status.finished { Err(DataFlowError::Cancelled) } else { Ok(()) }
    }
    async fn prepare(&self, activation: &str, context: Value, input: Value) -> Result<BusinessReply> {
        let entry = self.activation(activation)?;
        // Finish joins exactly this accepted transaction, even if Cancel races
        // lookup. Cancel only signals; it cannot abandon a physical write.
        let _io = entry.io.lock_async().await;
        Self::check(&entry)?;
        let (request, session) = identity(&context)?;
        {
            let mut status = entry.status.lock().unwrap();
            if status.prepared { return Err(invalid("duplicate input embedding preparation")); }
            status.prepared = true; status.identity = Some((request.clone(), session.clone()));
        }
        let work = async {
            let trace = omni_flow_llm_engine::generate::GenerateTrace::new(&request, &session, "input_embedding_lookup");
            if let Some(trace) = &trace { trace.mark("begin"); }
            let mut fields = fields(input, &self.config.identity_fields)?;
            let original = fields.get("full_text_ids").ok_or_else(|| invalid("input_embedding_lookup requires full_text_ids"))?.clone();
            let mut read = Map::from_iter([("ids".into(), original)]);
            if self.config.verify {
                read.insert("step".into(), fields.get("request_step").ok_or_else(|| invalid("embedding verification requires explicit request_step"))?.clone());
            }
            let values = self.output.materialize(read).await?;
            let tokens = ids(&values["ids"])?;
            if tokens.is_empty() || tokens.len() > self.config.max_rows {
                return Err(invalid("input embedding row count outside configured context"));
            }
            if let Some(trace) = &trace { trace.details("ids_ready", json!({"rows":tokens.len()})); }
            Self::check(&entry)?;
            // This service uses actual model embedding_lookup, original tmp
            // allocation and GPU->CPU completion. No historical rows are read
            // or regenerated here. Its full cost is inside request TTFT.
            let declaration = EmbeddingDeclaration {
                names: vec!["input_ids".into(), "input_ids_offset".into(), "embs".into()],
                specs: vec![TensorSpec::contiguous(Dtype::I32, vec![tokens.len()]),
                    TensorSpec::contiguous(Dtype::I32, vec![2]),
                    TensorSpec::contiguous(self.config.dtype, vec![tokens.len(), self.config.width])],
            };
            let result = EmbeddingInput { version: 1, request, session: Some(session), rows: vec![tokens.clone()],
                // The fixed text-lookup schema is known. The original writer
                // validates it, avoiding a redundant model describe lookup.
                aux: Map::new(), declaration: Some(declaration) }.execute(&self.embedding).await?;
            if let Some(trace) = &trace { trace.mark("embedding_complete"); }
            let (spec, embedding) = descriptor(&result, "embs")?;
            if spec.dtype != self.config.dtype || spec.shape != [tokens.len(), self.config.width] {
                return Err(invalid("embedding lookup dtype/shape differs from declared history schema"));
            }
            let (ids_spec, actual_ids) = descriptor(&result, "input_ids")?;
            if ids_spec.dtype != Dtype::I32 || ids_spec.shape != [tokens.len()] {
                return Err(invalid("embedding lookup token identity layout changed"));
            }
            let actual = self.output.materialize(Map::from_iter([("ids".into(), json!([actual_ids]))])).await?;
            if ids(&actual["ids"])? != tokens {
                return Err(invalid("input_embedding_lookup cannot change parsed token identities"));
            }
            if let Some(trace) = &trace { trace.mark("identity_validated"); }
            if self.config.verify {
                let mut step = &values["step"];
                while let Some(items) = step.as_array().filter(|items| items.len() == 1) { step = &items[0]; }
                let start = step.as_u64().and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| invalid("embedding verification requires an explicit nonnegative request_step"))?;
                if let Some(trace) = &trace { trace.mark("source_digest_begin"); }
                let source = self.output.materialize_binary(Map::from_iter([("embedding".into(),json!([embedding.clone()]))]),Some("embedding")).await?;
                let mut tensors = source.binary.ok_or_else(|| invalid("embedding verification requires binary source"))?;
                if tensors.len() != 1 { return Err(invalid("embedding verification source occurrence mismatch")); }
                let tensor = tensors.remove(0);
                if tensor.spec.dtype != spec.dtype || tensor.spec.shape != spec.shape { return Err(invalid("embedding verification source layout changed")); }
                let (digest,nonzero) = omni_native_runtime::task::submit_cpu(move||
                    (blake3::hash(&tensor.bytes).to_hex().to_string(),tensor.bytes.iter().filter(|b|**b!=0).count()))
                    .map_err(invalid)?.await.ok_or(DataFlowError::Stopping)?;
                entry.status.lock().unwrap().expected = Some(Expected {start,tokens:tokens.clone(),digest,nonzero});
                if let Some(trace) = &trace { trace.mark("source_digest_complete"); }
            }
            Self::check(&entry)?;
            // An aligned vector is essential: scalar pad identities would
            // replace varied text tokens and change KV/content matching.
            fields.extend(graph_output::typed_fields(json!({"modality_count":1,"modality_offset":0,
                "modality_source_length":tokens.len(),"pad_token_id":tokens,"hash_id":tokens})
                .as_object().unwrap().clone(), &[("pad_token_id",Dtype::I32),("hash_id",Dtype::I32)])?);
            fields.insert("ext_emb".into(), json!([embedding]));
            if let Some(trace) = &trace { trace.mark("facet_ready"); }
            Ok(BusinessReply::Input(json!({"kind":"mapping","value":fields})))
        }.await;
        if let Err(error @ (DataFlowError::Quarantined(_) | DataFlowError::Transfer(_) |
            DataFlowError::Io(_) | DataFlowError::Protocol(_) | DataFlowError::Stopping)) = &work {
            entry.status.lock().unwrap().uncertain = Some(error.to_string());
        }
        work
    }
    async fn finish(&self, activation: &str, cancelled: bool) -> Result<BusinessReply> {
        let entry = self.activations.lock().unwrap().get(activation).cloned();
        let Some(entry) = entry else { return Ok(BusinessReply::Complete); };
        if cancelled { entry.status.lock().unwrap().cancelled = true; }
        let _io = entry.io.lock_async().await;
        {
            let mut status = entry.status.lock().unwrap(); status.finished = true;
            if let Some(message) = &status.uncertain { return Err(DataFlowError::Quarantined(message.clone())); }
        }
        self.activations.lock().unwrap().remove(activation);
        Ok(BusinessReply::Complete)
    }
    async fn dispatch(&self, request: BusinessRequest) -> Result<BusinessReply> {
        if request.version != 1 { return Err(invalid("unsupported input embedding business protocol")); }
        match request.call {
            BusinessCall::Prepare { activation, context, input } => self.prepare(&activation, context, input).await,
            BusinessCall::Output { activation, fields } => {
                let entry = self.activations.lock().unwrap().get(&activation).cloned()
                    .ok_or_else(|| invalid("input embedding output without an active preparation"))?;
                Self::check(&entry)?;
                if !entry.status.lock().unwrap().prepared {
                    return Err(invalid("input embedding output before preparation"));
                }
                Ok(BusinessReply::Frames(vec![fields]))
            },
            BusinessCall::Cancel { activation } => {
                self.activation(&activation)?.status.lock().unwrap().cancelled = true; Ok(BusinessReply::Complete)
            },
            BusinessCall::Finish { activation, cancelled } => self.finish(&activation, cancelled).await,
            BusinessCall::Release { context } => {
                let identity = identity(&context)?;
                for entry in self.activations.lock().unwrap().values() {
                    let status = entry.status.lock().unwrap();
                    if status.identity.as_ref() == Some(&identity) {
                        return Err(DataFlowError::Quarantined("input embedding activation has not physically finished".into()));
                    }
                }
                Ok(BusinessReply::Complete)
            },
        }
    }
}
impl Service for InputEmbeddings {
    fn call(&self, bytes: Vec<u8>) -> ServiceFuture {
        let service = self.clone(); Box::pin(async move {
            let reply = match serde_json::from_slice::<BusinessRequest>(&bytes) {
                Ok(request) => service.dispatch(request).await,
                Err(error) => Err(invalid(error)),
            };
            serde_json::to_vec(&BusinessResponse { version: 1, reply: reply.unwrap_or_else(|e| BusinessReply::Error(e.to_string())) })
                .expect("input embedding business response")
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{future::Future, sync::mpsc, task::{Context, Poll, Wake, Waker}};
    use omni_flow_data_flow_v2::sdk::output::{Read, encode_read_reply};
    use omni_native_runtime::{promise::{promise, Promise}, service_abi::ExportedService};

    // Protocol fixtures only: these are not performance substitutes for the
    // actual engine/MM C1. The output fixture exercises bounded binary reads;
    // embedding values never travel through business JSON.
    struct Output;
    impl Service for Output {
        fn call(&self, bytes: Vec<u8>) -> ServiceFuture { Box::pin(async move {
            let reads: Vec<Read> = serde_json::from_slice(&bytes).unwrap();
            encode_read_reply(Ok(reads.into_iter().map(|read| {
                let tokens = ids(&read.allocation.source.unwrap()["fixture_tokens"]).unwrap();
                tokens[read.start..read.start + read.count.unwrap()].iter()
                    .flat_map(|id| id.to_le_bytes()).collect()
            }).collect()))
        }) }
    }
    struct Embedding {
        seen: Arc<Mutex<Vec<Vec<i32>>>>,
        gate: Mutex<Option<(mpsc::Sender<()>, Promise<()>)>>,
        dtype: Dtype, width: usize, change_ids: bool, unknown: bool,
    }
    impl Service for Embedding {
        fn call(&self, bytes: Vec<u8>) -> ServiceFuture {
            let request: EmbeddingInput = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(request.version, 1); assert_eq!(request.request, "gc");
            assert_eq!(request.session.as_deref(), Some("session")); assert!(request.aux.is_empty());
            assert_eq!(request.rows.len(), 1);
            let mut tokens = request.rows[0].clone(); self.seen.lock().unwrap().push(tokens.clone());
            let declaration = request.declaration.unwrap();
            assert_eq!(declaration.names, ["input_ids", "input_ids_offset", "embs"]);
            assert_eq!(declaration.specs[0].shape, [tokens.len()]);
            let gate = self.gate.lock().unwrap().take(); let dtype = self.dtype; let width = self.width;
            let unknown = self.unknown; if self.change_ids { tokens[0] += 1; }
            Box::pin(async move {
                if let Some((started, gate)) = gate { started.send(()).unwrap(); gate.await.unwrap(); }
                let reply = if unknown { json!({"status":"error","kind":"quarantined","message":"physical outcome unknown"}) }
                else { json!({"status":"ok","data":{"logical_names":["input_ids","embs"],"sources":[
                    {"view":TensorSpec::contiguous(Dtype::I32,vec![tokens.len()]),"fixture_tokens":tokens},
                    {"view":TensorSpec::contiguous(dtype,vec![tokens.len(),width]),"fixture_original_source":true}]}}) };
                serde_json::to_vec(&reply).unwrap()
            })
        }
    }
    fn native(service: impl Service) -> Arc<NativeService> {
        let export = Arc::new(ExportedService::new(Arc::new(service)));
        unsafe { NativeService::import(export.table(), export.clone()) }.unwrap()
    }
    fn config(dtype: Dtype, width: usize) -> Config {
        Config { dtype, width, max_rows: 70000, identity_fields: ["tokens".into(), "hashes".into(), "embeddings".into()],verify:false }
    }
    fn fixture(dtype: Dtype, width: usize, change_ids: bool, unknown: bool,
        gate: Option<(mpsc::Sender<()>, Promise<()>)>) -> (InputEmbeddings, Arc<Mutex<Vec<Vec<i32>>>>) {
        let seen = Arc::new(Mutex::new(vec![]));
        let embedding = native(Embedding { seen: seen.clone(), gate: Mutex::new(gate), dtype, width, change_ids, unknown });
        (InputEmbeddings::new(config(dtype, width), native(Output), embedding).unwrap(), seen)
    }
    fn context() -> Value { json!({"request":{"gc_id":"gc","session_id":"session"}}) }
    fn input(tokens: Vec<i32>, step: usize) -> Value {
        json!({"kind":"grouped","value":{"groups":[graph_output::fields(json!({"full_text_ids":tokens,
            "request_step":step,"sampling_params":{"temperature":0.0},"custom_control":{"a":1}})
            .as_object().unwrap().clone()).unwrap()],"extras":{}}})
    }
    fn run<T>(future: impl Future<Output = T> + Send) -> T { omni_native_runtime::task::block_on(future) }
    #[test]
    fn current_rows_preserve_identity_and_original_source_for_multiple_schemas() {
        for (dtype, width) in [(Dtype::Bf16, 2048), (Dtype::F32, 7)] {
            let (service, seen) = fixture(dtype, width, false, false, None);
            for (activation, count, step) in [("seed", 61440, 0), ("append", 4096, 61440)] {
                let tokens = (0..count).map(|n| 17 + (n % 257) as i32).collect::<Vec<_>>();
                let original = input(tokens.clone(), step);
                let BusinessReply::Input(out) = run(service.prepare(activation, context(), original.clone())).unwrap() else { panic!() };
                let fields = &out["value"];
                assert_eq!(fields["full_text_ids"], original["value"]["groups"][0]["full_text_ids"]);
                assert_eq!(fields["custom_control"], original["value"]["groups"][0]["custom_control"]);
                assert_eq!(fields["request_step"], original["value"]["groups"][0]["request_step"]);
                assert_eq!(fields["pad_token_id"][0]["value"]["value"], json!(tokens));
                assert_eq!(fields["hash_id"][0]["value"]["value"], json!(tokens));
                assert_eq!(fields["ext_emb"][0]["value"]["shape"], json!([count,width]));
                assert!(fields["ext_emb"][0]["value"]["value"].is_null());
                assert_eq!(fields["ext_emb"][0]["value"]["source"]["fixture_original_source"], true);
                // Test the actual shared assembly oracle, including content IDs.
                let template = tokens.iter().map(|id| i128::from(*id)).collect::<Vec<_>>();
                let assembled = omni_flow_llm_engine::input_assembly::assemble(&template,
                    &[omni_flow_llm_engine::input_assembly::Segment { offset:0,length:count,rows:count,
                        tokens:omni_flow_llm_engine::input_assembly::Tokens::Aligned {models:template.clone(),hashes:template.clone()}}],1).unwrap();
                assert_eq!(assembled.models, template); assert_eq!(assembled.hashes, template);
                assert_eq!(assembled.ranges, [(0,count)]);
                assert!(matches!(run(service.finish(activation, false)).unwrap(), BusinessReply::Complete));
            }
            assert_eq!(seen.lock().unwrap().iter().map(Vec::len).collect::<Vec<_>>(), [61440,4096]);
            assert!(matches!(run(service.finish("append", false)).unwrap(), BusinessReply::Complete));
        }
    }
    #[test]
    fn rejects_supplied_facets_unknown_versions_identity_change_and_schema_mismatch() {
        let identity = config(Dtype::Bf16, 8).identity_fields;
        for name in FACETS.into_iter().chain(identity.iter().map(String::as_str)) {
            let mut input = input(vec![3,4], 0); input["value"]["groups"][0][name] = json!([]);
            assert!(fields(input, &identity).is_err());
        }
        let (service, _) = fixture(Dtype::Bf16, 8, true, false, None);
        assert!(run(service.prepare("a", context(), input(vec![3,4], 0))).err().unwrap().to_string().contains("identities"));
        let (mut service, _) = fixture(Dtype::F32, 8, false, false, None);
        service.config = Arc::new(config(Dtype::Bf16,8));
        assert!(run(service.prepare("a", context(), input(vec![3,4], 0))).err().unwrap().to_string().contains("dtype/shape"));
        assert!(run(service.dispatch(BusinessRequest {version:2,call:BusinessCall::Finish {activation:"a".into(),cancelled:false}})).is_err());
        assert!(ids(&json!([true])).is_err()); assert!(ids(&json!([-1])).is_err()); assert!(ids(&json!([2147483648i64])).is_err());
    }
    struct NoWake;
    impl Wake for NoWake { fn wake(self: Arc<Self>) {} }
    #[test]
    fn cancel_does_not_abandon_accepted_embedding_and_finish_joins_it() {
        let (open, gate) = promise(); let (started, wait_started) = mpsc::channel();
        let (service, seen) = fixture(Dtype::F32, 3, false, false, Some((started,gate)));
        let prepare_service = service.clone();
        let prepare = std::thread::spawn(move || run(prepare_service.prepare("a",context(),input(vec![7,8],0))));
        wait_started.recv_timeout(std::time::Duration::from_secs(10)).unwrap();
        run(service.dispatch(BusinessRequest {version:1,call:BusinessCall::Cancel {activation:"a".into()}})).unwrap();
        let mut finish = Box::pin(service.finish("a",true));
        let waker = Waker::from(Arc::new(NoWake)); let mut cx = Context::from_waker(&waker);
        assert!(matches!(finish.as_mut().poll(&mut cx), Poll::Pending));
        assert_eq!(seen.lock().unwrap().len(),1); open.resolve(());
        assert!(matches!(prepare.join().unwrap(),Err(DataFlowError::Cancelled)));
        assert!(matches!(run(finish).unwrap(),BusinessReply::Complete));
        assert!(service.activations.lock().unwrap().is_empty());
        run(service.dispatch(BusinessRequest {version:1,call:BusinessCall::Cancel {activation:"early".into()}})).unwrap();
        assert!(matches!(run(service.prepare("early",context(),input(vec![9],0))),Err(DataFlowError::Cancelled)));
        assert_eq!(seen.lock().unwrap().len(),1);
        run(service.finish("early",true)).unwrap();
    }
    #[test]
    fn unknown_completion_stays_failed_at_finish_and_output_is_unchanged() {
        let (service, _) = fixture(Dtype::Bf16, 3, false, true, None);
        assert!(matches!(run(service.prepare("a",context(),input(vec![7],0))),Err(DataFlowError::Quarantined(_))));
        for _ in 0..2 { assert!(matches!(run(service.finish("a",true)),Err(DataFlowError::Quarantined(_)))); }
        assert!(run(service.dispatch(BusinessRequest {version:1,call:BusinessCall::Release {context:context()}})).is_err());
        let fields = graph_output::fields(json!({"output_tokens":[1],"step":61441,"custom":"preserved"}).as_object().unwrap().clone()).unwrap();
        let (service, _) = fixture(Dtype::F32, 11, false, false, None);
        run(service.prepare("a",context(),input(vec![7],0))).unwrap();
        let BusinessReply::Frames(out) = run(service.dispatch(BusinessRequest {version:1,
            call:BusinessCall::Output {activation:"a".into(),fields:fields.clone()}})).unwrap() else {panic!()};
        assert_eq!(out,vec![fields]);
        run(service.finish("a",false)).unwrap();
        assert!(run(service.dispatch(BusinessRequest {version:1,
            call:BusinessCall::Output {activation:"a".into(),fields:Map::new()}})).is_err());
        assert!(service.activations.lock().unwrap().is_empty());
        // GenerateOwner's admission-failure path may Finish without Prepare;
        // its contract guarantees no subsequent Prepare for this activation.
        run(service.finish("never-admitted",true)).unwrap();
        assert!(service.activations.lock().unwrap().is_empty());
    }
    #[test]
    fn original_business_abi_keeps_uncertainty_visible_at_finish() {
        let (service, _) = fixture(Dtype::F32,3,false,true,None);
        let adapter = omni_flow_llm_engine::assembly_fields::BusinessAdapter::new(native(service.clone()),"a".into()).unwrap();
        assert!(run(adapter.prepare(context(),input(vec![7],0))).is_err());
        // Prepare's old string error ABI loses the typed kind, but it must not
        // turn a later Finish into success. Original GenerateOwner classifies
        // every failed Finish as quarantine and retains its captured lifecycle.
        assert!(run(adapter.finish(false)).is_err());
        assert!(run(adapter.finish(true)).is_err());
        assert!(service.activations.lock().unwrap().contains_key("a"));

        struct MalformedEmbedding;
        impl Service for MalformedEmbedding {fn call(&self,_:Vec<u8>)->ServiceFuture {Box::pin(async {b"not-json".to_vec()})}}
        let service = InputEmbeddings::new(config(Dtype::F32,3),native(Output),native(MalformedEmbedding)).unwrap();
        assert!(matches!(run(service.prepare("b",context(),input(vec![7],0))),Err(DataFlowError::Protocol(_))));
        assert!(matches!(run(service.finish("b",true)),Err(DataFlowError::Quarantined(_))));
    }
    #[test]
    fn bounds_and_invalid_verification_binding_fail_before_embedding_io() {
        let (mut service, seen) = fixture(Dtype::F32,5,false,false,None);
        service.config = Arc::new(Config {max_rows:1,..config(Dtype::F32,5)});
        for (activation,tokens) in [("empty",vec![]),("too-large",vec![7,8])] {
            assert!(run(service.prepare(activation,context(),input(tokens,0))).is_err());
            run(service.finish(activation,true)).unwrap();
        }
        assert!(seen.lock().unwrap().is_empty());
        assert!(InputEmbeddings::new(Config {verify:true,..config(Dtype::F32,5)},native(Output),native(Output)).is_err());
        assert!(InputEmbeddings::new(config(Dtype::I32,5),native(Output),native(Output)).is_err());
        assert!(InputEmbeddings::new(config(Dtype::F32,0),native(Output),native(Output)).is_err());
    }
}
