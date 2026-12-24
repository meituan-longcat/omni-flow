//! Full Forward boundary tests. Protocol services below are NOT real MM tests.
use super::*;
use omni_flow_control::{protocol::RequestKey,runtime::models::GroupedInputs};
use omni_native_runtime::service_abi::{ExportedService,NativeService,Service,ServiceFuture};
use std::sync::{Mutex,atomic::{AtomicUsize,Ordering}};
fn parser()->Parser {
    let tokenizer=tokenizers::Tokenizer::new(tokenizers::models::wordlevel::WordLevel::builder()
        .vocab([("[UNK]".into(),0),("hello".into(),1)].into_iter().collect())
        .unk_token("[UNK]".into()).build().unwrap());
    Parser::new(omni_flow_compute_entry::text_request::Config {
        tokenizer_json:tokenizer.to_string(false).unwrap(),chat_template:Some("{{messages[0].content}}".into()),
        chat_templates:Default::default(),special_tokens:Default::default(),
        content_formats:std::collections::HashMap::from([("chat".into(),"string".into())]),
        text_part_separator:" ".into(),
        protected_placeholder_tokens:vec![],
    }).unwrap()
}
fn invocation(storage:&str)->ForwardInvocation {
    ForwardInvocation {request:RequestKey::new("boundary-session","boundary-request").unwrap(),node_key:"parse".into(),
        activation_id:"activation".into(),group_id:"group".into(),user_meta:Fields::new(),
        config:serde_json::json!({"join_mode":true,"tensor_output_storage":storage}).as_object().unwrap().clone(),
        activation_count_fields:vec![],passthrough_fields:vec![],base_path:vec![],cancellation:Default::default()}
}
fn execute(parser:Arc<dyn RequestParser>,payload:ActivationPayload,storage:&str)->(Result<()>,Vec<Fields>) {
    execute_with_output(parser,payload,storage,None)
}
fn execute_with_output(parser:Arc<dyn RequestParser>,payload:ActivationPayload,storage:&str,output:Option<OutputBridge>)->(Result<()>,Vec<Fields>) {
    let forward=ParseRequest {parser,output,dense:None,media:None};let out=Arc::new(Mutex::new(vec![]));let sink=out.clone();
    let emit:AsyncEmit=Arc::new(move |fields| {sink.lock().unwrap().push(fields);Box::pin(async {Ok(())})});
    let result=forward.start(payload,&invocation(storage),&mut |_|panic!("sync emit"),emit)
        .and_then(omni_native_runtime::task::block_on);
    let fields=out.lock().unwrap().clone();(result,fields)
}
fn payload(fields:Fields,kind:usize)->ActivationPayload {match kind {
    0=>ActivationPayload::Mapping(fields),1=>ActivationPayload::shared_mapping(fields),
    _=>ActivationPayload::Grouped(GroupedInputs::new(vec![graph_output::fields(fields).unwrap()])),
}}
#[test]
fn media_failures_precede_invalid_ids_and_step_in_owned_shared_and_grouped_paths() {
    for (media,expected) in [
        (serde_json::json!({"type":"input_audio","input_audio":{"data":"YQ=="}}),"input_audio requires base64 data and format"),
        (serde_json::json!({"type":"image_url","image_url":{"url":""}}),"media descriptor requires a nonempty url"),
        (serde_json::json!({"type":"image_url","image_url":{"url":"data:image/png;base64,YQ=="}}),"encoded request media requires the native role media scope capability"),
    ] {let mut errors=vec![];
        for kind in 0..3 {
            let fields=serde_json::json!({"input_request":{"input_ids":[-1],"step":"also invalid",
                "messages":[{"role":"user","content":[media.clone()]}]}}).as_object().unwrap().clone();
            let (result,emitted)=execute(Arc::new(parser()),payload(fields,kind),"request_tmp");
            let error=result.unwrap_err().to_string();assert!(error.contains(expected),"{error}");
            assert!(emitted.is_empty());errors.push(error);
        }
        assert_eq!(errors[0],errors[1]);assert_eq!(errors[0],errors[2]);
    }
}
struct Custom {parser:Parser,prepared:Arc<AtomicUsize>,parsed:Arc<AtomicUsize>,fail:bool}
impl RequestParser for Custom {
    fn execution_contract(&self)->omni_flow_control::extensions::ExecutionContract {omni_flow_control::extensions::ExecutionContract::NATIVE}
    fn prepare<'a>(&'a self,mut fields:Fields,_:&'a RequestContext)->std::pin::Pin<Box<dyn std::future::Future<Output=omni_flow_compute_entry::Result<Fields>>+Send+'a>> {
        Box::pin(async move {
            self.prepared.fetch_add(1,Ordering::SeqCst);
            // A real custom hook requires the FULL original token column.
            assert_eq!(fields["input_request"]["input_ids"],serde_json::json!([1,2,3]));
            if self.fail {return Err(omni_flow_compute_entry::Error::Protocol("actual prepare failed".into()));}
            fields["input_request"]["input_ids"]=serde_json::json!([7]);Ok(fields)
        })
    }
    fn parse(&self,fields:Fields)->omni_flow_compute_entry::Result<Vec<Fields>> {
        self.parsed.fetch_add(1,Ordering::SeqCst);self.parser.parse(fields).map(|f|vec![f])
    }
}
#[test]
fn actual_custom_prepare_is_invoked_with_full_payload_and_errors_stop_parse() {
    for fail in [false,true] {for kind in 0..3 {for storage in ["inline","request_tmp"] {
        let prepared=Arc::new(AtomicUsize::new(0));let parsed=Arc::new(AtomicUsize::new(0));
        let custom=Arc::new(Custom {parser:parser(),prepared:prepared.clone(),parsed:parsed.clone(),fail});
        assert!(custom.borrowed_text_parser().is_none());
        let fields=serde_json::json!({"input_request":{"input_ids":[1,2,3],"sampling_params":{"max_new_tokens":1}}}).as_object().unwrap().clone();
        let calls=Arc::new(AtomicUsize::new(0));
        let (result,emitted)=execute_with_output(custom,payload(fields,kind),storage,
            Some(protocol_output_expected(calls.clone(),vec![7])));
        assert_eq!(prepared.load(Ordering::SeqCst),1);
        if fail {assert!(result.unwrap_err().to_string().contains("actual prepare failed"));assert_eq!(parsed.load(Ordering::SeqCst),0);assert!(emitted.is_empty());}
        else {result.unwrap();assert_eq!(parsed.load(Ordering::SeqCst),1);
            if storage=="inline" {assert_eq!(emitted[0]["full_text_ids"][0]["value"]["value"],serde_json::json!([7]));}
            assert_eq!(calls.load(Ordering::SeqCst),usize::from(storage=="request_tmp"));
        }
    }}}
}
#[test]
fn default_parser_grouped_inline_string_and_transport_adapter_inputs_keep_owned_semantics() {
    let raw=serde_json::json!({"input_request":{"input_ids":[1,2,3],"sampling_params":{"max_new_tokens":1}}}).as_object().unwrap().clone();
    let expected=execute(Arc::new(parser()),ActivationPayload::Mapping(raw.clone()),"inline");expected.0.unwrap();
    for input in [
        payload(raw.clone(),2), // Grouped always remains owned.
        ActivationPayload::shared_mapping(raw.clone()), // Inline prevents borrowed path.
        ActivationPayload::shared_mapping(serde_json::json!({"input_request":"{\"input_ids\":[1,2,3],\"sampling_params\":{\"max_new_tokens\":1}}"}).as_object().unwrap().clone()),
        // A real transport TAG wrapper must be materialized, not treated as plain JSON.
        ActivationPayload::shared_mapping(graph_output::fields(raw.clone()).unwrap()),
    ] {
        let (result,emitted)=execute(Arc::new(parser()),input,"inline");result.unwrap();assert_eq!(emitted,expected.1);
    }
}
#[test]
fn custom_mutating_consumer_cannot_change_shared_parser_or_retained_query_payload() {
    let raw=serde_json::json!({"input_request":{"input_ids":[1,2,3],"sampling_params":{"max_new_tokens":1}}}).as_object().unwrap().clone();
    let parser_input=ActivationPayload::shared_mapping(raw.clone());let running=parser_input.clone();
    let mut custom_mutable=parser_input.clone().into_flat();custom_mutable["input_request"]["input_ids"][0]=(-1).into();
    let (result,emitted)=execute(Arc::new(parser()),parser_input,"inline");result.unwrap();
    assert_eq!(emitted[0]["full_text_ids"][0]["value"]["value"],serde_json::json!([1,2,3]));
    assert_eq!(running.flat(),raw);assert_eq!(custom_mutable["input_request"]["input_ids"][0],-1);
}

// Reuses the native service ABI protocol fixture pattern from dense_input_tests.
// This asserts parser dispatch/bytes only. Real ownership/fences are tested by
// test_native_entry_shared_parser.py against the original private MM daemon.
struct ProtocolPublisher {calls:Arc<AtomicUsize>,expected:Vec<i64>}
impl Service for ProtocolPublisher {
    fn execution_contract(&self)->omni_native_runtime::service_abi::ExecutionContract {omni_native_runtime::service_abi::ExecutionContract::NATIVE}
    fn call(&self,bytes:Vec<u8>)->ServiceFuture {
        let dense=omni_flow_data_flow_v2::sdk::output::dense::decode_dense(&bytes).unwrap();
        self.calls.fetch_add(1,Ordering::SeqCst);
        assert_eq!(dense.tensors["full_text_ids"].0.dtype,Dtype::I64);
        assert_eq!(dense.tensors["full_text_ids"].1,self.expected.iter().copied().flat_map(i64::to_le_bytes).collect::<Vec<_>>());
        let fields=dense.tensors.into_iter().map(|(name,(spec,_))|
            (name,serde_json::json!([graph_output::tensor(spec.shape,spec.dtype,serde_json::json!({"protocol_fixture_only":true}))]))).collect::<Fields>();
        Box::pin(async move {serde_json::to_vec(&std::result::Result::<Fields,String>::Ok(fields)).unwrap()})
    }
}
fn protocol_output(calls:Arc<AtomicUsize>)->OutputBridge {
    protocol_output_expected(calls,vec![1,2,3])
}
fn protocol_output_expected(calls:Arc<AtomicUsize>,expected:Vec<i64>)->OutputBridge {
    let export=Arc::new(ExportedService::new(Arc::new(ProtocolPublisher {calls,expected})));
    let native=unsafe {NativeService::import(export.table(),export.clone())}.unwrap();
    OutputBridge::new(native,"cpu".into())
}
#[test]
fn independent_fallback_guards_preserve_request_tmp_output_and_exact_bytes() {
    let raw=serde_json::json!({"input_request":{"input_ids":[1,2,3],"sampling_params":{"max_new_tokens":1}}}).as_object().unwrap().clone();
    for (name,input,storage) in [
        ("eligible_shared",ActivationPayload::shared_mapping(raw.clone()),"request_tmp"),
        ("owned_oracle",ActivationPayload::Mapping(raw.clone()),"request_tmp"),
        ("grouped",payload(raw.clone(),2),"request_tmp"),
        ("string",ActivationPayload::shared_mapping(serde_json::json!({"input_request":"{\"input_ids\":[1,2,3],\"sampling_params\":{\"max_new_tokens\":1}}"}).as_object().unwrap().clone()),"request_tmp"),
        ("transport_tag",ActivationPayload::shared_mapping(graph_output::fields(raw.clone()).unwrap()),"request_tmp"),
        ("inline",ActivationPayload::shared_mapping(raw.clone()),"inline"),
    ] {
        let calls=Arc::new(AtomicUsize::new(0));
        let (result,emitted)=execute_with_output(Arc::new(parser()),input,storage,Some(protocol_output(calls.clone())));
        result.unwrap_or_else(|e|panic!("{name}: {e}"));assert_eq!(emitted.len(),1,"{name}");
        assert_eq!(calls.load(Ordering::SeqCst),usize::from(storage=="request_tmp"),"{name}");
        if storage=="request_tmp" {assert_eq!(emitted[0]["full_text_ids"][0]["value"]["source"]["protocol_fixture_only"],true);}
        else {assert!(emitted[0]["full_text_ids"][0]["value"]["source"].is_null());}
    }
}
#[test]
fn media_error_precedes_real_custom_prepare_and_parse_hooks() {
    let prepared=Arc::new(AtomicUsize::new(0));let parsed=Arc::new(AtomicUsize::new(0));
    let custom=Arc::new(Custom {parser:parser(),prepared:prepared.clone(),parsed:parsed.clone(),fail:true});
    let input=serde_json::json!({"input_request":{"input_ids":[1,2,3],"messages":[{"role":"user","content":[
        {"type":"input_audio","input_audio":{"data":"YQ=="}}]}]}}).as_object().unwrap().clone();
    let (result,emitted)=execute(custom,ActivationPayload::shared_mapping(input),"inline");
    assert!(result.unwrap_err().to_string().contains("input_audio requires base64 data and format"));
    assert_eq!(prepared.load(Ordering::SeqCst),0);assert_eq!(parsed.load(Ordering::SeqCst),0);assert!(emitted.is_empty());
}

// These are protocol/forward fence tests. Real allocation ownership is also
// exercised by native media tests and the long-lived C32 model regression.
struct MediaPublisher {released:Arc<AtomicUsize>}
impl Service for MediaPublisher {
    fn execution_contract(&self)->omni_native_runtime::service_abi::ExecutionContract {
        omni_native_runtime::service_abi::ExecutionContract::NATIVE
    }
    fn call(&self,bytes:Vec<u8>)->ServiceFuture {
        use omni_native_runtime::media_scope::{Command,Reply,Scope,CHUNK_BYTES};
        let reply=match Command::decode(&bytes).unwrap() {
            Command::Describe=>Reply::Capabilities {chunk:CHUNK_BYTES as u64},
            Command::Create {..}=>Reply::Scope(Scope {request:1,id:1}),
            Command::Begin {..}=>Reply::Writer("record".into()),
            Command::Write {..}=>Reply::Written,
            Command::Finish {..}=>Reply::Reference("omniflow-media://v2/protocol-fixture".into()),
            Command::Release {..}=>{self.released.fetch_add(1,Ordering::SeqCst);Reply::Released},
            _=>panic!("unexpected publication command"),
        };
        Box::pin(async move {reply.encode().unwrap()})
    }
}
struct MediaParser;
impl RequestParser for MediaParser {
    fn execution_contract(&self)->omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }
    fn parse(&self,fields:Fields)->omni_flow_compute_entry::Result<Vec<Fields>> {
        let uri=fields["input_request"]["messages"][0]["content"][0]["audio_url"]["url"].clone();
        assert!(uri.as_str().unwrap().starts_with("omniflow-media://"));
        Ok(vec![[("audio".into(),uri)].into_iter().collect();2])
    }
}
#[test]
fn publication_waits_for_all_emission_receipts_and_keeps_failed_handoff_owned() {
    for fail in [false,true] {
        let released=Arc::new(AtomicUsize::new(0));
        let export=Arc::new(ExportedService::new(Arc::new(MediaPublisher {released:released.clone()})));
        let service=unsafe {NativeService::import(export.table(),export.clone())}.unwrap();
        let media=omni_flow_control::roles::media_scopes::MediaScopes::new(
            omni_native_runtime::task::block_on(omni_native_runtime::media_scope::Client::bind(service)).unwrap());
        let forward=ParseRequest {parser:Arc::new(MediaParser),output:None,dense:None,media:Some(media.clone())};
        let (gate,receipt)=omni_native_runtime::promise::promise();
        let receipt=Arc::new(Mutex::new(Some(receipt)));
        let (entered,observed)=std::sync::mpsc::channel();
        let count=Arc::new(AtomicUsize::new(0));
        let emit:AsyncEmit=Arc::new(move |_| {
            let index=count.fetch_add(1,Ordering::SeqCst);
            let pending=if index==1 {Some(receipt.lock().unwrap().take().unwrap())}else {None};
            let entered=entered.clone();
            Box::pin(async move {
                if let Some(pending)=pending {
                    entered.send(()).unwrap();pending.await.unwrap();
                    if fail {return Err(Error::Runtime("handoff failed".into()));}
                }
                Ok(())
            })
        });
        let input=serde_json::json!({"input_request":{"messages":[{"role":"user","content":[
            {"type":"audio_url","audio_url":{"url":"data:audio/wav;base64,YQ=="}}]}]}}).as_object().unwrap().clone();
        let invocation=invocation("inline");let request=invocation.request.clone();
        let future=forward.start(ActivationPayload::Mapping(input),&invocation,&mut |_|panic!("sync emit"),emit).unwrap();
        let running=std::thread::spawn(move ||omni_native_runtime::task::block_on(future));
        observed.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        assert_eq!(released.load(Ordering::SeqCst),0,"second DATA receipt is still pending");
        assert_eq!(media.count(),1);
        gate.resolve(());
        assert_eq!(running.join().unwrap().is_err(),fail);
        assert_eq!(released.load(Ordering::SeqCst),usize::from(!fail));
        assert_eq!(media.count(),usize::from(fail));
        omni_native_runtime::task::block_on(media.release(request)).unwrap();
        assert_eq!(released.load(Ordering::SeqCst),1);
        assert_eq!(media.count(),0);
    }
}
