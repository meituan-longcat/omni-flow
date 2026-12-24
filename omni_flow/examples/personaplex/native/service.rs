//! Persona frame policy. All IO uses the original native resource services.
use super::{Codes,Frame,Pending,Session};
use std::{collections::{BTreeMap,BTreeSet},sync::{Arc,Mutex}};
use serde::{Deserialize};
use serde_json::{json,Map,Value};
use omni_flow_llm_engine::assembly_fields::{BusinessCall,BusinessReply,BusinessRequest,BusinessResponse};
use omni_flow_data_flow_v2::{sdk::{graph_output,output::OutputBridge},weight_share::Dtype};
use omni_native_runtime::service_abi::{NativeService,Service,ServiceFuture};
use omni_native_runtime::text_codec::sentencepiece::SentencePieceAsset;
type Result<T> = std::result::Result<T,String>;
type Fields = Map<String,Value>;
const PERSONA:&str="You are a helpful, natural spoken-dialogue assistant.";
const ZERO_TEXT_TOKEN:i64=3;
const AUDIO_SILENCE_FRAME_CNT:usize=6;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {model_path:String,tokenizer_sha256:String,voice_conditioning:bool,#[serde(default)] voice_lengths:BTreeMap<String,usize>,held:bool,input_field:String,hash_field:String,embedding_field:String,embedding_width:usize,embedding_dtype:Dtype,pieces:Vec<Vec<u8>>}
#[derive(Default)]
struct Dialogue {state:Session,utf8:Vec<u8>}
struct Active {session:String,frame:Frame,text:String,tokens:Vec<i32>,model:Option<Codes>,finished:bool}
#[derive(Default)]
struct State {sessions:BTreeMap<String,Dialogue>,active:BTreeMap<String,Active>,cancelled:BTreeSet<String>}
#[derive(Clone)]
struct Moshi {config:Arc<Config>,tokenizer:Arc<SentencePieceAsset>,output:OutputBridge,state:Arc<Mutex<State>>}
fn scalar(mut v:&Value)->&Value {while let Some(a)=v.as_array().filter(|a|a.len()==1){v=&a[0];}v}
fn numbers(v:&Value)->Result<Vec<i64>> {
    fn append(v:&Value,out:&mut Vec<i64>)->Result<()> {if let Some(a)=v.as_array(){for v in a {append(v,out)?;}}else{out.push(v.as_i64().ok_or("expected integer tensor")?);}Ok(())}
    let mut out=vec![];append(v,&mut out)?;Ok(out)
}
fn codes(v:&Value)->Result<Codes> {numbers(v)?.try_into().map_err(|_|"expected eight codec IDs".into())}
fn object(v:&Value)->Result<Fields> {let v=scalar(v);if v.is_null(){return Ok(Map::new());}let v=if let Some(s)=v.as_str(){serde_json::from_str(s).map_err(|e|e.to_string())?}else{v.clone()};v.as_object().cloned().ok_or("expected JSON object".into())}
fn text(v:&Value)->String {scalar(v).as_str().unwrap_or_default().into()}
// Business rendering stays here; the shared encoder knows nothing about
// dialogue tags, voice assets, silence padding or any particular model.
fn persona_text(persona:&str)->String {
    // Python str.strip also treats U+001C..U+001F as whitespace.
    let text=persona.trim_matches(|c:char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c));
    if text.is_empty() || text.starts_with("<system>") {text.into()}
    else {format!("<system> {text} <system>")}
}
fn input_fields(input:&Value)->Result<Fields> {
    let groups=match input["kind"].as_str(){Some("mapping")=>vec![&input["value"]],Some("grouped")=>input["value"]["groups"].as_array().ok_or("invalid input groups")?.iter().chain(std::iter::once(&input["value"]["extras"])).collect(),_=>return Err("invalid input envelope".into())};
    let mut fields=Map::new();for group in groups {for (k,v) in group.as_object().ok_or("invalid input mapping")? {if fields.insert(k.clone(),v.clone()).is_some(){return Err(format!("duplicate field {k}"));}}}Ok(fields)
}
fn identity(context:&Value)->Result<(String,String)> {let r=&context["request"];Ok((r["gc_id"].as_str().ok_or("missing request")?.into(),r["session_id"].as_str().ok_or("missing session")?.into()))}
fn decode(pending:&mut Vec<u8>,tokens:&[i32],pieces:&[Vec<u8>],final_frame:bool)->Result<String> {
    for &id in tokens {if id==0||id==3 {continue;}pending.extend(pieces.get(usize::try_from(id).map_err(|_|"negative token")?).ok_or("token outside vocabulary")?);}
    let mut out=String::new();let mut consumed=0;
    while consumed<pending.len(){match std::str::from_utf8(&pending[consumed..]) {
        Ok(s)=>{out.push_str(s);consumed=pending.len();},
        Err(e)=>{let end=consumed+e.valid_up_to();out.push_str(std::str::from_utf8(&pending[consumed..end]).unwrap());consumed=end;
            if let Some(n)=e.error_len(){out.push('\u{fffd}');consumed+=n;}else if final_frame {out.push('\u{fffd}');consumed=pending.len();}else{break;}}
    }}pending.drain(..consumed);Ok(out)
}
impl Moshi {
    async fn prepare_prompt(&self,activation:&str,persona:&str,prompt:Vec<i64>)->Result<Vec<i64>> {
        let check=||->Result<()> {if self.state.lock().unwrap().cancelled.contains(activation) {Err("activation cancelled".into())}else{Ok(())}};
        check()?;
        if prompt.iter().any(|&id| u32::try_from(id).is_err()) {return Err("prompt_token_ids must contain uint32 integers".into());}
        // No-voice checkpoints retain their original one-tick model contract.
        // External empty IDs retain their previous 'encode persona' meaning;
        // the prepared result below may itself be empty and is authoritative.
        if !prompt.is_empty() || !self.config.voice_conditioning {return Ok(prompt);}
        let text=persona_text(persona);
        if text.is_empty() {return Ok(vec![]);}
        let pending=self.tokenizer.encode_owned(text).map_err(|e|e.to_string())?;
        let ids=pending.await.ok_or("tokenizer CPU owner stopped")?.map_err(|e|e.to_string())?;
        check()?;
        Ok(ids.into_iter().map(i64::from).collect())
    }
    async fn prepare(&self,activation:&str,context:&Value,input:Value)->Result<BusinessReply> {
        let (_request,session)=identity(context)?;
        let values=self.output.materialize(input_fields(&input)?).await.map_err(|e|e.to_string())?;
        let user=codes(&values["user_codes"])?;
        let sequence=match scalar(&values["frame_sequence_no"]) {
            Value::Null=>0,
            value=>value.as_u64().or_else(||value.as_str().and_then(|v|v.parse().ok()))
                .ok_or("frame sequence must be a nonnegative integer")?,
        };
        let reset=text(&values["operation"])=="reset";
        let held=context["user_meta"]["session_hold"].as_bool().or_else(||context["config"]["session_hold"].as_bool()).unwrap_or(self.config.held);
        let cached={let mut s=self.state.lock().unwrap();if s.cancelled.contains(activation){return Err("activation cancelled".into());}
            let d=s.sessions.entry(session.clone()).or_default();if reset{d.state.reset();d.utf8.clear();}d.state.check().map_err(|e|e.to_string())?;
            d.state.pending.as_ref().filter(|p|p.sequence.checked_add(1)==Some(sequence)).cloned()};
        if held && !reset && cached.is_none() && sequence>0 {
            return Err("held continuation requires consecutive pending state; reset first".into());
        }
        let fallback: Option<Pending> = None;
        let mut history_len=if reset {0}else if let Some(p)=&cached {p.history_len}else{0};
        let actual_prefill=history_len==0;
        if scalar(&values["requested_prefill"]).as_bool().unwrap_or(false)!=actual_prefill{return Err("requested_prefill conflicts with authoritative history".into());}
        let mut extra=object(&values["input_extra_infos"])?;
        let select=|primary:&str,alias:&str|extra.get(primary).map(text).filter(|v|!v.is_empty())
            .or_else(||extra.get(alias).map(text)).unwrap_or_default();
        let voice=select("voice","voice_prompt");
        let persona=select("persona","text_prompt");
        let mut direct=Map::new();
        let kv_prefix=if actual_prefill {
            let voice=if voice.is_empty(){"NATF2.pt".into()}else{voice};let persona=if persona.is_empty(){PERSONA.into()}else{persona};
            let prompt=if values["prompt_token_ids"].is_null(){vec![]}else{numbers(&values["prompt_token_ids"])?};
            let prompt=self.prepare_prompt(activation,&persona,prompt).await?;
            history_len=if !self.config.voice_conditioning {
                1
            } else {
                let voice_rows=match self.config.voice_lengths.get(&voice) {
                    Some(&n)=>n,
                    None if self.config.voice_lengths.is_empty()=>0,
                    None=>return Err(format!("voice prompt {voice:?} not found in startup voice assets")),
                };
                voice_rows + prompt.len() + 2 * AUDIO_SILENCE_FRAME_CNT + 1
            };
            if history_len==0{return Err("empty conditioning".into());}
            let ids=vec![ZERO_TEXT_TOKEN;history_len];
            extra.insert("personaplex_prefill".into(),json!({"model_path":self.config.model_path,"voice":voice,"persona":persona,"prompt_token_ids":prompt}));
            direct=json!({"full_text_ids":ids,"request_step":0,
                "moshi_user_codes":vec![[-1i64;8];history_len],"moshi_model_codes":vec![[-1i64;8];history_len]}).as_object().unwrap().clone();
            self.state.lock().unwrap().sessions.get_mut(&session).unwrap().state.conditioning_completed(voice,persona).map_err(|e|e.to_string())?;0
        }else{
            let s=self.state.lock().unwrap();let d=&s.sessions[&session];d.state.validate_conditioning(&voice,&persona).map_err(|e|e.to_string())?;
            let tail=d.state.tail(sequence,history_len,user,held,fallback.as_ref()).map_err(|e|e.to_string())?;
            direct.insert(self.config.input_field.clone(),json!([tail.text]));direct.insert(self.config.hash_field.clone(),json!([tail.hash]));
            direct.insert(self.config.embedding_field.clone(),json!([vec![0.0f32;self.config.embedding_width]]));
            direct.extend(json!({"request_step":tail.start,"input_start_len":tail.start,"extend_len":1,"moshi_user_codes":[tail.user],"moshi_model_codes":[tail.model]}).as_object().unwrap().clone());tail.kv_prefix
        };
        let frame=Frame {sequence,generation:if text(&values["generation_id"]).is_empty(){session.clone()}else{text(&values["generation_id"])},final_frame:scalar(&values["session_final"]).as_bool().unwrap_or(false),history_len,kv_prefix,actual_prefill,user};
        let mut prepared=frame.prepare(Map::new(),object(&values["sampling_params"])?,extra).map_err(|e|e.to_string())?;prepared.extend(direct);
        // A fresh prompt is appended by the shared history writer; its current
        // snapshot is still empty. The assembled rows determine the new end.
        if actual_prefill {prepared.remove("prefill_len");}
        let mut fields=graph_output::typed_fields(prepared,&[(&self.config.input_field,Dtype::I32),(&self.config.hash_field,Dtype::I32),("moshi_user_codes",Dtype::I64),("moshi_model_codes",Dtype::I64)]).map_err(|e|e.to_string())?;
        if !actual_prefill {
            let mut emb=graph_output::tensor(vec![1,self.config.embedding_width],self.config.embedding_dtype,Value::Null);
            emb["value"]["value"]=json!([vec![0.0f32;self.config.embedding_width]]);
            fields.insert(self.config.embedding_field.clone(),json!([emb]));
        }
        for value in fields.values_mut() {
            value[0]["__omni_transport_adapter_v1__"]=json!("omni.allocation-info/v1");
        }
        let mut s=self.state.lock().unwrap();if s.cancelled.contains(activation){return Err("activation cancelled".into());}if s.active.contains_key(activation){return Err("duplicate activation".into());}
        s.active.insert(activation.into(),Active {session,frame,text:String::new(),tokens:vec![],model:None,finished:false});
        Ok(BusinessReply::Input(json!({"kind":"mapping","value":fields})))
    }
    async fn output(&self,activation:&str,mut fields:Fields)->Result<BusinessReply> {
        fields.retain(|k,_|matches!(k.as_str(),"output_text"|"output_tokens"|"audio_codes"|"finish"));
        let values=self.output.materialize(fields).await.map_err(|e|e.to_string())?;
        let mut s=self.state.lock().unwrap();if s.cancelled.contains(activation){return Err("output cancelled".into());}
        let State {active,sessions,..}=&mut *s;let a=active.get_mut(activation).ok_or("unknown activation")?;
        if a.finished{return Err("output after finish".into());}
        a.text.push_str(&text(&values["output_text"]));
        if !values["output_tokens"].is_null(){for id in numbers(&values["output_tokens"])?{a.tokens.push(i32::try_from(id).map_err(|_|"token outside i32")?);}}
        if !values["audio_codes"].is_null(){let codes=numbers(&values["audio_codes"])?;if codes.is_empty()||codes.len()%8!=0{return Err("invalid audio output shape".into());}a.model=Some(codes[codes.len()-8..].try_into().unwrap());}
        if scalar(&values["finish"])!=&Value::Bool(true){return Ok(BusinessReply::Frames(vec![]));}
        let d=sessions.get_mut(&a.session).ok_or("missing dialogue")?;
        let text=if a.text.is_empty(){decode(&mut d.utf8,&a.tokens,&self.config.pieces,a.frame.final_frame)?}else{std::mem::take(&mut a.text)};
        let result=a.frame.completed(&mut d.state,text,std::mem::take(&mut a.tokens),a.model).map_err(|e|e.to_string())?;
        a.finished=true;if a.frame.final_frame{d.utf8.clear();}
        Ok(BusinessReply::Frames(vec![graph_output::fields(result).map_err(|e|e.to_string())?]))
    }
}
impl Service for Moshi {
    fn call(&self,bytes:Vec<u8>)->ServiceFuture {let service=self.clone();Box::pin(async move {
        let result=async {let request:BusinessRequest=serde_json::from_slice(&bytes).map_err(|e|e.to_string())?;if request.version!=1{return Err("unsupported business protocol".into());}
            match request.call {
                BusinessCall::Prepare {activation,context,input}=>{let result=service.prepare(&activation,&context,input).await;if result.is_err(){if let Ok((_,session))=identity(&context){let mut s=service.state.lock().unwrap();let d=s.sessions.entry(session).or_default();d.state.cancel();d.utf8.clear();}}result},
                BusinessCall::Output {activation,fields}=>service.output(&activation,fields).await,
                BusinessCall::Cancel {activation}=>{service.state.lock().unwrap().cancelled.insert(activation);Ok(BusinessReply::Complete)},
                BusinessCall::Finish {activation,cancelled}=>{let mut s=service.state.lock().unwrap();let cancelled=s.cancelled.remove(&activation)||cancelled;if let Some(a)=s.active.remove(&activation){if cancelled||!a.finished{let d=s.sessions.entry(a.session).or_default();d.state.cancel();d.utf8.clear();}}Ok(BusinessReply::Complete)},
                BusinessCall::Release {context}=>{let (_,session)=identity(&context)?;let mut s=service.state.lock().unwrap();let d=s.sessions.entry(session).or_default();d.state.cancel();d.utf8.clear();Ok(BusinessReply::Complete)},
            }
        }.await;serde_json::to_vec(&BusinessResponse {version:1,reply:result.unwrap_or_else(BusinessReply::Error)}).unwrap()
    })}
}
#[cfg(feature="python")]
#[pyo3::pymodule]
fn omni_personaplex_generate_native(module:&pyo3::Bound<'_,pyo3::types::PyModule>)->pyo3::PyResult<()> {
    use pyo3::prelude::*;
    #[pyfunction]
    #[pyo3(signature=(config, output, history, tokenizer_model))]
    fn business_service<'py>(py:Python<'py>,config:&str,output:&Bound<'_,pyo3::types::PyCapsule>,history:Option<&Bound<'_,pyo3::types::PyCapsule>>,tokenizer_model:Vec<u8>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        use omni_native_runtime::{bindings::service_abi::import_capsule,service_abi::ExportedService};
        use omni_native_runtime::bindings::python::PythonBoundary as _;
        if history.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err("history_info has been removed; PersonaPlex uses held session state"));
        }
        let config:Config=serde_json::from_str(config).map_err(|e|pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        if config.embedding_width==0{return Err(pyo3::exceptions::PyValueError::new_err("embedding width must be positive"));}
        let tokenizer=py.without_gil(|| SentencePieceAsset::from_model(&tokenizer_model,Some(&config.tokenizer_sha256)))
            .map_err(|e|pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let service=ExportedService::new(Arc::new(Moshi {config:Arc::new(config),tokenizer,output:OutputBridge::new(import_capsule(output)?,"cpu".into()),state:Default::default()}));
        pyo3::types::PyCapsule::new_with_destructor(py,service,Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),|s,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(s))
    }
    module.add_function(wrap_pyfunction!(business_service,module)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_native_runtime::service_abi::ExportedService;
    struct History;
    impl Service for History {fn call(&self,_:Vec<u8>)->ServiceFuture {Box::pin(async {serde_json::to_vec(&json!({"status":"ok","data":{"history_len":6,"start":5,"metadata":{},"fields":{"ids":[[7]],"moshi_model_codes":[[30,31,32,33,34,35,36,37]],"moshi_user_codes":[[10,11,12,13,14,15,16,17]]}}})).unwrap()})}}
    fn native(service:impl Service)->Arc<NativeService> {let export=Arc::new(ExportedService::new(Arc::new(service)));unsafe{NativeService::import(export.table(),export.clone())}.unwrap()}
    fn service()->Moshi {let output=native(History);let tokenizer=SentencePieceAsset::from_model(include_bytes!("../../../utils/native_runtime/tests/text_codec_data/tiny-bpe.model"),None).unwrap();Moshi {config:Arc::new(Config {model_path:"unused".into(),tokenizer_sha256:tokenizer.sha256().into(),voice_conditioning:true,voice_lengths:Default::default(),held:false,input_field:"ids".into(),hash_field:"hashes".into(),embedding_field:"embs".into(),embedding_width:2,embedding_dtype:Dtype::Bf16,pieces:vec![vec![];128]}),tokenizer,output:OutputBridge::new(output,"cpu".into()),state:Default::default()}}
    async fn call(s:&Moshi,call:BusinessCall)->BusinessReply {serde_json::from_slice::<BusinessResponse>(&s.call(serde_json::to_vec(&BusinessRequest {version:1,call}).unwrap()).await).unwrap().reply}
    fn context(held:bool)->Value {json!({"request":{"gc_id":"g","session_id":"s"},"user_meta":{"session_hold":held}})}
    fn input(sequence:u64)->Value {json!({"kind":"mapping","value":graph_output::fields(json!({"user_codes":[20,21,22,23,24,25,26,27],"frame_sequence_no":sequence,"requested_prefill":false}).as_object().unwrap().clone()).unwrap()})}
    #[test]
    fn persona_rendering_keeps_python_business_rules() {
        for (text,expected) in [("  hello  ","<system> hello <system>"),
            ("\u{1c}\u{85}<system> exact \u{1f}","<system> exact"),
            ("\n\t\u{1c}",""),("<System> case","<system> <System> case <system>")] {
            assert_eq!(persona_text(text),expected);
        }
    }
    #[test]
    fn native_prefill_prepares_ids_once_and_explicit_or_empty_results_are_authoritative() {omni_native_runtime::task::block_on(async {
        let mut s=service();
        let text="  中文🙂 helpful assistant ";
        let expected=s.tokenizer.encode(&persona_text(text)).unwrap().into_iter().map(i64::from).collect::<Vec<_>>();
        assert_eq!(s.prepare_prompt("a",text,vec![]).await.unwrap(),expected);
        assert_eq!(s.prepare_prompt("a",text,vec![0,10,11]).await.unwrap(),vec![0,10,11]);
        assert_eq!(s.prepare_prompt("a","\n\t",vec![]).await.unwrap(),Vec::<i64>::new());
        assert!(s.prepare_prompt("a",text,vec![-1]).await.is_err());
        assert!(s.prepare_prompt("a",text,vec![i64::from(u32::MAX)+1]).await.is_err());
        Arc::get_mut(&mut s.config).unwrap().voice_conditioning=false;
        assert!(s.prepare_prompt("a",text,vec![]).await.unwrap().is_empty());
        s.state.lock().unwrap().cancelled.insert("a".into());
        assert!(s.prepare_prompt("a",text,vec![]).await.unwrap_err().contains("cancelled"));
    });}
    #[test]
    fn continuation_cache_preserves_original_dtype_and_delay() {omni_native_runtime::task::block_on(async {
        for sequence in [1,3] {let s=service();let prepare=|activation:&str|BusinessCall::Prepare {activation:activation.into(),context:context(false),input:input(sequence)};
            {let mut state=s.state.lock().unwrap();let d=state.sessions.entry("s".into()).or_default();d.state.reset();d.state.pending=Some(Pending {sequence:sequence-1,text:7,model:[30,31,32,33,34,35,36,37],user:[10,11,12,13,14,15,16,17],history_len:6});}
            let BusinessReply::Input(cached)=call(&s,prepare("b")).await else{panic!("cache failed")};
            let f=&cached["value"];
            assert_eq!(f["input_start_len"][0]["value"]["value"],5);
            assert_eq!(f["embs"][0]["value"]["dtype"],"torch.bfloat16");
            assert_eq!(f["moshi_user_codes"][0]["value"]["value"][0][0],20);
            assert_eq!(f["moshi_user_codes"][0]["value"]["value"][0][1],if sequence==1{2048}else{11});
        }
    });}
    #[test]
    fn cancel_before_prepare_and_idle_release_require_reset() {omni_native_runtime::task::block_on(async {
        let s=service();call(&s,BusinessCall::Cancel {activation:"a".into()}).await;
        assert!(matches!(call(&s,BusinessCall::Prepare {activation:"a".into(),context:context(false),input:input(1)}).await,BusinessReply::Error(_)));
        call(&s,BusinessCall::Finish {activation:"a".into(),cancelled:true}).await;
        assert!(s.state.lock().unwrap().sessions["s"].state.check().is_err());
        s.state.lock().unwrap().sessions.get_mut("s").unwrap().state.reset();
        assert!(matches!(call(&s,BusinessCall::Prepare {activation:"b".into(),context:context(true),input:input(1)}).await,BusinessReply::Error(_)));
        call(&s,BusinessCall::Release {context:context(false)}).await;
        assert!(s.state.lock().unwrap().sessions["s"].state.check().is_err());
    });}
    #[test]
    fn output_accumulates_terminal_audio_and_failed_stream_cannot_continue() {omni_native_runtime::task::block_on(async {
        let s=service();
        {let mut state=s.state.lock().unwrap();let d=state.sessions.entry("s".into()).or_default();d.state.pending=Some(Pending {sequence:0,text:7,model:[30,31,32,33,34,35,36,37],user:[10,11,12,13,14,15,16,17],history_len:6});}
        call(&s,BusinessCall::Prepare {activation:"a".into(),context:context(false),input:input(1)}).await;
        let fields=|v:Value|graph_output::fields(v.as_object().unwrap().clone()).unwrap();
        assert!(matches!(call(&s,BusinessCall::Output {activation:"a".into(),fields:fields(json!({"output_tokens":[7]}))}).await,BusinessReply::Frames(v) if v.is_empty()));
        let BusinessReply::Frames(frames)=call(&s,BusinessCall::Output {activation:"a".into(),fields:fields(json!({"audio_codes":[1,2,3,4,5,6,7,8],"finish":true}))}).await else{panic!("output failed")};
        assert_eq!(frames.len(),1);assert_eq!(s.state.lock().unwrap().sessions["s"].state.pending.as_ref().unwrap().history_len,7);
        call(&s,BusinessCall::Finish {activation:"a".into(),cancelled:false}).await;
        call(&s,BusinessCall::Prepare {activation:"b".into(),context:context(true),input:input(2)}).await;
        call(&s,BusinessCall::Finish {activation:"b".into(),cancelled:false}).await;
        assert!(s.state.lock().unwrap().sessions["s"].state.check().is_err());
    });}
    #[test]
    fn utf8_partial_bytes_are_per_session_and_final_flush_replaces_invalid_bytes() {
        let pieces=vec![vec![],vec![],vec![],vec![],b" Hello".to_vec(),vec![0xe5],vec![0xa5],vec![0xbd],vec![0xc3],vec![0x87],"alış".as_bytes().to_vec(),vec![b'!']];
        let(mut a,mut b)=(vec![],vec![]);
        assert_eq!(decode(&mut a,&[4,5],&pieces,false).unwrap()," Hello");
        assert_eq!(decode(&mut b,&[8],&pieces,false).unwrap(),"");
        assert_eq!(decode(&mut a,&[0,3,6],&pieces,false).unwrap(),"");
        assert_eq!(decode(&mut b,&[9,10],&pieces,true).unwrap(),"Çalış");
        assert_eq!(decode(&mut a,&[7,11],&pieces,true).unwrap(),"好!");
        assert!(a.is_empty()&&b.is_empty());
        assert_eq!(decode(&mut a,&[5],&pieces,true).unwrap(),"�");
        assert_eq!(decode(&mut a,&[5,11],&pieces,false).unwrap(),"�!");
    }
}
