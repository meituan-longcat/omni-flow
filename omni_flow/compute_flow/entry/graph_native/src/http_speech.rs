//! Shared speech HTTP policy. GraphClient remains the sole graph, ACK,
//! cancellation and physical-drain owner, including sequential text segments.
use crate::{invalid, http_sequence::cpu};
use omni_flow_compute_entry::{http_audio, http_request};
use omni_flow_control::{extensions::{Context, GraphRequest, Implementation, Registry},
    execution::invocation::CancellationToken, protocol::{RequestKey, ResultEnvelope, ResultKind},
    roles::graph_call::{OriginFuture, ResultBinding}, transport::http::{Exchange, HttpRequest}, Error, Result};
use omni_flow_data_flow_v2::sdk::output::{self, OutputBridge};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::sync::{Arc, Mutex};

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config { graph: String, sample_rate: u32, allow_unconditioned_text_split: bool,
    #[serde(default="default_cancel_pre_call")] cancel_pre_call: bool }
fn default_cancel_pre_call()->bool {true}
struct Request { session: String, segments: Vec<Map<String,Value>>, stream: bool, json: bool }
fn truth(value:&Value)->bool {match value {Value::Null=>false,Value::Bool(v)=>*v,Value::String(v)=>!v.is_empty(),Value::Array(v)=>!v.is_empty(),Value::Object(v)=>!v.is_empty(),Value::Number(v)=>v.as_f64()!=Some(0.)}}
fn text(value:&Value)->String {match value {Value::Null|Value::Bool(false)=>String::new(), Value::String(v)=>v.clone(), Value::Bool(true)=>"True".into(),value if !truth(value)=>String::new(),value=>value.to_string()}}
fn integer(value:Option<&Value>)->Result<usize> {match value {None|Some(Value::Null)=>Ok(0),Some(Value::String(v))=>v.parse().map_err(invalid),Some(Value::Bool(v))=>Ok(usize::from(*v)),Some(Value::Number(v))=>v.as_u64().and_then(|v|usize::try_from(v).ok()).ok_or_else(||invalid("max_segment_chars must be nonnegative")),_=>Err(invalid("max_segment_chars must be an integer"))}}
fn strip(value:&str)->&str {value.trim_matches(|c:char|c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))}
fn split(value:&str,mode:&str,limit:usize)->Result<Vec<String>> {
    let value=strip(value);if value.is_empty(){return Err(invalid("input cannot be empty"));}
    if !["none","sentence","clause"].contains(&mode){return Err(invalid("split_granularity must be none, sentence, or clause"));}
    let chars:Vec<char>=value.chars().collect();let mut natural=vec![];let mut start=0;let mut i=0;
    while i<chars.len() {
        let boundary=mode!="none" && (".!?。！？".contains(chars[i]) || mode=="clause" && ",;:，；：、".contains(chars[i]));
        if !boundary {i+=1;continue;}
        i+=1;
        while i<chars.len() && (".!?。！？".contains(chars[i]) || mode=="clause" && ",;:，；：、".contains(chars[i])) {i+=1;}
        while i<chars.len() && "\"'’”」』】）)".contains(chars[i]) {i+=1;}
        natural.push(chars[start..i].iter().collect::<String>());start=i;
    }
    if start<chars.len(){natural.push(chars[start..].iter().collect());}
    let mut out=vec![];
    for part in natural {let mut rest=strip(&part).to_owned();
        while limit>0 && rest.chars().count()>limit {
            let chars:Vec<char>=rest.chars().collect();let at=chars[..chars.len().min(limit+1)].iter().rposition(|c|matches!(c,' '|'\n'|'\t')).filter(|at|*at>0).unwrap_or(limit);
            let head=strip(&chars[..at].iter().collect::<String>()).to_owned();if !head.is_empty(){out.push(head);}
            rest=strip(&chars[at..].iter().collect::<String>()).to_owned();
        }
        if !rest.is_empty(){out.push(rest);}
    }
    Ok(out)
}
impl Request {
    fn parse(value:Value,config:&Config)->Result<Self> {
        let mut body=value.as_object().cloned().ok_or_else(||invalid("TTS request must be a JSON object"))?;
        let stream=body.get("stream").map(|v|v.as_bool().ok_or_else(||invalid("stream must be a boolean"))).transpose()?.unwrap_or(false);
        let option=|name:&str,default:&str|body.get(name).map(text).unwrap_or_else(||default.into()).trim().to_lowercase();
        if stream && option("response_format","wav")!="pcm" {return Err(invalid("stream=true requires response_format='pcm'"));}
        let format=option("stream_format","audio");if !["audio","raw","pcm","json","ndjson"].contains(&format.as_str()){return Err(invalid("stream_format must be audio or json"));}
        let mut mode=option("split_granularity","none");let mut limit=integer(body.get("max_segment_chars"))?;
        if !config.allow_unconditioned_text_split && !body.get("references").is_some_and(truth) && !body.get("ref_audio").is_some_and(truth) {mode="none".into();limit=0;}
        let input=text(body.get("input").or_else(||body.get("text")).unwrap_or(&Value::Null));
        let session=body.remove("session_id").map(|v|text(&v)).unwrap_or(http_request::identifier().map_err(invalid)?);
        let segments=split(&input,&mode,limit)?.into_iter().map(|segment|{let mut part=body.clone();part.insert("input".into(),json!(segment));part.remove("text");part}).collect();
        Ok(Self {session,segments,stream,json:matches!(format.as_str(),"json"|"ndjson")})
    }
}
#[derive(Default)]
struct State { rate:Option<u32>, pcm:Vec<u8>, terminal:bool, cancelled:bool }
struct Consumer {state:Arc<Mutex<State>>,exchange:Arc<Exchange>,output:Option<OutputBridge>,stream:bool,json:bool,config:Config,index:usize,count:usize}
fn scalar(mut value:&Value)->&Value {while let Value::Array(v)=value {if v.len()!=1 {break;}value=&v[0];}value}
impl ResultBinding for Consumer {
    fn cancelled(&self)->OriginFuture<()> {
        // Stop delivery only. The original GraphClient still joins any in-flight
        // materialization/compute and owns physical drain before its final ACK.
        self.exchange.cancelled.cancel();
        let mut state=self.state.lock().unwrap();
        state.cancelled=true;
        state.pcm.clear();
        drop(state);
        Box::pin(async {Ok(())})
    }

    fn result(&self,event:ResultEnvelope,_cancel:CancellationToken)->OriginFuture<bool> {
        let state=self.state.clone();let exchange=self.exchange.clone();let output=self.output.clone();let stream=self.stream;let json_mode=self.json;let default=self.config.sample_rate;let index=self.index;let count=self.count;
        Box::pin(async move {
            if state.lock().unwrap().cancelled {return Err(Error::Settled);}
            if event.kind==ResultKind::Error || event.success==Some(false) {return Err(Error::Runtime(event.error.unwrap_or_else(||"speech graph failed".into())));}
            if event.kind==ResultKind::SystemFinish {let mut state=state.lock().unwrap();if state.cancelled {return Err(Error::Settled);}state.terminal=true;return Ok(true);}
            // The old audio callback consumed WAIT outputs, never business
            // finish flags. Reprocessing those flags could duplicate PCM.
            if event.kind!=ResultKind::Wait {return Ok(true);}
            let fields=Arc::unwrap_or_clone(event.data);
            // Binary native output avoids materializing audio as JSON numbers.
            let (fields,pcm)=if let Some(output)=output {
                let result=output.for_request(event.request.gc_id(),Some(event.request.session_id())).materialize_binary(fields,Some("audio_parts")).await.map_err(crate::native_io_error)?;
                let pcm=result.binary.map(|tensors|tensors.into_iter().try_fold(Vec::new(),|mut bytes,tensor| {bytes.extend(output::tensor_pcm16(&tensor.spec,&tensor.bytes)?);Ok::<_,omni_flow_data_flow_v2::types::DataFlowError>(bytes)})).transpose().map_err(crate::native_io_error)?;
                (result.fields,pcm)
            } else {let plan=output::plan(fields,"cpu").map_err(crate::native_io_error)?;if !plan.reads.is_empty(){return Err(invalid("speech HTTP requires the native MM output service"));}(output::finish(plan.fields),None)};
            let bytes=cpu(move || {
                let fields=fields.as_object().ok_or_else(||invalid("invalid speech output"))?;
                let Some(samples)=fields.get("audio_parts").filter(|_|pcm.is_none()).or_else(||pcm.as_ref().map(|_|&Value::Null)) else {return Ok(vec![]);};
                let mut state=state.lock().unwrap();
                if state.cancelled {return Err(Error::Settled);}
                let rate=fields.get("sample_rate").map(scalar).map(|v|v.as_u64().and_then(|v|u32::try_from(v).ok()).filter(|v|*v>0).ok_or_else(||invalid("audio graph returned an invalid sample rate"))).transpose()?.unwrap_or(state.rate.unwrap_or(default));
                if state.rate.is_some_and(|prior|prior!=rate){return Err(invalid("audio sample rate changed within one response"));}
                if stream && !json_mode && rate!=default {return Err(invalid("audio sample rate differs from the streaming response header"));}
                state.rate=Some(rate);let pcm=match pcm {Some(pcm)=>pcm,None=>http_audio::pcm16_bytes(samples).map_err(invalid)?};
                if !stream {state.pcm.extend(pcm);return Ok(vec![]);}
                if !json_mode {return Ok(pcm);}
                let value=json!({"audio":base64::encode(pcm),"sample_rate":rate,
                    "sequence_no":fields.get("decoded_sequence_no").map(scalar).unwrap_or(&json!(0)),
                    "finished":fields.get("decoder_finish").map(scalar).is_some_and(truth),
                    "call_index":index,"call_count":count,"segment_index":index,"segment_count":count});
                let mut bytes=serde_json::to_vec(&value).map_err(invalid)?;bytes.push(b'\n');Ok(bytes)
            }).await?;
            if !bytes.is_empty(){exchange.write(bytes.into()).await.map_err(|e|Error::RpcConnection(e.to_string()))?;}
            Ok(true)
        })
    }
}
struct Route {config:Config,context:Context}
impl Route {
    async fn handle(self:Arc<Self>,request:HttpRequest,exchange:Arc<Exchange>)->std::io::Result<()> {
        for graph in self.context.graphs.values() {graph.execution_contract().require_native_framework("Entry speech graph execution",true).map_err(std::io::Error::other)?;}
        if let Some(output)=&self.context.output {output.require_native_framework("Entry speech execution",false).map_err(std::io::Error::other)?;}
        let route=self.clone();let input=cpu(move || {let value=match request.json {Some(value)=>value.map_err(invalid)?,None=>serde_json::from_slice(&request.body).map_err(invalid)?};Request::parse(value,&route.config)}).await;
        let input=match input {Ok(input)=>input,Err(error)=>{exchange.start(400,vec![("content-type".into(),"application/json".into())])?;exchange.write(serde_json::to_vec(&json!({"error":error.to_string()})).map_err(std::io::Error::other)?.into()).await?;return exchange.finish().await;}};
        if input.stream {exchange.start(200,if input.json {vec![("content-type".into(),"application/x-ndjson".into())]}else{vec![("content-type".into(),"audio/pcm".into()),("x-sample-rate".into(),self.config.sample_rate.to_string()),("x-channels".into(),"1".into()),("x-bit-depth".into(),"16".into())]})?;}
        let state=Arc::new(Mutex::new(State::default()));let count=input.segments.len();
        for (index,segment) in input.segments.into_iter().enumerate() {
            if exchange.cancelled.is_cancelled(){return Err(std::io::Error::other("speech HTTP cancelled"));}
            state.lock().unwrap().terminal=false;
            let consumer=Arc::new(Consumer {state:state.clone(),exchange:exchange.clone(),output:self.context.output.clone(),stream:input.stream,json:input.json,config:self.config.clone(),index,count});
            self.context.graphs[&self.config.graph].call(GraphRequest {request:RequestKey::new(input.session.clone(),http_request::identifier().map_err(std::io::Error::other)?).map_err(std::io::Error::other)?,inputs:Map::from_iter([("tts_request".into(),json!(segment))]),metadata:Map::from_iter([("generation_id".into(),json!(format!("{}:{index}",input.session)))]),cancel_pre_call:self.config.cancel_pre_call,timeout:None,cancellation:exchange.cancelled.clone()},consumer).await.map_err(std::io::Error::other)?;
            {let state=state.lock().unwrap();if state.cancelled || !state.terminal {return Err(std::io::Error::other("speech graph cancelled or ended without physical SYSTEM_FINISH"));}}
        }
        // No successful EOF/WAV precedes every segment's physical drain.
        if !input.stream {let state=state.clone();let rate=self.config.sample_rate;let wav=cpu(move ||{let mut state=state.lock().unwrap();if state.cancelled {return Err(Error::Settled);}http_audio::wav_bytes(&std::mem::take(&mut state.pcm),state.rate.unwrap_or(rate),1).map_err(invalid)}).await.map_err(std::io::Error::other)?;exchange.start(200,vec![("content-type".into(),"audio/wav".into())])?;exchange.write(wav.into()).await?;}
        exchange.finish().await
    }
}
struct RequestPolicy(Config);
impl omni_flow_control::extensions::Transform for RequestPolicy {
    fn execution_contract(&self)->omni_flow_control::extensions::ExecutionContract {omni_flow_control::extensions::ExecutionContract::NATIVE}
    fn transform(&self,value:Value)->Result<Value> {
        let request=Request::parse(value,&self.0)?;
        Ok(json!({"session_id":request.session,"segments":request.segments,"stream":request.stream,"json":request.json}))
    }
}
pub fn register(registry:&Registry)->Result<()> {
    registry.register("entry.speech_request",Arc::new(|value| {
        let config:Config=serde_json::from_value(value).map_err(invalid)?;
        if config.sample_rate==0 {return Err(invalid("speech sample rate must be positive"));}
        Ok(Implementation::Transform(Arc::new(RequestPolicy(config))))
    }))?;
    registry.register_with_context("entry.speech_http",Arc::new(|value,context| {
        let config:Config=serde_json::from_value(value).map_err(invalid)?;
        if config.sample_rate==0 || !context.graphs.contains_key(&config.graph){return Err(invalid("speech requires a positive sample rate and an existing graph binding"));}
        if let Some(output)=&context.output {output.require_native_framework("Entry speech output",false).map_err(invalid)?;}
        for graph in context.graphs.values() {graph.execution_contract().require_native_framework("Entry speech graph",true).map_err(invalid)?;}
        let effects=context.output.as_ref().map(OutputBridge::execution_contract).unwrap_or(omni_flow_control::extensions::ExecutionContract::NATIVE);
        let route=Arc::new(Route {config,context});
        Ok(Implementation::Http(omni_flow_control::extensions::HttpImplementation::new(Arc::new(move |request,exchange|Box::pin(route.clone().handle(request,exchange))),effects)))
    }))
}
#[cfg(test)]
mod tests {
    use super::*;
    fn config(allow:bool)->Config {Config {graph:"speech".into(),sample_rate:24000,allow_unconditioned_text_split:allow,cancel_pre_call:true}}
    #[test]
    fn splitting_keeps_unicode_closers_and_whitespace_hard_limits() {
        assert_eq!(split("你好。\" Next! 结束", "sentence",0).unwrap(),["你好。\"","Next!","结束"]);
        assert_eq!(split("a,b; c。 d", "clause",0).unwrap(),["a,","b;","c。","d"]);
        assert_eq!(split("\u{1c}hello\u{1f}","none",0).unwrap(),["hello"]);
        assert_eq!(split("abc de 你好世界", "none",3).unwrap(),["abc","de","你好世","界"]);
        assert!(split(" ","none",0).is_err());assert!(split("x","bad",0).is_err());
    }
    #[test]
    fn request_preserves_segment_controls_and_conditioning_policy() {
        let raw=json!({"session_id":"s","input":"one. two!","stream":true,"response_format":"pcm","stream_format":"ndjson","split_granularity":"sentence","model":"declared"});
        let request=Request::parse(raw.clone(),&config(true)).unwrap();assert!(request.stream&&request.json);assert_eq!(request.session,"s");assert_eq!(request.segments.len(),2);assert_eq!(request.segments[1]["input"],"two!");assert!(request.segments[0].get("session_id").is_none());assert_eq!(request.segments[0]["model"],"declared");
        assert_eq!(Request::parse(raw.clone(),&config(false)).unwrap().segments.len(),1);
        let mut conditioned=raw;conditioned["references"]=json!([{"audio":"uri"}]);assert_eq!(Request::parse(conditioned,&config(false)).unwrap().segments.len(),2);
        assert!(Request::parse(json!({"input":"x","stream":1}),&config(true)).is_err());
        assert!(Request::parse(json!({"input":"x","stream":true}),&config(true)).is_err());
        assert!(Request::parse(json!({"input":"x","max_segment_chars":-1}),&config(true)).is_err());
    }
}

#[cfg(test)]
mod transport_tests {
    use super::*;
    use omni_flow_control::{extensions::GraphClient,roles::{cancel_coordinator::CancelSpec,cancellation::CancelReceipt},transport::http::HttpServer};
    use omni_native_runtime::promise::{promise,Promise};
    use std::{io::{Read,Write},sync::mpsc,time::Duration};
    struct Graph {calls:Arc<Mutex<Vec<Value>>>,gate:Mutex<Option<Promise<()>>>,staged:mpsc::Sender<()>,fail:bool}
    impl GraphClient for Graph {
        fn execution_contract(&self)->omni_flow_control::extensions::ExecutionContract {omni_flow_control::extensions::ExecutionContract::NATIVE}
        fn call(&self,request:GraphRequest,consumer:Arc<dyn ResultBinding>)->OriginFuture<()> {
            self.calls.lock().unwrap().push(json!({"inputs":request.inputs,"meta":request.metadata}));
            let gate=self.gate.lock().unwrap().take();let staged=self.staged.clone();let fail=self.fail;
            Box::pin(async move {
                let event=|kind,data|ResultEnvelope {request:request.request.clone(),result_id:"fixture".into(),sequence:0u64.into(),kind,data:Arc::new(data),success:Some(true),terminal_status:None,error:None};
                consumer.result(event(ResultKind::Wait,json!({"audio_parts":[0.25,0.5],"sample_rate":16000,"decoded_sequence_no":3,"decoder_finish":true}).as_object().unwrap().clone()),CancellationToken::default()).await?;
                consumer.result(event(ResultKind::SystemFinish,Map::new()),CancellationToken::default()).await?;
                if let Some(gate)=gate {staged.send(()).unwrap();gate.await.ok_or_else(||invalid("fixture drain owner stopped"))?;}
                if fail {return Err(invalid("actual graph drain failed"));}
                Ok(())
            })
        }
        fn cancel(&self,_:CancelSpec)->OriginFuture<CancelReceipt> {Box::pin(async {Err(invalid("fixture does not cancel outside the original request token"))})}
    }
    fn run(stream:bool,json_mode:bool,fail:bool) {
        let (release,gate)=promise();let (staged,seen)=mpsc::channel();let calls=Arc::new(Mutex::new(vec![]));
        let mut context=Context::default();context.graphs.insert("speech".into(),Arc::new(Graph {calls:calls.clone(),gate:Mutex::new(Some(gate)),staged,fail}));
        let registry=Registry::default();register(&registry).unwrap();
        let handler=match registry.resolve_with_context("entry.speech_http",json!({"graph":"speech","sample_rate":16000,"allow_unconditioned_text_split":true}),context).unwrap() {Implementation::Http(handler)=>handler.handler(),_=>panic!("speech route must be native HTTP")};
        let routes=std::collections::HashMap::from([(("POST".into(),"/speech".into()),handler)]);
        let server=HttpServer::start("127.0.0.1",0,routes,65536).unwrap();let address=server.address;
        let body=serde_json::to_vec(&json!({"input":"First. Next!","session_id":"same-session","split_granularity":"sentence","stream":stream,"response_format":if stream {"pcm"}else{"wav"},"stream_format":if json_mode {"json"}else{"audio"}})).unwrap();
        let (complete,received)=mpsc::channel();
        let client=std::thread::spawn(move || {let mut socket=std::net::TcpStream::connect(address).unwrap();socket.set_read_timeout(Some(Duration::from_secs(10))).unwrap();write!(socket,"POST /speech HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: {}\r\nContent-Type: application/json\r\n\r\n",body.len()).unwrap();socket.write_all(&body).unwrap();let mut response=vec![];let read=socket.read_to_end(&mut response);complete.send((read.is_ok(),response)).unwrap();});
        seen.recv_timeout(Duration::from_secs(10)).unwrap();
        assert!(matches!(received.try_recv(),Err(mpsc::TryRecvError::Empty)),"EOF preceded actual graph drain");
        release.resolve(());let (success,response)=received.recv_timeout(Duration::from_secs(10)).unwrap();client.join().unwrap();
        let calls=calls.lock().unwrap();
        if fail {assert_eq!(calls.len(),1);assert!(!response.windows(4).any(|w|w==b"RIFF"));}
        else {assert!(success);assert_eq!(calls.len(),2);assert_eq!(calls[0]["inputs"]["tts_request"]["input"],"First.");assert_eq!(calls[1]["inputs"]["tts_request"]["input"],"Next!");assert_eq!(calls[1]["meta"]["generation_id"],"same-session:1");
            if !stream {assert!(response.windows(4).any(|w|w==b"RIFF"));assert!(response.windows(4).any(|w|w==[255,31,255,63]));}
            else if json_mode {let text=String::from_utf8_lossy(&response);assert!(text.contains("\"segment_index\":0"));assert!(text.contains("\"segment_index\":1"));assert!(text.contains("\"sequence_no\":3"));}
            else {assert!(response.windows(4).any(|w|w==[255,31,255,63]));}
        }
        drop(calls);server.stop();omni_native_runtime::task::block_on(server.drained());
    }
    #[test] fn wav_joins_sequential_segments_only_after_physical_drain(){run(false,false,false);}
    #[test] fn pcm_stream_preserves_bytes_and_waits_for_drain(){run(true,false,false);}
    #[test] fn ndjson_stream_preserves_segment_sequence_and_sample_rate(){run(true,true,false);}
    #[test] fn drain_error_never_returns_successful_wav_or_runs_next_segment(){run(false,false,true);}
}
