//! Direct native HTTP → origin plan → result consumer. Entry's native-only
//! contract rejects Python bindings before request side effects and at execution.
use crate::{Error,Result};
use crate::python_extensions::TransformBinding;
use crate::python_graph_call::{NativeGraphPlan,OriginInputs,PythonGraphStartPlan};
use crate::roles::{graph_call::{OriginFuture,ResultBinding},http_graph::{GraphHttpState,TerminalPolicy},openai::{ChatOptions,ChatState,TranscriptionState},http_request};
use crate::roles::chunked_reload::{ChunkDecision,ChunkObservation,ChunkedReloadState,resolve_chunk_tokens};
use crate::transport::http::{Exchange,Handler,HttpRequest};
use crate::protocol::{RequestKey,ResultEnvelope,ResultKind};
use crate::execution::invocation::CancellationToken;
use pyo3::{prelude::*,types::PyDict};
use serde::Deserialize;
use serde_json::{Map,Value,json};
use std::{collections::HashMap,io,sync::{Arc,Mutex},time::{SystemTime,UNIX_EPOCH}};
use hyper::body::Bytes;
fn protocol(message:&str)->Error {Error::Protocol(message.into())}
fn output_error(error:io::Error)->Error {Error::RpcConnection(error.to_string())}
#[derive(Deserialize)]
struct Config {
    role:String,protocol:String,models:Value,input_fields:Vec<String>,text_output:String,
    policies:HashMap<String,TerminalPolicy>,cancel_reasons:Vec<String>,interrupt_name:String,
    #[serde(default)] chat_options:Map<String,Value>,
    #[serde(default)] graph_chat_options:HashMap<String,Map<String,Value>>,
    #[serde(default)] non_tool_graphs:Vec<String>,
    #[serde(default)] output_codecs:HashMap<String,crate::roles::detokenize::CodecConfigs>,
    #[serde(default)] media_file_types:Option<HashMap<String,String>>,
    #[serde(default)] materialize_plain:bool,
    #[serde(default)] native_materialize:bool,
    #[serde(default)] native_only:bool,
    #[serde(default)] default_media_policy:Option<omni_flow_compute_entry::http_media::DefaultMediaPolicy>,
    #[serde(default="default_cancel_pre_call")] cancel_pre_call:bool,
    #[serde(default)] reload_chunk_tokens:i64,
    #[serde(default)] reload_max_chunks:usize,
}
fn default_cancel_pre_call()->bool {true}
struct Route {request_limits:HashMap<String,crate::support::request_limit::RequestCountLimiter>,codecs:HashMap<String,Arc<crate::roles::detokenize::Codecs>>,entry_policy:Option<Arc<dyn crate::extensions::EntryPolicy>>,pcm_output:Option<crate::roles::http_audio::PcmOutput>,plans:HashMap<String,NativeGraphPlan>,config:Config,materialize:Option<TransformBinding>,materialize_async:bool,native_output:Option<omni_flow_data_flow_v2::sdk::output::OutputBridge>,media:Option<TransformBinding>,default_media_policy:Option<Arc<omni_flow_compute_entry::http_media::DefaultMediaPolicy>>,prepare:Option<TransformBinding>,prepare_async:bool}
// The existing limiter remains the capacity authority. This guard only ties
// its lease to the HTTP owner, which awaits the graph's physical drain.
struct HttpAdmission(Arc<crate::support::request_limit::RequestCountLease>);
impl Drop for HttpAdmission {fn drop(&mut self){self.0.release();}}
impl Route {
    fn validate_native_only(&self)->Result<()> {
        if !self.config.native_only {return Ok(());}
        if let Some(output)=&self.native_output {output.require_native_framework("Entry HTTP output execution",false).map_err(|error|protocol(&error))?;}
        for (name,binding) in [("prepare",self.prepare.as_ref()),("materialize",self.materialize.as_ref()),("media",self.media.as_ref())] {
            match binding {
                Some(TransformBinding::Python(_))=>return Err(protocol(&format!("native-only HTTP route requires a Rust {name} transform"))),
                Some(TransformBinding::Rust(transform))=>transform.execution_contract().require_native_framework(&format!("Entry HTTP {name}"),false).map_err(|error|protocol(&error))?,
                None=>(),
            }
        }
        if let Some(policy)=&self.entry_policy {policy.execution_contract().require_native_framework("Entry HTTP playback policy",false).map_err(|error|protocol(&error))?;}
        if !self.config.native_materialize && self.materialize.is_none() {return Err(protocol("native-only HTTP output requires native materialization or a Rust transform"));}
        if self.default_media_policy.is_none() && self.config.media_file_types.is_none() && self.media.is_none() {
            return Err(protocol("native-only HTTP media requires a native policy or Rust transform"));
        }
        Ok(())
    }
}

struct ResponseState {
    graph:GraphHttpState,
    chat:Option<ChatState>,
    transcription:Option<TranscriptionState>,
    failed:bool,
    chunk_observation:Option<ChunkObservation>,
    suppress_business_finish:bool,
}
struct ResponseBinding {
    route:Arc<Route>,plan:NativeGraphPlan,exchange:Arc<Exchange>,state:Arc<Mutex<ResponseState>>,codec:Option<Arc<Mutex<crate::roles::detokenize::OutputStream>>>,
    deferred_headers:Option<Vec<(String,String)>>,
}
impl ResponseBinding {
    async fn send(&self,frame:Option<Value>,cancel:Option<CancellationToken>,best_effort:bool)->Result<()> {
        let Some(frame)=frame else {return Ok(());};
        if frame["kind"]=="error" {self.state.lock().unwrap().failed=true;}
        let candidates={let state=self.state.lock().unwrap();state.chat.as_ref().map(|chat|
            chat.media_candidates(frame["kind"].as_str().unwrap_or(""),&frame["data"])).unwrap_or_default()};
        let media=if candidates.is_empty() {vec![]} else if let Some(policy)=&self.route.default_media_policy {
            omni_flow_compute_entry::http_media::load_default(candidates,policy.clone()).await.map_err(|e|Error::Runtime(e.to_string()))?
        } else if let Some(types)=&self.route.config.media_file_types {
            omni_flow_compute_entry::http_media::load(candidates,types.clone()).await.map_err(|e|Error::Runtime(e.to_string()))?
        }else if let Some(media)=&self.route.media {self.plan.materialize_media(candidates,media.clone()).await?}
        else{return Err(protocol("HTTP media requires a native media policy or transform"));};
        let response_state=self.state.clone();
        let trace=self.exchange.trace.clone();
        if let Some(trace)=&trace {trace.mark("http_output_format_queued");}
        let format_frame = move || -> Result<Vec<u8>> {
            if let Some(trace)=&trace {trace.mark("http_output_format_running");}
            let mut state=response_state.lock().unwrap();
            let result=Ok(
            if let Some(transcription)=&mut state.transcription {
                transcription.frame(frame["kind"].as_str().unwrap_or(""),&frame["data"]);vec![]
            } else if let Some(chat)=&mut state.chat {
                let frames=chat.frame(frame["kind"].as_str().unwrap_or(""),frame["data"].clone(),media)?;
                chat.encode(frames,false)
            } else {let mut bytes=serde_json::to_vec(&frame).map_err(|error|Error::Runtime(error.to_string()))?;bytes.push(b'\n');bytes});
            drop(state);
            if let Some(trace)=&trace {trace.mark("http_output_format_finished");}
            result
        };
        // Native HTTP routes already execute on the shared continuation
        // executor (`submit_continuation`), not on Tokio's IO readiness threads.
        // Avoid an extra continuation queue hop when already off the IO reactor.
        let bytes = if omni_native_runtime::task::in_native_execution() {
            format_frame()?
        } else {
            omni_native_runtime::task::submit_cpu(format_frame)
                .map_err(|e|Error::Runtime(e.into()))?.await
                .ok_or_else(||protocol("response CPU task was lost"))??
        };
        if let Some(trace)=&self.exchange.trace {trace.mark("http_output_format_resumed");}
        if !bytes.is_empty() {
            if best_effort {
                if !self.exchange.try_write(&bytes,false).map_err(output_error)? {
                    self.exchange.cancelled.cancel();
                }
            } else if let Some(cancel)=cancel {
                let write=self.exchange.write(Bytes::from(bytes));tokio::pin!(write);
                tokio::select! {biased;_=cancel.when_cancelled()=>return Err(Error::Settled),result=&mut write=>result.map_err(output_error)?}
            } else {self.exchange.write(Bytes::from(bytes)).await.map_err(output_error)?;}
        }
        Ok(())
    }
    async fn error(&self,message:String)->Result<()> {
        let frame={
            let mut state=self.state.lock().unwrap();
            if state.failed {return Ok(());}
            state.failed=true;
            let frame=state.graph.fail(message.clone());
            // A staged frame can fail media conversion after being taken for
            // commit. Every protocol must expose that error rather than EOF.
            frame.or_else(||Some(json!({"kind":"error","data":message})))
        };
        self.send(frame,None,true).await
    }
    async fn finish(&self)->Result<()> {
        // consume_native has returned only after the original graph owner has
        // joined its physical drain. Until here, SystemFinish is response data
        // held by GraphHttpState, never a success marker on the HTTP socket.
        let (frame, has_terminal_formatter) = {
            let mut state = self.state.lock().unwrap();
            (state.graph.commit_finish(), state.chat.is_some() || state.transcription.is_some())
        };
        if let Err(error)=self.send(frame,None,false).await {
            self.error(error.to_string()).await?;
        }
        // Already encoded streaming protocols have no buffered body to finalize.
        if !has_terminal_formatter && self.deferred_headers.is_none() {
            return self.exchange.finish().await.map_err(output_error);
        }
        let response_state=self.state.clone();
        let bytes=omni_native_runtime::task::submit_cpu(move || -> Result<Option<Vec<u8>>> {let mut state=response_state.lock().unwrap();
            Ok(if let Some(transcription)=&mut state.transcription {
                transcription.finish().map(|value|serde_json::to_vec(&value)).transpose().map_err(|error|Error::Runtime(error.to_string()))?
            } else {
                let encoded=state.chat.as_mut().map(|chat|{let frames=chat.finish();chat.encode(frames,true)});
                if state.chat.as_ref().is_some_and(ChatState::has_error) {state.failed=true;}
                encoded
            })
        }).map_err(|e|Error::Runtime(e.into()))?.await.ok_or_else(||protocol("response CPU task was lost"))??;
        if let Some(headers)=&self.deferred_headers {
            let status=if self.state.lock().unwrap().failed {500} else {200};
            self.exchange.start(status,headers.clone()).map_err(output_error)?;
        }
        if let Some(bytes)=bytes {if !bytes.is_empty(){self.exchange.write(Bytes::from(bytes)).await.map_err(output_error)?;}}
        self.exchange.finish().await.map_err(output_error)
    }
}
// The Arc is the concrete callback owner, so a native consumer can retain it
// across HTTP cancellation without a Python Task or another lifecycle ledger.
impl ResultBinding for Arc<ResponseBinding> {
    fn result(&self,envelope:ResultEnvelope,cancel:CancellationToken)->OriginFuture<bool> {
        let owner=self.clone();Box::pin(async move {
            if let Some(trace)=&owner.exchange.trace {trace.mark("http_result_consumer_entered");}
            if owner.state.lock().unwrap().graph.terminal(){return Ok(true);}
            let terminal=envelope.kind==ResultKind::SystemFinish;
            if envelope.kind==ResultKind::Error || (terminal && envelope.success==Some(false)) {
                let reason=envelope.error.unwrap_or_else(||"graph failed".into());
                let reason=if owner.route.config.cancel_reasons.contains(&reason){"cancelled".into()}else{reason};
                owner.error(reason).await?;return Ok(true);
            }
            if envelope.kind==ResultKind::BusinessFinish && owner.plan.formats_results() {return Ok(true);}
            let playback_request=envelope.request.clone();
            let data=Arc::unwrap_or_clone(envelope.data);
            let mut pcm=None;
            let value=if owner.route.config.native_materialize || owner.route.native_output.is_some() {
                use omni_flow_data_flow_v2::sdk::output;
                if !data.values().all(output::supported) {
                    return Err(protocol("default HTTP output requires native AllocationInfo or JSON; opaque values and custom wire adapters are unsupported"));
                }
                if !data.values().any(crate::python_payload::PayloadInner::has_reserved_json) {Value::Object(data)}
                else if let Some(output)=&owner.route.native_output {
                    // The service future owns real IO drain even after cancellation.
                    let result=output.for_request(envelope.request.gc_id(),Some(envelope.request.session_id())).materialize_binary(data,owner.route.pcm_output.as_ref().map(|c|c.input.as_str())).await.map_err(|e|Error::Runtime(e.to_string()))?;
                    if let Some(tensors)=result.binary {
                        let mut bytes=Vec::new();
                        for tensor in tensors {bytes.extend(omni_flow_data_flow_v2::sdk::output::tensor_pcm16(&tensor.spec,&tensor.bytes).map_err(|e|Error::Runtime(e.to_string()))?);}
                        pcm=Some(bytes);
                    }
                    result.fields
                } else {
                    let plan=output::plan(data,"cpu").map_err(|e|Error::Runtime(e.to_string()))?;
                    if !plan.reads.is_empty() {return Err(protocol("physical HTTP output requires the native MM output service"));}
                    output::finish(plan.fields)
                }
            } else {owner.plan.materialize_fields(envelope.request,data,owner.route.materialize.clone().ok_or_else(||protocol("HTTP output materializer is not bound"))?,owner.route.config.materialize_plain,owner.route.materialize_async,&cancel).await?};
            if let Some(trace)=&owner.exchange.trace {trace.mark("http_result_materialized");}
            let value=if let Some(config)=&owner.route.pcm_output {
                crate::roles::http_audio::materialize_pcm_bytes(value,config,pcm)?
            } else {value};
            let value=if envelope.kind==ResultKind::Wait {
                if let Some(playback)=&owner.route.entry_policy {playback.output(playback_request.session_id(),playback_request.gc_id(),value)?}else{value}
            }else{value};
            let value=if let Some(codec)=owner.codec.as_ref().filter(|_| envelope.kind!=ResultKind::BusinessFinish) {
                let codec=codec.clone();let terminal=envelope.kind==ResultKind::SystemFinish;
                omni_native_runtime::task::submit_cpu(move || -> Result<Value> {
                    let mut value=value;
                    if let Some(fields)=value.as_object_mut() {codec.lock().unwrap().frame(fields,terminal)?;}
                    Ok(value)
                }).map_err(|e|Error::Runtime(e.into()))?.await.ok_or_else(||protocol("decode CPU task was lost"))??
            } else {value};
            if let Some(tail)=value.get("_omni_result_tail").filter(|v|v.is_object()) {
                let text=crate::roles::openai::text(&tail[&owner.route.config.text_output]);
                let frame=owner.state.lock().unwrap().graph.wait(tail.clone(),&text);
                owner.send(frame,Some(cancel.clone()),false).await?;
            }
            if owner.codec.is_some() && terminal {
                let tail=crate::roles::openai::text(&value[&owner.route.config.text_output]);
                if !tail.is_empty() {
                    let frame=owner.state.lock().unwrap().graph.wait(json!({owner.route.config.text_output.clone():tail,"output_tokens":[]}),&tail);
                    owner.send(frame,Some(cancel.clone()),false).await?;
                }
            }
            let frame={let mut state=owner.state.lock().unwrap();match envelope.kind {
                ResultKind::Wait=>{
                    if value.as_object().is_none_or(Map::is_empty){return Ok(true);}
                    if let Some(obs)=&mut state.chunk_observation {
                        obs.observe_wait(&value,&owner.route.config.text_output);
                    }
                    let text=crate::roles::openai::text(&value[&owner.route.config.text_output]);
                    if !text.is_empty(){if let Some(trace)=&owner.exchange.trace{trace.mark("http_first_valid_output");}}
                    state.graph.wait(value,&text)
                },
                ResultKind::BusinessFinish|ResultKind::SystemFinish=>{
                    if let Some(obs)=&mut state.chunk_observation {
                        obs.observe_finish(&value);
                    }
                    let mut payload=if terminal {
                        let mut fields=value.get("_omni_result_finish").and_then(Value::as_object).cloned().unwrap_or_default();
                        fields.insert(crate::protocol::events::SYSTEM_FINISH.into(),json!([]));Value::Object(fields)
                    }else{value};
                    if let Some(payload)=payload.as_object_mut(){payload.insert("full_output_text".into(),json!(state.graph.full_text()));}
                    if !terminal && state.suppress_business_finish {
                        None
                    } else {
                        state.graph.finish(payload,terminal)
                    }
                },ResultKind::Error=>unreachable!(),
            }};
            owner.send(frame,Some(cancel),false).await?;Ok(true)
        })
    }
    fn cancelled(&self)->OriginFuture<()> {let owner=self.clone();Box::pin(async move{owner.error("cancelled".into()).await})}
}
async fn json_response(exchange:&Exchange,status:u16,value:Value)->io::Result<()> {
    exchange.start(status,vec![("content-type".into(),"application/json".into())])?;
    exchange.write(Bytes::from(serde_json::to_vec(&value).map_err(io::Error::other)?)).await?;exchange.finish().await
}
impl Route {
    async fn handle(self:Arc<Self>,request:HttpRequest,exchange:Arc<Exchange>,dispatcher:omni_native_runtime::bindings::dispatch::DispatchSender)->io::Result<()> {
        // Validate the actual stored variants before input conversion, IO or
        // graph admission. Python registration cannot weaken this contract.
        self.validate_native_only().map_err(io::Error::other)?;
        let transcription=self.config.protocol=="openai_transcription";
        let multipart=if transcription {
            let content_type=request.headers.iter().find(|(name,_)|name.eq_ignore_ascii_case("content-type")).map(|(_,value)|value.as_str()).unwrap_or("");
            Some(crate::roles::http_transcription::payload(content_type,request.body.clone()).await.map_err(Error::from))
        } else {None};
        let value=if let Some(value)=multipart {value} else {match request.json {Some(Ok(value))=>Ok(value),Some(Err(error))=>Err(Error::Protocol(error)),None=>serde_json::from_slice(&request.body).map_err(|error|Error::Protocol(error.to_string()))}};
        // Keep only lightweight chat metadata (role/tool_calls + non-messages keys)
        // for shared request fields across a custom business converter, avoiding
        // multi-MB base64 media clones on every multimodal HTTP request.
        let mut original_chat = if self.config.protocol == "prepared_chat" {
            value.as_ref().ok().and_then(Value::as_object)
                .filter(|body| body.contains_key("messages"))
                .map(|body| {
                    let mut slim = Map::with_capacity(body.len());
                    for (k, v) in body {
                        if k == "messages" {
                            if let Value::Array(msgs) = v {
                                let slim_msgs: Vec<Value> = msgs.iter().map(|m| {
                                    if let Value::Object(obj) = m {
                                        let mut sm = Map::new();
                                        if let Some(role) = obj.get("role") {
                                            sm.insert("role".into(), role.clone());
                                        }
                                        if let Some(tc) = obj.get("tool_calls") {
                                            sm.insert("tool_calls".into(), tc.clone());
                                        }
                                        Value::Object(sm)
                                    } else {
                                        Value::Null
                                    }
                                }).collect();
                                slim.insert("messages".into(), Value::Array(slim_msgs));
                            }
                        } else {
                            slim.insert(k.clone(), v.clone());
                        }
                    }
                    slim
                })
        } else {None};
        let value=match value {
            Ok(value)=>if let Some(prepare)=&self.prepare {
                let observer=exchange.trace.clone().map(|trace| std::sync::Arc::new(move |stage| {
                    use omni_native_runtime::bindings::business::BusinessStage;
                    trace.mark(match stage {
                        BusinessStage::Queued=>"http_python_prepare_queued",
                        BusinessStage::Dequeued=>"http_python_prepare_dequeued",
                        BusinessStage::GilRequested=>"http_python_prepare_gil_request",
                        BusinessStage::GilAcquired=>"http_python_prepare_gil_acquired",
                        BusinessStage::OwnerLoopEntered=>"http_python_prepare_owner_loop_entered",
                        BusinessStage::PythonReturned=>"http_python_prepare_return",
                    });
                }) as omni_native_runtime::bindings::business::BusinessObserver);
                // Shared boundary also covers native CPU queueing/conversion;
                // Python-only marks must not be invented for a Rust transform.
                if let Some(trace)=&exchange.trace {trace.mark("http_prepare_begin");}
                let result=if matches!(prepare,TransformBinding::Rust(_)) {
                    let native_observer=exchange.trace.clone().map(|trace| std::sync::Arc::new(move |stage| {
                        use crate::python_extensions::NativeTransformStage;
                        trace.mark(match stage {
                            NativeTransformStage::Queued=>"http_native_prepare_queued",
                            NativeTransformStage::Running=>"http_native_prepare_running",
                            NativeTransformStage::Finished=>"http_native_prepare_finished",
                            NativeTransformStage::Resumed=>"http_native_prepare_resumed",
                        });
                    }) as crate::python_extensions::NativeTransformObserver);
                    prepare.apply_native_observed(value,native_observer).await
                } else if self.prepare_async {
                    prepare.apply_awaitable(value,&dispatcher,&exchange.cancelled,observer).await
                } else {prepare.apply_observed(value,observer).await};
                if let Some(trace)=&exchange.trace {trace.mark("http_prepare_return");}
                result
            } else {Ok(value)},
            Err(error)=>Err(error),
        };
        let parsed=(||->Result<(Map<String,Value>,Option<ChatOptions>)>{
            let mut value=value?;
            if original_chat.is_some() {
                // Custom converters can own a different graph input schema. Only
                // the canonical request envelope has a shared merge contract.
                if let Some(input) = value.pointer_mut("/input_params/input_request") {
                    if !input.is_object() {return Err(protocol("prepared chat input_request must be an object"));}
                    let Value::Object(converted)=std::mem::take(input) else {unreachable!()};
                    let mut original = original_chat.take().unwrap();
                    if !converted.contains_key("messages") {
                        if let Ok(Value::Object(mut full)) = serde_json::from_slice::<Value>(&request.body) {
                            if let Some(full_msgs) = full.remove("messages") {
                                original.insert("messages".into(), full_msgs);
                            }
                        }
                    }
                    *input = Value::Object(crate::roles::chat_request::merge_owned(original, converted)?);
                }
            }
            let Value::Object(payload)=value else {return Err(protocol("request body must be a JSON object"));};
            if self.config.protocol=="graph" {return Ok((payload,None));}
            let prepared=self.config.protocol=="prepared_chat";
            let options_payload=if prepared {http_request::object(payload.get("_openai"),"prepared request requires _openai options")?} else {http_request::defaults(payload.clone(),&self.config.models)};
            let payload_options=&options_payload;
            let stream=match payload_options.get("stream") {None=>false,Some(Value::Bool(value))=>*value,_=>return Err(protocol("stream must be a boolean"))};
            let model=payload_options.get("model").and_then(Value::as_str).unwrap_or("").trim();
            if model.is_empty(){return Err(protocol("model is required"));}
            let graph=if prepared {Value::Object(payload)} else {http_request::graph_request(&options_payload,&self.config.models,&self.config.input_fields)?};
            if transcription {let Value::Object(graph)=graph else {unreachable!()};return Ok((graph,None));}
            let options=ChatOptions {request_id:payload_options.get("request_id").and_then(Value::as_str).map(str::to_owned).unwrap_or(format!("chatcmpl-{}",http_request::identifier()?)),model:model.into(),stream,
                created:SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs(),output_text_keys:vec!["output_text".into()],
                text_frame_kinds:vec!["wait".into()],media_fields:["response_json","image_response","video_response","response"].into_iter().map(str::to_owned).collect(),
                media_frame_kinds:vec!["wait".into(),"finish".into()],action_fields:vec!["action_response".into()],
                extension_fields:["audio","video_event","video_started","camera_ack"].into_iter().map(str::to_owned).collect(),reasoning_tags:false,emit_ack:true,initial_in_reasoning:None,reasoning_exit_markers:vec![],preformatted:false,audio_field:None,tool_protocol:None,tool_names:vec![],parallel_tool_calls:true,tool_parse_failure_mode:Default::default()};
            let mut options=serde_json::to_value(options).map_err(|error|Error::Protocol(error.to_string()))?;
            if let Some(declared)=graph.get("name").and_then(Value::as_str).and_then(|name|self.config.graph_chat_options.get(name)) {
                for (key,value) in declared {options.as_object_mut().unwrap().insert(key.clone(),value.clone());}
            }
            for (key,value) in &self.config.chat_options {if key != "pcm_output" {options.as_object_mut().unwrap().insert(key.clone(),value.clone());}}
            let dynamic_initial_in_reasoning = options
                .as_object_mut()
                .and_then(|obj| obj.remove("dynamic_initial_in_reasoning"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let mut options:ChatOptions=serde_json::from_value(options).map_err(|error|Error::Protocol(error.to_string()))?;
            if let Some(input)=graph.pointer("/input_params/input_request").and_then(Value::as_object).or(original_chat.as_ref()) {
                if options.reasoning_tags && dynamic_initial_in_reasoning {
                    options.initial_in_reasoning = Some(crate::roles::chat_request::resolve_initial_in_reasoning(
                        input,
                        options.initial_in_reasoning,
                    ));
                }
                if input.contains_key("messages") {
                    if input.get("tools").and_then(Value::as_array).is_some_and(|tools|!tools.is_empty()) &&
                        graph.get("name").and_then(Value::as_str).is_some_and(|name|self.config.non_tool_graphs.iter().any(|blocked|blocked==name)) {
                        return Err(protocol("this graph output contract does not support tools"));
                    }
                    let (protocol,names,parallel)=crate::roles::chat_request::output_protocol(input,options.tool_protocol.clone())?;
                    options.tool_protocol=protocol;options.tool_names=names;options.parallel_tool_calls=parallel;
                }
            }
            let Value::Object(graph)=graph else {unreachable!()};
            Ok((graph,Some(options)))
        })();
        let (mut request,chat)=match parsed {Ok(value)=>value,Err(error)=>return json_response(&exchange,400,json!({"error":{"message":error.to_string(),"type":"invalid_request_error","code":null}})).await};
        let prepared=(||->Result<_>{
            let name=request.get("name").and_then(Value::as_str).unwrap_or("").trim().to_owned();
            if name.is_empty(){return Err(protocol("request field 'name' is required"));}
            let meta=http_request::object(request.get("meta"),"request field meta must be an object")?;
            let session=meta.get("session_id").and_then(Value::as_str).unwrap_or("").to_owned();
            if session.is_empty(){return Err(protocol("meta.session_id is required"));}
            let input=match request.remove("input_params") {
                None|Some(Value::Null)=>Map::new(),Some(Value::Object(fields))=>fields,
                _=>return Err(protocol("request field input_params must be an object")),
            };
            let mut metadata=http_request::object(request.get("user_meta"),"request field user_meta must be an object")?;
            if let Some(hold)=request.get("session_hold").filter(|value|!value.is_null()) {
                if !hold.is_boolean(){return Err(protocol("session_hold must be boolean"));}
                metadata.insert("session_hold".into(),hold.clone());
            }
            if request.get("release_session").is_some_and(|value|!value.is_boolean()) {
                return Err(protocol("release_session must be boolean"));
            }
            metadata.insert("dp_room".into(),meta.get("dp_room").cloned().unwrap_or(json!(0)));metadata.insert("_request_meta".into(),json!(meta));
            let timeout=request.get("timeout").filter(|value|!value.is_null()).map(|value|value.as_f64().ok_or_else(||protocol("timeout must be a number"))).transpose()?;
            let timeout=timeout.filter(|value|*value>0.).map(crate::support::deadline::duration_from_seconds).transpose()?;
            Ok((name,session,input,metadata,timeout))
        })();
        let (name,session,inputs,metadata,timeout)=match prepared {Ok(value)=>value,Err(error)=>return json_response(&exchange,400,json!({"error":error.to_string()})).await};
        if name==self.config.interrupt_name {
            let Some(plan)=self.plans.values().next() else {return json_response(&exchange,503,json!({"error":"graph plans are not ready"})).await;};
            let result=plan.plan.cancellation.cancel(crate::roles::cancel_coordinator::CancelSpec {release_session:request.get("release_session").and_then(Value::as_bool).unwrap_or(false),session_id:session.clone(),gc_id:None,cancel_id:http_request::identifier().map_err(io::Error::other)?,reason:"user_interrupt".into(),wait:false,timeout_s:30.}).await;
            return match result {
                Ok(receipt) if receipt.failures.is_empty() && receipt.state!=crate::roles::cancellation::CancelReceiptState::Partial=>json_response(&exchange,200,json!({"ok":true,"session_id":session,"cancelled":receipt.target_gc_ids,"state":receipt.state,"drain_complete":matches!(receipt.state,crate::roles::cancellation::CancelReceiptState::Drained|crate::roles::cancellation::CancelReceiptState::NotFound)})).await,
                other=>json_response(&exchange,500,json!({"ok":false,"error":format!("{other:?}")})).await,
            };
        }
        let Some(plan)=self.plans.get(&name).cloned() else {return json_response(&exchange,400,json!({"error":format!("unknown graph call {name}")})).await;};
        let inputs=if let Some(playback)=&self.entry_policy {match playback.prepare(&name,&session,inputs) {Ok(value)=>value,Err(error)=>return json_response(&exchange,400,json!({"error":error.to_string()})).await}}else{inputs};
        let key=RequestKey::new(&session,crate::roles::service::new_gc_id(&name,&session).map_err(io::Error::other)?).map_err(io::Error::other)?;
        let _admission=if let Some(limiter)=self.request_limits.get(&name) {
            match limiter.try_acquire(&key) {
                Some(lease)=>Some(HttpAdmission(lease)),
                None=>{
                    let payload=if self.config.protocol=="graph" {json!({"error":"graph request capacity reached"})}
                        else {json!({"error":{"message":"graph request capacity reached","type":"rate_limit_error","code":"rate_limit_exceeded"}})};
                    exchange.start(429,vec![("content-type".into(),"application/json".into()),("retry-after".into(),"1".into())])?;
                    exchange.write(Bytes::from(serde_json::to_vec(&payload).map_err(io::Error::other)?)).await?;
                    return exchange.finish().await;
                },
            }
        }else{None};
        plan.bind_http_trace(&exchange,&key,&self.config.role);
        let content_type=if transcription {"application/json"} else {chat.as_ref().map(|chat|if chat.stream{"text/event-stream"}else{"application/json"}).unwrap_or("application/x-ndjson")};
        let headers=vec![("content-type".into(),content_type.into()),("cache-control".into(),"no-cache, no-transform".into()),("x-accel-buffering".into(),"no".into())];
        let deferred_headers=if chat.as_ref().is_some_and(|chat|!chat.stream) {Some(headers)}
            else {exchange.start(200,headers)?;None};
        let preserve_special=chat.as_ref().is_some_and(|chat|chat.tool_protocol.is_some()||chat.reasoning_tags);
        let sampling=inputs.get("input_request").and_then(|v|v.get("sampling_params")).and_then(Value::as_object).cloned().unwrap_or_default();
        let codec=self.codecs.get(&name).map(|codec|->Result<_>{let mut stream=codec.stream(preserve_special);
            stream.configure(&sampling,preserve_special)?;Ok(Arc::new(Mutex::new(stream)))
        }).transpose().map_err(io::Error::other)?;
        let chunk_tokens=resolve_chunk_tokens(&inputs,self.config.reload_chunk_tokens).map_err(io::Error::other)?;
        let mut chunk_state=ChunkedReloadState::maybe_new(
            key.gc_id().to_owned(),
            &inputs,
            chunk_tokens,
            self.config.reload_max_chunks,
        ).map_err(io::Error::other)?;
        let chunked=chunk_state.is_some();
        let binding=Arc::new(ResponseBinding {route:self.clone(),plan:plan.clone(),exchange:exchange.clone(),deferred_headers,codec,state:Arc::new(Mutex::new(ResponseState {
            graph:GraphHttpState::new(name.clone(),self.config.policies.get(&name).cloned()).map_err(io::Error::other)?,
            chat:chat.map(ChatState::new).transpose().map_err(io::Error::other)?,
            transcription:transcription.then(TranscriptionState::default),
            failed:false,
            chunk_observation:chunked.then(ChunkObservation::default),
            suppress_business_finish:chunked,
        }))});
        if exchange.cancelled.is_cancelled(){return Ok(());}
        let result=if let Some(ref mut reload)=chunk_state {
            let mut chunk_key=key;
            let overall_deadline=timeout.and_then(crate::support::deadline::after);
            let final_result:Result<()>;
            loop {
                let chunk_timeout=match overall_deadline {
                    Some(deadline)=>{
                        let remaining=deadline.saturating_duration_since(std::time::Instant::now());
                        if remaining.is_zero() {
                            final_result=Err(Error::RpcTimeout("chunked reload request deadline exceeded".into()));
                            break;
                        }
                        Some(remaining)
                    }
                    None=>timeout,
                };
                let chunk_inputs=match reload.build_chunk_inputs() {
                    Ok(value)=>value,
                    Err(error)=>{final_result=Err(Error::Protocol(error.to_string()));break;}
                };
                let mut chunk_metadata=metadata.clone();
                chunk_metadata.insert("reload_chunk_index".into(),json!(reload.chunk_index()));
                let step_result=match plan.start(chunk_key,OriginInputs::Json(chunk_inputs),chunk_metadata,self.config.cancel_pre_call,None,None) {
                    Ok(ticket)=>{
                        let token=ticket.cancellation();let body=ticket.consume_native(Arc::new(binding.clone()),chunk_timeout);tokio::pin!(body);
                        tokio::select! {biased;result=&mut body=>result,_=exchange.cancelled.cancelled()=>{token.cancel();body.await}}
                    },Err(error)=>Err(error),
                };
                if step_result.is_err() || exchange.cancelled.is_cancelled() {
                    final_result=step_result;
                    break;
                }
                let (obs,failed)={
                    let mut state=binding.state.lock().unwrap();
                    let obs=state.chunk_observation.replace(ChunkObservation::default()).unwrap_or_default();
                    (obs,state.failed)
                };
                if failed {
                    final_result=Ok(());
                    break;
                }
                match reload.advance(obs) {
                    ChunkDecision::Continue {..}=>{
                        binding.state.lock().unwrap().graph.reset_for_next_chunk();
                        match crate::roles::service::new_gc_id(&name,&session)
                            .and_then(|gc_id|RequestKey::new(&session,gc_id)) {
                            Ok(next_key)=>{chunk_key=next_key;}
                            Err(error)=>{final_result=Err(error);break;}
                        }
                    }
                    ChunkDecision::Finished=>{
                        final_result=Ok(());
                        break;
                    }
                }
            }
            final_result
        } else {
            match plan.start(key,OriginInputs::Json(inputs),metadata,self.config.cancel_pre_call,None,None) {
                Ok(ticket)=>{
                    let token=ticket.cancellation();let body=ticket.consume_native(Arc::new(binding.clone()),timeout);tokio::pin!(body);
                    tokio::select! {biased;result=&mut body=>result,_=exchange.cancelled.cancelled()=>{token.cancel();body.await}}
                },Err(error)=>Err(error),
            }
        };
        if let Err(error)=&result {
            if !exchange.cancelled.is_cancelled() {binding.error(error.to_string()).await.map_err(io::Error::other)?;}
        }
        if !exchange.cancelled.is_cancelled(){binding.finish().await.map_err(io::Error::other)?;}
        result.map_err(io::Error::other)
    }
}
#[pyclass(name="NativeGraphHttpRoute",module="omni_flow.control_flow._native")]
pub(crate) struct PythonNativeGraphHttpRoute {route:Arc<Route>,fallback:Option<Py<PyAny>>}
impl PythonNativeGraphHttpRoute {
    pub(crate) fn handler(&self,dispatcher:omni_native_runtime::bindings::dispatch::DispatchSender)->Handler {
        let route=self.route.clone();
        Arc::new(move |request,exchange| {
            let body=route.clone().handle(request,exchange,dispatcher.clone());
            Box::pin(async move {
                // HTTP transport retains its tracked handler and disconnect
                // token until the same graph owner physically drains. Protocol
                // orchestration resumes on native continuation workers; sockets
                // and timers retain their original reactor context.
                omni_native_runtime::io::submit_continuation(body)?.await
                    .ok_or_else(||io::Error::other("native HTTP continuation stopped"))?
            })
        })
    }
}
#[pymethods]
impl PythonNativeGraphHttpRoute {
    #[new]
    #[pyo3(signature=(plans,config,materialize=None,media=None,fallback=None,prepare=None,native_output=None,playback=None,request_limits=None))]
    fn new(py:Python<'_>,plans:&Bound<'_,PyDict>,config:&Bound<'_,PyAny>,materialize:Option<Py<PyAny>>,media:Option<Py<PyAny>>,fallback:Option<Py<PyAny>>,prepare:Option<Py<PyAny>>,native_output:Option<(Py<pyo3::types::PyCapsule>,String)>,playback:Option<PyRef<'_,crate::python_entry_playback::PythonEntryPlayback>>,request_limits:Option<&Bound<'_,PyDict>>)->PyResult<Self> {
        let mut bound=HashMap::new();for (name,plan) in plans {bound.insert(name.extract()?,plan.extract::<PyRef<'_,PythonGraphStartPlan>>()?.native.clone());}
        let mut config:Config=crate::python_protocol::from_python(config)?;
        if !["graph","openai_chat","openai_transcription","prepared_chat"].contains(&config.protocol.as_str()){return Err(pyo3::exceptions::PyValueError::new_err("unsupported native graph HTTP protocol"));}
        if (config.protocol=="prepared_chat") != prepare.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err("prepared_chat requires a prepare converter; other protocols do not accept one"));
        }
        for key in config.chat_options.keys() {
            if !["output_text_keys","text_frame_kinds","media_fields","media_frame_kinds","action_fields","extension_fields","reasoning_tags","emit_ack","audio_field","pcm_output","tool_protocol","tool_parse_failure_mode"].contains(&key.as_str()) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!("unsupported chat protocol option {key}")));
            }
        }
        if let Some(types)=&config.media_file_types {omni_flow_compute_entry::http_media::validate(types).map_err(|e|crate::python_graph_call::error(e.into()))?;}
        let pcm_output=config.chat_options.get("pcm_output").map(crate::roles::http_audio::PcmOutput::parse).transpose().map_err(|e|crate::python_graph_call::error(e.into()))?;
        for policy in config.policies.values(){policy.validate().map_err(|e|crate::python_graph_call::error(e.into()))?;}
        let prepare=prepare.map(|value|TransformBinding::bind(py,value)).transpose()?;
        let prepare_async=prepare.as_ref().map(|binding|binding.is_async(py)).transpose()?.unwrap_or(false);
        let materialize=materialize.map(|value|TransformBinding::bind(py,value)).transpose()?;
        let materialize_async=materialize.as_ref().map(|binding|binding.is_async(py)).transpose()?.unwrap_or(false);
        let media=media.map(|value|TransformBinding::bind(py,value)).transpose()?;
        let default_media_policy=config.default_media_policy.take().map(Arc::new);
        if let Some(policy)=&default_media_policy {policy.validate().map_err(|e|crate::python_graph_call::error(e.into()))?;}
        if config.native_only && fallback.is_some() {return Err(pyo3::exceptions::PyTypeError::new_err("native-only HTTP route cannot retain a Python fallback"));}
        let native_output=native_output.map(|(capsule,target)| {
            let mut service=omni_native_runtime::bindings::service_abi::import_capsule(capsule.bind(py))?;
            if config.native_only {service=service.native_only("Entry HTTP output",false).map_err(pyo3::exceptions::PyTypeError::new_err)?;}
            Ok::<_,PyErr>(omni_flow_data_flow_v2::sdk::output::OutputBridge::new(service,target))
        }).transpose()?;
        let codecs=py.allow_threads(||config.output_codecs.iter().map(|(name,config)| {
            if !bound.contains_key(name) {return Err(protocol("output codec references unknown graph"));}
            Ok((name.clone(),Arc::new(crate::roles::detokenize::Codecs::new(config.clone().into_vec())?)))
        }).collect::<Result<HashMap<_,_>>>()).map_err(crate::python_graph_call::error)?;
        if let Some(protocol)=config.chat_options.get("tool_protocol").filter(|v|!v.is_null()) {
            let protocol:crate::roles::tool_output::ToolProtocol=serde_json::from_value(protocol.clone()).map_err(|e|pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
            protocol.validate().map_err(|e|crate::python_graph_call::error(e.into()))?;
        }
        let mut limits=HashMap::new();
        if let Some(request_limits)=request_limits {for (name,limiter) in request_limits {
            let name:String=name.extract()?;
            if !bound.contains_key(&name){return Err(pyo3::exceptions::PyValueError::new_err("request limit references unknown graph"));}
            let limiter=limiter.extract::<PyRef<'_,crate::python_support::PythonRequestCountLimiter>>()?.limiter.clone();
            if limiter.limit()<=0{return Err(pyo3::exceptions::PyValueError::new_err("graph request limit must be positive"));}
            limits.insert(name,limiter);
        }}
        let route=Arc::new(Route {request_limits:limits,codecs,entry_policy:playback.map(|p|p.policy()),pcm_output,plans:bound,config,materialize,materialize_async,native_output,media,default_media_policy,prepare,prepare_async});
        route.validate_native_only().map_err(crate::python_graph_call::error)?;
        // This is the same branch selected by ResponseBinding. Validate the
        // retained binding before publishing the route, not after graph IO has
        // already begun. Unused callbacks do not select an execution path.
        if !route.config.native_materialize && route.native_output.is_none() {
            let materialize = route.materialize.clone().ok_or_else(||
                pyo3::exceptions::PyTypeError::new_err("HTTP output materializer is not bound"))?;
            crate::python_graph_call::native_http_transform(materialize)
                .map_err(|error|pyo3::exceptions::PyTypeError::new_err(error.to_string()))?;
        }
        Ok(Self {route,fallback})
    }
    #[getter]
    fn fallback(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        if self.route.config.native_only {return Err(pyo3::exceptions::PyTypeError::new_err("native-only HTTP route cannot downgrade to a Python fallback"));}
        self.fallback.as_ref().map(|fallback|fallback.clone_ref(py))
            .ok_or_else(||pyo3::exceptions::PyTypeError::new_err("HTTP route has no Python fallback"))
    }
    #[getter]
    fn native_only(&self)->bool {self.route.config.native_only}
}
pub(crate) fn register(module:&Bound<'_,PyModule>)->PyResult<()> {module.add_class::<PythonNativeGraphHttpRoute>()}

#[cfg(test)]
mod native_only_tests {
    use super::*;
    struct Transform(omni_native_runtime::service_abi::ExecutionContract);
    impl crate::extensions::Transform for Transform {
        fn execution_contract(&self)->omni_native_runtime::service_abi::ExecutionContract {self.0}
        fn transform(&self,_:Value)->Result<Value> {panic!("a contract gate must precede callback side effects")}
    }
    fn route(contract:omni_native_runtime::service_abi::ExecutionContract)->Route {
        Route {request_limits:HashMap::new(),codecs:HashMap::new(),entry_policy:None,pcm_output:None,plans:HashMap::new(),
            config:serde_json::from_value(json!({"role":"entry","protocol":"graph","models":[],"input_fields":[],"text_output":"text","policies":{},"cancel_reasons":[],"interrupt_name":"interrupt","native_only":true,"media_file_types":{}})).unwrap(),
            materialize:Some(TransformBinding::Rust(Arc::new(Transform(contract)))),materialize_async:false,native_output:None,media:None,default_media_policy:None,prepare:None,prepare_async:false}
    }
    #[test]
    fn actual_rust_variant_cannot_hide_unverified_python_or_model_dependencies() {
        use omni_native_runtime::service_abi::ExecutionContract as E;
        for contract in [E::UNVERIFIED,E::PYTHON_RUNTIME,E::MODEL_COMPUTE,E::NATIVE.union(E::PYTHON_RUNTIME)] {
            assert!(route(contract).validate_native_only().is_err());
        }
        assert!(route(E::NATIVE).validate_native_only().is_ok());
    }
}
