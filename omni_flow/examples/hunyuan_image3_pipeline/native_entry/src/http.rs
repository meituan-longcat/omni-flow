//! Native Hunyuan multi-stage business orchestration. GraphClient owns every
//! activation, timeout, callback ACK, cancellation and physical drain.
use super::{
    answer::Answer, conversation::History, image_output::ImageOutput, llm_output::LlmOutput, Converter,
};
use omni_flow_compute_entry::{http_request, openai::ChatOptions};
use omni_flow_compute_entry_graph::http_sequence::{self as shared, Requests, Response};
use omni_flow_control::{
    execution::invocation::CancellationToken,
    extensions::{Context, GraphRequest, Implementation, Registry, Transform},
    protocol::{RequestKey, ResultEnvelope, ResultKind},
    roles::{
        cancel_coordinator::CancelSpec,
        graph_call::{OriginFuture, ResultBinding},
    },
    transport::http::{Exchange, HttpRequest},
    Error, Result,
};
use serde_json::{json, Map, Value};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio_util::sync::CancellationToken as RequestToken;
fn invalid(e: impl ToString) -> Error {
    Error::Protocol(e.to_string())
}
fn check(token: &RequestToken) -> Result<()> {
    if token.is_cancelled() {
        Err(Error::Settled)
    } else {
        Ok(())
    }
}
async fn apply(policy: Arc<dyn Transform>, value: Value) -> Result<Value> {
    policy.execution_contract().require_native_framework("Entry multi-stage transform",false).map_err(invalid)?;
    shared::cpu(move || policy.transform(value)).await
}
async fn json_response(exchange: &Exchange, status: u16, value: Value) -> std::io::Result<()> {
    let bytes = shared::cpu(move || serde_json::to_vec(&value).map_err(invalid))
        .await
        .map_err(std::io::Error::other)?;
    exchange.start(
        status,
        vec![("content-type".into(), "application/json".into())],
    )?;
    exchange.write(bytes.into()).await?;
    exchange.finish().await
}
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Understand,
    Ar,
    Image,
}
#[derive(Default)]
struct PhaseState {
    done: bool,
    cancelled: bool,
    summary: Option<Value>,
    terminal: Option<Value>,
}
struct Phase {
    mode: Mode,
    policy: Arc<dyn Transform>,
    answer: Arc<Answer>,
    response: Arc<Response>,
    output: Option<omni_flow_data_flow_v2::sdk::output::OutputBridge>,
    state: Arc<Mutex<PhaseState>>,
    token: RequestToken,
}
impl ResultBinding for Phase {
    fn result(&self, event: ResultEnvelope, _cancel: CancellationToken) -> OriginFuture<bool> {
        let mode = self.mode;
        let policy = self.policy.clone();
        let answer = self.answer.clone();
        let response = self.response.clone();
        let output = self.output.clone();
        let state = self.state.clone();
        let token = self.token.clone();
        Box::pin(async move {
            if event.kind == ResultKind::Error || event.success == Some(false) {
                return Err(Error::Runtime(
                    event
                        .error
                        .unwrap_or_else(|| "graph execution failed".into()),
                ));
            }
            check(&token)?;
            let kind = event.kind;
            let data = shared::materialize(Arc::unwrap_or_clone(event.data), output.map(|output|output.for_request(event.request.gc_id(),Some(event.request.session_id())))).await?;
            let frames=shared::cpu(move|| {
                let mut state=state.lock().unwrap();
                if state.done {return Ok(vec![]);}
                let mut frames=vec![];
                let mut feed=|data:Value,wait:bool|->Result<()> {
                    if mode==Mode::Image {
                        let result=policy.transform(if wait{json!({"wait":data})}else{json!({"finish":data})})?;
                        frames.extend(result["frames"].as_array().cloned().unwrap_or_default());
                    }else if wait || mode==Mode::Ar {
                        let result=policy.transform(json!({"wait":wait,"data":data}))?;
                        frames.extend(result["frames"].as_array().cloned().unwrap_or_default());
                    }Ok(())
                };
                if kind==ResultKind::SystemFinish {
                    // Graph-call formatter may flush incomplete UTF-8 at its
                    // terminal boundary. Consume that tail without replaying IDs.
                    if let Some(tail)=data.get("_omni_result_tail").and_then(Value::as_object) {
                        if tail.get("output_text").and_then(Value::as_str).is_some_and(|s|!s.is_empty()) || mode==Mode::Image {
                            feed(json!(tail),mode!=Mode::Image)?;
                        }
                    }
                    let result=policy.transform(if mode==Mode::Image{json!({"system_finish":true})}else{json!({"finish":true})})?;
                    state.done=true;
                    if mode==Mode::Image {
                        state.terminal=result["frames"].as_array().and_then(|frames|frames.iter().find(|frame|frame["kind"]=="finish")).cloned();
                        state.summary=Some(json!({"image_path":result["image_path"]}));
                    }else {
                        let summary=result["summary"].clone();
                        if mode==Mode::Understand {
                            let answer=answer.transform(json!({"tokens":summary["tokens"],"text":summary["text"]}))?;
                            state.terminal=Some(json!({"kind":"finish","task":"understand","data":{
                                "full_output_text":answer["text"],"full_output_tokens":summary["tokens"]}}));
                            state.summary=Some(answer);
                        }else {
                            state.terminal=summary.get("terminal_frame").filter(|v|!v.is_null()).cloned();
                            state.summary=Some(summary);
                        }
                    }
                }else {feed(data,kind==ResultKind::Wait)?;}
                Ok(frames)
            }).await?;
            check(&token)?;
            for frame in frames {
                response.frame(frame, vec![]).await?;
            }
            Ok(true)
        })
    }
    fn cancelled(&self) -> OriginFuture<()> {
        self.token.cancel();
        self.state.lock().unwrap().cancelled = true;
        Box::pin(async { Ok(()) })
    }
}
struct Route {
    context: Context,
    converter: Arc<Converter>,
    answer: Arc<Answer>,
    history: Arc<History>,
    requests: Requests,
    types: HashMap<String, String>,
    models: Map<String, Value>,
}
struct Input {
    session: String,
    task: String,
    params: Map<String, Value>,
    metadata: Map<String, Value>,
    timeout: Option<Duration>,
    openai: Option<Value>,
}
impl Route {
    fn input(&self, value: Value) -> Result<Input> {
        let body = value
            .as_object()
            .ok_or_else(|| invalid("request must be an object"))?;
        let meta =
            http_request::object(body.get("meta"), "meta must be an object").map_err(invalid)?;
        let session = match meta.get("session_id") {
            None | Some(Value::Null) => None,
            Some(value) => Some(
                value
                    .as_str()
                    .ok_or_else(|| invalid("session_id must be a string"))?,
            ),
        }
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or(format!(
            "e2e-{}",
            http_request::identifier().map_err(invalid)?
        ));
        let params =
            http_request::object(body.get("input_params"), "input_params must be an object")
                .map_err(invalid)?;
        let task = match params.get("task") {
            None | Some(Value::Null) => "auto_split",
            Some(value) => value
                .as_str()
                .ok_or_else(|| invalid("task must be a string"))?,
        }
        .to_lowercase();
        if params
            .get("tools")
            .is_some_and(|v| !v.is_null() && v != &json!([]))
        {
            return Err(invalid("this output protocol does not support tools"));
        }
        if !matches!(task.as_str(), "understand" | "generate" | "auto_split") {
            return Err(invalid("unknown task"));
        }
        let mut metadata =
            http_request::object(body.get("user_meta"), "user_meta must be an object")
                .map_err(invalid)?;
        metadata.insert(
            "dp_room".into(),
            meta.get("dp_room").cloned().unwrap_or(json!(0)),
        );
        metadata.insert("_request_meta".into(), json!(meta));
        let timeout = body
            .get("timeout")
            .filter(|v| !v.is_null())
            .map(|v| v.as_f64().ok_or_else(|| invalid("timeout must be numeric")))
            .transpose()?;
        let timeout = timeout
            .filter(|value| *value > 0.)
            .map(Duration::try_from_secs_f64)
            .transpose()
            .map_err(invalid)?;
        for key in ["sampling_params", "diffusion_params"] {
            http_request::object(params.get(key), &format!("{key} must be an object"))
                .map_err(invalid)?;
        }
        Ok(Input {
            session,
            task,
            params,
            metadata,
            timeout,
            openai: body.get("_openai").filter(|v| !v.is_null()).cloned(),
        })
    }
    fn chat(&self, input: &Input) -> Result<Option<ChatOptions>> {
        let Some(chat) = &input.openai else {
            return Ok(None);
        };
        let model = chat["model"]
            .as_str()
            .ok_or_else(|| invalid("OpenAI model must be a string"))?;
        Ok(Some(ChatOptions {
            request_id: chat["request_id"]
                .as_str()
                .ok_or_else(|| invalid("request_id required"))?
                .into(),
            model: model.into(),
            stream: chat["stream"]
                .as_bool()
                .ok_or_else(|| invalid("stream must be boolean"))?,
            created: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
            output_text_keys: vec!["output_text".into()],
            text_frame_kinds: vec!["wait".into(), "finish".into()],
            media_fields: vec!["image_path".into()],
            media_frame_kinds: vec!["finish".into()],
            action_fields: vec![],
            extension_fields: vec![],
            reasoning_tags: self
                .models
                .get(model)
                .and_then(|v| v.get("reasoning_tags"))
                .and_then(Value::as_bool)
                .unwrap_or(false),
            emit_ack: true,
            initial_in_reasoning: None,
            reasoning_exit_markers: vec![],
            preformatted: input.task == "understand",
            audio_field: None,
            tool_protocol: None,
            tool_names: vec![],
            parallel_tool_calls: true,
            tool_parse_failure_mode: Default::default(),
        }))
    }
    async fn phase(
        &self,
        input: &Input,
        name: &str,
        session: String,
        request: Value,
        mode: Mode,
        response: Arc<Response>,
        token: RequestToken,
    ) -> Result<(Value, Option<Value>)> {
        check(&token)?;
        let policy: Arc<dyn Transform> = match mode {
            Mode::Understand => {
                if input.openai.is_some() {
                    Arc::new(LlmOutput::understand_openai(self.answer.codec()))
                } else {
                    Arc::new(LlmOutput::understand())
                }
            }
            Mode::Ar => Arc::new(LlmOutput::default()),
            Mode::Image => Arc::new(ImageOutput::new(
                json!({"graph":name,"task":input.task,"phase":if name=="auto_dit"{json!("dit")}else{Value::Null}}),
            )?),
        };
        let state = Arc::new(Mutex::new(PhaseState::default()));
        let consumer = Arc::new(Phase {
            mode,
            policy,
            answer: self.answer.clone(),
            response,
            output: self.context.output.clone(),
            state: state.clone(),
            token: token.clone(),
        });
        let graph = self
            .context
            .graphs
            .get(name)
            .ok_or_else(|| invalid("missing graph binding"))?;
        graph
            .call(
                GraphRequest {
                    request: RequestKey::new(
                        session,
                        http_request::identifier().map_err(invalid)?,
                    )?,
                    inputs: json!({"input_request":request})
                        .as_object()
                        .unwrap()
                        .clone(),
                    metadata: input.metadata.clone(),
                    cancel_pre_call: true,
                    timeout: input.timeout,
                    cancellation: token.clone(),
                },
                consumer,
            )
            .await?;
        // GraphClient completion, including failure, is the physical drain fence.
        check(&token)?;
        let mut state = state.lock().unwrap();
        if state.cancelled {
            return Err(Error::Settled);
        }
        if !state.done {
            return Err(invalid(format!("{name} graph ended without SYSTEM_FINISH")));
        }
        let summary = state
            .summary
            .take()
            .ok_or_else(|| invalid("phase produced no summary"))?;
        if mode == Mode::Image && summary["image_path"].as_str().is_none() {
            return Err(invalid(format!(
                "{name} graph completed without an image output"
            )));
        }
        Ok((summary, state.terminal.take()))
    }
    async fn execute(
        &self,
        input: &Input,
        messages: Value,
        response: Arc<Response>,
        token: RequestToken,
    ) -> Result<()> {
        let mut sampling = http_request::object(
            input.params.get("sampling_params"),
            "sampling_params must be an object",
        )
        .map_err(invalid)?;
        let diffusion = http_request::object(
            input.params.get("diffusion_params"),
            "diffusion_params must be an object",
        )
        .map_err(invalid)?;
        let mut flow = Map::new();
        for key in [
            "system_prompt",
            "use_system_prompt",
            "infer_align_image_size",
        ] {
            if let Some(value) = input.params.get(key) {
                flow.insert(key.into(), value.clone());
            }
        }
        let (summary, terminal) = if input.task == "understand" {
            sampling.entry("max_new_tokens").or_insert(json!(512));
            self.phase(input,"understand",input.session.clone(),json!({"messages":messages,"sampling_params":sampling,"_hunyuan_flow":{"task":"understand"}}),Mode::Understand,response.clone(),token.clone()).await?
        } else if input.task == "generate" {
            flow.insert("task".into(), json!("generate"));
            flow.insert(
                "bot_task".into(),
                input
                    .params
                    .get("bot_task")
                    .cloned()
                    .unwrap_or(json!("image")),
            );
            flow.entry("infer_align_image_size").or_insert(json!(false));
            self.phase(input,"generate",input.session.clone(),json!({"messages":messages,"sampling_params":sampling,"diffusion_params":diffusion,"_hunyuan_flow":flow}),Mode::Image,response.clone(),token.clone()).await?
        } else {
            flow.insert("task".into(), json!("auto_llm"));
            flow.insert(
                "bot_task".into(),
                input
                    .params
                    .get("bot_task")
                    .cloned()
                    .unwrap_or(json!("think_recaption")),
            );
            flow.insert(
                "need_ratio".into(),
                input
                    .params
                    .get("need_ratio")
                    .cloned()
                    .unwrap_or(json!(true)),
            );
            let (ar,terminal)=self.phase(input,"auto_llm",format!("{}-llm",input.session),json!({"messages":messages,"sampling_params":sampling,"diffusion_params":diffusion,"_hunyuan_flow":flow}),Mode::Ar,response.clone(),token.clone()).await?;
            if ar["ratio_token"].is_null() {
                (ar, terminal)
            } else {
                flow.insert("task".into(), json!("auto_dit"));
                flow.remove("need_ratio");
                flow.insert("cot_tokens".into(), ar["tokens"].clone());
                self.phase(input,"auto_dit",format!("{}-dit",input.session),json!({"messages":messages,"sampling_params":sampling,"diffusion_params":diffusion,"_hunyuan_flow":flow}),Mode::Image,response.clone(),token.clone()).await?
            }
        };
        check(&token)?;
        let path = summary
            .get("image_path")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let media = shared::media(
            path.clone().into_iter().collect(),
            self.types.clone(),
            Some("image/png".into()),
        )
        .await?;
        check(&token)?;
        // No response terminal or history commit precedes physical graph drain
        // and required media IO. The same loaded bytes serve both consumers.
        let commit = json!({"op":"commit","session_id":input.session,
            "messages":input.params.get("messages").cloned().unwrap_or(json!([])),"text":summary.get("text").cloned().unwrap_or(json!("")),
            "image_path":path,"media":media.first()});
        let history = self.history.clone();
        let commit_token = token.clone();
        shared::cpu(move || {
            check(&commit_token)?;
            history.transform(commit)
        })
        .await?;
        check(&token)?;
        if let Some(frame) = terminal {
            response.frame(frame, media).await?;
        }
        Ok(())
    }
    async fn interrupt(&self, value: &Value, exchange: &Exchange) -> std::io::Result<()> {
        let Some(session) = value["meta"]["session_id"]
            .as_str()
            .filter(|s| !s.is_empty())
        else {
            return json_response(
                exchange,
                400,
                json!({"ok":false,"error":"interrupt requires meta.session_id"}),
            )
            .await;
        };
        self.requests.cancel(session);
        let mut cancelled = vec![];
        let mut drain_complete = true;
        // Bound graphs all belong to this Entry role and share its coordinator.
        let graph = self.context.graphs.get("understand").unwrap();
        for target in [
            session.to_owned(),
            format!("{session}-llm"),
            format!("{session}-dit"),
        ] {
            let result = graph
                .cancel(CancelSpec {
                    release_session: false,
                    session_id: target,
                    gc_id: None,
                    cancel_id: http_request::identifier().map_err(std::io::Error::other)?,
                    reason: "user_interrupt".into(),
                    timeout_s: 30.,
                    wait: false,
                })
                .await;
            match result.and_then(|receipt| {
                drain_complete &= matches!(receipt.state,
                    omni_flow_control::roles::cancellation::CancelReceiptState::Drained |
                    omni_flow_control::roles::cancellation::CancelReceiptState::NotFound);
                receipt.checked_targets()
            }) {
                Ok(targets) => cancelled.extend(targets),
                Err(error) => {
                    return json_response(
                        exchange,
                        500,
                        json!({"ok":false,"error":error.to_string()}),
                    )
                    .await
                }
            }
        }
        cancelled.sort();
        cancelled.dedup();
        json_response(
            exchange,
            200,
            json!({"ok":true,"session_id":session,"cancelled":cancelled,
                "state":if drain_complete {"drained"} else {"accepted"},"drain_complete":drain_complete}),
        )
        .await
    }
    async fn handle(
        self: Arc<Self>,
        request: HttpRequest,
        exchange: Arc<Exchange>,
    ) -> std::io::Result<()> {
        for graph in self.context.graphs.values() {graph.execution_contract().require_native_framework("Entry multi-stage graph execution",true).map_err(std::io::Error::other)?;}
        if let Some(output)=&self.context.output {output.require_native_framework("Entry multi-stage output execution",false).map_err(std::io::Error::other)?;}
        let chat = request.uri.split('?').next() == Some("/v1/chat/completions");
        let parsed = shared::cpu(move || match request.json {
            Some(value) => value.map_err(invalid),
            None => serde_json::from_slice(&request.body).map_err(invalid),
        })
        .await;
        let value =
            match parsed {
                Ok(value) => value,
                Err(error) => return json_response(
                    &exchange,
                    400,
                    json!({"error":{"message":error.to_string(),"type":"invalid_request_error"}}),
                )
                .await,
            };
        if value["name"] == "interrupt_or_abort" {
            return self.interrupt(&value, &exchange).await;
        }
        let value = if chat {
            match apply(self.converter.clone(), value).await {
                Ok(value) => value,
                Err(error) => return json_response(
                    &exchange,
                    400,
                    json!({"error":{"message":error.to_string(),"type":"invalid_request_error"}}),
                )
                .await,
            }
        } else {
            value
        };
        let route = self.clone();
        let input = match shared::cpu(move || route.input(value)).await {
            Ok(input) => input,
            Err(error) => {
                return json_response(&exchange, 400, json!({"error":error.to_string()})).await
            }
        };
        let scope = self
            .requests
            .enter(
                input.session.clone(),
                http_request::identifier().map_err(std::io::Error::other)?,
                &exchange.cancelled,
            )
            .map_err(std::io::Error::other)?;
        let messages=match apply(self.history.clone(),json!({"op":"prepare","session_id":input.session,"messages":input.params.get("messages").cloned().unwrap_or(json!([]))})).await {
            Ok(value)=>value["messages"].clone(),Err(error)=>return json_response(&exchange,400,json!({"error":error.to_string()})).await,
        };
        let options = match self.chat(&input) {
            Ok(value) => value,
            Err(error) => {
                return json_response(&exchange, 400, json!({"error":error.to_string()})).await
            }
        };
        let response = Response::new(exchange.clone(), options).map_err(std::io::Error::other)?;
        let result = async {
            response
                .frame(
                    json!({"kind":"ack","data":{"task":input.task,"session_id":input.session}}),
                    vec![],
                )
                .await?;
            self.execute(&input, messages, response.clone(), scope.token.clone())
                .await
        }
        .await;
        if let Err(error) = result {
            if exchange.cancelled.is_cancelled() {
                return Ok(());
            }
            response.frame(json!({"kind":"error","task":input.task,"data":if matches!(error,Error::Settled){"cancelled".to_owned()}else{error.to_string()}}),vec![]).await.map_err(std::io::Error::other)?;
        }
        response.finish().await.map_err(std::io::Error::other)
    }
}
pub fn register(registry: &Registry) -> Result<()> {
    registry.register_with_context(
        "hunyuan.http",
        Arc::new(|config, mut context| {
            for name in ["understand", "generate", "auto_llm", "auto_dit"] {
                if !context.graphs.contains_key(name) {
                    return Err(invalid(format!("missing native graph binding: {name}")));
                }
            }
            context.graphs = context.graphs.into_iter().map(|(name, graph)| {
                omni_flow_control::extensions::native_graph_client(graph).map(|graph| (name, graph))
            }).collect::<Result<_>>()?;
            if let Some(output)=&context.output {output.require_native_framework("Entry multi-stage output",false).map_err(invalid)?;}
            let effects=context.output.as_ref().map(|output|output.execution_contract()).unwrap_or(omni_flow_control::extensions::ExecutionContract::NATIVE);
            let models = config
                .get("models")
                .and_then(Value::as_object)
                .ok_or_else(|| invalid("models must be an object"))?
                .clone();
            let types = serde_json::from_value(
                config
                    .get("media_types")
                    .cloned()
                    .unwrap_or(json!({"png":"image/png"})),
            )
            .map_err(invalid)?;
            omni_flow_compute_entry::http_media::validate(&types).map_err(invalid)?;
            let route = Arc::new(Route {
                context,
                converter: Arc::new(Converter {
                    models: models.clone(),
                }),
                answer: Arc::new(Answer::new(config)?),
                history: Arc::new(History::default()),
                requests: Requests::default(),
                types,
                models,
            });
            Ok(Implementation::Http(omni_flow_control::extensions::HttpImplementation::new(Arc::new(move |request, exchange| {
                let route = route.clone();
                Box::pin(async move { route.handle(request, exchange).await })
            }),effects)))
        }),
    )
}
