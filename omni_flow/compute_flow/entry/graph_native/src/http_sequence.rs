//! HTTP request scope across multiple existing GraphClient calls. This layer
//! never starts a graph, consumes an ACK, or owns MM resources itself.
use omni_flow_compute_entry::{
    http_media,
    openai::{ChatOptions, ChatState},
};
use omni_flow_control::transport::http::Exchange;
use omni_flow_control::{Error, Result};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};
use tokio_util::sync::CancellationToken;

pub async fn cpu<T: Send + 'static>(job: impl FnOnce() -> Result<T> + Send + 'static) -> Result<T> {
    omni_native_runtime::task::submit_cpu(job)
        .map_err(|e| Error::Runtime(e.into()))?
        .await
        .ok_or_else(|| Error::Runtime("Entry CPU owner stopped".into()))?
}
fn invalid(e: impl ToString) -> Error {
    Error::Protocol(e.to_string())
}
fn io(e: std::io::Error) -> Error {
    Error::RpcConnection(e.to_string())
}
#[derive(Default, Clone)]
pub struct Requests(Arc<Mutex<HashMap<String, HashMap<String, CancellationToken>>>>);
pub struct RequestScope {
    registry: Requests,
    session: String,
    id: String,
    pub token: CancellationToken,
}
impl Requests {
    pub fn enter(
        &self,
        session: String,
        id: String,
        parent: &CancellationToken,
    ) -> Result<RequestScope> {
        let token = parent.child_token();
        let mut sessions = self.0.lock().unwrap();
        let requests = sessions.entry(session.clone()).or_default();
        if requests.contains_key(&id) {
            return Err(invalid("HTTP request scope already exists"));
        }
        requests.insert(id.clone(), token.clone());
        Ok(RequestScope {
            registry: self.clone(),
            session,
            id,
            token,
        })
    }
    pub fn cancel(&self, session: &str) {
        if let Some(requests) = self.0.lock().unwrap().get(session) {
            for token in requests.values() {
                token.cancel();
            }
        }
    }
}
impl Drop for RequestScope {
    fn drop(&mut self) {
        let mut sessions = self.registry.0.lock().unwrap();
        if let Some(requests) = sessions.get_mut(&self.session) {
            requests.remove(&self.id);
            if requests.is_empty() {
                sessions.remove(&self.session);
            }
        }
    }
}
struct State {
    chat: Option<ChatState>,
    failed: bool,
}
pub struct Response {
    exchange: Arc<Exchange>,
    state: Arc<Mutex<State>>,
    stream: bool,
    chat: bool,
}
impl Response {
    pub fn new(exchange: Arc<Exchange>, chat: Option<ChatOptions>) -> Result<Arc<Self>> {
        let stream = chat.as_ref().is_none_or(|v| v.stream);
        let is_chat = chat.is_some();
        let chat = chat.map(ChatState::new).transpose().map_err(invalid)?;
        if stream {
            exchange
                .start(200, Self::headers(is_chat, stream))
                .map_err(io)?;
        }
        Ok(Arc::new(Self {
            exchange,
            state: Arc::new(Mutex::new(State {
                chat,
                failed: false,
            })),
            stream,
            chat: is_chat,
        }))
    }
    fn headers(chat: bool, stream: bool) -> Vec<(String, String)> {
        vec![
            (
                "content-type".into(),
                if !chat {
                    "application/x-ndjson"
                } else if stream {
                    "text/event-stream"
                } else {
                    "application/json"
                }
                .into(),
            ),
            ("cache-control".into(), "no-cache".into()),
            ("x-accel-buffering".into(), "no".into()),
        ]
    }
    pub async fn frame(&self, frame: Value, media: Vec<Value>) -> Result<()> {
        let state = self.state.clone();
        let bytes = cpu(move || {
            let mut state = state.lock().unwrap();
            let kind = frame["kind"].as_str().unwrap_or("");
            if state.failed {
                return Ok(vec![]);
            }
            if kind == "error" {
                state.failed = true;
            }
            if let Some(chat) = &mut state.chat {
                let frames = chat
                    .frame(kind, frame.get("data").cloned().unwrap_or(json!({})), media)
                    .map_err(invalid)?;
                Ok(chat.encode(frames, false))
            } else {
                let mut bytes = serde_json::to_vec(&frame).map_err(invalid)?;
                bytes.push(b'\n');
                Ok(bytes)
            }
        })
        .await?;
        self.exchange.write(bytes.into()).await.map_err(io)
    }
    pub async fn finish(&self) -> Result<()> {
        let state = self.state.clone();
        let (bytes, failed) = cpu(move || {
            let mut state = state.lock().unwrap();
            let failed = state.failed;
            let bytes = if let Some(chat) = &mut state.chat {
                let frames = chat.finish();
                chat.encode(frames, true)
            } else {
                vec![]
            };
            Ok((bytes, failed))
        })
        .await?;
        if !self.stream {
            self.exchange
                .start(
                    if failed { 500 } else { 200 },
                    Self::headers(self.chat, false),
                )
                .map_err(io)?;
        }
        self.exchange.write(bytes.into()).await.map_err(io)?;
        self.exchange.finish().await.map_err(io)
    }
}
pub async fn materialize(
    fields: omni_flow_control::runtime::models::Fields,
    output: Option<omni_flow_data_flow_v2::sdk::output::OutputBridge>,
) -> Result<Value> {
    use omni_flow_data_flow_v2::sdk::output as projection;
    if let Some(output) = output {
        output.require_native_framework("Entry HTTP sequence output", false).map_err(invalid)?;
        output.materialize(fields).await.map_err(invalid)
    } else {
        let plan = projection::plan(fields, "cpu").map_err(invalid)?;
        if !plan.reads.is_empty() {
            return Err(invalid(
                "native HTTP requires MM output service for physical fields",
            ));
        }
        Ok(projection::finish(plan.fields))
    }
}
pub async fn media(
    paths: Vec<String>,
    types: HashMap<String, String>,
    fallback: Option<String>,
) -> Result<Vec<Value>> {
    http_media::load_with_default(paths, types, fallback)
        .await
        .map_err(invalid)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interruption_survives_the_gap_between_graph_calls() {
        let requests = Requests::default();
        let transport = CancellationToken::new();
        let request = requests
            .enter("session".into(), "request".into(), &transport)
            .unwrap();
        // No graph is active here: the scope spans media/CPU work and stages.
        requests.cancel("session");
        assert!(request.token.is_cancelled());
        assert!(!transport.is_cancelled()); // Error framing remains possible.
        drop(request);
        assert!(!requests
            .enter("session".into(), "next".into(), &transport)
            .unwrap()
            .token
            .is_cancelled());
    }
    #[test]
    fn scopes_preserve_sibling_and_foreign_ownership() {
        let requests = Requests::default();
        let parent = CancellationToken::new();
        let a = requests.enter("s".into(), "a".into(), &parent).unwrap();
        let b = requests.enter("s".into(), "b".into(), &parent).unwrap();
        let c = requests.enter("other".into(), "c".into(), &parent).unwrap();
        assert!(requests.enter("s".into(), "a".into(), &parent).is_err());
        drop(a);
        requests.cancel("s");
        assert!(b.token.is_cancelled());
        assert!(!c.token.is_cancelled());
        parent.cancel();
        assert!(c.token.is_cancelled());
    }
}
