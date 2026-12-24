//! Deployment-wide FIFO admission. The native IO owner owns both HTTP sides,
//! cancellation and transport drain. Python only reads metadata snapshots.
use crate::{Connection, Error, Framing, Request, RequestBody, Sender};
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::{
    body::{Body, Frame, Incoming, SizeHint},
    service::service_fn,
    Response,
};
use hyper_util::rt::TokioIo;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    convert::Infallible,
    path::Path,
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll},
    time::Duration,
};
use tokio::{
    sync::{mpsc, watch, Semaphore},
    task::JoinSet,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    upstream_url: String,
    catalog_url: String,
    concurrency: usize,
    heartbeat_s: f64,
    ready_file: String,
    stats_file: String,
}
impl Plan {
    pub fn read(path: &Path) -> Result<Self, Error> {
        let plan: Self = crate::plan_input::read(path)?;
        for url in [&plan.upstream_url, &plan.catalog_url] {
            let uri: hyper::Uri = url.parse()?;
            if uri.scheme_str() != Some("http") || uri.authority().is_none() {
                return Err(
                    "native CI queue requires a cleartext HTTP upstream; TLS is not configured"
                        .into(),
                );
            }
        }
        if plan.concurrency == 0 || !plan.heartbeat_s.is_finite() || plan.heartbeat_s <= 0.0 {
            return Err("queue concurrency and heartbeat must be positive".into());
        }
        Ok(plan)
    }
}
struct State {
    plan: Plan,
    stats: Mutex<Value>,
    dirty: watch::Sender<u64>,
    stop: watch::Receiver<bool>,
}
impl State {
    fn update(&self, fields: &[(&str, i64)]) {
        let mut stats = self.stats.lock().unwrap();
        for (name, delta) in fields {
            let value = stats[*name].as_i64().unwrap() + delta;
            assert!(value >= 0);
            stats[*name] = value.into();
        }
        for (current, maximum) in [("active", "max_active"), ("queue_depth", "max_queue_depth")] {
            stats[maximum] = stats[maximum]
                .as_i64()
                .unwrap()
                .max(stats[current].as_i64().unwrap())
                .into();
        }
        self.dirty.send_modify(|v| *v += 1);
    }
    fn snapshot(&self) -> Value {
        self.stats.lock().unwrap().clone()
    }
}
async fn atomic_json(path: &str, data: &Value) -> Result<(), Error> {
    let temporary = format!("{path}.tmp");
    tokio::fs::write(&temporary, serde_json::to_vec(data)?).await?;
    tokio::fs::rename(temporary, path).await?;
    Ok(())
}
struct Job {
    url: String,
    body: Bytes,
    headers: BTreeMap<String, String>,
    stream: bool,
    output: mpsc::Sender<Bytes>,
    cancelled: watch::Receiver<bool>,
}
// Dropping the actual downstream HTTP body cancels its native job, including
// pending admission. No Python thread/socket mirror or polling cancellation.
struct Output {
    incoming: mpsc::Receiver<Bytes>,
    cancel: watch::Sender<bool>,
    heartbeat: Option<tokio::time::Interval>,
    trailing_newlines: u8,
}
impl Output {
    fn record_chunk(&mut self, data: &[u8]) {
        for &byte in data {
            if byte == b'\n' {
                self.trailing_newlines = self.trailing_newlines.saturating_add(1).min(2);
            } else if byte != b'\r' {
                self.trailing_newlines = 0;
            }
        }
    }
    fn at_sse_event_boundary(&self) -> bool {
        self.trailing_newlines >= 2
    }
}
impl Body for Output {
    type Data = Bytes;
    type Error = Infallible;
    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
        match self.incoming.poll_recv(cx) {
            Poll::Ready(Some(data)) => {
                self.record_chunk(&data);
                if let Some(interval) = self.heartbeat.as_mut() {
                    interval.reset();
                }
                return Poll::Ready(Some(Ok(Frame::data(data))));
            }
            Poll::Ready(None) => return Poll::Ready(None),
            Poll::Pending => {}
        }
        let at_boundary = self.at_sse_event_boundary();
        if let Some(interval) = self.heartbeat.as_mut() {
            if interval.poll_tick(cx).is_ready() {
                if at_boundary {
                    return Poll::Ready(Some(Ok(Frame::data(Bytes::from_static(
                        b": keep-alive\n\n",
                    )))));
                }
            }
        }
        Poll::Pending
    }
    fn size_hint(&self) -> SizeHint {
        SizeHint::default()
    }
}
impl Drop for Output {
    fn drop(&mut self) {
        let _ = self.cancel.send(true);
    }
}
fn full(status: u16, content_type: &str, body: impl Into<Bytes>) -> Response<RequestBody> {
    Response::builder()
        .status(status)
        .header("content-type", content_type)
        .body(Full::new(body.into()).boxed_unsync())
        .unwrap()
}
fn spec(url: String, body: Bytes, method: &str, headers: BTreeMap<String, String>) -> Request {
    Request {
        id: "".into(),
        url,
        method: method.into(),
        headers,
        body_file: "".into(),
        body,
        framing: Framing::Json,
        terminal: None,
        terminal_json_pointer: None,
        terminal_json_equals: Default::default(),
        expected_frames: Default::default(),
        disconnect_after_output: false,
        output_contract: None,
        response_bindings: Vec::new(),
        terminal_alternatives: vec![],
        output_json_pointers: vec![],
        empty_output_json_pointers: vec![],
        retry_body_files: vec![],
        empty_output_retry_body_files: vec![],
        repeat_suffix_json_pointers: vec![],
        retry_bodies: vec![],
        empty_output_retry_bodies: vec![],
        send_time_unix_ms_offsets: vec![],
        send_time_unix_ns_json_pointers: vec![],
    }
}
async fn send(
    connection: &mut Connection,
    request: &Request,
) -> Result<hyper::Response<Incoming>, Error> {
    let uri: hyper::Uri = request.url.parse()?;
    let mut builder = hyper::Request::builder()
        .method(request.method.as_str())
        .uri(uri.path_and_query().map_or("/", |v| v.as_str()))
        .header("host", uri.authority().unwrap().as_str());
    for (name, value) in &request.headers {
        builder = builder.header(name, value);
    }
    let body = builder.body(Full::new(request.body.clone()).boxed_unsync())?;
    match connection.sender.as_mut().ok_or("missing transport")? {
        Sender::Http1(sender) => Ok(sender.send_request(body).await?),
        Sender::Http2(_) => Err("queue HTTP/1 transport expected".into()),
    }
}
async fn catalog(
    request: hyper::Request<Incoming>,
    state: &State,
) -> Result<Response<RequestBody>, Error> {
    let mut url = state.plan.catalog_url.clone();
    if let Some(query) = request.uri().query() {
        url.push('?');
        url.push_str(query);
    }
    let spec = spec(
        url,
        Bytes::new(),
        "GET",
        forwarded_headers(request.headers()),
    );
    let mut connection = None;
    let mut stop = state.stop.clone();
    let result = tokio::select! {
        result = tokio::time::timeout(Duration::from_secs(5), async {
            connection = Some(Connection::open(&spec, Duration::from_secs(5)).await?);
            let response = send(connection.as_mut().unwrap(), &spec).await?;
            let status = response.status().as_u16();
            let content_type = response.headers().get("content-type").and_then(|v|v.to_str().ok()).unwrap_or("application/json").to_owned();
            let body = response.into_body().collect().await?.to_bytes();
            Ok::<_, Error>(full(status, &content_type, body))
        }) => result.map_err(|e| -> Error {e.into()}).and_then(|r|r),
        _ = stop.changed() => Err("CI request queue stopped".into()),
    };
    if let Some(mut connection) = connection {
        connection.drain().await;
    }
    result
}

fn forwarded_headers(headers: &hyper::HeaderMap) -> BTreeMap<String, String> {
    headers
        .iter()
        .filter(|(k, _)| matches!(k.as_str(), "accept" | "authorization" | "content-type"))
        .filter_map(|(k, v)| v.to_str().ok().map(|v| (k.to_string(), v.to_string())))
        .collect()
}
async fn handle(
    request: hyper::Request<Incoming>,
    state: Arc<State>,
    jobs: mpsc::UnboundedSender<Job>,
) -> Result<Response<RequestBody>, Infallible> {
    let path = request.uri().path();
    if request.method() == hyper::Method::GET {
        if matches!(path, "/health" | "/__omni_ci_queue/health") {
            return Ok(full(
                200,
                "application/json",
                serde_json::to_vec(&state.snapshot()).unwrap(),
            ));
        }
        let catalog_uri: hyper::Uri = state.plan.catalog_url.parse().unwrap();
        if path == "/v1/models" || path == catalog_uri.path() {
            return Ok(catalog(request, &state).await.unwrap_or_else(|e| {
                full(
                    502,
                    "application/json",
                    json!({"error":e.to_string()}).to_string(),
                )
            }));
        }
        return Ok(full(404, "application/json", "unknown route"));
    }
    if request.method() != hyper::Method::POST {
        return Ok(full(405, "application/json", "POST required"));
    }
    if !request.headers().contains_key("content-length") {
        return Ok(full(411, "application/json", "Content-Length required"));
    }
    let headers = forwarded_headers(request.headers());
    let upstream: hyper::Uri = state.plan.upstream_url.parse().unwrap();
    let target = request.uri().path_and_query().map_or("/", |v| v.as_str());
    let url = format!("http://{}{target}", upstream.authority().unwrap());
    let mut stop = state.stop.clone();
    let body = tokio::select! {
        body = request.into_body().collect() => match body { Ok(v) => v.to_bytes(), Err(e) => return Ok(full(400,"application/json",e.to_string())) },
        _ = stop.changed() => return Ok(full(503,"application/json","queue stopping")),
    };
    if *state.stop.borrow() {
        return Ok(full(503, "application/json", "queue stopping"));
    }
    let stream = serde_json::from_slice::<Value>(&body)
        .ok()
        .and_then(|v| v.get("stream").and_then(Value::as_bool))
        .unwrap_or(false);
    let (output, incoming) = mpsc::channel(16);
    let (cancel, cancelled) = watch::channel(false);
    // Admission and channel insertion cannot yield: FIFO order is the order
    // of fully materialized requests accepted by this native owner.
    state.update(&[("accepted", 1), ("queue_depth", 1)]);
    if jobs
        .send(Job {
            url,
            body,
            headers,
            stream,
            output,
            cancelled,
        })
        .is_err()
    {
        state.update(&[("queue_depth", -1), ("cancelled", 1)]);
        return Ok(full(503, "application/json", "queue stopping"));
    }
    let heartbeat = stream.then(|| {
        let period = Duration::from_secs_f64(state.plan.heartbeat_s);
        let mut interval = tokio::time::interval_at(tokio::time::Instant::now() + period, period);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        interval
    });
    Ok(Response::builder()
        .header(
            "content-type",
            if stream {
                "text/event-stream"
            } else {
                "application/json"
            },
        )
        .header("cache-control", "no-store")
        .body(
            Output {
                incoming,
                cancel,
                heartbeat,
                trailing_newlines: 2,
            }
            .boxed_unsync(),
        )
        .unwrap())
}
async fn forward(job: &Job, connection: &mut Option<Connection>) -> Result<(), Error> {
    let request = spec(
        job.url.clone(),
        job.body.clone(),
        "POST",
        job.headers.clone(),
    );
    *connection = Some(Connection::open(&request, Duration::from_secs(5)).await?);
    let response = send(connection.as_mut().unwrap(), &request).await?;
    if !response.status().is_success() {
        return Err(format!("HTTP {}", response.status()).into());
    }
    let is_sse = response
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("text/event-stream"));
    let mut body = response.into_body();
    let mut line = Vec::new();
    while let Some(frame) = body.frame().await {
        if let Ok(data) = frame?.into_data() {
            let mut terminal = false;
            // Only the documented SSE sentinel ends a response before EOF;
            // opaque JSON, multipart and binary bytes remain unchanged.
            if is_sse {
                for byte in &data {
                    if *byte == b'\n' {
                        if line.strip_suffix(b"\r").unwrap_or(&line) == b"data: [DONE]" {
                            terminal = true;
                        }
                        line.clear();
                    } else if line.len() < 32 * 1024 * 1024 {
                        line.push(*byte);
                    } else {
                        return Err("upstream SSE frame exceeds 32 MiB".into());
                    }
                }
            }
            job.output
                .send(data)
                .await
                .map_err(|_| "downstream disconnected")?;
            if terminal {
                break;
            }
        }
    }
    Ok(())
}
async fn execute(job: Job, state: Arc<State>) {
    let mut stop = state.stop.clone();
    if *stop.borrow() || *job.cancelled.borrow() {
        state.update(&[("queue_depth", -1), ("cancelled", 1)]);
        return;
    }
    state.update(&[("queue_depth", -1), ("active", 1)]);
    let mut cancelled = job.cancelled.clone();
    let mut connection = None;
    let result = tokio::select! {
        result = forward(&job,&mut connection) => Some(result),
        _ = stop.changed() => None,
        _ = cancelled.changed() => None,
    };
    // A permit remains held until both directions' upstream IO is physically
    // closed/joined. Cancelling a Rust future alone is not the resource fence.
    if let Some(mut connection) = connection {
        connection.drain().await;
    }
    let (counter, error) = match result {
        None => (
            "cancelled",
            Some("CI request queue stopped or downstream disconnected".to_owned()),
        ),
        Some(Err(e)) => (
            "failed",
            Some(format!("CI request queue upstream failed: {e}")),
        ),
        Some(Ok(())) => ("completed", None),
    };
    if let Some(error) = error {
        let text = json!({"error":{"message":error,"type":"server_error","code":null}}).to_string();
        let text = if job.stream {
            format!("data: {text}\n\n")
        } else {
            text
        };
        // On stop do not wait for an unresponsive consumer to release capacity.
        let _ = job.output.try_send(Bytes::from(text));
    }
    state.update(&[("active", -1), (counter, 1)]);
}
pub async fn run(plan: Plan) -> Result<Value, Error> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let address = listener.local_addr()?;
    let (stop, _, signal) = crate::signal_owner();
    let (dirty, mut changes) = watch::channel(0u64);
    let state = Arc::new(State {
        stats: Mutex::new(json!({"schema_version":"1.0","runtime":"rust",
        "upstream_url":plan.upstream_url,"concurrency":plan.concurrency,
        "accepted":0,"completed":0,"failed":0,"cancelled":0,"active":0,"max_active":0,"queue_depth":0,"max_queue_depth":0})),
        plan,
        dirty,
        stop: stop.clone(),
    });
    atomic_json(&state.plan.stats_file, &state.snapshot()).await?;
    let writer_state = state.clone();
    let (writer_stop_tx, mut writer_stop) = watch::channel(false);
    let writer = tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = writer_stop.changed() => break,
                changed = changes.changed() => if changed.is_err() { break; },
            }
            changes.borrow_and_update();
            atomic_json(&writer_state.plan.stats_file, &writer_state.snapshot()).await?;
        }
        Ok::<_, Error>(())
    });
    let (jobs, mut pending) = mpsc::unbounded_channel::<Job>();
    let dispatcher_state = state.clone();
    let mut dispatcher_stop = stop.clone();
    let dispatcher = tokio::spawn(async move {
        let permits = Arc::new(Semaphore::new(dispatcher_state.plan.concurrency));
        let mut running = JoinSet::new();
        loop {
            // Keep the pending queue's ownership in one task. This single
            // fair acquisition point prevents later requests overtaking FIFO.
            let permit = tokio::select! {
                _ = dispatcher_stop.changed() => break,
                permit = permits.clone().acquire_owned() => permit.unwrap(),
            };
            let job = tokio::select! {
                _ = dispatcher_stop.changed() => break,
                job = pending.recv() => match job { Some(j) => j, None => break },
            };
            let state = dispatcher_state.clone();
            running.spawn(async move {
                execute(job, state).await;
                drop(permit);
            });
            while let Some(result) = running.try_join_next() {
                result?;
            }
        }
        pending.close();
        while let Some(job) = pending.recv().await {
            dispatcher_state.update(&[("queue_depth", -1), ("cancelled", 1)]);
            let text = "{\"error\":{\"message\":\"CI request queue stopped\"}}";
            let text = if job.stream {
                format!("data: {text}\n\n")
            } else {
                text.into()
            };
            let _ = job.output.try_send(Bytes::from(text));
        }
        while let Some(result) = running.join_next().await {
            result?;
        }
        Ok::<_, Error>(())
    });
    atomic_json(
        &state.plan.ready_file,
        &json!({"base_url":format!("http://{address}"),"runtime":"rust"}),
    )
    .await?;
    let mut connections = JoinSet::new();
    let mut stopping = stop.clone();
    loop {
        tokio::select! {
            _ = stopping.changed() => break,
            accepted = listener.accept() => {
                let (socket,_) = accepted?;
                socket.set_nodelay(true)?;
                let state = state.clone();
                let jobs = jobs.clone();
                connections.spawn(async move {
                    let service = service_fn(move |request|handle(request,state.clone(),jobs.clone()));
                    let _ = hyper::server::conn::http1::Builder::new().serve_connection(TokioIo::new(socket),service).await;
                });
            },
            result = connections.join_next(), if !connections.is_empty() => { if let Some(result) = result { result?; } },
        }
    }
    drop(listener);
    drop(jobs);
    dispatcher.await??;
    // Let error/EOF frames reach connected clients, but never depend on a
    // downstream reader to finish shutdown. Every remaining driver is joined.
    let drain = async {
        while let Some(result) = connections.join_next().await {
            result?;
        }
        Ok::<_, Error>(())
    };
    let _ = tokio::time::timeout(Duration::from_millis(100), drain).await;
    connections.abort_all();
    while connections.join_next().await.is_some() {}
    let _ = writer_stop_tx.send(true);
    writer.await??;
    atomic_json(&state.plan.stats_file, &state.snapshot()).await?;
    signal.abort();
    let _ = signal.await;
    Ok(state.snapshot())
}

#[cfg(test)]
mod tests {
    use super::*;
    use http_body_util::BodyExt;

    #[tokio::test]
    async fn sse_heartbeat_never_splices_mid_event_frame() {
        let (tx, rx) = mpsc::channel(4);
        let (cancel, _cancelled) = watch::channel(false);
        let period = Duration::from_millis(15);
        let mut interval = tokio::time::interval_at(tokio::time::Instant::now() + period, period);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut output = Output {
            incoming: rx,
            cancel,
            heartbeat: Some(interval),
            trailing_newlines: 2,
        };

        // Before any data arrives (at initial boundary), keep-alive is permitted.
        let first = output.frame().await.unwrap().unwrap().into_data().unwrap();
        assert_eq!(&first[..], b": keep-alive\n\n");

        // Send the first half of a large SSE JSON event without trailing \n\n.
        tx.send(Bytes::from_static(b"data: {\"payload\":\"part1")).await.unwrap();
        let part1 = output.frame().await.unwrap().unwrap().into_data().unwrap();
        assert_eq!(&part1[..], b"data: {\"payload\":\"part1");
        assert!(!output.at_sse_event_boundary());

        // Sleep longer than heartbeat period while mid-event: heartbeat must NOT fire.
        tokio::time::sleep(Duration::from_millis(45)).await;
        let second_task = tokio::spawn(async move {
            let frame = output.frame().await.unwrap().unwrap().into_data().unwrap();
            (output, frame)
        });
        tokio::time::sleep(Duration::from_millis(25)).await;
        assert!(!second_task.is_finished(), "keep-alive must not splice mid-SSE event");

        // Finish the event with \n\n; now the second half arrives uncorrupted.
        tx.send(Bytes::from_static(b"_part2\"}\n\n")).await.unwrap();
        let (mut output, part2) = second_task.await.unwrap();
        assert_eq!(&part2[..], b"_part2\"}\n\n");
        assert!(output.at_sse_event_boundary());

        // After \n\n boundary, keep-alive is permitted again.
        let after = output.frame().await.unwrap().unwrap().into_data().unwrap();
        assert_eq!(&after[..], b": keep-alive\n\n");
    }
}
