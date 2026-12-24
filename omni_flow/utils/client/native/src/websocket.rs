//! Native JSON WebSocket protocol adapter. Immutable inputs are prepared before
//! IO starts. Session ownership, pacing, correlation, deadlines and close ACKs
//! remain on this Rust owner; Python only evaluates the drained event log.
use crate::{now, Error, Event, Record, Report, TIMING_IDENTITY};
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, VecDeque},
    path::Path,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};
use tokio::{net::TcpStream, sync::watch};
use tokio_tungstenite::{connect_async, tungstenite::Message, MaybeTlsStream, WebSocketStream};
pub(crate) type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JsonCall {
    pub body_file: String,
    #[serde(default)]
    pub expected_tokens: Option<usize>,
    #[serde(default)]
    pub expected_cursor: Option<i64>,
    #[serde(skip)]
    body: Value,
}
#[derive(Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Flow {
    EventScript {
        steps: Vec<crate::websocket_script::Step>,
        #[serde(default)]
        variables: BTreeMap<String, Value>,
        #[serde(default)]
        hello_bindings: BTreeMap<String, String>,
    },
    Correlated {
        calls: Vec<JsonCall>,
        #[serde(default)]
        warmup: Vec<JsonCall>,
        duration_s: f64,
        interval_s: f64,
        #[serde(default)]
        offset_s: f64,
        #[serde(default)]
        open_loop: bool,
        #[serde(default)]
        feedback: bool,
        #[serde(default)]
        probability_pointers: Vec<String>,
    },
    CreditStream {
        update: Value,
        frames_file: String,
        commit: Value,
        period_s: f64,
        post_terminal_grace_s: f64,
        require_text: bool,
        #[serde(default = "required_audio")]
        require_audio: bool,
        #[serde(skip)]
        frames: Vec<String>,
    },
}
fn required_audio() -> bool {
    true
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Session {
    #[serde(default)]
    pub id: Option<String>,
    pub url: String,
    pub hello: BTreeMap<String, Value>,
    pub measured: bool,
    pub flow: Flow,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub version: u32,
    pub concurrency: usize,
    pub warmup_concurrency: usize,
    pub timeout_s: f64,
    #[serde(default)]
    pub fail_fast: bool,
    #[serde(default)]
    pub min_duration_s: Option<f64>,
    pub sessions: Vec<Session>,
}
impl Plan {
    pub fn read(path: &Path) -> Result<Self, Error> {
        let mut p: Self = crate::plan_input::read(path)?;
        if p.version != 1
            || p.concurrency == 0
            || p.warmup_concurrency == 0
            || p.sessions.is_empty()
            || !p.timeout_s.is_finite()
            || p.timeout_s <= 0.0
        {
            return Err("invalid websocket benchmark plan".into());
        }
        if let Some(seconds) = p.min_duration_s {
            if !seconds.is_finite() || seconds <= 0.0 {
                return Err("invalid websocket min_duration_s".into());
            }
            Duration::try_from_secs_f64(seconds)?;
            if p.sessions
                .iter()
                .any(|s| s.measured && matches!(s.flow, Flow::Correlated { .. }))
            {
                return Err("websocket min_duration_s is only for CreditStream/EventScript sessions".into());
            }
        }
        let mut ids = std::collections::HashSet::new();
        let root = path.parent().unwrap_or(Path::new("."));
        for session in &mut p.sessions {
            if let Some(id) = &session.id {
                if !ids.insert(id.clone())
                    || !matches!(
                        session.flow,
                        Flow::CreditStream { .. } | Flow::EventScript { .. }
                    )
                {
                    return Err("fixed session IDs require unique credit-stream calls".into());
                }
            }
            if !session.url.starts_with("ws://") && !session.url.starts_with("wss://") {
                return Err("explicit WS(S) URL required".into());
            }
            match &mut session.flow {
                Flow::EventScript {
                    steps,
                    variables,
                    hello_bindings,
                } => crate::websocket_script::validate(steps, variables, hello_bindings)?,
                Flow::Correlated {
                    calls,
                    warmup,
                    duration_s,
                    interval_s,
                    offset_s,
                    ..
                } => {
                    if [*duration_s, *interval_s, *offset_s]
                        .iter()
                        .any(|v| !v.is_finite() || *v < 0.0)
                        || *duration_s == 0.0
                        || *interval_s == 0.0
                        || (session.measured && calls.is_empty())
                    {
                        return Err("invalid periodic session schedule".into());
                    }
                    for c in calls.iter_mut().chain(warmup) {
                        c.body = serde_json::from_slice(&std::fs::read(root.join(&c.body_file))?)?;
                        if c.body["type"] != "request" || !c.body["sequence"].is_u64() {
                            return Err(
                                "correlated call requires request type and integer sequence".into(),
                            );
                        }
                    }
                }
                Flow::CreditStream {
                    frames_file,
                    frames,
                    period_s,
                    post_terminal_grace_s,
                    ..
                } => {
                    if [*period_s, *post_terminal_grace_s]
                        .iter()
                        .any(|v| !v.is_finite() || *v < 0.0)
                    {
                        return Err("invalid duplex schedule".into());
                    }
                    for line in std::fs::read_to_string(root.join(frames_file))?.lines() {
                        let _: Value = serde_json::from_str(line)?;
                        frames.push(line.to_owned());
                    }
                    if frames.is_empty() {
                        return Err("empty duplex input".into());
                    }
                }
            }
        }
        Ok(p)
    }
}

pub(crate) fn row(id: usize, lane: usize, warmup: bool) -> Record {
    Record {
        id: format!("{}-{id}", if warmup { "warmup" } else { "requests" }),
        template_id: None,
        pass_index: None,
        sequence_index: None,
        lane,
        start_ns: now(),
        headers_ns: None,
        terminal_ns: None,
        drained_ns: 0,
        status: 101,
        response_headers: BTreeMap::new(),
        protocol_metadata: BTreeMap::new(),
        events: Vec::new(),
        error: None,
        attempts: Vec::new(),
    }
}
pub(crate) fn force_transport_close(ws: &mut Socket) {
    // No detached driver exists; shutdown the underlying socket even for TLS
    // before stamping a cancelled/failed protocol exchange as drained.
    use std::os::fd::AsRawFd;
    let fd = match ws.get_mut() {
        MaybeTlsStream::Plain(socket) => Some(socket.as_raw_fd()),
        MaybeTlsStream::NativeTls(socket) => Some(socket.get_ref().get_ref().get_ref().as_raw_fd()),
        _ => None,
    };
    if let Some(fd) = fd {
        unsafe {
            libc::shutdown(fd, libc::SHUT_RDWR);
        }
    }
}
async fn send_business(
    ws: &mut Socket,
    body: String,
    timeout: Duration,
    stop: &watch::Receiver<bool>,
) -> Result<(), Error> {
    let mut cancel = stop.clone();
    tokio::select! {
        result=tokio::time::timeout(timeout,ws.send(Message::Text(body.into())))=>result.map_err(|_|"websocket send deadline")?.map_err(|e|e.into()),
        _=async{let _=cancel.wait_for(|v|*v).await;}=>Err("client interrupted".into())
    }
}

pub(crate) async fn physical_close(ws: &mut Socket) -> Result<(), Error> {
    ws.close(None).await?;
    while let Some(message) = ws.next().await {
        match message? {
            Message::Close(_) => return Ok(()),
            Message::Ping(_) | Message::Pong(_) => {
                ws.flush().await?;
            }
            _ => return Err("application event after physical close began".into()),
        }
    }
    Ok(())
}

pub(crate) async fn send(ws: &mut Socket, body: &Value) -> Result<(), Error> {
    ws.send(Message::Text(serde_json::to_string(body)?.into()))
        .await?;
    Ok(())
}
pub(crate) async fn receive(ws: &mut Socket) -> Result<(Value, Event), Error> {
    loop {
        match ws
            .next()
            .await
            .ok_or("websocket EOF before protocol completion")??
        {
            Message::Text(text) => {
                let observed_ns = now();
                let v: Value = serde_json::from_str(&text)?;
                if !v.is_object() {
                    return Err("websocket event must be an object".into());
                }
                if v["type"] == "error" {
                    return Err(format!("server error: {v}").into());
                }
                return Ok((
                    v,
                    Event {
                        observed_ns,
                        data: text.as_bytes().to_vec(),
                    },
                ));
            }
            Message::Ping(_) | Message::Pong(_) => {
                ws.flush().await?;
            }
            _ => return Err("unexpected websocket frame before protocol completion".into()),
        }
    }
}
pub(crate) fn last_integer(mut v: &Value) -> Result<i64, Error> {
    while let Some(a) = v.as_array() {
        v = a.last().ok_or("empty cursor array")?;
    }
    v.as_i64().ok_or_else(|| "invalid response cursor".into())
}
struct Pending {
    record: Record,
    call: JsonCall,
    tokens: usize,
    cursor: Option<i64>,
    data: serde_json::Map<String, Value>,
    received: usize,
}
fn apply(
    p: &mut Pending,
    v: &Value,
    event: Event,
    owner: &Value,
    probabilities: &[String],
) -> Result<bool, Error> {
    let observed = event.observed_ns;
    p.received = p
        .received
        .checked_add(event.data.len())
        .ok_or("response byte count overflow")?;
    p.record.events.push(event);
    if p.received > crate::response_limit() {
        return Err("websocket response byte bound exceeded".into());
    }
    if &v["gc_id"] != owner || v["sequence"] != p.call.body["sequence"] {
        return Err(format!("response owner/sequence mismatch: {v}").into());
    }
    let terminal = v["type"] == "response.done";
    if !terminal && v["type"] != "response.delta" {
        return Err(format!("unexpected correlated response: {v}").into());
    }
    if !terminal {
        let data = &v["data"];
        if let Some(map) = data.as_object() {
            p.data.extend(map.clone());
        }
        if let Some(tokens) = data.get("output_tokens") {
            let ts = if let Some(a) = tokens.as_array() {
                a.clone()
            } else {
                vec![tokens.clone()]
            };
            if ts.iter().any(|v| !v.is_i64()) {
                return Err("invalid output token IDs".into());
            }
            p.tokens += ts.len();
        }
        if let Some(step) = data.get("step") {
            p.cursor = Some(last_integer(step)?);
        }
    }
    if terminal {
        let data = Value::Object(p.data.clone());
        for pointer in probabilities {
            let a = data
                .pointer(pointer.trim_start_matches("/data"))
                .and_then(Value::as_array)
                .ok_or("missing probability array")?;
            if a.len() != 1
                || !a[0]
                    .as_f64()
                    .is_some_and(|v| v.is_finite() && (0.0..=1.0).contains(&v))
            {
                return Err("invalid probability array".into());
            }
        }
        if p.call.expected_tokens.is_some_and(|n| n != p.tokens) {
            return Err("response token budget mismatch".into());
        }
        if let Some(expected) = p.call.expected_cursor {
            if p.cursor != Some(expected) {
                return Err(format!("response cursor {:?}, expected {expected}", p.cursor).into());
            }
        } else if p.cursor.is_none()
            || p.cursor.unwrap() <= last_integer(&p.call.body["request"]["step"])?
        {
            return Err("response cursor did not advance".into());
        }
        p.record.terminal_ns = Some(observed);
        p.record.drained_ns = observed;
    }
    Ok(terminal)
}

async fn correlated(
    ws: &mut Socket,
    owner: &Value,
    lane: usize,
    calls: &[JsonCall],
    probability_pointers: &[String],
    feedback: bool,
    start: u64,
    duration_s: f64,
    interval_s: f64,
    offset_s: f64,
    open_loop: bool,
    warmup: bool,
    ids: &AtomicUsize,
    timeout: Duration,
    stop: &mut watch::Receiver<bool>,
    cursor: &mut i64,
) -> (Vec<Record>, Option<String>) {
    let mut pending: VecDeque<Pending> = VecDeque::new();
    let mut rows = Vec::new();
    let mut index = 0;
    let mut error = None;
    let deadline = start + (duration_s * 1e9) as u64;
    let mut due = start + (offset_s * 1e9) as u64;
    loop {
        let can_send =
            index < calls.len() && (warmup || due < deadline) && (open_loop || pending.is_empty());
        if !can_send && pending.is_empty() {
            break;
        }
        let send_at = if can_send { due } else { u64::MAX };
        let expires = pending
            .front()
            .map(|p| p.record.start_ns + timeout.as_nanos() as u64)
            .unwrap_or(u64::MAX);
        let sleep_ns = send_at.min(expires).saturating_sub(now());
        let result: Result<(), Error> = tokio::select! {
            _=async { let _=stop.wait_for(|v|*v).await; }=>Err("client interrupted".into()),
            _=tokio::time::sleep(Duration::from_nanos(sleep_ns))=> {
                if now()>=expires {Err("request deadline exceeded".into())}
                else if !warmup && now()>=deadline {
                    // A delayed timer closes admission, not the input corpus.
                    // Preserve the real cursor and drain any admitted responses.
                    due=deadline; Ok(())
                }
                else {
                    let mut call=calls[index].clone();
                    if feedback {call.body["request"]["step"]=json!(*cursor);}
                    let encoded=serde_json::to_string(&call.body).expect("validated JSON input");
                    let record=row(ids.fetch_add(1,Ordering::Relaxed),lane,warmup);
                    // Install ownership and encode feedback before the send clock.
                    pending.push_back(Pending{record,call,tokens:0,cursor:None,data:serde_json::Map::new(),received:0});
                    index+=1;
                    let record=&mut pending.back_mut().unwrap().record;
                    record.start_ns=now();
                    due=record.start_ns+(interval_s*1e9) as u64;
                    send_business(ws,encoded,timeout,stop).await
                }
            },
            event=receive(ws), if !pending.is_empty()=> {
                match event {
                    Ok((v,event))=> {
                        let p=pending.front_mut().unwrap();
                        match apply(p,&v,event,owner,probability_pointers) {
                            Ok(true)=> {let p=pending.pop_front().unwrap(); *cursor=p.cursor.unwrap_or(*cursor); if !open_loop {due=due.max(p.record.drained_ns);} rows.push(p.record); Ok(())},
                            Ok(false)=>Ok(()), Err(e)=>Err(e),
                        }
                    }, Err(e)=>Err(e),
                }
            }
        };
        if let Err(e) = result {
            error = Some(e.to_string());
            break;
        }
    }
    if let Some(e) = &error {
        // No detached read/send jobs exist. Close drops this transport after the
        // native owner stops all application IO; session.close ACK is separate.
        force_transport_close(ws);
        for mut p in pending {
            p.record.error = Some(e.clone());
            p.record.drained_ns = now();
            rows.push(p.record);
        }
    } else if !warmup && index == calls.len() && due < deadline {
        error = Some("prepared corpus exhausted before the sending deadline".into());
    }
    (rows, error)
}

async fn credit_stream(
    ws: &mut Socket,
    hello: &Value,
    flow: &Flow,
    lane: usize,
    warmup: bool,
    ids: &AtomicUsize,
    timeout: Duration,
    stop: &mut watch::Receiver<bool>,
) -> (Vec<Record>, Option<String>) {
    let Flow::CreditStream {
        update,
        frames,
        commit,
        period_s,
        post_terminal_grace_s,
        require_text,
        require_audio,
        ..
    } = flow
    else {
        unreachable!()
    };
    let update = serde_json::to_string(update).expect("validated JSON update");
    let commit = serde_json::to_string(commit).expect("validated JSON commit");
    let mut record = row(ids.fetch_add(1, Ordering::Relaxed), lane, warmup);
    let work = async {
        let initial = hello
            .get("input_frame_window")
            .cloned()
            .unwrap_or(json!(16));
        let mut credits = initial
            .as_u64()
            .filter(|n| (1..=1024).contains(n))
            .ok_or("invalid input frame window")?;
        record.start_ns = now();
        send_business(ws, update, timeout, stop).await?;
        let origin = now();
        let mut index = 0usize;
        let mut committed = false;
        let mut grace = None;
        let mut audio_seen = false;
        let mut text_seen = false;
        loop {
            let due = origin + ((index as f64) * period_s * 1e9) as u64;
            let send_ready = credits > 0 && index < frames.len();
            let commit_ready = index == frames.len() && !committed;
            // Retain the final input frame's pacing delay before commit.
            let next_due = if send_ready || commit_ready {
                due
            } else {
                u64::MAX
            };
            let wake = next_due.min(grace.unwrap_or(u64::MAX));
            tokio::select! {
                _=async { let _=stop.wait_for(|v|*v).await; }=>return Err::<(),Error>("client interrupted".into()),
                _=tokio::time::sleep(Duration::from_nanos(wake.saturating_sub(now())))=> {
                    if grace.is_some_and(|end|now()>=end) {break;}
                    if commit_ready {send_business(ws,commit.clone(),timeout,stop).await?; committed=true; record.protocol_metadata.insert("native-commit-ns".into(),now().to_string());}
                    else if send_ready {send_business(ws,frames[index].clone(),timeout,stop).await?; index+=1; credits-=1;}
                },
                event=receive(ws)=> {
                    let (v,event)=event?;
                    match v["type"].as_str() {
                        Some("session.updated")=>{},
                        Some("response.text.delta")=> {let text=v["text"].as_str().ok_or("invalid text delta")?;text_seen|=!text.trim().is_empty();},
                        Some("response.audio.delta")=> {
                            if v["format"]!="pcm_f32le" || v["sample_rate"]!=hello["sample_rate"] {return Err("invalid output PCM protocol".into());}
                            let bytes=base64::decode(v["audio"].as_str().ok_or("missing PCM audio")?)?;
                            if bytes.len()%4!=0 || bytes.chunks_exact(4).any(|b|!f32::from_le_bytes(b.try_into().unwrap()).is_finite()) {return Err("invalid PCM samples".into());}
                            audio_seen|=!bytes.is_empty();
                        },
                        Some("response.frame.done")=> {
                            match v["operation"].as_str() {
                                Some("flush")=> {if !committed {return Err("flush before input commit".into());} if grace.is_none() {record.terminal_ns=Some(event.observed_ns);grace=Some(event.observed_ns+(*post_terminal_grace_s*1e9) as u64);}},
                                Some("open"|"frame"|"reset")=>credits+=1,
                                _=>return Err("invalid frame completion operation".into()),
                            }
                        }, _=>return Err(format!("unexpected duplex event: {v}").into()),
                    }
                    record.events.push(event);
                }
            }
        }
        if (*require_audio && !audio_seen) || (*require_text && !text_seen) {
            return Err("missing effective duplex audio/text output".into());
        }
        record
            .protocol_metadata
            .insert("native-input-frames".into(), index.to_string());
        Ok(())
    };
    let result = tokio::time::timeout(timeout, work)
        .await
        .map_err(|_| "request deadline exceeded".into())
        .and_then(|v| v);
    let error = result.err().map(|e: Error| e.to_string());
    let close_error = if error.is_some() {
        // Close this native transport immediately on failure/cancellation.
        // A local close is not advertised as a server resource-completion ACK.
        force_transport_close(ws);
        None
    } else {
        match tokio::time::timeout(timeout, physical_close(ws)).await {
            Ok(Ok(())) => None,
            Ok(Err(e)) => {
                force_transport_close(ws);
                Some(e.to_string())
            }
            Err(_) => {
                force_transport_close(ws);
                Some("websocket close deadline".into())
            }
        }
    };
    record.drained_ns = now();
    record.error = error.or(close_error);
    let error = record.error.clone();
    (vec![record], error)
}

struct Owner {
    index: usize,
    spec: Session,
    ws: Socket,
    hello: Value,
    cursor: i64,
}
#[derive(Serialize)]
pub struct WebSocketReport {
    #[serde(flatten)]
    pub batch: Report,
    pub protocol: &'static str,
    pub session_count: usize,
    pub measured_session_count: usize,
}
async fn close_inner(owner: &mut Owner, timeout: Duration) -> Result<(), Error> {
    if matches!(owner.spec.flow, Flow::Correlated { .. }) {
        tokio::time::timeout(timeout, async {
            send(&mut owner.ws, &json!({"type":"session.close"})).await?;
            let (v, _) = receive(&mut owner.ws).await?;
            if v["type"] != "session.closed" || v["gc_id"] != owner.hello["gc_id"] {
                return Err::<(), Error>("invalid session close ACK".into());
            }
            physical_close(&mut owner.ws).await?;
            Ok(())
        })
        .await
        .map_err(|_| "session close ACK deadline")??;
    }
    Ok(())
}
async fn close(owner: &mut Owner, timeout: Duration) -> Result<(), Error> {
    let result = close_inner(owner, timeout).await;
    if result.is_err() {
        force_transport_close(&mut owner.ws);
    }
    result
}

async fn execute(
    mut o: Owner,
    warmup: bool,
    start: u64,
    ids: Arc<AtomicUsize>,
    timeout: Duration,
    mut stop: watch::Receiver<bool>,
) -> (Owner, Vec<Record>, Option<String>) {
    let (rows, error) = match &o.spec.flow {
        Flow::EventScript {
            steps,
            variables,
            hello_bindings,
        } => {
            crate::websocket_script::execute(
                &mut o.ws,
                &o.hello,
                steps,
                variables,
                hello_bindings,
                o.index,
                warmup,
                &ids,
                timeout,
                &mut stop,
            )
            .await
        }
        Flow::Correlated {
            calls,
            warmup: pre,
            duration_s,
            interval_s,
            offset_s,
            open_loop,
            feedback,
            probability_pointers,
        } => {
            correlated(
                &mut o.ws,
                &o.hello["gc_id"],
                o.index,
                if warmup { pre } else { calls },
                probability_pointers,
                *feedback,
                start,
                *duration_s,
                if warmup { 0.0 } else { *interval_s },
                if warmup { 0.0 } else { *offset_s },
                if warmup { false } else { *open_loop },
                warmup,
                &ids,
                timeout,
                &mut stop,
                &mut o.cursor,
            )
            .await
        }
        _ => {
            credit_stream(
                &mut o.ws,
                &o.hello,
                &o.spec.flow,
                o.index,
                warmup,
                &ids,
                timeout,
                &mut stop,
            )
            .await
        }
    };
    let mut rows = rows;
    if let Some(id) = &o.spec.id {
        assert_eq!(rows.len(), 1, "fixed session id requires one logical call");
        rows[0].id = id.clone();
    }
    (o, rows, error)
}
async fn phase(
    owners: Vec<Owner>,
    warmup: bool,
    start: u64,
    limit: usize,
    ids: Arc<AtomicUsize>,
    timeout: Duration,
    gate: &crate::failure_gate::Gate,
    fail_fast: bool,
) -> (Vec<Owner>, Vec<Record>, Vec<String>) {
    let semaphore = Arc::new(tokio::sync::Semaphore::new(limit));
    let mut tasks = Vec::new();
    for mut owner in owners {
        let (s, ids, mut stop) = (semaphore.clone(), ids.clone(), gate.stop.clone());
        let admission = gate.admission.clone();
        let trigger = gate.trigger.clone();
        let failure_reason = gate.reason.clone();
        tasks.push(tokio::spawn(async move {
            // The gate closes admission synchronously at the first failure;
            // its native stop then cancels all active protocol owners.
            // Keep queued sockets alive by answering server heartbeat pings
            // while waiting for a concurrency permit.
            let permit = loop {
                let ping = tokio::select! {biased;
                    _ = stop.wait_for(|v| *v) => break None,
                    permit = s.acquire() => break Some(permit.expect("websocket semaphore closed")),
                    frame = owner.ws.next() => match frame {
                        Some(Ok(Message::Ping(payload))) => Some(payload),
                        Some(Ok(Message::Close(_))) | Some(Err(_)) | None => break None,
                        Some(Ok(_)) => None,
                    },
                };
                if let Some(payload) = ping {
                    if owner.ws.send(Message::Pong(payload)).await.is_err() {
                        break None;
                    }
                }
            };
            if permit.is_none() || admission.load(Ordering::Acquire) || *stop.borrow() {
                force_transport_close(&mut owner.ws);
                (
                    owner,
                    Vec::new(),
                    Some("client interrupted before admission".into()),
                )
            } else {
                let mut result = execute(owner, warmup, start, ids, timeout, stop).await;
                // Preserve the primary business error and label only the actual
                // stop-driven sibling outcome as cancellation in the audit log.
                if failure_reason.lock().unwrap().is_some()
                    && result.2.as_deref() == Some("client interrupted")
                {
                    result.2 = Some("client cancelled after sibling failure".into());
                    for row in &mut result.1 {
                        if row.error.as_deref() == Some("client interrupted") {
                            row.error = result.2.clone();
                        }
                    }
                }
                if fail_fast {
                    if let Some(error) = result
                        .2
                        .as_ref()
                        .or_else(|| result.1.iter().find_map(|row| row.error.as_ref()))
                    {
                        admission.store(true, Ordering::Release);
                        let _ = trigger.send(error.clone());
                    }
                }
                // Retain the permit until the owner has stopped all protocol IO.
                drop(permit);
                result
            }
        }));
    }
    let mut owners = Vec::new();
    let mut rows = Vec::new();
    let mut errors = Vec::new();
    for task in tasks {
        let (o, mut r, e) = task.await.expect("websocket owner panicked");
        owners.push(o);
        rows.append(&mut r);
        if let Some(e) = e {
            errors.push(e);
        }
    }
    (owners, rows, errors)
}

fn suffix_ws_query_params(url: &str, pass: usize) -> String {
    if pass == 0 {
        return url.to_owned();
    }
    let Some((base, query)) = url.split_once('?') else {
        return url.to_owned();
    };
    let suffix = format!("-p{pass}");
    let rewritten: Vec<String> = query
        .split('&')
        .map(|pair| {
            if let Some((key, value)) = pair.split_once('=') {
                if matches!(key, "session_id" | "generation_id" | "request_id") && !value.is_empty()
                {
                    return format!("{key}={value}{suffix}");
                }
            }
            pair.to_owned()
        })
        .collect();
    format!("{base}?{}", rewritten.join("&"))
}

async fn connect_owner(
    index: usize,
    spec: Session,
    timeout: Duration,
    stop: &watch::Receiver<bool>,
) -> Result<Owner, Error> {
    let connect_future = tokio::time::timeout(timeout, async {
        let (mut ws, _) = connect_async(&spec.url).await?;
        let (hello, _) = receive(&mut ws).await?;
        for (k, v) in &spec.hello {
            if &hello[k] != v {
                return Err::<Owner, Error>(format!("invalid handshake field {k}: {hello}").into());
            }
        }
        if matches!(spec.flow, Flow::Correlated { .. })
            && hello.get("gc_id").is_none_or(Value::is_null)
        {
            return Err("session hello has no correlation owner".into());
        }
        Ok(Owner {
            index,
            spec,
            ws,
            hello,
            cursor: 0,
        })
    });
    let mut cancel = stop.clone();
    tokio::select! {
        result = connect_future => result
            .map_err(|_| Error::from("websocket initialization deadline"))
            .and_then(|v| v),
        _ = async { let _ = cancel.wait_for(|v| *v).await; } => Err("initialization interrupted".into()),
    }
}

async fn sustained_measured_phase(
    measured_owners: Vec<Owner>,
    start: u64,
    limit: usize,
    min_duration_ns: u64,
    ids: Arc<AtomicUsize>,
    timeout: Duration,
    gate: &crate::failure_gate::Gate,
    fail_fast: bool,
) -> (Vec<Owner>, Vec<Record>, Vec<String>) {
    let templates: Arc<Vec<(usize, Session)>> = Arc::new(
        measured_owners
            .iter()
            .map(|o| (o.index, o.spec.clone()))
            .collect(),
    );
    let (mut owners, mut rows, mut errors) = phase(
        measured_owners,
        false,
        start,
        limit,
        ids.clone(),
        timeout,
        gate,
        fail_fast,
    )
    .await;
    for row in &mut rows {
        row.template_id = Some(row.id.clone());
        row.pass_index = Some(0);
    }
    let total_templates = templates.len();
    if !errors.is_empty()
        || *gate.stop.borrow()
        || gate.admission.load(Ordering::Acquire)
        || total_templates == 0
        || now().saturating_sub(start) >= min_duration_ns
    {
        return (owners, rows, errors);
    }
    let next = Arc::new(AtomicUsize::new(total_templates));
    let mut lanes = Vec::new();
    for _ in 0..limit {
        let templates = templates.clone();
        let next = next.clone();
        let ids = ids.clone();
        let stop = gate.stop.clone();
        let admission = gate.admission.clone();
        let trigger = gate.trigger.clone();
        let failure_reason = gate.reason.clone();
        lanes.push(tokio::spawn(async move {
            let mut lane_owners = Vec::new();
            let mut lane_rows = Vec::new();
            let mut lane_errors = Vec::new();
            while !*stop.borrow() && !admission.load(Ordering::Acquire) {
                let Some(seq_num) =
                    crate::claim_next_group(&next, total_templates, Some(min_duration_ns), start)
                else {
                    break;
                };
                let pass = seq_num / total_templates;
                let (orig_index, template_spec) = &templates[seq_num % total_templates];
                let mut spec = template_spec.clone();
                let template_id = spec
                    .id
                    .clone()
                    .unwrap_or_else(|| format!("requests-{}", seq_num % total_templates));
                spec.id = Some(format!("requests-{seq_num}"));
                spec.url = suffix_ws_query_params(&spec.url, pass);
                let owner = match connect_owner(*orig_index, spec, timeout, &stop).await {
                    Ok(owner) => owner,
                    Err(err) => {
                        let msg = err.to_string();
                        if fail_fast {
                            admission.store(true, Ordering::Release);
                            let _ = trigger.send(msg.clone());
                        }
                        lane_errors.push(msg);
                        break;
                    }
                };
                let mut result = execute(owner, false, start, ids.clone(), timeout, stop.clone()).await;
                if failure_reason.lock().unwrap().is_some()
                    && result.2.as_deref() == Some("client interrupted")
                {
                    result.2 = Some("client cancelled after sibling failure".into());
                    for row in &mut result.1 {
                        if row.error.as_deref() == Some("client interrupted") {
                            row.error = result.2.clone();
                        }
                    }
                }
                for row in &mut result.1 {
                    row.template_id = Some(template_id.clone());
                    row.pass_index = Some(pass);
                }
                if fail_fast {
                    if let Some(error) = result
                        .2
                        .as_ref()
                        .or_else(|| result.1.iter().find_map(|row| row.error.as_ref()))
                    {
                        admission.store(true, Ordering::Release);
                        let _ = trigger.send(error.clone());
                    }
                }
                lane_owners.push(result.0);
                lane_rows.append(&mut result.1);
                if let Some(err) = result.2 {
                    lane_errors.push(err);
                }
            }
            (lane_owners, lane_rows, lane_errors)
        }));
    }
    for task in lanes {
        let (mut lo, mut lr, mut le) = task.await.expect("sustained websocket lane panicked");
        owners.append(&mut lo);
        rows.append(&mut lr);
        errors.append(&mut le);
    }
    (owners, rows, errors)
}
pub async fn run(plan: Plan) -> Result<WebSocketReport, Error> {
    let began = now();
    let timeout = Duration::from_secs_f64(plan.timeout_s);
    let (signal_stop, interrupted, signal) = crate::signal_owner();
    let gate = crate::failure_gate::Gate::start(signal_stop, None, 0.0);
    let stop = gate.stop.clone();
    let mut errors = Vec::new();
    let mut owners = Vec::new();
    // All handshakes happen before warmup or measured admission. Explicit size
    // bounds prevent unbounded untrusted frame accumulation.
    for (index, spec) in plan.sessions.iter().cloned().enumerate() {
        let result = tokio::time::timeout(timeout, async {
            let (mut ws, _) = connect_async(&spec.url).await?;
            let (hello, _) = receive(&mut ws).await?;
            for (k, v) in &spec.hello {
                if &hello[k] != v {
                    return Err::<Owner, Error>(
                        format!("invalid handshake field {k}: {hello}").into(),
                    );
                }
            }
            if matches!(spec.flow, Flow::Correlated { .. })
                && hello.get("gc_id").is_none_or(Value::is_null)
            {
                return Err("session hello has no correlation owner".into());
            }
            Ok(Owner {
                index,
                spec,
                ws,
                hello,
                cursor: 0,
            })
        });
        let mut cancel = stop.clone();
        let result = tokio::select! {r=result=>r.map_err(|_|"websocket initialization deadline".into()).and_then(|v|v),_=async { let _=cancel.wait_for(|v|*v).await; }=>Err::<Owner,Error>("initialization interrupted".into())};
        match result {
            Ok(o) => owners.push(o),
            Err(e) => {
                errors.push(e.to_string());
                break;
            }
        }
    }
    let initialization_ns = now() - began;
    let warmup_started_ns = now();
    let mut warm_owners = Vec::new();
    let mut idle = Vec::new();
    for o in owners {
        let needs = match &o.spec.flow {
            Flow::Correlated { warmup, .. } => !warmup.is_empty(),
            _ => !o.spec.measured,
        };
        if needs {
            warm_owners.push(o)
        } else {
            idle.push(o)
        }
    }
    let warm_ids = Arc::new(AtomicUsize::new(0));
    let (mut owners, warmup, mut warm_errors) = if errors.is_empty() {
        phase(
            warm_owners,
            true,
            now(),
            plan.warmup_concurrency,
            warm_ids,
            timeout,
            &gate,
            plan.fail_fast,
        )
        .await
    } else {
        (warm_owners, Vec::new(), Vec::new())
    };
    errors.append(&mut warm_errors);
    owners.append(&mut idle);
    let mut measured_owners = Vec::new();
    for mut o in owners {
        if o.spec.measured {
            measured_owners.push(o)
        } else if gate.admission.load(Ordering::Acquire) {
            force_transport_close(&mut o.ws);
        } else if let Err(e) = close(&mut o, timeout).await {
            errors.push(e.to_string());
        }
    }
    let warmup_drained_ns = now();
    let measured_started_ns = now();
    let ids = Arc::new(AtomicUsize::new(0));
    let (mut owners, requests, mut measure_errors) = if errors.is_empty() && !*stop.borrow() {
        if let Some(min_s) = plan.min_duration_s {
            sustained_measured_phase(
                measured_owners,
                measured_started_ns,
                plan.concurrency,
                (min_s * 1e9) as u64,
                ids,
                timeout,
                &gate,
                plan.fail_fast,
            )
            .await
        } else {
        phase(
            measured_owners,
            false,
            measured_started_ns,
            plan.concurrency,
            ids,
            timeout,
            &gate,
            plan.fail_fast,
        )
        .await
        }
    } else {
        (measured_owners, Vec::new(), Vec::new())
    };
    errors.append(&mut measure_errors);
    // A duration-based admission window includes its planned idle intervals.
    // Fixed-count duplex calls finish when all admitted calls physically drain.
    let duration = plan
        .sessions
        .iter()
        .filter(|s| s.measured)
        .filter_map(|s| match s.flow {
            Flow::Correlated { duration_s, .. } => Some(duration_s),
            _ => None,
        })
        .fold(0.0, f64::max);
    if errors.is_empty() && duration > 0.0 && !*stop.borrow() {
        let deadline = measured_started_ns + (duration * 1e9) as u64;
        let mut cancel = stop.clone();
        tokio::select! {_=tokio::time::sleep(Duration::from_nanos(deadline.saturating_sub(now())))=>{},_=async{let _=cancel.wait_for(|v|*v).await;}=>{}}
    }
    let measured_drained_ns = now();
    let cleanup = now();
    for o in &mut owners {
        if gate.admission.load(Ordering::Acquire) || *stop.borrow() {
            force_transport_close(&mut o.ws);
            continue;
        }
        if let Err(e) = close(o, timeout).await {
            errors.push(e.to_string());
        }
    }
    if let Some(reason) = gate.finish().await {
        if !errors.contains(&reason) {
            errors.push(reason);
        }
    }
    signal.abort();
    let _ = signal.await;
    let interrupted = interrupted.load(Ordering::Acquire);
    let expected_sessions = plan.sessions.iter().filter(|s| s.measured).count();
    let used: std::collections::HashSet<_> = requests.iter().map(|r| r.lane).collect();
    let elapsed_ns = measured_drained_ns.saturating_sub(measured_started_ns);
    let duration_ok = plan
        .min_duration_s
        .map_or(true, |min_s| elapsed_ns >= (min_s * 1e9) as u64);
    let passed = !interrupted
        && errors.is_empty()
        && !requests.is_empty()
        && used.len() == expected_sessions
        && duration_ok
        && requests.iter().chain(&warmup).all(|r| r.error.is_none());
    Ok(WebSocketReport {
        protocol: "json-websocket-v1",
        session_count: plan.sessions.len(),
        measured_session_count: expected_sessions,
        batch: Report {
            timing_identity: TIMING_IDENTITY,
            clock: "CLOCK_MONOTONIC/client-host/ns",
            arrival_schedule: if plan.min_duration_s.is_some() {
                "sustained-native-session-schedule-v1"
            } else {
                "declared-native-session-schedule-v1"
            },
            warmup_schedule: "session-preparation-v1",
            initialization_ns,
            warmup_started_ns,
            warmup_drained_ns,
            measured_started_ns,
            measured_drained_ns,
            cleanup_ns: now() - cleanup,
            warmup,
            requests,
            passed,
            interrupted,
            errors,
        },
    })
}

#[cfg(test)]
mod correlated_deadline_tests {
    use super::*;
    async fn sockets()->(Socket,WebSocketStream<TcpStream>) {
        let listener=tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url=format!("ws://{}",listener.local_addr().unwrap());
        let (server,client)=tokio::join!(async {
            tokio_tungstenite::accept_async(listener.accept().await.unwrap().0).await.unwrap()
        },connect_async(url));
        (client.unwrap().0,server)
    }
    fn call(sequence:usize)->JsonCall {
        JsonCall {body_file:String::new(),expected_tokens:Some(1),expected_cursor:Some(1),
            body:json!({"sequence":sequence,"request":{"step":0}})}
    }
    async fn reply(server:&mut WebSocketStream<TcpStream>,sequence:usize) {
        for value in [json!({"type":"response.delta","gc_id":"owner","sequence":sequence,
                "data":{"output_tokens":[7],"step":1}}),
            json!({"type":"response.done","gc_id":"owner","sequence":sequence})] {
            server.send(Message::Text(value.to_string().into())).await.unwrap();
        }
    }
    #[tokio::test]
    async fn expired_admission_does_not_claim_unconsumed_calls_are_exhausted() {
        let (mut socket,_server)=sockets().await;
        let (_sender,mut stop)=watch::channel(false);let mut cursor=0;
        let (rows,error)=correlated(&mut socket,&json!("owner"),0,&[call(1)],&[],false,
            now()-2_000_000_000,1.0,0.01,0.0,false,false,&AtomicUsize::new(0),
            Duration::from_secs(1),&mut stop,&mut cursor).await;
        assert!(rows.is_empty());assert!(error.is_none(),"{error:?}");
    }
    #[tokio::test]
    async fn delayed_timer_drains_admitted_response_without_sending_after_deadline() {
        let (mut socket,mut server)=sockets().await;
        let (_sender,mut stop)=watch::channel(false);let mut cursor=0;
        let calls=[call(1),call(2),call(3)];let ids=AtomicUsize::new(0);let owner=json!("owner");
        let request=correlated(&mut socket,&owner,0,&calls,&[],false,
            now(),0.05,0.025,0.0,true,false,&ids,Duration::from_secs(1),&mut stop,&mut cursor);
        let response=async {
            let message=server.next().await.unwrap().unwrap();assert!(message.is_text());
            // Intentionally delay this test's single-threaded event loop past
            // the send deadline while a real response is still outstanding.
            std::thread::sleep(Duration::from_millis(100));
            reply(&mut server,1).await;
        };
        let ((rows,error),())=tokio::join!(request,response);
        assert!(error.is_none(),"{error:?}");assert_eq!(rows.len(),1);
        assert!(rows[0].terminal_ns.is_some());assert!(rows[0].error.is_none());
        assert_eq!(ids.load(Ordering::Relaxed),1);assert_eq!(cursor,1);
    }
    #[tokio::test]
    async fn actual_corpus_exhaustion_before_deadline_still_fails() {
        let (mut socket,mut server)=sockets().await;
        let (_sender,mut stop)=watch::channel(false);let mut cursor=0;
        let calls=[call(1)];let ids=AtomicUsize::new(0);let owner=json!("owner");
        let request=correlated(&mut socket,&owner,0,&calls,&[],false,now(),10.0,0.01,0.0,
            false,false,&ids,Duration::from_secs(1),&mut stop,&mut cursor);
        let response=async {server.next().await.unwrap().unwrap();reply(&mut server,1).await;};
        let ((rows,error),())=tokio::join!(request,response);
        assert_eq!(rows.len(),1);assert_eq!(error.as_deref(),Some("prepared corpus exhausted before the sending deadline"));
        assert!(rows[0].terminal_ns.is_some());
    }
}
    #[test]
    fn suffix_ws_query_params_rewrites_session_ids_only_on_repeat_passes() {
        let url = "ws://127.0.0.1:8181/v1/realtime?session_id=s0&generation_id=g0&mode=duplex";
        assert_eq!(suffix_ws_query_params(url, 0), url);
        assert_eq!(
            suffix_ws_query_params(url, 2),
            "ws://127.0.0.1:8181/v1/realtime?session_id=s0-p2&generation_id=g0-p2&mode=duplex"
        );
    }

    #[tokio::test]
    async fn sustained_credit_stream_cycles_sessions_with_suffixed_query_ids() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let seen_uris = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let seen_clone = seen_uris.clone();
        let server = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let seen = seen_clone.clone();
                tokio::spawn(async move {
                    let callback = |req: &tokio_tungstenite::tungstenite::handshake::server::Request,
                                    resp: tokio_tungstenite::tungstenite::handshake::server::Response| {
                        seen.lock().unwrap().push(req.uri().to_string());
                        Ok(resp)
                    };
                    let Ok(mut ws) = tokio_tungstenite::accept_hdr_async(stream, callback).await else {
                        return;
                    };
                    let _ = ws
                        .send(Message::Text(
                            json!({"type":"session.created","sample_rate":24000,"frame_samples":1920,"input_frame_window":4}).to_string().into(),
                        ))
                        .await;
                    while let Some(Ok(msg)) = ws.next().await {
                        let text = match msg {
                            Message::Text(t) => t,
                            Message::Close(frame) => {
                                let _ = ws.close(frame).await;
                                let _ = ws.flush().await;
                                break;
                            }
                            _ => continue,
                        };
                        let Ok(val) = serde_json::from_str::<Value>(&text) else {
                            break;
                        };
                        match val["type"].as_str() {
                            Some("session.update") => {
                                let _ = ws.send(Message::Text(json!({"type":"session.updated"}).to_string().into())).await;
                            }
                            Some("input_audio_buffer.append") => {
                                let _ = ws.send(Message::Text(json!({"type":"response.frame.done","operation":"frame"}).to_string().into())).await;
                            }
                            Some("input_audio_buffer.commit") => {
                                tokio::time::sleep(Duration::from_millis(20)).await;
                                let pcm = base64::encode(0.1_f32.to_le_bytes());
                                let _ = ws.send(Message::Text(json!({"type":"response.text.delta","text":"hi"}).to_string().into())).await;
                                let _ = ws.send(Message::Text(json!({"type":"response.audio.delta","format":"pcm_f32le","sample_rate":24000,"audio":pcm}).to_string().into())).await;
                                let _ = ws.send(Message::Text(json!({"type":"response.frame.done","operation":"flush"}).to_string().into())).await;
                            }
                            _ => {}
                        }
                    }
                });
            }
        });
        let directory = std::env::temp_dir().join(format!("omni-ws-sustained-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(
            directory.join("frames.jsonl"),
            format!("{}\n", json!({"type":"input_audio_buffer.append","audio":""})),
        )
        .unwrap();
        let plan_path = directory.join("plan.json");
        let plan_json = json!({
            "version": 1,
            "concurrency": 2,
            "warmup_concurrency": 1,
            "timeout_s": 5.0,
            "min_duration_s": 0.12,
            "sessions": [
                {
                    "id": "requests-0",
                    "url": format!("ws://{address}/v1/realtime?session_id=ws0&generation_id=wg0"),
                    "hello": {"type":"session.created","sample_rate":24000,"frame_samples":1920},
                    "measured": true,
                    "flow": {
                        "kind": "credit_stream",
                        "update": {"type":"session.update"},
                        "frames_file": "frames.jsonl",
                        "commit": {"type":"input_audio_buffer.commit"},
                        "period_s": 0.0,
                        "post_terminal_grace_s": 0.005,
                        "require_text": true,
                        "require_audio": true
                    }
                },
                {
                    "id": "requests-1",
                    "url": format!("ws://{address}/v1/realtime?session_id=ws1&generation_id=wg1"),
                    "hello": {"type":"session.created","sample_rate":24000,"frame_samples":1920},
                    "measured": true,
                    "flow": {
                        "kind": "credit_stream",
                        "update": {"type":"session.update"},
                        "frames_file": "frames.jsonl",
                        "commit": {"type":"input_audio_buffer.commit"},
                        "period_s": 0.0,
                        "post_terminal_grace_s": 0.005,
                        "require_text": true,
                        "require_audio": true
                    }
                }
            ]
        });
        std::fs::write(&plan_path, serde_json::to_vec(&plan_json).unwrap()).unwrap();
        let plan = Plan::read(&plan_path).unwrap();
        let report = run(plan).await.unwrap();
        server.abort();
        assert!(report.batch.passed, "errors={:?}", report.batch.errors);
        assert_eq!(report.batch.arrival_schedule, "sustained-native-session-schedule-v1");
        assert!(report.batch.requests.len() > 2);
        assert!(report.batch.requests.iter().any(|r| r.pass_index.unwrap_or(0) >= 1));
        let uris = seen_uris.lock().unwrap();
        assert!(uris.iter().any(|u| u.contains("session_id=ws0-p1") || u.contains("session_id=ws1-p1")));
        std::fs::remove_dir_all(directory).unwrap();
    }
